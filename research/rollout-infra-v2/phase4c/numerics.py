"""Exact-token replay of the preregistered Phase 4B failure and its controls."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from statistics import mean
from time import monotonic, perf_counter

from common import boundary, digest, file_sha, load_model, memory, read_json, setup, write_json
from adapter import attach, inspect
from safetensors.torch import load_file

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

VERSION = 'phase4c-exact-replay-v1'
SEED, TARGET, RESPONSE_INDEX = 32003, 7138, 2
PRIMARY = ('default-single', 'default-batch')


def replay_rows(prior):
    rows = read_json(prior / 'serial.json')['rows']
    original = read_json(prior / 'numerics.json')
    if len(rows) != 8 or original['passed'] or original['failures'] != ['smoke-serial-0-3']:
        raise ValueError('Unexpected Phase 4B archived cohort')
    index, = [i for i, row in enumerate(rows) if row['seed'] == SEED]
    suspect = rows[index]
    if suspect['generated_ids'][RESPONSE_INDEX] != TARGET or index != 3:
        raise ValueError('Preregistered failing token differs from the archive')
    archived = next(row for row in original['original_lanes']['serial']['scoring']['4']['records']
                    if row['request_id'] == suspect['request_id'])
    if not .0613 < archived['max_error'] < .0615:
        raise ValueError('The archived error differs')
    return rows, index, archived


def full(model, ids, prompt, count):
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    return logits[:, prompt - 1:prompt + count - 1]


def cached(model, ids, prompt, count):
    cache = None
    found = []
    for index in range(count):
        tail = prompt + index
        current = ids[:, :prompt] if index == 0 else ids[:, tail - 1:tail]
        answer = model(input_ids=current, attention_mask=torch.ones_like(ids[:, :tail]),
                       use_cache=True, past_key_values=cache)
        cache = answer.past_key_values
        found.append(answer.logits[:, -1:, :])
    return torch.cat(found, dim=1)


@contextmanager
def capture_layers(model, slot, position, destination):
    def install(layer, name):
        def record(_module, _inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            destination[name] = value[slot, position].float().cpu()
        handles.callback(layer.register_forward_hook(record).remove)

    with ExitStack() as handles:
        for index, layer in enumerate(model.model.layers):
            for label, mod in [('norm', layer.input_layernorm), ('q', layer.self_attn.q_proj),
                               ('attention', layer.self_attn), ('mlp', layer.mlp), ('block', layer)]:
                install(mod, f'{index:02d}.{label}')
        install(model.model.norm, 'final.norm')
        yield


def reduction(logits):
    row = logits.detach().float().cpu()
    wide = row.double()
    lse32, lse64 = row.logsumexp(0).item(), wide.logsumexp(0).item()
    return dict(logit=row[TARGET].item(), lse_fp32=lse32, lse_fp64=lse64,
                selected_fp64=wide.log_softmax(0)[TARGET].item(),
                normalization_delta=lse32-lse64)


def score_case(model, rows, suspect, width, backend, kv, hooks=False, profile=False):
    scored, tapped, ops = [], {}, []
    start = perf_counter()
    math = sdpa_kernel(SDPBackend.MATH) if backend == 'math' else nullcontext()
    with torch.inference_mode(), math:
        for offset in range(0, len(rows), width):
            batch = rows[offset:offset + width]
            lengths = {(len(r['prompt_ids']), len(r['generated_ids'])) for r in batch}
            (prompt, count), = lengths
            ids = torch.tensor([r['prompt_ids'] + r['generated_ids'] for r in batch], device='cuda')
            has_suspect = offset <= suspect < offset + len(batch)
            capture = capture_layers(model, suspect-offset, prompt+RESPONSE_INDEX-1, tapped) if has_suspect and hooks else nullcontext()
            profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if has_suspect and profile else nullcontext()
            with profiler as trace, capture:
                logits = (cached if kv else full)(model, ids, prompt, count)
                selected = logits.log_softmax(dim=-1, dtype=torch.float32).gather(
                    2, ids[:, prompt:].unsqueeze(-1)).squeeze(-1).tolist()
                if has_suspect:
                    reduce = reduction(logits[suspect-offset, RESPONSE_INDEX])
            if trace is not None:
                ops = sorted({item.key for item in trace.key_averages() if 'scaled_dot_product' in item.key})
            scored.extend(dict(seed=r['seed'], request_id=r['request_id'], logp=lp)
                          for r, lp in zip(batch, selected, strict=True))
            del logits
    return dict(width=width, backend=backend, cached=kv, scores=scored, suspect=reduce, attention_ops=ops,
                seconds=perf_counter()-start, memory=memory(torch)), tapped


def difference(left, right):
    signed = [b-a for x, y in zip(left['scores'], right['scores'], strict=True)
              for a, b in zip(x['logp'], y['logp'], strict=True)]
    a = left['scores'][3]['logp'][RESPONSE_INDEX]
    b = right['scores'][3]['logp'][RESPONSE_INDEX]
    return dict(maximum=max(map(abs, signed)), average=mean(map(abs, signed)), failing_position=b-a)


def compare_layers(left, right):
    if left.keys() != right.keys():
        raise ValueError('Layer observations do not line up')
    return {name: dict(rms=(right[name]-x).square().mean().sqrt().item(),
                       max_abs=(right[name]-x).abs().max().item(), reference_rms=x.square().mean().sqrt().item())
            for name, x in left.items()}


def precision(args, rows, suspect, dtype, base, log):
    label = str(dtype).split('.')[-1]
    model = load_model(torch, args.model, dtype, log)
    original = model.model.layers[0].self_attn.q_proj
    boot = args.prior / 'adapters/v000'
    synthetic = args.prior / 'synthetic/v001'
    policy, _ = attach(torch, model, boot, base)
    if any(row['policy'] != policy.receipt() for row in rows):
        raise ValueError('Archived rollout policy differs from verified replay weights')
    results, layers = {}, {}
    configurations = (
        ('default-single', 1, 'default', False), ('default-batch', 4, 'default', False),
        ('math-single', 1, 'math', False), ('math-batch', 4, 'math', False),
        ('cached-single', 1, 'default', True), ('cached-batch', 4, 'default', True),
    )
    for name, width, backend, kv in configurations:
        boundary(torch, log.started)
        with log.span('replay.case', dtype=label, name=name):
            result, tapped = score_case(model, rows, suspect, width, backend, kv, hooks=name in PRIMARY,
                                        profile=name in ('default-batch', 'math-batch'))
        results[name] = result
        if tapped:
            layers[name] = tapped
        write_json(args.out / f'{label}-{name}.json', result)

    # A zero fixture is equivalent to removing LoRA. The nonzero fixture
    # checks operation ordering and the one-time rounded weight merge.
    attention = model.model.layers[0].self_attn
    attention.q_proj = original
    results['base-without-adapter'], _ = score_case(model, rows, suspect, 4, 'default', False)
    _, (a, b) = attach(torch, model, synthetic, base)
    results['synthetic-split'], _ = score_case(model, rows, suspect, 4, 'default', False)
    with torch.no_grad():
        merged = torch.nn.Linear(original.in_features, original.out_features, bias=False,
                                 dtype=dtype, device=original.weight.device)
        merged.weight.copy_((original.weight.float() + b.float() @ a.float()).to(dtype))
    attention.q_proj = merged.eval()
    results['synthetic-merged'], _ = score_case(model, rows, suspect, 4, 'default', False)
    for name in ('base-without-adapter', 'synthetic-split', 'synthetic-merged'):
        write_json(args.out / f'{label}-{name}.json', results[name])
    return results, layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    start = monotonic()
    rows, suspect, archived = replay_rows(args.prior)
    log, base = setup(torch, args, VERSION)
    original = dict(scores=[dict(logp=row['raw_logp']) for row in rows])
    write_json(args.out / 'replay-packet.json', dict(rows=rows, archived_failure=archived, inputs={
        name: file_sha(args.prior / name) for name in ('serial.json', 'numerics.json')}, seed=SEED,
        token=TARGET, zero_index_in_response=RESPONSE_INDEX, prompt_response_digest=digest([
            [r['prompt_ids'], r['generated_ids']] for r in rows])))
    cases, layers = {}, {}
    for dtype in (torch.float16, torch.float32):
        name = str(dtype).split('.')[-1]
        cases[name], layers[name] = precision(args, rows, suspect, dtype, base, log)
        torch.cuda.empty_cache()
    contrasts = {}
    for name, group in cases.items():
        paired = (('default-single', 'default-batch'), ('math-single', 'math-batch'),
                  ('default-single', 'math-single'), ('default-batch', 'math-batch'),
                  ('default-single', 'cached-single'), ('default-batch', 'cached-batch'),
                  ('default-batch', 'base-without-adapter'), ('synthetic-split', 'synthetic-merged'))
        contrasts[name] = {f'{a} -> {b}': difference(group[a], group[b]) for a, b in paired}
    contrasts['FP16 -> FP32'] = {name: difference(cases['float16'][name], cases['float32'][name]) for name in PRIMARY}
    write_json(args.out / 'result.json', dict(contrasts=contrasts, compared_to_archived_vllm={
        dtype: {name: difference(original, case) for name, case in group.items() if not name.startswith('synthetic')}
        for dtype, group in cases.items()},
        failure_token_scores={dtype: {name: row['scores'][suspect]['logp'][RESPONSE_INDEX] for name, row in group.items()}
                              for dtype, group in cases.items()},
        layer_stats={dtype: compare_layers(probes['default-single'], probes['default-batch'])
                     for dtype, probes in layers.items()} | {'FP16_to_FP32_single': compare_layers(
                         layers['float16']['default-single'], layers['float32']['default-single'])},
        wall_s=monotonic()-start, memory=memory(torch)))


if __name__ == '__main__':
    main()
