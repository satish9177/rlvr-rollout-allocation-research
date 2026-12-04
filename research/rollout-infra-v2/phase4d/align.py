"""Fresh vLLM alignment panels, paired FP16 scoring and FP32 diagnostics."""

import argparse
from pathlib import Path
from statistics import mean, median
import sys
from time import monotonic, perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase4c'))
from common import append, boundary, file_sha, load_model, memory, read_json, setup, write_json
from adapter import attach, inspect
from contract import CAPTURE_ERROR, score_delta, validate_records
from rollout import Backend, fidelity
from trainer import selected

import torch
from transformers import AutoTokenizer

VERSION = 'phase4d-alignment-confirmation-v1'
HERE = Path(__file__).resolve().parent
MANIFEST = HERE / 'alignment_manifest.json'


def plan_rows(manifest, version, tokenize):
    prompts = {}
    for prompt in manifest['prompts']:
        ids = tokenize(prompt['text'])
        lo, hi = (12, 32) if prompt['band'] == 'short' else (64, 104)
        if not lo <= len(ids) <= hi:
            raise ValueError(f"{prompt['id']} has {len(ids)} tokens, outside {lo}–{hi}")
        prompts[prompt['id']] = ids
    plan = {}
    for row in manifest['panels'][version]['requests']:
        name = row['prompt']
        plan[row['request_id']] = (row['width'], dict(prompt_name=name, seed=row['seed'],
                                  group=f"{row['width']}-{name}", prompt_ids=prompts[name], sampler='raw'))
    if len(plan) != 64 or len({r['seed'] for _, r in plan.values()}) != 64:
        raise ValueError('Panel requires 64 unique request IDs and seeds')
    return prompts, plan


def snapshot(policy_version):
    historical = Path(__file__).resolve().parents[1] / 'phase4d-fixtures'
    return historical / ('adapters/v000' if policy_version == 0 else 'synthetic/v001')


def generation(args, log, base, prompts, plan, eos, manifest):
    engine = Backend(torch, args.model, log)
    barrier = dict(prompt_name='s0', group='barrier', prompt_ids=prompts['s0'],
                   seed=manifest['barrier_seed'], sampler='raw')
    old = None
    if args.action == 'generate' and args.policy == 1:
        old = engine.activate(snapshot(0), base)
        before, _ = engine.generate({'barrier-old': barrier}, old, eos, 1)
    policy = engine.activate(snapshot(args.policy), base)
    changed = None
    if old is not None:
        try:
            engine.generate({'stale-barrier': barrier}, old, eos, 1)
        except ValueError as exc:
            if str(exc) != 'Stale or unverified policy':
                raise
        else:
            raise RuntimeError('Old policy was admitted after exchange')
    row, seconds = engine.generate({'barrier': barrier}, policy, eos, 1)
    if old is not None:
        changed = max(abs(a - b) for a, b in zip(before[0]['first_probe'], row[0]['first_probe'], strict=True))
    write_json(args.out / 'barrier.json', dict(rows=row, seconds=seconds, fidelity=fidelity(row),
               stale_rejected=old is not None, synthetic_change=changed, memory=memory(torch)))
    if not fidelity(row)['passed'] or (changed is not None and changed < .02):
        raise RuntimeError('Synchronization probe failed')
    if args.action == 'fresh':
        earlier = read_json(args.out.parent / f'generate-{args.policy}/barrier.json')['rows'][0]
        sample = row[0]
        delta = max(abs(a - b) for name in ('first_probe', 'raw_logp', 'behavior_logp')
                    for a, b in zip(earlier[name], sample[name], strict=True))
        matched = all(sample[k] == earlier[k] for k in ('policy', 'generated_ids', 'prompt_ids', 'finish_reason'))
        passed = matched and delta <= CAPTURE_ERROR
        write_json(args.out / 'check.json', dict(passed=passed, token_and_policy_match=matched, max_delta=delta))
        return 0 if passed else 42
    rows = []
    items = list(plan.items())
    for offset in range(0, len(items), 4):
        boundary(torch, log.started)
        width = items[offset][1][0]
        group = {key: r for key, (_, r) in items[offset:offset+4]}
        actual, wall = engine.generate(group, policy, eos, width)
        capture = fidelity(actual)
        append(args.out / 'waves.jsonl', dict(rows=actual, width=width, seconds=wall, fidelity=capture, memory=memory(torch)))
        rows.extend(actual)
    capture = fidelity(rows)
    write_json(args.out / 'panel.json', dict(rows=rows, policy=policy.receipt(), fidelity=capture))
    return 0 if capture['passed'] else 42


def forward(model, rows, width, pad):
    start = perf_counter()
    with torch.inference_mode():
        scores = []
        for offset in range(0, len(rows), width):
            scores.extend(v.tolist() for v in selected(torch, model, rows[offset:offset+width], pad))
        torch.cuda.synchronize()
    return scores, perf_counter()-start


def compare_arm(rows, values, width, plan):
    records = []
    for row, lp in zip(rows, values, strict=True):
        records.append(dict(request_id=row['request_id'], rollout_width=plan[row['request_id']][0],
                            scorer_width=width, band='short' if row['prompt_name'].startswith('s') else 'long',
                            forward_logp=lp, **score_delta(row['raw_logp'], lp)))
    return records


def score(args, log, base, plan, eos, pad, manifest):
    panel = read_json(args.out.parent / f'generate-{args.policy}/panel.json')
    barrier = read_json(args.out.parent / f'fresh-{args.policy}/check.json')
    if not barrier['passed'] or not panel['fidelity']['passed']:
        raise ValueError('Missing capture or synchronization gate')
    rows = panel['rows']
    policy = inspect(snapshot(args.policy), base)
    validate_records(rows, policy, {key: r for key, (_, r) in plan.items()}, eos)
    if [row['request_id'] for row in rows] != list(plan):
        raise ValueError('Panel order differs')
    default = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    if default is not True:
        raise RuntimeError('FP16 default control must use runtime default True')
    model = load_model(torch, args.model, torch.float16, log)
    attach(torch, model, snapshot(args.policy), base)
    metrics = {}
    try:
        for width in (1, 4):
            last = {}
            timings = {True: [], False: []}
            for repetition in range(-1, manifest['timing_repetitions']):
                for flag in ((True, False) if repetition % 2 == 0 else (False, True)):
                    boundary(torch, log.started)
                    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = flag
                    if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is not flag:
                        raise RuntimeError('The scorer did not adopt the requested setting')
                    scores, seconds = forward(model, rows, width, pad)
                    if repetition >= 0:
                        timings[flag].append(seconds)
                        if flag in last and scores != last[flag]:
                            raise RuntimeError('Repeated scores changed with identical geometry and settings')
                        last[flag] = scores
            for key, flag in (('default', True), ('candidate', False)):
                records = compare_arm(rows, last[flag], width, plan)
                metrics[f'{key}-{width}'] = dict(flag=flag, seconds=timings[flag], records=records)
            write_json(args.out / f'fp16-{width}.json', {k: v for k, v in metrics.items() if k.endswith(f'-{width}')})
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = default
    del model
    torch.cuda.empty_cache()
    model = load_model(torch, args.model, torch.float32, log)
    attach(torch, model, snapshot(args.policy), base)
    for width in (1, 4):
        values, seconds = forward(model, rows, width, pad)
        metrics[f'fp32-{width}'] = dict(seconds=seconds, records=compare_arm(rows, values, width, plan))
        write_json(args.out / f'fp32-{width}.json', metrics[f'fp32-{width}'])
    summary = {}
    for key, value in metrics.items():
        records = value['records']
        summary[key] = dict(fails=[r for r in records if not r['passed']], mean_abs_error=mean(r['mean_error'] for r in records),
                            maximum=max(r['max_error'] for r in records), max_response_mean=max(r['mean_error'] for r in records),
                            median_seconds=median(value['seconds']) if isinstance(value['seconds'], list) else value['seconds'])
    passed = not any(value['fails'] for key, value in summary.items() if key.startswith('candidate'))
    write_json(args.out / 'decision.json', dict(passed=passed, policy=policy.receipt(), trajectories=len(rows),
               tokens=sum(len(r['generated_ids']) for r in rows), capture=panel['fidelity'], summary=summary, memory=memory(torch)))
    return 0 if passed else 42


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('generate', 'fresh', 'score'))
    parser.add_argument('--policy', type=int, choices=(0, 1), required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    if args.policy == 1 and not read_json(args.out.parent / 'score-0/decision.json')['passed']:
        raise RuntimeError('The zero-adapter confirmation did not pass')
    log, base = setup(torch, args, VERSION)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    manifest = read_json(MANIFEST)
    prompts, plans = plan_rows(manifest, args.policy, lambda text: tokenizer(text, add_special_tokens=False).input_ids)
    write_json(args.out / 'plan.json', dict(manifest_sha256=file_sha(MANIFEST), prompt_ids=prompts, requests=plans))
    eos = read_json(args.model / 'generation_config.json')['eos_token_id']
    if args.action == 'score':
        return score(args, log, base, plans, eos, tokenizer.pad_token_id, manifest)
    return generation(args, log, base, prompts, plans, eos, manifest)


if __name__ == '__main__':
    raise SystemExit(main())
