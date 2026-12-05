"""Phase 7A GPU stages on the local RTX 5050: batched-decoding equivalence and controlled throughput.

equivalence: historical serial HF path vs the batched decoder (B = 1, 2, 4, 8) on development prompts with
             fresh seeds, under the zero, synthetic and a trained rank-8 adapter; gates G1-G7 of PROTOCOL.md.
bench:       matched serial and batched workloads, round-robin over configurations, one warmup and three
             measured trials each, zero and trained adapters.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import monotonic, perf_counter

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase5c'), str(HERE)]
import run as runner  # noqa: E402  (adds the historical phase paths and pins the FP32 setup)
import batched  # noqa: E402
from common import append, write_json  # noqa: E402
from contract import Admission  # noqa: E402
from freeze_hf_bank import derived_seed  # noqa: E402
from reference import CAPTURE_ERROR, MAX_ERROR, compare, draw, validate_row  # noqa: E402
from rollout_policy import generate_batch, score_response  # noqa: E402
from sampling_contract import TRAIN_SAMPLING, compare_chosen_logprobs  # noqa: E402
import adapter8  # noqa: E402

import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from transformers import GenerationConfig  # noqa: E402

VERSION = 'phase7a-hf-batched-rollout-v1'
WORKLOAD = V2 / 'phase5d' / 'workload_c_v2.json'
TRAINED = V2 / 'phase6b/evidence/phase6b-local-001/fixed4/train-84121/policies/v024'
TRAIN_CAP, EVAL_CAP = 32, 64
GROUP = 4
BATCHES = (2, 4, 8)
TRIALS = 4  # The first is warmup.
# Software smoke: its own seed namespace and a reduced request set, never the frozen Phase 7A requests.
SMOKE = os.environ.get('PHASE7A_SMOKE') == '1'
NS = 'phase7a-smoke' if SMOKE else 'phase7a'


def utc():
    return datetime.now(timezone.utc).isoformat()


class Context:
    def __init__(self, args, stage):
        self.args, self.out = args, args.out
        self.log, self.base, self.tok, self.model, self.eos = runner.setup(args, stage)
        self.data = runner.workload(WORKLOAD)
        self.pad = self.tok.pad_token_id
        root = args.out / 'policies'
        root.mkdir()
        zero_path, zero = adapter8.publish(torch, root, self.base, 0, adapter8.fixture(torch, 'zero'))
        synthetic_root = args.out / 'policies-synthetic'
        synthetic_root.mkdir()
        synthetic_path, synthetic = adapter8.publish(torch, synthetic_root, self.base, 0,
                                                     adapter8.fixture(torch, 'synthetic'))
        trained = adapter8.inspect(TRAINED, self.base)
        self.adapters = dict(zero=(zero_path, zero), synthetic=(synthetic_path, synthetic), trained=(TRAINED, trained))
        attached, self.parameters = adapter8.attach(torch, self.model, zero_path, self.base)
        if attached != zero:
            raise RuntimeError('Attached adapter identity differs')
        self.ids = sorted(self.data['development'])[:8 if SMOKE else None]
        self.prompts = {i: runner.prompt(self.tok, self.data['development'][i], self.data)
                        for i in sorted(self.data['development'])}
        self.probes = runner.probe_ids(self.data)[:2 if SMOKE else None]
        self.count = 0

    def use(self, label):
        path, policy = self.adapters[label]
        adapter8.reload(torch, path, policy, self.parameters)
        admission = Admission()
        admission.activate(policy)
        return policy, admission

    def name(self, label):
        self.count += 1
        return f'{label}/{self.count}'


def serial_row(ctx, policy, admission, ids, seed, cap, label):
    name = ctx.name(label)
    admission.submit(name, policy)
    row = draw(ctx.model, ctx.tok, ids, seed, policy, cap)
    validate_row(row, policy, ctx.eos, cap)
    if not row['capture']['passed']:
        raise RuntimeError('Serial multinomial capture failed')
    admission.finish(name)
    return dict(row, request_id=name, cap=cap)


def serial_greedy(ctx, ids, cap):
    r, = generate_batch(ctx.model, ctx.tok, [ids], cap, 0, greedy=True)
    return dict(generated_ids=list(r.token_ids), truncated=r.truncated)


def hf_plain(ctx, ids, seed, cap):
    """Uninstrumented Transformers sampling (no capture processors, no multinomial patch): overhead baseline."""
    from rollout_policy import generation_seed
    config = GenerationConfig(max_new_tokens=cap, pad_token_id=ctx.pad, eos_token_id=sorted(ctx.eos), use_cache=True,
                              **TRAIN_SAMPLING)
    tensor = torch.tensor([ids], device='cuda')
    with generation_seed(seed, tensor.device), torch.inference_mode():
        ctx.model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor), generation_config=config,
                           use_model_defaults=False)


def batch_rows(ctx, policy, admission, prompts, seeds, cap, label, *, observe=None, capture=True, check=True,
               prefill='separate'):
    names = [ctx.name(label) for _ in prompts]
    for name in names:
        admission.submit(name, policy)
    rows, trace = batched.decode(ctx.model, prompts, cap, ctx.eos, ctx.pad, seeds=seeds, observe=observe,
                                 capture=capture, prefill=prefill)
    out = []
    for name, ids, seed, row in zip(names, prompts, seeds, rows, strict=True):
        record = dict(seed=seed, prompt_ids=list(ids), generated_ids=row.generated_ids, truncated=row.truncated,
                      behavior_logp=row.behavior_logp, phase1_logp=row.phase1_logp, policy=policy.receipt(),
                      request_id=name, cap=cap)
        if check:
            record['capture'] = compare_chosen_logprobs(torch.tensor(row.behavior_logp), torch.tensor(row.phase1_logp),
                                                        max_tol=CAPTURE_ERROR, mean_tol=CAPTURE_ERROR)
            validate_row(record, policy, ctx.eos, cap)
        admission.finish(name)
        out.append(record)
    return out, trace


def chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


# ---------------------------------------------------------------------------------------------- equivalence

class Recorder:
    """Per-step float32 logits of every active row, kept on the host (diagnostics only)."""

    def __init__(self, n):
        self.logits = [[] for _ in range(n)]

    def __call__(self, step, active, logits):
        host = logits.cpu()
        for j, r in enumerate(active):
            self.logits[r].append(host[j])


def replay_serial(ctx, ids, tokens):
    recorder = Recorder(1)
    batched.decode(ctx.model, [ids], len(tokens), ctx.eos, ctx.pad, mode='forced', forced=[tokens], observe=recorder)
    return recorder.logits[0]


def history_metrics(batched_logits, serial_logits, tokens):
    """Identical token histories, two geometries: full-vocabulary and chosen-token disagreement per step."""
    a = torch.stack(batched_logits).double().log_softmax(-1)
    b = torch.stack(serial_logits).double().log_softmax(-1)
    # Probabilities exactly as the generation path forms them (float32 softmax), for total variation.
    pa = torch.stack(batched_logits).softmax(-1).double()
    pb = torch.stack(serial_logits).softmax(-1).double()
    index = torch.tensor(tokens).unsqueeze(1)
    chosen = (a.gather(1, index) - b.gather(1, index)).abs().squeeze(1)
    return dict(steps=len(tokens), max_full_logp=(a - b).abs().max().item(),
                max_chosen_logp=chosen.max().item(), mean_chosen_logp=chosen.mean().item(),
                max_tv=(.5 * (pa - pb).abs().sum(-1)).max().item(),
                argmax_agree=bool((a.argmax(-1) == b.argmax(-1)).all()))


def divergence(seed, serial_tokens, batch_tokens, batched_logits, serial_logits):
    """First differing step under one seed: is it the same exponential race with different probabilities?"""
    step = next((i for i, (x, y) in enumerate(zip(serial_tokens, batch_tokens)) if x != y), None)
    if step is None:
        return None
    pb = batched_logits[step].cuda().unsqueeze(0).softmax(-1)
    ps = serial_logits[step].cuda().unsqueeze(0).softmax(-1)
    choice_b, q = batched.exponential_choice(pb, seed, step)
    choice_s, _ = batched.exponential_choice(ps, seed, step)
    race = (pb / q).double().squeeze(0)
    top = race.topk(2).values
    tokens = [serial_tokens[step], batch_tokens[step]]
    return dict(step=step, serial_token=tokens[0], batched_token=tokens[1],
                reconstructed_serial=choice_s == tokens[0], reconstructed_batched=choice_b == tokens[1],
                race_relative_margin=(top[0] / top[1] - 1).item(),
                logp_delta_at_tokens=[(pb[0, t].double().log() - ps[0, t].double().log()).item() for t in tokens],
                serial_logp=[ps[0, t].double().log().item() for t in tokens])


def greedy_flip(batched_logits, serial_logits, serial_tokens, batch_tokens):
    step = next((i for i, (x, y) in enumerate(zip(serial_tokens, batch_tokens)) if x != y), None)
    if step is None:
        return None
    s = serial_logits[step].double().log_softmax(-1)
    b = batched_logits[step].double().log_softmax(-1)
    top = s.topk(2)
    return dict(step=step, serial_token=serial_tokens[step], batched_token=batch_tokens[step],
                serial_top2_gap=(top.values[0] - top.values[1]).item(),
                batched_top2_gap=(b.topk(2).values[0] - b.topk(2).values[1]).item(),
                tokens_are_serial_top2=sorted(top.indices.tolist()) == sorted([serial_tokens[step], batch_tokens[step]]))


def sampled_case(ctx, policy, admission, label, plan, geometry, cap, sink):
    """plan: list of (id, seed). geometry: list of batches of plan indices. Returns per-row receipts."""
    serial = [serial_row(ctx, policy, admission, ctx.prompts[i], s, cap, f'{label}/serial') for i, s in plan]
    single = []
    for i, s in plan:
        rows, _ = batch_rows(ctx, policy, admission, [ctx.prompts[i]], [s], cap, f'{label}/b1')
        single.append(rows[0])
    receipts = []
    for k, (a, b) in enumerate(zip(serial, single, strict=True)):
        receipts.append(dict(case=label, geometry='B1', index=k, id=plan[k][0], seed=plan[k][1],
                             bitwise_serial=all(a[x] == b[x] for x in ('generated_ids', 'behavior_logp', 'phase1_logp',
                                                                       'truncated'))))
    for size in BATCHES:
        for batch in geometry[size]:
            recorder = Recorder(len(batch))
            rows, trace = batch_rows(ctx, policy, admission, [ctx.prompts[plan[k][0]] for k in batch],
                                     [plan[k][1] for k in batch], cap, f'{label}/b{size}', observe=recorder)
            compare(ctx.model, rows)
            with torch.no_grad():
                group_teacher = batched.score_group(ctx.model, [r['prompt_ids'] for r in rows],
                                                    [r['generated_ids'] for r in rows])
            for j, (k, row) in enumerate(zip(batch, rows, strict=True)):
                tokens = row['generated_ids']
                reference = replay_serial(ctx, row['prompt_ids'], tokens)
                same = tokens == serial[k]['generated_ids']
                receipts.append(dict(
                    case=label, geometry=f'B{size}', index=k, id=plan[k][0], seed=plan[k][1], tokens=len(tokens),
                    shared_prefill=trace.prefill_rows == 1, identical_to_serial=same,
                    truncated=row['truncated'], capture=row['capture'], teacher=row['numerics'],
                    batched_teacher_vs_serial_teacher=(group_teacher[j].double().cpu()
                                                       - torch.tensor(row['forward_logp']).double()).abs().max().item(),
                    history=history_metrics(recorder.logits[j], reference, tokens),
                    first_token_bitwise=bool(torch.equal(recorder.logits[j][0], reference[0])),
                    divergence=None if same else divergence(
                        plan[k][1], serial[k]['generated_ids'], tokens, recorder.logits[j],
                        replay_serial(ctx, row['prompt_ids'], serial[k]['generated_ids']))))
                append(sink, receipts[-1])
    return receipts


def greedy_case(ctx, label, ids, cap, sink):
    serial = [serial_greedy(ctx, ctx.prompts[i], cap) for i in ids]
    receipts = []
    for k, i in enumerate(ids):
        (row,), _ = batched.decode(ctx.model, [ctx.prompts[i]], cap, ctx.eos, ctx.pad, mode='greedy')
        receipts.append(dict(case=label, geometry='B1', index=k, id=i,
                             bitwise_serial=row.generated_ids == serial[k]['generated_ids']
                             and row.truncated == serial[k]['truncated']))
    for size in BATCHES:
        for batch in chunks(list(range(len(ids))), size):
            recorder = Recorder(len(batch))
            rows, _ = batched.decode(ctx.model, [ctx.prompts[ids[k]] for k in batch], cap, ctx.eos, ctx.pad,
                                     mode='greedy', observe=recorder)
            for j, (k, row) in enumerate(zip(batch, rows, strict=True)):
                tokens = row.generated_ids
                reference = replay_serial(ctx, ctx.prompts[ids[k]], tokens)
                same = tokens == serial[k]['generated_ids']
                receipts.append(dict(
                    case=label, geometry=f'B{size}', index=k, id=ids[k], tokens=len(tokens), identical_to_serial=same,
                    history=history_metrics(recorder.logits[j], reference, tokens),
                    flip=None if same else greedy_flip(recorder.logits[j],
                                                       replay_serial(ctx, ctx.prompts[ids[k]], serial[k]['generated_ids']),
                                                       serial[k]['generated_ids'], tokens)))
                append(sink, receipts[-1])
    return receipts


def gates(receipts, policy_checks=(True,)):
    sampled = [r for r in receipts if r['case'].endswith(('train', 'eval')) and r['geometry'] != 'B1']
    greedy = [r for r in receipts if r['case'].endswith('greedy') and r['geometry'] != 'B1']
    singles = [r for r in receipts if r['geometry'] == 'B1']
    diverged = [r['divergence'] for r in sampled if r['divergence']]
    flips = [r['flip'] for r in greedy if r['flip']]
    history = [r['history'] for r in sampled + greedy]
    result = dict(
        G1_serial_identity=all(r['bitwise_serial'] for r in singles),
        G2_capture=all(r['capture']['passed'] for r in sampled),
        G3_teacher=all(r['teacher']['passed'] for r in sampled),
        G4_identical_history=all(h['max_chosen_logp'] <= MAX_ERROR and h['max_tv'] <= MAX_ERROR for h in history),
        G5_random_stream=all(d['reconstructed_serial'] and d['reconstructed_batched'] for d in diverged)
        and all(r['first_token_bitwise'] for r in sampled if r['shared_prefill']),
        G6_greedy_near_ties=all(f['serial_top2_gap'] <= MAX_ERROR and f['tokens_are_serial_top2'] for f in flips),
        G7_policy_identity=all(policy_checks))
    summary = dict(
        rows=dict(sampled=len(sampled), greedy=len(greedy), single=len(singles)),
        sampled_identical=sum(r['identical_to_serial'] for r in sampled),
        greedy_identical=sum(r['identical_to_serial'] for r in greedy),
        divergences=len(diverged), greedy_flips=len(flips),
        max_capture=max(r['capture']['max_abs_diff'] for r in sampled),
        max_teacher=max(r['teacher']['max_abs_diff'] for r in sampled),
        max_teacher_mean=max(r['teacher']['mean_abs_diff'] for r in sampled),
        max_history_chosen=max(h['max_chosen_logp'] for h in history),
        max_history_full=max(h['max_full_logp'] for h in history),
        max_history_tv=max(h['max_tv'] for h in history),
        max_batched_teacher_vs_serial=max(r['batched_teacher_vs_serial_teacher'] for r in sampled),
        min_divergence_margin=min((d['race_relative_margin'] for d in diverged), default=None),
        max_flip_gap=max((f['serial_top2_gap'] for f in flips), default=None))
    return result, summary


def equivalence(args):
    started = monotonic()
    ctx = Context(args, 'phase7a-equivalence')
    sink = args.out / 'equivalence.jsonl'
    receipts, identities, policy_checks = [], {}, []
    probe = ctx.prompts[ctx.probes[0]]
    zero_first = None
    for label in ('zero', 'synthetic', 'trained'):
        policy, admission = ctx.use(label)
        identities[label] = policy.receipt()
        # The batched path must see the adapter just reloaded: its shared-prefill first-step distribution equals
        # a fresh serial no-cache forward, and nonzero adapters move it away from the zero adapter.
        serial_first = runner.first_logits(ctx.model, probe).log_softmax(-1)
        recorder = Recorder(GROUP)
        batched.decode(ctx.model, [probe] * GROUP, 1, ctx.eos, ctx.pad, mode='forced', forced=[[0]] * GROUP,
                       observe=recorder)
        batch_first = [r[0].double().log_softmax(-1) for r in recorder.logits]
        zero_first = serial_first if label == 'zero' else zero_first
        moved = (serial_first - zero_first).abs().max().item()
        check = dict(label=label, policy=policy.receipt(),
                     max_batched_vs_serial=max((b - serial_first).abs().max().item() for b in batch_first),
                     change_from_zero=moved)
        check['passed'] = check['max_batched_vs_serial'] <= MAX_ERROR and (moved > 1e-3 if label != 'zero' else True)
        policy_checks.append(check)
        append(sink, dict(case='policy', **check))
        # Training geometry: the eight probe prompts, four fresh draws each, cap 32.
        plan = [(i, derived_seed(NS, 'equivalence', label, i, d)) for i in ctx.probes for d in range(GROUP)]
        groups = chunks(list(range(len(plan))), GROUP)
        geometry = {2: [g[:2] for g in groups] + [g[2:] for g in groups], 4: groups,
                    8: [a + b for a, b in zip(groups[0::2], groups[1::2])]}
        receipts += sampled_case(ctx, policy, admission, f'{label}/train', plan, geometry, TRAIN_CAP, sink)
        # Evaluation geometry: all 32 development prompts, two draws each, mixed-prompt batches, cap 64.
        plan = [(i, derived_seed(NS, 'equivalence-eval', label, i, d)) for d in range(2) for i in ctx.ids]
        geometry = {size: chunks(list(range(len(plan))), size) for size in BATCHES}
        receipts += sampled_case(ctx, policy, admission, f'{label}/eval', plan, geometry, EVAL_CAP, sink)
        receipts += greedy_case(ctx, f'{label}/greedy', ctx.ids, EVAL_CAP, sink)
        if admission.pending:
            raise RuntimeError('Requests left outstanding')
    result, summary = gates(receipts, [c['passed'] for c in policy_checks])
    by_adapter = {label: gates([r for r in receipts if r['case'].startswith(label)])[1]
                  for label in ('zero', 'synthetic', 'trained')}
    write_json(args.out / 'equivalence.json', dict(
        version=VERSION, gates=result, passed=all(result.values()), summary=summary, by_adapter=by_adapter,
        policies=identities, policy_checks=policy_checks, elapsed_s=monotonic() - started, memory=runner.snapshot()))
    print('gates', result, flush=True)
    print('summary', summary, flush=True)
    return 0 if all(result.values()) else 44


# ---------------------------------------------------------------------------------------------------- bench

def timed(fn):
    torch.cuda.synchronize()
    start, tick = utc(), perf_counter()
    value = fn()
    torch.cuda.synchronize()
    return value, perf_counter() - tick, start, utc()


def workloads(ctx):
    train = [(i, derived_seed(NS, 'bench-train', i, d)) for i in ctx.probes for d in range(GROUP)]
    evaluate = [(i, derived_seed(NS, 'bench-eval', i)) for i in ctx.ids]
    qualify = [(item['id'], derived_seed(NS, 'bench-qualify', item['id']))
               for item in ctx.data['calibration'][:GROUP]]
    return train, evaluate, qualify


def configurations(ctx, policy, admission):
    train, evaluate, qualify = workloads(ctx)
    p = ctx.prompts

    def serial(plan, cap):
        def run():
            rows = [serial_row(ctx, policy, admission, p[i], s, cap, 'bench') for i, s in plan]
            return rows, None
        return run

    def plain(plan, cap):
        def run():
            for i, s in plan:
                hf_plain(ctx, p[i], s, cap)
            return None, None
        return run

    def grouped(plan, cap, batches, capture=True, prefill='separate'):
        def run():
            rows, traces = [], []
            for batch in batches:
                out, trace = batch_rows(ctx, policy, admission, [p[plan[k][0]] for k in batch],
                                        [plan[k][1] for k in batch], cap, 'bench', capture=capture, check=capture,
                                        prefill=prefill)
                rows += out
                traces.append(trace)
            return rows, traces
        return run

    def greedy_serial(plan, cap):
        def run():
            return [serial_greedy(ctx, p[i], cap) for i, _ in plan], None
        return run

    def greedy_grouped(plan, cap, batches, prefill='separate'):
        def run():
            rows, traces = [], []
            for batch in batches:
                out, trace = batched.decode(ctx.model, [p[plan[k][0]] for k in batch], cap, ctx.eos, ctx.pad,
                                            mode='greedy', prefill=prefill)
                rows += [asdict(r) for r in out]
                traces.append(trace)
            return rows, traces
        return run

    def qualification(batch, teacher):
        def run():
            if batch:
                rows, traces = grouped(qualify, TRAIN_CAP, [list(range(GROUP))])()
            else:
                rows, traces = serial(qualify, TRAIN_CAP)()
            if teacher == 'serial':
                compare(ctx.model, rows)
            else:
                with torch.no_grad():
                    scored = batched.score_group(ctx.model, [r['prompt_ids'] for r in rows],
                                                 [r['generated_ids'] for r in rows])
                for row, current in zip(rows, scored, strict=True):
                    row['numerics'] = compare_chosen_logprobs(current.new_tensor(row['behavior_logp']), current,
                                                              max_tol=MAX_ERROR, mean_tol=MAX_ERROR)
            if not all(r['numerics']['passed'] for r in rows):
                raise RuntimeError('Qualification numerics failed in the benchmark')
            return rows, traces
        return run

    n = list(range(len(train)))
    shared = {size: [g[i:i + size] for g in chunks(n, GROUP) for i in range(0, GROUP, size)] for size in (1, 2, 4)}
    e = list(range(len(evaluate)))
    configs = {
        'train/hf_serial': serial(train, TRAIN_CAP),
        'train/hf_plain': plain(train, TRAIN_CAP),
        'train/b1': grouped(train, TRAIN_CAP, shared[1]),
        'train/b1_nocapture': grouped(train, TRAIN_CAP, shared[1], capture=False),
        'train/b2_shared': grouped(train, TRAIN_CAP, shared[2]),
        'train/b4_shared': grouped(train, TRAIN_CAP, shared[4]),
        'train/b4_nocapture': grouped(train, TRAIN_CAP, shared[4], capture=False),
        'train/b8_two_groups': grouped(train, TRAIN_CAP, chunks(n, 8)),
        'eval_sampled/hf_serial': serial(evaluate, EVAL_CAP),
        **{f'eval_sampled/b{size}': grouped(evaluate, EVAL_CAP, chunks(e, size)) for size in (1, *BATCHES)},
        'eval_sampled/b8_joint_prefill': grouped(evaluate, EVAL_CAP, chunks(e, 8), prefill='joint'),
        'eval_greedy/hf_serial': greedy_serial(evaluate, EVAL_CAP),
        **{f'eval_greedy/b{size}': greedy_grouped(evaluate, EVAL_CAP, chunks(e, size)) for size in (1, *BATCHES)},
        'eval_greedy/b8_joint_prefill': greedy_grouped(evaluate, EVAL_CAP, chunks(e, 8), prefill='joint'),
        'qualify/hf_serial': qualification(False, 'serial'),
        'qualify/b4_serial_teacher': qualification(True, 'serial'),
        'qualify/b4_batched_teacher': qualification(True, 'batched'),
    }
    return configs, train


def teacher_costs(ctx, policy, admission, train):
    """Teacher-forcing cost on identical training-geometry rows: one forward per row vs one per group."""
    groups = [batch_rows(ctx, policy, admission, [ctx.prompts[i]] * GROUP, [s for _, s in train[k:k + GROUP]],
                         TRAIN_CAP, 'teacher')[0] for k, (i, _) in list(enumerate(train))[::GROUP]]
    out = {}
    for name, fn in (('serial_teacher', lambda: [[score_response(ctx.model, r['prompt_ids'], r['generated_ids'])
                                                  for r in g] for g in groups]),
                     ('group_teacher', lambda: [batched.score_group(ctx.model, [r['prompt_ids'] for r in g],
                                                                    [r['generated_ids'] for r in g]) for g in groups])):
        times = []
        for _ in range(TRIALS):
            with torch.no_grad():
                _, seconds, _, _ = timed(fn)
            times.append(seconds)
        out[name] = dict(seconds=times, tokens=sum(len(r['generated_ids']) for g in groups for r in g))
    return out


def bench(args):
    started = monotonic()
    ctx = Context(args, 'phase7a-bench')
    write_json(args.out / 'bench_start.json', dict(utc=utc(), startup_s=monotonic() - started,
                                                   memory=runner.snapshot()))
    results = {}
    for label in ('zero', 'trained'):
        policy, admission = ctx.use(label)
        configs, train = configurations(ctx, policy, admission)
        stats = {name: dict(trials=[]) for name in configs}
        for trial in range(2 if SMOKE else TRIALS):
            for name, fn in configs.items():
                torch.cuda.reset_peak_memory_stats()
                (rows, traces), seconds, start, stop = timed(fn)
                tokens = None if rows is None else sum(len(r['generated_ids']) for r in rows)
                record = dict(trial=trial, warmup=trial == 0, seconds=seconds, utc_start=start, utc_stop=stop,
                              requests=None if rows is None else len(rows), tokens=tokens,
                              peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved())
                if traces:
                    record.update(steps=sum(t.steps for t in traces), row_steps=sum(t.row_steps for t in traces),
                                  slots=sum(t.steps * t.widths[0] for t in traces),
                                  prefill_rows=sum(t.prefill_rows for t in traces),
                                  prefill_tokens=sum(t.prefill_tokens for t in traces))
                if rows is not None and name.startswith('train/'):
                    record['group_tokens'] = [sum(len(r['generated_ids']) for r in rows[k:k + GROUP])
                                              for k in range(0, len(rows), GROUP)]
                stats[name]['trials'].append(record)
                append(args.out / 'bench.jsonl', dict(adapter=label, config=name, **record))
        if admission.pending:
            raise RuntimeError('Requests left outstanding')
        results[label] = dict(policy=policy.receipt(), configs=stats,
                              teacher=teacher_costs(ctx, policy, admission, train))
    write_json(args.out / 'bench.json', dict(version=VERSION, results=results, elapsed_s=monotonic() - started,
                                             memory=runner.snapshot(), utc_stop=utc()))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('equivalence', 'bench'))
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.workload = WORKLOAD
    args.out.mkdir(parents=True, exist_ok=False)
    return dict(equivalence=equivalence, bench=bench)[args.action](args)


if __name__ == '__main__':
    raise SystemExit(main())
