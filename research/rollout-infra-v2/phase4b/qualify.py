"""Run one GPU stage in a fresh process, with durable versioned receipts."""

import argparse
from importlib.metadata import version
import os
from pathlib import Path
import platform
import resource
from statistics import mean, median
import sys
from time import monotonic

STARTED = monotonic()
V2 = Path(__file__).resolve().parent.parent
for path in (V2, V2 / 'phase3', V2 / 'phase4', V2.parent / 'experiments', V2.parent / 'sara-grpo-training'):
    sys.path.insert(0, str(path))

from adapter import inspect, publish
from contract import CAPTURE_ERROR, PROMPTS, VERSION, stable_prefix, validate_records
from infra_v1 import ENGINE_ENV, digest, file_sha, read_json, verify_snapshot, write_json
from lab import kv_bytes_per_token
from startup_timing import StartupLog

PINS = {'torch': '2.8.0+cu128', 'transformers': '4.57.1', 'triton': '3.4.0', 'vllm': '0.11.0',
        'safetensors': '0.8.0'}
GIB = 2**30


def request(prompt, seed, group, tokens, sampler='raw'):
    return dict(prompt_name=prompt, seed=seed, group=group, prompt_ids=tokens[prompt], sampler=sampler)


def plans(suite, tokens):
    if suite == 'smoke':
        lanes = [('batched', 4, 2, 32000), ('serial', 1, 2, 32000)]
    elif suite == 'expand':
        lanes = [('batched', 4, 8, 32100), ('serial', 1, 8, 32200)]
    else:
        lanes = [('batched', 4, 2, 34900 + 100 * int(suite[-1]))]
    for lane, width, groups, start in lanes:
        case = {}
        for group in range(groups):
            prompt = PROMPTS[group % len(PROMPTS)][0]
            for draw in range(4):
                case[f'{suite}-{lane}-{group}-{draw}'] = request(
                    prompt, start + 4 * group + draw, f'{lane}-{group}', tokens)
        yield lane, width, case


def guard(torch):
    free, total = torch.cuda.mem_get_info()
    if free < 1.25 * GIB:
        raise MemoryError('CUDA headroom below 1.25 GiB')
    return dict(free_bytes=free, total_bytes=total,
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def rollout(args, torch, base, adapter, tokens, eos, log):
    from rollout import Backend, fidelity

    engine = Backend(torch, args.model, log)
    geometry = dict(engine.cache, bytes_per_token=kv_bytes_per_token(read_json(args.model / 'config.json'), 2))
    write_json(args.out / 'cache.json', geometry)
    policy = engine.activate(adapter, base)
    all_rows = []
    for lane, width, plan in plans(args.suite, tokens):
        with log.span('rollout.generate', lane=lane, width=width):
            rows, seconds = engine.generate(plan, policy, eos, width)
        capture = fidelity(rows)
        write_json(args.out / f'{lane}.json', dict(rows=rows, seconds=seconds, fidelity=capture, memory=guard(torch)))
        if not capture['passed']:
            raise RuntimeError('Actual behavior probability fidelity gate failed')
        all_rows.extend(rows)
    write_json(args.out / 'rollouts.json', all_rows)
    if args.suite == 'smoke':
        plan = {f'filtered-{i}': request('short', 33000 + i, 'filtered', tokens, 'filtered') for i in range(4)}
        with log.span('rollout.filtered'):
            rows, seconds = engine.generate(plan, policy, eos, 4)
        capture = fidelity(rows)
        write_json(args.out / 'filtered.json', dict(rows=rows, seconds=seconds, fidelity=capture, memory=guard(torch)))
        if not capture['passed'] or not all(x > 0 for row in rows for x in row['excluded_raw_mass']):
            raise RuntimeError('Filtered fidelity or excluded-mass diagnostic failed')

        probe = request('long', 34000, 'synthetic-probe', tokens)
        before, before_s = engine.generate({'probe-old': probe}, policy, eos, 1)
        next_path = args.out.parent / 'synthetic'
        next_path.mkdir()
        with log.span('adapter.publish_synthetic'):
            next_path, next_policy = publish(torch, next_path, base, policy.version + 1)
        if engine.activate(next_path, base) != next_policy:
            raise RuntimeError('Published synthetic identity differs')
        try:
            engine.generate({'stale': probe}, policy, eos, 1)
        except ValueError as exc:
            if str(exc) != 'Stale or unverified policy':
                raise
        else:
            raise RuntimeError('A stale request was accepted')
        after, after_s = engine.generate({'probe-new': probe}, next_policy, eos, 1)
        probe_change = max(abs(x - y) for x, y in zip(before[0]['first_probe'], after[0]['first_probe'], strict=True))
        capture = fidelity(before + after)
        write_json(args.out / 'synchronize.json', dict(before=before[0], after=after[0], adapter=str(next_path),
                   stale_rejected=True, first_probe_max_logp_change=probe_change, fidelity=capture,
                   before_seconds=before_s, after_seconds=after_s, memory=guard(torch)))
        if probe_change < .02 or not capture['passed']:
            raise RuntimeError('The synthetic adapter did not produce a verified distribution change')


def fresh(args, torch, base, adapter, tokens, eos, log):
    from rollout import Backend, fidelity

    prior = read_json(args.out.parent / 'generate-smoke/synchronize.json')
    engine = Backend(torch, args.model, log)
    policy = engine.activate(adapter, base)
    probe = request('long', 34000, 'synthetic-probe', tokens)
    with log.span('rollout.fresh_reference'):
        rows, seconds = engine.generate({'probe-new': probe}, policy, eos, 1)
    candidate, = rows
    prior = prior['after']
    delta = max(abs(x - y) for key in ('first_probe', 'raw_logp', 'behavior_logp')
                for x, y in zip(prior[key], candidate[key]))
    same = all(candidate[key] == prior[key] for key in ('policy', 'generated_ids', 'prompt_ids', 'finish_reason'))
    capture = fidelity(rows)
    passed = same and delta <= CAPTURE_ERROR and capture['passed']
    write_json(args.out / 'reference.json', dict(passed=passed, same_tokens_and_policy=same,
               max_score_difference=delta, seconds=seconds, rollout=candidate, memory=guard(torch)))
    if not passed:
        raise RuntimeError('Fresh engine does not reproduce the synchronized adapter')


def expected_adapter(prior, action, suite, version_id, base):
    if action == 'fresh':
        receipt = read_json(prior / 'generate-smoke/synchronize.json')
        path = prior / 'synthetic/v001'
        if suite != 'smoke' or version_id != 1 or inspect(path, base).receipt() != receipt['after']['policy']:
            raise ValueError('Fresh reference requires the verified synthetic policy')
        return path
    expected = int(suite[-1]) - 1 if suite.startswith('cycle') else 0
    if version_id != expected:
        raise ValueError('Stale or incorrectly versioned stage')
    path = prior / 'adapters' / f'v{expected:03}'
    if expected:
        receipt = read_json(prior / f'update-cycle{expected}/update.json')
        if receipt['status'] != 'updated' or inspect(path, base).receipt() != receipt['policy']:
            raise ValueError('Missing or unverified preceding adapter update')
    return path


def score(args, torch, base, adapter, tokenizer, tokens, eos, log):
    from trainer import compare, load_model, rewards, update

    source = args.out.parent / f'generate-{args.suite}'
    model, policy, parameters = load_model(torch, args.model, adapter, base, log, trainable=args.action == 'update')
    measurements, all_rows, groups = {}, [], []
    for lane, width, plan in plans(args.suite, tokens):
        generation = read_json(source / f'{lane}.json')
        rows = generation['rows']
        validate_records(rows, policy, plan, eos)
        if not generation['fidelity']['passed']:
            raise RuntimeError('Unqualified generation receipt')
        lane_groups, reward_s = rewards(tokenizer, rows, log)
        compared = compare(torch, model, rows, tokenizer.pad_token_id, log)
        measurements[lane] = dict(width=width, generation_seconds=generation['seconds'],
                                  reward_seconds=reward_s, groups=lane_groups, scoring=compared)
        all_rows.extend(rows)
        groups.extend(lane_groups)
    records = [r for item in measurements.values() for result in item['scoring'].values() for r in result['records']]
    failed = [r['request_id'] for r in records if not r['passed']]
    ratios = [ratio for row in records for ratio in row['token_ratios']]
    trajectory = [r['trajectory_ratio'] for r in records]
    pairing = []
    if args.suite == 'smoke':
        for batched, serial in zip(all_rows[:8], all_rows[8:], strict=True):
            n = stable_prefix(batched, serial)
            delta = [abs(a - b) for a, b in zip(batched['raw_logp'][:n], serial['raw_logp'][:n], strict=True)]
            pairing.append(dict(seed=batched['seed'], common_tokens=n, same_ids=batched['generated_ids'] ==
                                serial['generated_ids'], shared_max=max(delta, default=None)))
    write_json(args.out / 'numerics.json', dict(passed=not failed, failures=failed, suite=args.suite,
               policy=policy.receipt(), trajectories=len(all_rows), comparisons=len(records),
               generated_tokens=sum(len(r['generated_ids']) for r in all_rows),
               max_error=max(r['max_error'] for r in records), mean_of_response_means=mean(r['mean_error'] for r in records),
               max_response_mean=max(r['mean_error'] for r in records), token_ratio_summary=[min(ratios), median(ratios), max(ratios)],
               trajectory_ratio_summary=[min(trajectory), median(trajectory), max(trajectory)],
               pairs=pairing, informative_groups=sum(any(r['advantage'] for r in g) for g in groups),
               original_lanes=measurements, memory=guard(torch)))
    if failed:
        return 42
    if args.action == 'update':
        details = update(torch, model, parameters, all_rows, groups, tokenizer.pad_token_id, log)
        if details['status'] == 'updated':
            with log.span('adapter.publish_optimizer'):
                path, new = publish(torch, adapter.parent, base, policy.version + 1, parameters)
            details.update(adapter=str(path), policy=new.receipt())
        write_json(args.out / 'update.json', dict(details, memory=guard(torch)))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('generate', 'fresh', 'score', 'update'))
    parser.add_argument('--suite', choices=('smoke', 'expand', 'cycle1', 'cycle2', 'cycle3'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--policy-version', type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    log = StartupLog(VERSION, args.out / 'startup', started=STARTED)
    os.environ.update(ENGINE_ENV | {'VLLM_LOGGING_LEVEL': 'INFO', 'VLLM_USE_FLASHINFER_SAMPLER': '0'})
    prior = args.out.parent
    if args.suite != 'smoke':
        for gate in ('fresh-smoke/reference.json', 'score-smoke/numerics.json'):
            if not read_json(prior / gate)['passed']:
                raise RuntimeError(f'Unqualified prerequisite {gate}')
    if args.suite.startswith('cycle'):
        if not read_json(prior / 'score-expand/numerics.json')['passed']:
            raise RuntimeError('Unqualified expansion prerequisite')
        if (args.action == 'update' and args.suite == 'cycle3') or args.action == 'fresh':
            raise RuntimeError('Invalid optimizer cycle operation')
    elif args.action == 'update':
        raise RuntimeError('Optimizer requires a freshly qualified cycle')

    spec = read_json(V2 / 'phase2a/protocol.json')['models']['control']
    base = digest(spec)
    verify_snapshot(args.model, spec['files'], log=log)
    installed = {key: version(key) for key in PINS}
    if installed != PINS:
        raise RuntimeError(f'Unexpected environment {installed}')
    with log.span('cuda.initialize'):
        import torch
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError('Expected one local SM120 GPU')
        torch.cuda.set_per_process_memory_fraction(.65)
        torch.ones(1, device='cuda').sum().item()
        if torch.cuda.mem_get_info()[0] < 5.75 * GIB:
            raise MemoryError('Need at least 5.75 GiB before worker launch')
    with log.span('tokenizer.load'):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
        tokens = {key: tokenizer(text, add_special_tokens=False).input_ids for key, text, _ in PROMPTS}
    eos = read_json(args.model / 'generation_config.json')['eos_token_id']
    policy_root = prior / 'adapters'
    if args.action == 'generate' and args.suite == 'smoke':
        policy_root.mkdir()
        with log.span('adapter.publish_bootstrap'):
            publish(torch, policy_root, base, 0)
    adapter = expected_adapter(prior, args.action, args.suite, args.policy_version, base)
    policy = inspect(adapter, base)
    write_json(args.out / 'identity.json', dict(protocol=VERSION, suite=args.suite, action=args.action,
               environment=installed, platform=platform.platform(), python=platform.python_version(),
               gpu=torch.cuda.get_device_name(), model=spec, eos=eos, prompt_ids=tokens, policy=policy.receipt(),
               source_sha256={name: file_sha(Path(__file__).with_name(name)) for name in
                              ('qualify.py', 'contract.py', 'adapter.py', 'trainer.py', 'rollout.py')},
               memory=guard(torch)))
    with log.span('worker.total'):
        if args.action == 'generate':
            rollout(args, torch, base, adapter, tokens, eos, log)
            status = 0
        elif args.action == 'fresh':
            fresh(args, torch, base, adapter, tokens, eos, log)
            status = 0
        else:
            status = score(args, torch, base, adapter, tokenizer, tokens, eos, log)
    write_json(args.out / 'complete.json', dict(status=status, seconds=monotonic() - STARTED, memory=guard(torch)))
    return status


if __name__ == '__main__':
    raise SystemExit(main())
