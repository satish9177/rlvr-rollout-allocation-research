"""CPU summary of matched held-out records, seed curves and paired uncertainty."""

import argparse
import csv
import gzip
from hashlib import sha256
import json
from math import fsum, isclose, sqrt
from pathlib import Path
import random
from statistics import mean
import struct

from arithmetic_v1 import grade

HERE = Path(__file__).resolve().parent
BOOTSTRAP_SEED = 49302
BOOTSTRAP_REPEATS = 10000


def text(path):
    if path.is_file():
        return path.read_text(encoding='utf-8')
    with gzip.open(path.with_suffix(path.suffix + '.gz'), 'rt', encoding='utf-8') as stream:
        return stream.read()


def receipt(path):
    return json.loads(text(path))


def rows(path):
    return [json.loads(line) for line in text(path).splitlines() if line]


def exists(path):
    return path.is_file() or path.with_suffix(path.suffix + '.gz').is_file()


def elapsed(path):
    fields = dict(part.split('=', 1) for part in text(path).split())
    return float(fields['end_unix']) - float(fields['start_unix'])


def arm_summary(records):
    metrics = {}
    for mode in ('greedy', 'sampled'):
        selected = [row for row in records if row['mode'] == mode]
        metrics[mode] = dict(n=len(selected), correct=sum(row['grading']['correct'] for row in selected),
                             parsed=sum(row['grading']['status'] == 'parsed' for row in selected),
                             compliant=sum(row['grading']['compliant'] for row in selected),
                             truncated=sum(row['truncated'] for row in selected))
    return metrics


def bootstrap(differences, prompts):
    rng = random.Random(BOOTSTRAP_SEED)
    seeds = list(differences)
    observed = mean(value for by_prompt in differences.values() for value in by_prompt.values())
    draws = []
    for _ in range(BOOTSTRAP_REPEATS):
        sampled_seeds = rng.choices(seeds, k=len(seeds))
        sampled_prompts = rng.choices(prompts, k=len(prompts))
        draws.append(mean(differences[seed][prompt] for seed in sampled_seeds for prompt in sampled_prompts))
    draws.sort()
    lower, upper = (draws[round((len(draws)-1)*quantile)] for quantile in (.025, .975))
    return dict(delta=observed, lower_95=lower, upper_95=upper)


def transitions(old, new, mode):
    counts = dict(gains_both_parsed=0, losses_both_parsed=0, gains_became_parsable=0, losses_became_unparsable=0)
    for key, record in old.items():
        if key[1] != mode:
            continue
        left, right = record['grading'], new[key]['grading']
        if left['correct'] == right['correct']:
            continue
        if right['correct']:
            label = 'gains_both_parsed' if left['status'] == 'parsed' else 'gains_became_parsable'
        else:
            label = 'losses_both_parsed' if right['status'] == 'parsed' else 'losses_became_unparsable'
        counts[label] += 1
    return counts


def adapter_tensors(path):
    data = path.read_bytes()
    width = struct.unpack_from('<Q', data)[0]
    descriptor = json.loads(data[8:8+width])
    tensors = {}
    for name, item in descriptor.items():
        if name == '__metadata__':
            continue
        if item['dtype'] != 'F32':
            raise ValueError('Expected FP32 adapter master tensors')
        lo, hi = item['data_offsets']
        tensors[name] = [value for value, in struct.iter_unpack('<f', data[8+width+lo:8+width+hi])]
    return tensors


def verified_changes(run, seed):
    stage = run / f'train-{seed}'
    path = stage / 'updates.jsonl'
    if not exists(path):
        return []
    prior = run / 'calibration/policies/v000'
    audited = []
    for index, record in enumerate(rows(path), start=1):
        after = stage / f'policies/v{index:03}'
        initial = receipt(prior / 'policy.json')
        final = receipt(after / 'policy.json')
        if record['source'] != initial['policy'] or record['target'] != final['policy']:
            raise ValueError('Update policy sequence differs from published artifacts')
        for adir, policy in ((prior, initial), (after, final)):
            if any(sha256((adir / f).read_bytes()).hexdigest() != value for f, value in policy['sha256'].items()):
                raise ValueError('An adapter file digest differs')
        a, b = (adapter_tensors(folder / 'adapter_model.safetensors') for folder in (prior, after))
        if a.keys() != b.keys():
            raise ValueError('Adapter keys differ across update')
        delta = sqrt(fsum((x-y)**2 for key in a for x, y in zip(a[key], b[key], strict=True)))
        if not isclose(delta, record['parameter_delta_l2'], rel_tol=1e-9):
            raise ValueError('Reported parameter change differs from exact artifact readback')
        qualified = stage / f'qualified-v{index}.json'
        post = receipt(qualified) if exists(qualified) else None
        if post is not None and post['policy'] != final['policy']:
            raise ValueError('Post-update requalification refers to a different adapter')
        audited.append(dict(version=index, delta_l2=delta, gradient_l2=record['gradient_l2_preclip'],
                            qualified=post is not None and post['passed']))
        prior = after
    return audited


def summarize(run):
    manifest = receipt(HERE / 'learning_manifest.json')
    plan = manifest['evaluation']
    prompts = [row['id'] for row in plan]
    tasks = {row['id']: row for row in manifest['banks']['eval']}
    expected = {(r['id'], 'greedy', r['greedy_seed']) for r in plan} | {
        (r['id'], 'sampled', seed) for r in plan for seed in r['sampled_seeds']}
    ev = run / 'evaluation'
    baseline_path = ev / 'control.jsonl'
    matched, timings, status, comparisons = {}, {}, {}, {}
    names = ['control']
    for seed in (plan['seed'] for plan in manifest['training']):
        stage = run / f'train-{seed}'
        result = stage / 'result.json'
        if exists(result):
            status[seed] = receipt(result)
        else:
            status[seed] = dict(status='missing-worker-result')
        names.extend(f'{seed}-v{i}' for i in range(1, 4) if (stage / f'checkpoint-{i}.json').is_file())
    if not exists(baseline_path):
        return dict(status='no-held-out-control', training=status)
    for name in names:
        path = ev / f'{name}.jsonl'
        if not exists(path):
            continue
        records = rows(path)
        mapped = {(r['task']['id'], r['mode'], r['seed']): r for r in records}
        if len(mapped) != len(records) or not mapped.keys() <= expected:
            raise ValueError('Unexpected held-out prompt or draw seed')
        for record in records:
            verdict = grade(record['text'], tasks[record['task']['id']]['answer'])
            archived = record['grading']
            if (verdict.status, verdict.value, verdict.correct, verdict.compliant) != (
                    archived['status'], archived['value'], archived['correct'], archived['compliant']):
                raise ValueError('Verifier readback differs')
        matched[name] = mapped
        comparisons[name] = dict(complete=mapped.keys() == expected, **arm_summary(records))
        marker = ev / f'{name}.json'
        if exists(marker):
            timings[name] = receipt(marker)
    baseline = matched['control']
    for name, values in matched.items():
        if any(record['prompt_ids'] != baseline[key]['prompt_ids'] for key, record in values.items() if key in baseline):
            raise ValueError(f'Held-out input IDs differ in {name}')
    finals = {seed: f'{seed}-v{max((i for i in range(1, 4) if f"{seed}-v{i}" in names), default=0)}'
              for seed in status}
    finals = {seed: 'control' if name.endswith('-v0') else name for seed, name in finals.items()}
    uncertainty, parse_transitions = {}, {}
    if (any(name != 'control' for name in finals.values()) and baseline.keys() == expected
            and all(name in matched and matched[name].keys() == expected for name in finals.values())):
        selections = {(prompt, mode): [key for key in baseline if key[:2] == (prompt, mode)]
                      for prompt in prompts for mode in ('greedy', 'sampled')}
        for mode in ('greedy', 'sampled'):
            diffs = {seed: {prompt: mean(int(matched[name][key]['grading']['correct'])
                                         - int(baseline[key]['grading']['correct'])
                                         for key in selections[(prompt, mode)]) for prompt in prompts}
                     for seed, name in finals.items()}
            uncertainty[mode] = bootstrap(diffs, prompts)
        parse_transitions = {seed: {mode: transitions(baseline, matched[name], mode) for mode in ('greedy', 'sampled')}
                             for seed, name in finals.items()}
    for seed, stage_result in status.items():
        stage_result['parameter_change_readback'] = verified_changes(run, seed)
        groups = run / f'train-{seed}/groups.jsonl'
        if exists(groups):
            records = rows(groups)
            tokens = sum(r['generated'] for r in records)
            informative = sum(r['mixed'] for r in records)
            wall = elapsed(run / f'train-{seed}.launch.txt')
            stage_result.update(group_tokens=tokens, verified_groups=len(records), verified_informative=informative,
                                informative_per_1000_tokens=1000*informative/tokens,
                                informative_per_1000_generated=1000*informative/stage_result['generated'],
                                launcher_seconds=wall, informative_per_launcher_minute=60*informative/wall)
    with (run / 'board.csv').open(encoding='utf-8') as stream:
        samples = list(csv.reader(stream))
    return dict(training=status, evaluation=comparisons, costs=timings, endpoint=finals, parse_transitions=parse_transitions,
                uncertainty=uncertainty, positive_learning=bool(uncertainty) and
                all(item['lower_95'] > 0 for item in uncertainty.values()),
                board_peak_used_mib=max(int(r[1]) for r in samples), pipeline_seconds=elapsed(run/'pipeline.txt'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    print(json.dumps(summarize(parser.parse_args().run), indent=2, allow_nan=False))
