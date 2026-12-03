"""Verify committed Phase 2B score and scheduler receipts on CPU (stdlib only)."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent / 'results'


def read(path):
    return json.loads(path.read_text())


def payload(path):
    envelope = read(path)
    contents = envelope['payload']
    canonical = json.dumps(contents, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))
    assert hashlib.sha256(canonical.encode()).hexdigest() == envelope['payload_sha256'], path
    return contents


def audit(scores, raws, expected):
    failures = Counter()
    worst = 0.0
    count = 0
    for score_path, raw_path in zip(scores, raws, strict=True):
        scored, raw = payload(score_path), payload(raw_path)
        for row, emitted in zip(scored if isinstance(scored, list) else scored['rows'], raw['rows'], strict=True):
            assert all(row[k] == value for k, value in emitted.items()), score_path
            errors = [abs(a-b) for a, b in zip(row['selected_logprobs'], row['forward_logprobs'], strict=True)]
            assert errors and all(map(math.isfinite, errors)), score_path
            largest, average = max(errors), math.fsum(errors) / len(errors)
            assert math.isclose(largest, row['max_abs_diff'], abs_tol=1e-6)
            assert math.isclose(average, row['mean_abs_diff'], abs_tol=1e-6)
            assert row['passed'] == (largest <= 0.05 and average <= 0.02)
            failures['max'] += largest > 0.05
            failures['mean'] += average > 0.02
            worst = max(worst, largest)
            count += 1
    assert count == expected
    return {'trajectories': count, 'max_failures': failures['max'], 'mean_failures': failures['mean'],
            'worst_max_error': worst}


def scheduler():
    folder = BASE / 'scheduler-original'
    summary = read(folder / 'summary.json')
    assert summary['status'] == 'insufficient_parity' and not summary['qualifies']
    pair = summary['pairs'][0]
    round_run, event_run = (read(folder / f'{name}-{pair["seed"]}.json') for name in ('round', 'event'))
    for run in (round_run, event_run):
        assert sum(len(x['ids']) for x in run['responses'].values()) == run['metrics']['generated_tokens']
    left, right = round_run['responses'], event_run['responses']
    keys = left.keys() & right.keys()
    agreement = sum(left[k]['ids'] == right[k]['ids'] for k in keys) / len(keys)
    reward = sum(left[k]['reward'] == right[k]['reward'] for k in keys) / len(keys)
    speed = event_run['metrics']['process_seconds'] / round_run['metrics']['process_seconds']
    assert pair['common_keys'] == len(keys) and pair['token_agreement'] == agreement
    assert pair['reward_agreement'] == reward and pair['speed_ratio'] == speed
    return {'common_keys': len(keys), 'token_agreement': agreement, 'reward_agreement': reward, 'speed_ratio': speed}


def main():
    primary = BASE / 'fp16-fresh-audit'
    for engine in ('hf', 'vllm'):
        scores = sorted(primary.glob(f'score-{engine}-fresh-*.json'))
        print(engine, audit(scores, [p.with_name('raw-' + p.name[6:]) for p in scores], 64))
    replication = BASE / 'fp16-replication'
    scores = sorted(p for p in replication.glob('score-*.json') if p.name != 'score-smoke.json')
    print('replication', audit(scores, [p.with_name('raw-' + p.name[6:]) for p in scores], 32))
    print('scheduler', scheduler())


if __name__ == '__main__':
    main()
