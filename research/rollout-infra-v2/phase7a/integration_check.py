"""Phase 7A integration check of run.py --rollout-backend (training data and development qualification only).

serial:  a short default-backend fixed4 run must equal the archived Phase 6B run of the same seed bit for bit
         (groups, sampled tokens and probabilities, update targets, qualification rows).
batched: a short batched-backend fixed4 run must pass every historical gate on every row.
Usage: python integration_check.py --serial DIR --batched DIR --archive PHASE6B_RUN_DIR --out FILE
"""

import argparse
import gzip
import json
from pathlib import Path

FIELDS = ('seed', 'prompt_ids', 'generated_ids', 'truncated', 'behavior_logp', 'phase1_logp', 'policy', 'reward',
          'advantage', 'forward_logp')


def lines(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def serial_check(new, old):
    groups, archived = lines(new / 'groups.jsonl'), lines(old / 'groups.jsonl.gz')
    updates, archived_updates = lines(new / 'updates.jsonl'), lines(old / 'updates.jsonl')
    versions = json.loads((new / 'result.json').read_text())['state']['version']
    same_groups = all(a['mixed'] == b['mixed'] and a['task']['id'] == b['task']['id']
                      and all(x[f] == y[f] for x, y in zip(a['rows'], b['rows'], strict=True) for f in FIELDS)
                      for a, b in zip(groups, archived))
    same_updates = all(a['target'] == b['target'] and a['optimizer_sha256'] == b['optimizer_sha256']
                       for a, b in zip(updates, archived_updates))
    same_qualification = all(
        all(x[f] == y[f] for x, y in zip(json.loads((new / f'qualified-v{v:03}.json').read_text())['rows'],
                                         json.loads((old / f'qualified-v{v:03}.json').read_text())['rows'], strict=True)
            for f in ('generated_ids', 'behavior_logp', 'forward_logp', 'policy'))
        for v in range(versions + 1))
    return dict(groups=len(groups), updates=len(updates), versions=versions, identical_groups=same_groups,
                identical_updates=same_updates, identical_qualification=same_qualification,
                passed=same_groups and same_updates and same_qualification and versions >= 1)


def batched_check(new):
    groups = lines(new / 'groups.jsonl')
    state = json.loads((new / 'result.json').read_text())['state']
    qualified = [json.loads((new / f'qualified-v{v:03}.json').read_text()) for v in range(state['version'] + 1)]
    rows = [r for g in groups for r in g['rows']] + [r for q in qualified for r in q['rows']]
    return dict(groups=len(groups), versions=state['version'], rollout_backend=state.get('rollout_backend'),
                all_rows_batched=all(r.get('backend') == 'batched' for r in rows),
                max_capture=max(r['capture']['max_abs_diff'] for r in rows),
                max_teacher=max(r['numerics']['max_abs_diff'] for r in rows),
                qualification_passed=all(q['passed'] for q in qualified),
                passed=(state.get('rollout_backend') == 'batched' and state['version'] >= 1
                        and all(r.get('backend') == 'batched' and r['capture']['passed'] and r['numerics']['passed']
                                for r in rows) and all(q['passed'] for q in qualified)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', type=Path, required=True)
    parser.add_argument('--batched', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = dict(serial=serial_check(args.serial, args.archive), batched=batched_check(args.batched))
    report['passed'] = report['serial']['passed'] and report['batched']['passed']
    args.out.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=1))
    return 0 if report['passed'] else 45


if __name__ == '__main__':
    raise SystemExit(main())
