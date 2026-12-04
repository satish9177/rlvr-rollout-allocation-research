"""Determinism gate: the Phase 6B fixed4 runs must reproduce the archived Phase 5D training streams.

Required: identical schedule groups, generated token IDs for every draw, update decisions, published policy
identities for every version (each identity is a digest of the adapter file hashes), and, where the archive
keeps them, bit-identical adapter tensors and AdamW states. Exit 0 passes, 46 fails.
"""

import argparse
from glob import glob
import gzip
import json
from pathlib import Path
import sys

SEEDS = (84121, 84143, 84163)


def jsonl(pattern):
    path, = glob(str(pattern) + '*')
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def checkpoints(home):
    return {int(p.stem.split('-')[1]): json.loads(p.read_text(encoding='utf-8'))['policy']
            for p in sorted(Path(home).glob('checkpoint-*.json'))}


def compare_seed(new, old):
    a, b = jsonl(Path(new) / 'groups.jsonl'), jsonl(Path(old) / 'groups.jsonl')
    report = dict(groups_new=len(a), groups_archived=len(b), token_mismatches=[], decision_mismatches=[])
    for x, y in zip(a, b):
        if [r['generated_ids'] for r in x['rows']] != [r['generated_ids'] for r in y['rows']]:
            report['token_mismatches'].append(x['group'])
        if x['mixed'] != y['mixed'] or x['task']['id'] != y['task']['id']:
            report['decision_mismatches'].append(x['group'])
    ua = [u['group'] for u in jsonl(Path(new) / 'updates.jsonl')]
    ub = [u['group'] for u in jsonl(Path(old) / 'updates.jsonl')]
    report['update_groups_equal'] = ua == ub
    ca, cb = checkpoints(new), checkpoints(old)
    report['policy_identities_equal'] = ca == cb and len(ca) == 24
    import torch
    from safetensors.torch import load_file
    tensors, moments = {}, {}
    for version in (0, 8, 16, 24):
        archived = Path(old) / f'policies/v{version:03}/adapter_model.safetensors'
        if archived.exists():
            x = load_file(Path(new) / f'policies/v{version:03}/adapter_model.safetensors')
            y = load_file(archived)
            tensors[version] = x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
        archived = Path(old) / f'optimizer/v{version:03}.pt'
        if version and archived.exists():
            x = torch.load(Path(new) / f'optimizer/v{version:03}.pt', map_location='cpu')['state']
            y = torch.load(archived, map_location='cpu')['state']
            moments[version] = x.keys() == y.keys() and all(
                torch.equal(x[k][m], y[k][m]) for k in x for m in ('step', 'exp_avg', 'exp_avg_sq'))
    report.update(adapter_tensors_equal=tensors, optimizer_states_equal=moments)
    report['passed'] = (report['groups_new'] == report['groups_archived'] and not report['token_mismatches']
                        and not report['decision_mismatches'] and report['update_groups_equal']
                        and report['policy_identities_equal'] and all(tensors.values()) and all(moments.values())
                        and len(tensors) == 4 and len(moments) == 2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, help='directory holding fixed4/train-SEED')
    parser.add_argument('archive', type=Path, help='phase5d/evidence/phase5d-local-001')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = {str(s): compare_seed(args.runs / f'fixed4/train-{s}', args.archive / f'train-{s}') for s in SEEDS}
    result['passed'] = all(r['passed'] for r in result.values())
    args.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=1))
    return 0 if result['passed'] else 46


if __name__ == '__main__':
    sys.exit(main())
