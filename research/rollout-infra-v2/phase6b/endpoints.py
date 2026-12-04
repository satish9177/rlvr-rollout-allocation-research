"""Select E_tok and E_upd for every arm and seed from training receipts only (no held-out data).

Cumulative tokens at version k = initial v0 qualification + every training draw through the group that
produced v_k + every post-update qualification through v_k. This equals the checkpoint receipt's
train_tokens + qualification_tokens; version 0 charges only the v0 qualification.
"""

import argparse
import json
from pathlib import Path

from allocation import ALLOCATIONS, endpoint_versions

SEEDS = (84121, 84143, 84163)
BUDGET = 3000


def cumulative(home):
    home = Path(home)
    v0 = json.loads((home / 'qualified-v000.json').read_text(encoding='utf-8'))
    tokens = {0: sum(len(r['generated_ids']) for r in v0['rows'])}
    for path in sorted(home.glob('checkpoint-*.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        state = record['state']
        if not json.loads((home / f"qualified-v{record['policy']['version']:03}.json").read_text(encoding='utf-8'))['passed']:
            continue
        tokens[record['policy']['version']] = state['train_tokens'] + state['qualification_tokens']
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    runs = []
    for arm in ALLOCATIONS:
        for seed in SEEDS:
            home = args.runs / arm / f'train-{seed}'
            tokens = cumulative(home)
            chosen = endpoint_versions(tokens, budget=BUDGET)
            versions = [v for v in (chosen['e_tok'], chosen['e_upd'] if chosen['e_upd'] is not None else chosen['last'])
                        if v is not None]
            runs.append(dict(name=f'{arm}-{seed}', arm=arm, seed=seed, dir=str(home.resolve()), versions=versions,
                             e_tok=chosen['e_tok'], e_upd=chosen['e_upd'], last=chosen['last'],
                             cumulative_tokens={str(k): v for k, v in sorted(tokens.items())}))
    args.out.write_text(json.dumps(dict(budget=BUDGET, runs=runs), indent=2) + '\n', encoding='utf-8')
    print(json.dumps([{k: r[k] for k in ('name', 'e_tok', 'e_upd', 'last')} for r in runs], indent=1))


if __name__ == '__main__':
    main()
