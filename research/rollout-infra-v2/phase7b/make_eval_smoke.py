"""Phase 7B evaluation-integration smoke manifest: development prompts only, no held-out material.

Derives a smoke bank from the frozen held-out-2 bank. Development, training, schedules and calibration are kept
unchanged; the `held_out` slot is filled with the development items themselves (same IDs and content), and the
evaluation plan draws fresh seeds in the `phase7b-eval-smoke` namespace. The retired-bank pointer is dropped.
Both evaluation modes end in a partial batch-8 chunk (30 greedy, 15 prompts x 2 sampled).

Usage: python make_eval_smoke.py   (writes bank_eval_smoke.json and workload_eval_smoke.json next to this file)
"""

import copy
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path.insert(0, str(V2 / 'phase5a'))
from freeze_hf_bank import derived_seed  # noqa: E402

SOURCE_BANK = V2 / 'phase6a/bank_c_v2_heldout2.json'
SOURCE_WORKLOAD = V2 / 'phase6a/workload_c_v2_heldout2.json'
BANK = HERE / 'bank_eval_smoke.json'
WORKLOAD = HERE / 'workload_eval_smoke.json'
NAMESPACE = 'phase7b-eval-smoke'
GREEDY, SAMPLED, DRAWS = 30, 15, 2


def dump(path, value):
    path.write_bytes((json.dumps(value, indent=1) + '\n').encode())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(source):
    bank = copy.deepcopy(source)
    development = bank['banks']['development']
    bank['banks']['held_out'] = copy.deepcopy(development)
    ids = [r['id'] for r in development]
    bank['evaluation'] = dict(
        greedy=[dict(id=i, seed=derived_seed(NAMESPACE, 'greedy', i)) for i in ids[:GREEDY]],
        sampled=[dict(id=i, seeds=[derived_seed(NAMESPACE, 'sampled', i, d) for d in range(DRAWS)])
                 for i in ids[-SAMPLED:]])
    bank.pop('retired_held_out', None)
    bank['version'] = 'phase7b-eval-smoke-development-only'
    bank['provenance'] = (f'Phase 7B evaluation-integration smoke derived from {SOURCE_BANK.relative_to(V2).as_posix()}: '
                          'held_out slot = development items (no held-out material); fresh seeds in namespace '
                          f'{NAMESPACE}. Not an evaluation bank.')
    return bank


def main():
    source = json.loads(SOURCE_BANK.read_text(encoding='utf-8'))
    bank = build(source)
    held = {r['id'] for r in source['banks']['held_out']} | {r['question'] for r in source['banks']['held_out']}
    if any(r['id'] in held or r['question'] in held for r in bank['banks']['held_out']):
        raise SystemExit('Smoke bank contains held-out material')
    sha = dump(BANK, bank)
    workload = json.loads(SOURCE_WORKLOAD.read_text(encoding='utf-8'))
    workload.update(version='phase7b-eval-smoke', job='Phase 7B evaluation-integration smoke',
                    status='Development-only smoke manifest; never an evaluation of held-out outcomes.',
                    bank=BANK.relative_to(V2).as_posix(), bank_sha256=sha)
    dump(WORKLOAD, workload)
    print(BANK.name, sha)


if __name__ == '__main__':
    main()
