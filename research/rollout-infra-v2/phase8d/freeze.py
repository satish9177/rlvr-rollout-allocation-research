"""Freeze the Phase 8D workload and execution order (CPU only, from a Git checkout; writes into this directory).

Unchanged from Phase 7C (bank_c_v2_heldout3.json): development set, calibration seeds, training questions, the
three historical schedules, the three Phase 7C extension schedules (training_extension, byte-identical), families,
verifier V2, the answer-only suffix and admission (cap 32). New:
  - 96 held-out questions from the same C task generator under namespace `phase8d-heldout4`, unique against every
    question in every tracked dataset file of the repository (exact and whitespace/case normalized), which includes
    the Phase 7C held-out bank, now retired;
  - fresh greedy and sampled evaluation seeds, checked against every seed value in the repository;
  - the counterbalanced backend order: the six seeds sorted by SHA-256('phase8d-order:<seed>'); the first three run
    batched first, the last three graph first.
The audit is written to freeze_audit.json and the order to order.json.

Usage: python freeze.py
"""

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase5c'), str(V2 / 'phase7c'), str(HERE)]
from freeze_banks import SEEDS, bank, easy, history, schedules  # noqa: E402
from schedules import extension_errors  # noqa: E402
import freeze as p7c_freeze  # noqa: E402  (phase7c/freeze.py: prior-material scan and normalization)

HELDOUT_NAMESPACE = 'phase8d-heldout4'
SOURCE = 'phase7c/bank_c_v2_heldout3.json'
RETIRED = [dict(bank='phase5d/bank_c_v2.json', reason='Phase 5D held-out outcomes are known'),
           dict(bank='phase6a/bank_c_v2_heldout2.json', reason='Phase 6B held-out outcomes are known'),
           dict(bank='phase7c/bank_c_v2_heldout3.json', reason='Phase 7C held-out outcomes are known')]
TRAINING_SEEDS = (84121, 84143, 84163, 91578, 38882, 10138)


def order(seeds=TRAINING_SEEDS):
    """Deterministic counterbalancing, fixed before execution: seeds in run order, each with its first arm."""
    ranked = sorted(seeds, key=lambda s: hashlib.sha256(f'phase8d-order:{s}'.encode()).hexdigest())
    first = {s: ('batched' if s in ranked[:3] else 'graph') for s in seeds}
    return [dict(seed=s, arms=[first[s], 'graph' if first[s] == 'batched' else 'batched']) for s in seeds]


def main():
    out_bank, out_workload = HERE / 'bank_c_v2_heldout4.json', HERE / 'workload_c_v2_heldout4.json'
    prior, prior_seeds, scanned = p7c_freeze.prior_material(exclude={out_bank.resolve()})
    _, seen = history()
    prior |= seen
    source = V2 / SOURCE
    base = json.loads(source.read_text(encoding='utf-8'))
    fresh = bank(base['families'], easy, ('held_out',), set(prior), HELDOUT_NAMESPACE)['held_out']
    banks = dict(base['banks'], held_out=fresh)
    _, _, evaluation = schedules(HELDOUT_NAMESPACE, banks, base['families'])
    out = dict(base, version='hf-arithmetic-easy-v2-verifier-heldout4', banks=banks, evaluation=evaluation,
               retired_held_out=RETIRED, source_bank=dict(file=SOURCE, sha256=p7c_freeze.lf_sha(source)),
               provenance=base['provenance'] + '; Phase 8D: a fresh held-out bank and evaluation seeds '
                                               '(training data and all six schedules unchanged)')
    errors = extension_errors(out, SEEDS)
    if errors:
        raise ValueError(errors)
    new_questions = [r['question'] for r in fresh]
    normalized_prior = {p7c_freeze.normal(q) for q in prior}
    new_draw_seeds = {r['seed'] for r in evaluation['greedy']} | {s for r in evaluation['sampled'] for s in r['seeds']}
    plan = order()
    audit = dict(
        held_out=len(fresh), cells={f'{f}-{level}': sum((r['family'], r['level']) == (f, level) for r in fresh)
                                    for f in base['families'] for level in (1, 2)},
        unique_within_bank=len(set(new_questions)) == len(new_questions),
        prior_questions=len(prior), scanned_files=scanned,
        heldout3_scanned=any(s['file'].endswith(SOURCE) for s in scanned),
        exact_overlap=sorted(set(new_questions) & prior),
        normalized_overlap=sorted({p7c_freeze.normal(q) for q in new_questions} & normalized_prior),
        prior_seed_values=len(prior_seeds), seed_collisions=sorted(new_draw_seeds & prior_seeds),
        new_draw_seeds=len(new_draw_seeds),
        training_unchanged=all(out[k] == base[k] for k in ('training', 'training_extension', 'calibration',
                                                           'families'))
        and all(out['banks'][k] == base['banks'][k] for k in ('development', 'training')),
        extension_errors=errors, order=plan)
    if (audit['exact_overlap'] or audit['normalized_overlap'] or audit['seed_collisions']
            or not audit['unique_within_bank'] or not audit['training_unchanged'] or not audit['heldout3_scanned']):
        raise ValueError('Phase 8D held-out bank or seeds are not fresh, or training data changed')
    out_bank.write_bytes((json.dumps(out, indent=2, ensure_ascii=False) + '\n').encode())
    workload = json.loads((V2 / 'phase7c/workload_c_v2_heldout3.json').read_text(encoding='utf-8'))
    workload.update(version=out['version'], job='Phase 8D',
                    status='Frozen before any Phase 8D generation. Admission reused from Phase 5D: unchanged '
                           'development set, calibration, training questions, all six schedules, verifier and '
                           'suffix, selected cap 32. Fresh held-out bank and evaluation seeds.',
                    bank='phase8d/bank_c_v2_heldout4.json', bank_sha256=p7c_freeze.lf_sha(out_bank))
    out_workload.write_bytes((json.dumps(workload, indent=2) + '\n').encode())
    audit.update(bank_sha256=workload['bank_sha256'], workload_sha256=p7c_freeze.lf_sha(out_workload))
    (HERE / 'freeze_audit.json').write_bytes((json.dumps(audit, indent=1, ensure_ascii=False) + '\n').encode())
    (HERE / 'order.json').write_bytes((json.dumps(plan, indent=1) + '\n').encode())
    print(json.dumps({k: v for k, v in audit.items() if k != 'scanned_files'}, indent=1))
    print('scanned', len(scanned), 'files with questions')


if __name__ == '__main__':
    main()
