"""Freeze the Phase 6A workload: C-V2 training distribution with a fresh, independent held-out bank.

The Phase 5D held-out outcomes are known, so that bank is retired from confirmatory use. New held-out
questions come from the same C task generator under a new namespace and are unique against every
earlier V3, Phase 4D, Job B and Job C question. Development, training questions, training schedules,
verifier V2 and the Phase 4D answer-only suffix are unchanged.
"""

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path.insert(0, str(V2 / 'phase5c'))
from freeze_banks import bank, easy, history, schedules  # noqa: E402


def lf_sha(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def main():
    _, seen = history()
    for name in ('phase5c/bank_b_v2.json', 'phase5c/bank_c_easy_v1.json'):
        prior = json.loads((V2 / name).read_text(encoding='utf-8'))
        seen |= {row['question'] for rows in prior['banks'].values() for row in rows}
    source = V2 / 'phase5d/bank_c_v2.json'
    base = json.loads(source.read_text(encoding='utf-8'))
    fresh = bank(base['families'], easy, ('held_out',), seen, 'phase6a-heldout2')
    _, _, evaluation = schedules('phase6a-heldout2', dict(base['banks'], held_out=fresh['held_out']), base['families'])
    out = dict(base, version='hf-arithmetic-easy-v2-verifier-heldout2',
               banks=dict(base['banks'], held_out=fresh['held_out']), evaluation=evaluation,
               retired_held_out=dict(bank='phase5d/bank_c_v2.json', reason='Phase 5D held-out outcomes are known'),
               source_bank=dict(file='phase5d/bank_c_v2.json', sha256=lf_sha(source)),
               provenance=base['provenance'] + '; fresh Phase 6A held-out bank and evaluation seeds')
    path = HERE / 'bank_c_v2_heldout2.json'
    path.write_bytes((json.dumps(out, indent=2, ensure_ascii=False) + '\n').encode())
    workload = json.loads((V2 / 'phase5d/workload_c_v2.json').read_text(encoding='utf-8'))
    workload.update(version=out['version'], job='Phase 6A',
                    status='Frozen before any Phase 6A generation. Admission reused from Phase 5D: unchanged '
                           'development set, training distribution, verifier and suffix, selected cap 32.',
                    bank='phase6a/bank_c_v2_heldout2.json', bank_sha256=lf_sha(path))
    (HERE / 'workload_c_v2_heldout2.json').write_bytes((json.dumps(workload, indent=2) + '\n').encode())
    overlap = {r['question'] for r in fresh['held_out']} & {r['question'] for rows in base['banks'].values() for r in rows}
    print(workload['bank_sha256'], len(fresh['held_out']), 'overlap', len(overlap))


if __name__ == '__main__':
    main()
