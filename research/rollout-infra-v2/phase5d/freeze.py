"""Freeze the Phase 5D C-V2 workload: the Job C bank graded by frozen verifier V2, fresh confirmation seeds.

Questions, answers, training schedules, held-out bank and evaluation seeds are Job C's, none of which
were generated beyond Job C's development confirmation. Only the development-confirmation seeds change.
"""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
NAMESPACE = 'phase5d-c-v2'


def seed(*parts):
    data = json.dumps([NAMESPACE, *parts], separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'big') % (2**63 - 1)


def lf_sha(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def main():
    source = V2 / 'phase5c/bank_c_easy_v1.json'
    bank = json.loads(source.read_text(encoding='utf-8'))
    old = {s for item in bank['calibration'] for s in item['seeds']}
    bank['calibration'] = [dict(id=item['id'], seeds=[seed('development', item['id'], d) for d in range(4)])
                           for item in bank['calibration']]
    if old & {s for item in bank['calibration'] for s in item['seeds']}:
        raise ValueError('Fresh confirmation seeds collide with Job C seeds')
    bank.update(version='hf-arithmetic-easy-v2-verifier', source_bank=dict(file='phase5c/bank_c_easy_v1.json',
                sha256=lf_sha(source)), provenance=bank['provenance'] + '; fresh Phase 5D confirmation seeds')
    out = HERE / 'bank_c_v2.json'
    out.write_bytes((json.dumps(bank, indent=2, ensure_ascii=False) + '\n').encode())
    old_workload = json.loads((V2 / 'phase5c/workload_c_easy_v1.json').read_text(encoding='utf-8'))
    workload = dict(old_workload, version='hf-arithmetic-easy-v2-verifier', job='Phase 5D',
                    status='Frozen before any generation. Verifier V2 frozen at phase5c/arithmetic_v2.py; '
                           'no verifier or prompt change after this confirmation.',
                    bank='phase5d/bank_c_v2.json', bank_sha256=lf_sha(out), verifier='arithmetic_v2',
                    verifier_source=dict(file='phase5c/arithmetic_v2.py', sha256=lf_sha(V2 / 'phase5c/arithmetic_v2.py'),
                                         tests='phase5c/test_arithmetic_v2.py'))
    (HERE / 'workload_c_v2.json').write_bytes((json.dumps(workload, indent=2) + '\n').encode())
    print(workload['bank_sha256'], workload['verifier_source']['sha256'])


if __name__ == '__main__':
    main()
