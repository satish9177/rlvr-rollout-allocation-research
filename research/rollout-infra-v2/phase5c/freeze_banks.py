"""Freeze the Phase 5C Job B and Job C banks and seed schedules before any generation.

Job B keeps the V3 development and training questions and training schedules, but draws fresh
development-confirmation seeds and a fresh held-out bank, because the local software smoke generated
outcomes for six V3 held-out items. Job C is an independent Phase 4D-style bank with new instances.
"""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
SEEDS = (84121, 84143, 84163)
SIZES = {'development': 4, 'training': 24, 'held_out': 12}


def seed(namespace, *parts):
    data = json.dumps([namespace, *parts], separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'big') % (2**63 - 1)


def easy(identity, family, level):
    def draw(label, start, stop):
        return start + seed('phase5c-easy-v1-numbers', identity, label) % (stop - start + 1)

    if family == 'addsub':
        if level == 1:
            a, b = draw('a', 21, 89), draw('b', 12, 79)
            return f'Compute {a} + {b}.', Fraction(a + b)
        a, b = draw('a', 205, 489), draw('b', 61, 198)
        return f'Compute {a} − {b}.', Fraction(a - b)
    if family == 'precedence':
        if level == 1:
            a, b, c = draw('a', 3, 19), draw('b', 3, 12), draw('c', 3, 9)
            return f'Compute {a} + {b} × {c} using standard order of operations.', Fraction(a + b * c)
        a, b, c, d = draw('a', 41, 79), draw('b', 11, 29), draw('c', 3, 7), draw('d', 12, 69)
        return f'Compute ({a} − {b}) × {c} + {d} using standard order of operations.', Fraction((a - b) * c + d)
    if family == 'word':
        if level == 1:
            a, b = draw('a', 21, 69), draw('b', 11, 39)
            return (f'Rina collected {a} shells in the morning and {b} more in the afternoon. '
                    'How many shells did she collect altogether?', Fraction(a + b))
        a, b = draw('a', 4, 9), draw('b', 4, 9)
        c = draw('c', 5, a * b - 3)
        return (f'A librarian puts {a} bookmarks in each of {b} envelopes. She then gives away {c} bookmarks '
                'from those envelopes. How many bookmarks does she have left?', Fraction(a * b - c))
    if family == 'fraction':
        if level == 1:
            d = draw('d', 5, 12)
            a, b = draw('a', 1, d - 1), draw('b', 1, d - 1)
            return f'Compute ({a}/{d}) + ({b}/{d}) exactly.', Fraction(a, d) + Fraction(b, d)
        b, d = draw('b', 3, 9), draw('d', 4, 11)
        a, c = draw('a', 1, b - 1), draw('c', 1, d - 1)
        return f'Compute ({a}/{b}) − ({c}/{d}) exactly.', Fraction(a, b) - Fraction(c, d)
    raise ValueError(family)


def history():
    seen = set()
    v3 = json.loads((V2 / 'phase5a/hf_arithmetic_bank_v3.json').read_text(encoding='utf-8'))
    seen |= {row['question'] for rows in v3['banks'].values() for row in rows}
    for name in ('learning_manifest.json', 'learning_manifest_answer_v2.json'):
        manifest = json.loads((V2 / 'phase4d' / name).read_text(encoding='utf-8'))
        seen |= {row['question'] for rows in manifest['banks'].values() for row in rows}
    return v3, seen


def bank(families, maker, splits, seen, tag):
    banks = {split: [] for split in splits}
    for split in splits:
        for family in families:
            for level in (1, 2):
                for index in range(SIZES[split]):
                    identity = f'{split}-{family}-{level}-{index:02}'
                    for attempt in range(1000):
                        question, answer = maker(f'{tag}-{identity}-{attempt}', family, level)
                        if question not in seen:
                            break
                    else:
                        raise ValueError(f'No unique question for {identity}')
                    seen.add(question)
                    banks[split].append(dict(id=identity, family=family, level=level, question=question,
                                             answer_numerator=answer.numerator, answer_denominator=answer.denominator))
    return banks


def schedules(namespace, banks, families):
    calibration = [dict(id=row['id'], seeds=[seed(namespace, 'development', row['id'], d) for d in range(4)])
                   for row in banks['development']]
    training = {}
    for s in SEEDS:
        cells = {f'{f}-{level}': sorted([row['id'] for row in banks['training'] if (row['family'], row['level']) == (f, level)],
                                        key=lambda key: seed(namespace, 'order', s, key))
                 for f in families for level in (1, 2)}
        order = [ident for wave in zip(*cells.values(), strict=True) for ident in wave]
        training[str(s)] = [dict(id=ident, seeds=[seed(namespace, 'train', s, ident, d) for d in range(4)])
                            for ident in order]
    evaluation = dict(greedy=[dict(id=row['id'], seed=seed(namespace, 'greedy', row['id']))
                              for row in banks['held_out']],
                      sampled=[dict(id=row['id'], seeds=[seed(namespace, 'evaluation', row['id'], d) for d in range(2)])
                               for row in banks['held_out'] if int(row['id'][-2:]) < 4])
    return calibration, training, evaluation


def build():
    v3, seen = history()
    families_b = ['modular', 'precedence', 'signed_fraction', 'linear_equation']
    sys_path = V2 / 'phase5a'
    import sys
    sys.path.insert(0, str(sys_path))
    from freeze_hf_bank import task
    fresh = bank(families_b, task, ('held_out',), seen, 'phase5c-b-v2')
    banks_b = dict(development=v3['banks']['development'], training=v3['banks']['training'],
                   held_out=fresh['held_out'])
    calibration, _, evaluation = schedules('phase5c-b-v2', banks_b, families_b)
    b = dict(version='hf-arithmetic-answer-only-v2', families=families_b, banks=banks_b, calibration=calibration,
             training=v3['training'], evaluation=evaluation,
             provenance='V3 development and training questions and training schedules; fresh confirmation seeds, '
                        'held-out bank and evaluation seeds')
    families_c = ['addsub', 'precedence', 'word', 'fraction']
    banks_c = bank(families_c, easy, ('development', 'training', 'held_out'), seen, 'phase5c-c-v1')
    calibration, training, evaluation = schedules('phase5c-easy-v1', banks_c, families_c)
    c = dict(version='hf-arithmetic-easy-v1', families=families_c, banks=banks_c, calibration=calibration,
             training=training, evaluation=evaluation,
             provenance='Phase 4D answer-only families with new instances, unique against V3 and Phase 4D banks')
    return b, c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    b, c = build()
    for name, value in (('bank_b_v2.json', b), ('bank_c_easy_v1.json', c)):
        (args.out / name).write_bytes((json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode())


if __name__ == '__main__':
    main()
