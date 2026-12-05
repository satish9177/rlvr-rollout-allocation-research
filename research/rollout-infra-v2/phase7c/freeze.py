"""Freeze the Phase 7C workload: C-V2 training distribution, three new training schedules, fresh held-out bank.

Unchanged from Phase 6A: development set, calibration seeds, training questions, the three historical training
schedules, families, verifier V2, the answer-only suffix and admission (cap 32 from Phase 5D). New:
  - three training seeds and their schedules, from the historical generator under namespace `phase7c-schedules`,
    stored beside (not inside) the historical schedules so the admission-equivalence check still compares them;
  - 96 held-out questions from the same C task generator under namespace `phase7c-heldout3`, unique against
    every question in every tracked dataset file of the repository (exact and whitespace/case normalized);
  - fresh greedy and sampled evaluation seeds.
The audit (files scanned, overlaps, seed collisions) is written to freeze_audit.json.

Usage: python freeze.py   (from a Git checkout; writes into this directory)
"""

import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase5c'), str(HERE)]
from freeze_banks import SEEDS, bank, easy, history, schedules  # noqa: E402
from schedules import derived, extension_errors, training_schedule  # noqa: E402

SCHEDULE_NAMESPACE = 'phase7c-schedules'
HELDOUT_NAMESPACE = 'phase7c-heldout3'
SOURCE = 'phase6a/bank_c_v2_heldout2.json'
RETIRED = [dict(bank='phase5d/bank_c_v2.json', reason='Phase 5D held-out outcomes are known'),
           dict(bank='phase6a/bank_c_v2_heldout2.json', reason='Phase 6B held-out outcomes are known')]


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def normal(text):
    return ' '.join(text.split()).casefold()


def new_seeds():
    out = []
    for k in range(100):
        s = derived('phase7c-training-seeds', k) % 90_000 + 10_000
        if s not in SEEDS and s not in out:
            out.append(s)
        if len(out) == 3:
            return tuple(out)
    raise ValueError('No fresh training seeds')


def walk(value, questions, seeds, key=None):
    if isinstance(value, dict):
        for k, v in value.items():
            walk(v, questions, seeds, k)
    elif isinstance(value, list):
        for v in value:
            walk(v, questions, seeds, key)
    elif key == 'question' and isinstance(value, str):
        questions.add(value)
    elif key in ('seed', 'seeds') and isinstance(value, int) and not isinstance(value, bool):
        seeds.add(value)


def load(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        if '.jsonl' in path.name:
            return [json.loads(line) for line in stream if line.strip()]
        return json.load(stream)


def prior_material(exclude=()):
    """Every question and seed in every tracked JSON/JSONL(.gz) file of the repository."""
    repo = Path(subprocess.check_output(['git', '-C', str(V2), 'rev-parse', '--show-toplevel'], text=True).strip())
    tracked = subprocess.check_output(['git', '-C', str(repo), 'ls-files', '*.json', '*.jsonl', '*.json.gz',
                                       '*.jsonl.gz'], text=True).split()
    questions, seeds, scanned = set(), set(), []
    for name in tracked:
        path = repo / name
        if path.resolve() in exclude or not path.exists():
            continue
        found_q, found_s = set(), set()
        try:
            walk(load(path), found_q, found_s)
        except (ValueError, UnicodeDecodeError, OSError):
            continue
        if found_q:
            scanned.append(dict(file=name, questions=len(found_q), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        questions |= found_q
        seeds |= found_s
    return questions, seeds, scanned


def main():
    out_bank, out_workload = HERE / 'bank_c_v2_heldout3.json', HERE / 'workload_c_v2_heldout3.json'
    prior, prior_seeds, scanned = prior_material(exclude={out_bank.resolve()})
    _, seen = history()
    prior |= seen
    source = V2 / SOURCE
    base = json.loads(source.read_text(encoding='utf-8'))
    fresh = bank(base['families'], easy, ('held_out',), set(prior), HELDOUT_NAMESPACE)['held_out']
    banks = dict(base['banks'], held_out=fresh)
    _, _, evaluation = schedules(HELDOUT_NAMESPACE, banks, base['families'])
    seeds = new_seeds()
    extension = dict(namespace=SCHEDULE_NAMESPACE, seeds=list(seeds), generator='phase7c/schedules.py:training_schedule',
                     schedules={str(s): training_schedule(SCHEDULE_NAMESPACE, s, base['banks']['training'],
                                                          base['families']) for s in seeds})
    out = dict(base, version='hf-arithmetic-easy-v2-verifier-heldout3', banks=banks, evaluation=evaluation,
               training_extension=extension, retired_held_out=RETIRED,
               source_bank=dict(file=SOURCE, sha256=lf_sha(source)),
               provenance=base['provenance'] + '; Phase 7C: three new training schedules and a fresh held-out bank '
                                               'and evaluation seeds')
    errors = extension_errors(out, SEEDS)
    if errors:
        raise ValueError(errors)
    new_questions = [r['question'] for r in fresh]
    normalized_prior = {normal(q) for q in prior}
    new_draw_seeds = ({s for r in evaluation['greedy'] for s in [r['seed']]}
                      | {s for r in evaluation['sampled'] for s in r['seeds']}
                      | {s for rows in extension['schedules'].values() for r in rows for s in r['seeds']})
    audit = dict(
        held_out=len(fresh), cells={f'{f}-{level}': sum((r['family'], r['level']) == (f, level) for r in fresh)
                                    for f in base['families'] for level in (1, 2)},
        unique_within_bank=len(set(new_questions)) == len(new_questions),
        prior_questions=len(prior), scanned_files=scanned,
        exact_overlap=sorted(set(new_questions) & prior),
        normalized_overlap=sorted({normal(q) for q in new_questions} & normalized_prior),
        prior_seed_values=len(prior_seeds), seed_collisions=sorted(new_draw_seeds & prior_seeds),
        new_training_seeds=list(seeds), new_draw_seeds=len(new_draw_seeds),
        historical_schedules_unchanged=out['training'] == base['training'],
        development_training_calibration_unchanged=all(out['banks'][k] == base['banks'][k]
                                                       for k in ('development', 'training'))
        and out['calibration'] == base['calibration'] and out['families'] == base['families'],
        extension_errors=errors)
    if audit['exact_overlap'] or audit['normalized_overlap'] or audit['seed_collisions'] or not audit['unique_within_bank']:
        raise ValueError('Phase 7C held-out bank or seeds are not fresh')
    out_bank.write_bytes((json.dumps(out, indent=2, ensure_ascii=False) + '\n').encode())
    workload = json.loads((V2 / 'phase6a/workload_c_v2_heldout2.json').read_text(encoding='utf-8'))
    workload.update(version=out['version'], job='Phase 7C',
                    status='Frozen before any Phase 7C generation. Admission reused from Phase 5D: unchanged '
                           'development set, calibration, training questions, historical schedules, verifier and '
                           'suffix, selected cap 32. Three extension schedules over the same training bank.',
                    bank='phase7c/bank_c_v2_heldout3.json', bank_sha256=lf_sha(out_bank))
    out_workload.write_bytes((json.dumps(workload, indent=2) + '\n').encode())
    audit.update(bank_sha256=workload['bank_sha256'], workload_sha256=lf_sha(out_workload))
    (HERE / 'freeze_audit.json').write_bytes((json.dumps(audit, indent=1, ensure_ascii=False) + '\n').encode())
    print(json.dumps({k: v for k, v in audit.items() if k != 'scanned_files'}, indent=1))
    print('scanned', len(scanned), 'files with questions')


if __name__ == '__main__':
    main()
