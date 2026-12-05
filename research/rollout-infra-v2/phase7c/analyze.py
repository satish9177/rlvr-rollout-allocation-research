"""Phase 7C analysis: per-run correctness gates, historical-seed reproduction, paired divergence, speedups, the
held-out evaluation integrity check and the frozen non-inferiority decision. Reads receipts only; CPU is enough.

Usage: python analyze.py RUNS --bank bank_c_v2_heldout3.json --archives PHASE6B_FIXED4_DIR --out phase7c.json
Exit 0: every correctness gate passed and non-inferiority is established. Exit 47: a correctness gate failed.
Exit 48: gates passed but non-inferiority is not established (inconclusive or inferior). The report is always written.
"""

import argparse
from fractions import Fraction
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase5c'), str(V2 / 'phase4b'), str(V2 / 'phase3'), str(V2 / 'phase4d'),
                str(V2 / 'phase5a'), str(V2 / 'phase6b')]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


p7b = module('phase7b_analyze', V2 / 'phase7b/analyze.py')
p6b = module('phase6b_analyze', V2 / 'phase6b/analyze.py')
decide = p6b.decide

HISTORICAL = (84121, 84143, 84163)
ARMS = (('serial', 'hf-serial'), ('batched', 'batched'))
BOOTSTRAP_SEED = 87019  # Frozen in the Phase 7C freeze commit; Phase 6B used 86011.
MARGIN = -.03
VERSION = 24


def seeds_of(bank):
    return HISTORICAL + tuple(bank['training_extension']['seeds'])


def correctness(run, backend, seed):
    """The ten Phase 7B per-arm gates. That module checks qualification seeds against its own single seed, so it
    is pointed at this run's seed for the call."""
    p7b.SEED = seed
    try:
        return p7b.correctness(run, backend)
    finally:
        p7b.SEED = 84121


def divergence(serial, batched):
    out = p7b.divergence(serial, batched)
    out['first_reward_difference'] = next(
        (dict(position=i, group=a['group']) for i, (a, b) in enumerate(zip(serial.groups, batched.groups))
         if [r['reward'] for r in a['rows']] != [r['reward'] for r in b['rows']]), None)
    out['first_adapter_difference'] = out['first_update_target_difference']
    out['first_qualification_probability_difference'] = next(
        (v for v in range(min(serial.version, batched.version) + 1)
         if [r['behavior_logp'] for r in serial.qualified[v]['rows']]
         != [r['behavior_logp'] for r in batched.qualified[v]['rows']]), None)
    out['groups_token_identical'] = sum(
        [r['generated_ids'] for r in a['rows']] == [r['generated_ids'] for r in b['rows']]
        for a, b in zip(serial.groups, batched.groups))
    out['qualifications_token_identical'] = sum(
        [r['generated_ids'] for r in serial.qualified[v]['rows']] == [r['generated_ids'] for r in batched.qualified[v]['rows']]
        for v in range(min(serial.version, batched.version) + 1))
    return out


# ---------------------------------------------------------------- held-out evaluation

def evaluation_integrity(home, bank, grade, runs, seeds):
    """The serial evaluator ran the frozen plan on exactly the control and every v24 endpoint."""
    home = Path(home)
    result = p7b.read(home / 'result.json')
    expected_targets = ['control'] + [f'{arm}-{s}-v{VERSION:03}' for s in seeds for arm, _ in ARMS]
    plan = p7b.plan(bank)
    held = {r['id']: r for r in bank['banks']['held_out']}
    report = dict(status=result['status'] == 'evaluated', targets=result['targets'] == expected_targets,
                  order=True, seeds=True, grading=True, capture=True, serial_evaluator=True, endpoint_identity=True,
                  receipts=True)
    tokens = 0
    for name in result['targets']:
        rows, draws = p7b.lines(home / f'{name}.jsonl'), p7b.lines(home / f'{name}.draws.jsonl')
        receipt = p7b.read(home / f'{name}.json')
        report['receipts'] &= len(rows) == len(draws) == len(plan)
        report['order'] &= [(r['mode'], r['id'], r['draw']) for r in rows] == [(m, i, d) for m, i, _, d in plan]
        report['order'] &= [d['request_id'] for d in draws] == [f'{name}/{m}/{i}/{d}' for m, i, _, d in plan]
        report['seeds'] &= [d['seed'] for d in draws] == [s for _, _, s, _ in plan]
        for row, draw in zip(rows, draws):
            task = held[row['id']]
            regraded = grade(draw['text'], Fraction(task['answer_numerator'], task['answer_denominator']))
            report['grading'] &= (row['text'] == draw['text'] and row['tokens'] == len(draw['generated_ids'])
                                  and row['grading'] == asdict(regraded) and row['family'] == task['family']
                                  and row['level'] == task['level'])
            if row['mode'] == 'sampled':
                report['capture'] &= draw['capture']['passed'] and draw['capture']['max_abs_diff'] <= p7b.CAPTURE
            report['serial_evaluator'] &= draw.get('backend', 'hf-serial') == 'hf-serial'
            tokens += len(draw['generated_ids'])
        if name != 'control':
            run = runs[name.rsplit('-v', 1)[0]]
            report['endpoint_identity'] &= (receipt['version'] == VERSION
                                            and receipt['policy'] == run.checkpoints[VERSION]['policy'])
    zero = p7b.read(home / 'zero_adapter_check.json')
    report['zero_adapter_identical'] = (len(zero['initial']) == 2 * len(seeds)
                                        and all(r['identical_to_control'] and r['policy'] == zero['control']
                                                for r in zero['initial']))
    report['ledger_matches'] = tokens == result['held_out_tokens']
    report['held_out_ids'] = sorted({e[1] for e in plan}) == sorted(held)
    report['passed'] = all(report.values())
    return report


def interval(result):
    return [100 * decide.percentile(result, 2.5), 100 * decide.percentile(result, 97.5)]


def verdict(lower, upper, margin=MARGIN):
    """Frozen rule on the two-sided 95% joint interval of batched minus serial."""
    if lower >= margin:
        return 'non-inferior'
    if upper < margin:
        return 'inferior'
    return 'inconclusive'


def compare(tables, seeds, mode, prompts, strata, seed=BOOTSTRAP_SEED):
    serial = p6b.matrix([tables['serial', s] for s in seeds], mode, prompts)
    batched = p6b.matrix([tables['batched', s] for s in seeds], mode, prompts)
    joint = decide.bootstrap(batched - serial, strata, seed=seed)
    prompt_only = decide.bootstrap(batched - serial, strata, seeds_axis=False, seed=seed)
    lower, upper = interval(joint)
    return dict(seeds=list(seeds), estimate_pp=100 * joint['estimate'],
                per_seed_pp=dict(zip(map(str, seeds), [100 * x for x in joint['per_seed']])),
                serial_accuracy=float(serial.mean()), batched_accuracy=float(batched.mean()),
                joint_95=[lower, upper], prompt_only_95=interval(prompt_only), verdict=verdict(lower / 100, upper / 100),
                replicates=decide.REPLICATES, bootstrap_seed=seed)


def held_out(home, bank, seeds):
    home = Path(home)
    control = p6b.outcomes(home / 'control.jsonl')
    tables = {(arm, s): p6b.outcomes(home / f'{arm}-{s}-v{VERSION:03}.jsonl') for s in seeds for arm, _ in ARMS}
    prompts = sorted({k[1] for k in control if k[0] == 'greedy'})
    sampled_prompts = sorted({k[1] for k in control if k[0] == 'sampled'})
    stratum = {k[1]: v['stratum'] for k, v in control.items()}
    strata, sampled_strata = [stratum[p] for p in prompts], [stratum[p] for p in sampled_prompts]
    families = sorted({v['family'] for v in control.values()})
    new = tuple(s for s in seeds if s not in HISTORICAL)
    report = dict(
        primary=compare(tables, seeds, 'greedy', prompts, strata),
        sampled=compare(tables, seeds, 'sampled', sampled_prompts, sampled_strata),
        sensitivity_new_seeds=dict(greedy=compare(tables, new, 'greedy', prompts, strata),
                                   sampled=compare(tables, new, 'sampled', sampled_prompts, sampled_strata),
                                   note='descriptive only; not a decision input'),
        control=dict(greedy=p6b.accuracy(control, 'greedy'), sampled=p6b.accuracy(control, 'sampled'),
                     by_family={f: p6b.accuracy(control, 'greedy', f) for f in families}),
        per_seed={}, per_family={}, text_identity={})
    for s in seeds:
        entry = {}
        for arm, _ in ARMS:
            t = tables[arm, s]
            entry[arm] = dict(greedy=p6b.accuracy(t, 'greedy'), sampled=p6b.accuracy(t, 'sampled'),
                              greedy_gain_vs_control_pp=100 * (p6b.accuracy(t, 'greedy')['correct']
                                                               - report['control']['greedy']['correct']) / len(prompts),
                              by_family={f: p6b.accuracy(t, 'greedy', f) for f in families},
                              transitions_vs_control=dict(greedy=p6b.transitions(control, t, 'greedy'),
                                                          sampled=p6b.transitions(control, t, 'sampled')))
        entry['batched_vs_serial_transitions'] = dict(
            greedy=p6b.transitions(tables['serial', s], tables['batched', s], 'greedy'),
            sampled=p6b.transitions(tables['serial', s], tables['batched', s], 'sampled'))
        report['per_seed'][str(s)] = entry
        texts = {arm: {(r['mode'], r['id'], r['draw']): r['text'] for r in p7b.lines(home / f'{arm}-{s}-v{VERSION:03}.jsonl')}
                 for arm, _ in ARMS}
        report['text_identity'][str(s)] = {mode: dict(identical=sum(texts['serial'][k] == texts['batched'][k]
                                                                    for k in texts['serial'] if k[0] == mode),
                                                      total=sum(k[0] == mode for k in texts['serial']))
                                           for mode in ('greedy', 'sampled')}
    for f in families:
        cell = {arm: sum(p6b.accuracy(tables[arm, s], 'greedy', f)['correct'] for s in seeds) for arm, _ in ARMS}
        n = sum(p6b.accuracy(tables['serial', s], 'greedy', f)['n'] for s in seeds)
        report['per_family'][f] = dict(serial_correct=cell['serial'], batched_correct=cell['batched'], n=n,
                                       delta_pp=100 * (cell['batched'] - cell['serial']) / n,
                                       control_correct=p6b.accuracy(control, 'greedy', f)['correct'] * len(seeds))
    return report


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--archives', type=Path, required=True, help='Phase 6B fixed4 directory with train-SEED runs')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    import arithmetic_v2
    bank = p7b.read(args.bank)
    seeds = seeds_of(bank)
    spans = p7b.windows(args.runs / 'campaign.txt')
    gates, runs, measurements, divergences, info, reproduction, speedups = {}, {}, {}, {}, {}, {}, {}
    for s in seeds:
        for arm, backend in ARMS:
            name = f'{arm}-{s}'
            if not (args.runs / name / 'result.json').exists():
                gates[f'{name}.completed'] = False
                continue
            runs[name] = run = p7b.Run(args.runs / name)
            checks, info[name] = correctness(run, backend, s)
            gates.update({f'{name}.{k}': v for k, v in checks.items()})
            measurements[name] = p7b.measurements(run)
        if s in HISTORICAL and f'serial-{s}' in runs:
            try:
                reproduction[str(s)] = p7b.reproduction(runs[f'serial-{s}'], args.archives / f'train-{s}')
            except (KeyError, FileNotFoundError, ValueError) as exc:  # e.g. a run that stopped short of v24
                reproduction[str(s)] = dict(passed=False, error=repr(exc))
            gates[f'serial-{s}.reproduces_phase6b'] = reproduction[str(s)]['passed']
        if f'serial-{s}' in runs and f'batched-{s}' in runs:
            divergences[str(s)] = divergence(runs[f'serial-{s}'], runs[f'batched-{s}'])
            a, b = measurements[f'serial-{s}'], measurements[f'batched-{s}']
            wall = {arm: (spans[f'{arm}-{s}']['stop'] - spans[f'{arm}-{s}']['start']).total_seconds() for arm, _ in ARMS}
            speedups[str(s)] = dict(serial_loop_s=a['loop_s'], batched_loop_s=b['loop_s'],
                                    training_loop=p7b.ratio(a['loop_s'], b['loop_s']),
                                    rollout_generation=p7b.ratio(a['components']['generation_s'],
                                                                 b['components']['generation_s']),
                                    qualification=p7b.ratio(a['components']['post_qualification_s'],
                                                            b['components']['post_qualification_s']),
                                    serial_process_s=wall['serial'], batched_process_s=wall['batched'],
                                    process_wall=p7b.ratio(wall['serial'], wall['batched']),
                                    train_tokens=dict(serial=a['train_tokens'], batched=b['train_tokens']),
                                    groups=dict(serial=a['groups'], batched=b['groups']))
    order = [k for k in spans if k.startswith(('serial-', 'batched-'))]
    gates['campaign.alternating_order'] = order == [f'{arm}-{s}' for s in seeds for arm, _ in ARMS]
    totals = {}
    if len(speedups) == len(seeds):
        loop = {arm: sum(speedups[str(s)][f'{arm}_loop_s'] for s in seeds) for arm, _ in ARMS}
        wall = {arm: sum(speedups[str(s)][f'{arm}_process_s'] for s in seeds) for arm, _ in ARMS}
        totals = dict(loop_s=loop, process_s=wall, training_loop=loop['serial'] / loop['batched'],
                      process_wall=wall['serial'] / wall['batched'],
                      per_seed_training_loop=[speedups[str(s)]['training_loop'] for s in seeds])
    pooled = {arm: dict(
        capture_max=p7b.quantiles([r['capture']['max_abs_diff'] for n, run in runs.items() if n.startswith(arm)
                                   for r in run.training_rows() + run.qualification_rows()]),
        teacher_max=p7b.quantiles([r['numerics']['max_abs_diff'] for n, run in runs.items() if n.startswith(arm)
                                   for r in run.training_rows() + run.qualification_rows()]),
        teacher_mean=p7b.quantiles([r['numerics']['mean_abs_diff'] for n, run in runs.items() if n.startswith(arm)
                                    for r in run.training_rows() + run.qualification_rows()]))
        for arm, _ in ARMS}
    evaluation, learning = None, None
    if (args.runs / 'evaluate' / 'result.json').exists():
        evaluation = evaluation_integrity(args.runs / 'evaluate', bank, arithmetic_v2.grade, runs, seeds)
        gates['evaluation.integrity'] = evaluation['passed']
        learning = held_out(args.runs / 'evaluate', bank, seeds)
    else:
        gates['evaluation.completed'] = False
    correct = all(gates.values())
    primary = learning['primary']['verdict'] if learning else None
    if not correct:
        outcome = 'NOT QUALIFIED: correctness gate failed'
    elif primary == 'non-inferior':
        outcome = 'QUALIFIED for the tested multi-seed fixed4 workload'
    elif primary == 'inconclusive':
        outcome = 'INCONCLUSIVE: learning non-inferiority not established'
    else:
        outcome = 'NOT QUALIFIED: batched learning inferior beyond the margin'
    report = dict(
        gates=gates, correctness_passed=correct,
        decision=dict(outcome=outcome, learning_verdict=primary, margin_pp=100 * MARGIN,
                      blockers=[k for k, v in gates.items() if not v]),
        held_out=learning, evaluation_integrity=evaluation, speedups=dict(per_seed=speedups, totals=totals),
        measurements=measurements, numerics_pooled=pooled, reproduction=reproduction, divergence=divergences,
        info=info, board=p7b.board(args.runs / 'board.csv', spans),
        process_wall_s={k: (v['stop'] - v['start']).total_seconds() for k, v in spans.items()},
        campaign_exits={k: v['exit'] for k, v in spans.items()})
    args.out.write_text(json.dumps(report, indent=1, default=str) + '\n', encoding='utf-8')
    summary = dict(decision=report['decision'], totals=totals,
                   primary=learning and {k: v for k, v in learning['primary'].items()},
                   divergence={s: {k: d[k] for k in ('first_token_divergence', 'first_logp_difference',
                                                     'first_reward_difference', 'first_adapter_difference',
                                                     'first_qualification_token_difference',
                                                     'first_qualification_probability_difference')}
                               for s, d in divergences.items()})
    print(json.dumps(summary, indent=1, default=str))
    if not correct:
        return 47
    return 0 if primary == 'non-inferior' else 48


if __name__ == '__main__':
    sys.exit(main())
