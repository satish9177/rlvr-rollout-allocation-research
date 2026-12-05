"""Phase 8D analysis (CPU only, receipts only): per-run Phase 7B/7C gates on both arms, graph lifecycle and memory,
the frozen counterbalanced order, reproduction of the archived Phase 7C batched runs (reported), paired divergence,
the held-out evaluation integrity check, the frozen non-inferiority decision (graph minus batched, -3 pp) and the
performance and numerical analysis.

Usage: python analyze.py RUNS --bank bank_c_v2_heldout4.json --archives PHASE7C_RUN_DIR --archived-summary phase7c.json
       --out phase8d.json
Exit 0: every correctness gate passed and non-inferiority is established. Exit 47: a correctness gate failed.
Exit 48: gates passed but non-inferiority is not established. The report is always written.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase5c'), str(V2 / 'phase4b'), str(V2 / 'phase3'), str(V2 / 'phase4d'),
                str(V2 / 'phase5a'), str(V2 / 'phase6b'), str(V2 / 'phase7c'), str(HERE)]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


p7b = module('phase7b_analyze', V2 / 'phase7b/analyze.py')
p7c = module('phase7c_analyze', V2 / 'phase7c/analyze.py')
p8c = module('phase8c_analyze', V2 / 'phase8c/analyze.py')
p6b, decide = p7c.p6b, p7c.decide
order_of = module('phase8d_freeze', HERE / 'freeze.py').order

SEEDS = (84121, 84143, 84163, 91578, 38882, 10138)
REFERENCE, CANDIDATE = 'batched', 'graph'
ARMS = ((REFERENCE, 'batched'), (CANDIDATE, 'graph'))
BOOTSTRAP_SEED = 88231  # frozen in the Phase 8D freeze commit (Phase 7C used 87019, Phase 6B 86011)
MARGIN = -.03
VERSION = 24


def correctness(run, arm, seed):
    gates, info = p7c.correctness(run, dict(ARMS)[arm], seed)
    if arm == CANDIDATE:
        gates['backend_tag'] = (all(r.get('backend') == 'graph' for r in run.training_rows())
                                and all(r.get('backend') == 'batched' for r in run.qualification_rows()))
        lifecycle, info['graph_lifecycle'] = p8c.lifecycle(run)
        gates.update({f'graph_{k}': v for k, v in lifecycle.items()})
    memory = p8c.memory_gate(run)
    gates['memory'], info['memory'] = memory['passed'], memory
    return gates, info


def expected_order(seeds=SEEDS):
    return [f'{arm}-{entry["seed"]}' for entry in order_of(seeds) for arm in entry['arms']]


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


def compare(tables, seeds, mode, prompts, strata, seed=BOOTSTRAP_SEED):
    reference = p6b.matrix([tables[REFERENCE, s] for s in seeds], mode, prompts)
    candidate = p6b.matrix([tables[CANDIDATE, s] for s in seeds], mode, prompts)
    joint = decide.bootstrap(candidate - reference, strata, seed=seed)
    prompt_only = decide.bootstrap(candidate - reference, strata, seeds_axis=False, seed=seed)
    lower, upper = p7c.interval(joint)
    nonzero = int((candidate != reference).sum())
    return dict(seeds=list(seeds), estimate_pp=100 * joint['estimate'],
                per_seed_pp=dict(zip(map(str, seeds), [100 * x for x in joint['per_seed']])),
                batched_accuracy=float(reference.mean()), graph_accuracy=float(candidate.mean()),
                joint_95=[lower, upper], prompt_only_95=p7c.interval(prompt_only),
                verdict=p7c.verdict(lower / 100, upper / 100), paired_outcomes=int(reference.size),
                nonzero_paired_differences=nonzero, degenerate=nonzero == 0,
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
    report = dict(
        primary=compare(tables, seeds, 'greedy', prompts, strata),
        sampled=compare(tables, seeds, 'sampled', sampled_prompts, sampled_strata),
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
        entry['graph_vs_batched_transitions'] = dict(
            greedy=p6b.transitions(tables[REFERENCE, s], tables[CANDIDATE, s], 'greedy'),
            sampled=p6b.transitions(tables[REFERENCE, s], tables[CANDIDATE, s], 'sampled'))
        report['per_seed'][str(s)] = entry
        texts = {arm: {(r['mode'], r['id'], r['draw']): r['text']
                       for r in p7b.lines(home / f'{arm}-{s}-v{VERSION:03}.jsonl')} for arm, _ in ARMS}
        report['text_identity'][str(s)] = {mode: dict(identical=sum(texts[REFERENCE][k] == texts[CANDIDATE][k]
                                                                    for k in texts[REFERENCE] if k[0] == mode),
                                                      total=sum(k[0] == mode for k in texts[REFERENCE]))
                                           for mode in ('greedy', 'sampled')}
    for f in families:
        cell = {arm: sum(p6b.accuracy(tables[arm, s], 'greedy', f)['correct'] for s in seeds) for arm, _ in ARMS}
        n = sum(p6b.accuracy(tables[REFERENCE, s], 'greedy', f)['n'] for s in seeds)
        report['per_family'][f] = dict(batched_correct=cell[REFERENCE], graph_correct=cell[CANDIDATE], n=n,
                                       delta_pp=100 * (cell[CANDIDATE] - cell[REFERENCE]) / n,
                                       control_correct=p6b.accuracy(control, 'greedy', f)['correct'] * len(seeds))
    return report


# ---------------------------------------------------------------- performance

def board(path, spans):
    """GPU monitor per run: utilization and memory (as Phase 7B), plus power and temperature."""
    out = p7b.board(path, spans)
    samples = []
    for line in Path(path).read_text().splitlines():
        parts = [p.strip() for p in line.split(',')]
        try:
            when = datetime.strptime(parts[0], '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc)
            samples.append((when, float(parts[6]), int(parts[7])))
        except (ValueError, IndexError):
            continue
    for name, span in spans.items():
        inside = [s for s in samples if span['start'] <= s[0] <= span['stop'] and s[1] < 500]
        if inside and name in out:
            out[name].update(median_power_w=median(s[1] for s in inside), max_power_w=max(s[1] for s in inside),
                             median_temperature_c=median(s[2] for s in inside),
                             max_temperature_c=max(s[2] for s in inside))
    return out


def capture_seconds(run):
    events = p7b.lines(run.home / 'graph.jsonl')
    return sum(e['seconds'] for e in events if e['event'] == 'capture') + sum(
        s for e in events if e['event'] == 'recapture' for s in e.get('capture_s', []))


def performance(runs, measurements, divergences, spans, archived, seeds):
    per_seed = {}
    for s in seeds:
        a, b = measurements[f'{REFERENCE}-{s}'], measurements[f'{CANDIDATE}-{s}']
        wall = {arm: (spans[f'{arm}-{s}']['stop'] - spans[f'{arm}-{s}']['start']).total_seconds() for arm, _ in ARMS}
        capture = capture_seconds(runs[f'{CANDIDATE}-{s}'])
        old = archived['speedups']['per_seed'].get(str(s), {})
        per_seed[str(s)] = dict(
            first_arm=next(e['arms'][0] for e in order_of(seeds) if e['seed'] == s),
            batched_loop_s=a['loop_s'], graph_loop_s=b['loop_s'], graph_capture_s=capture,
            training_loop=p7b.ratio(a['loop_s'], b['loop_s']),
            training_loop_including_capture=p7b.ratio(a['loop_s'], b['loop_s'] + capture),
            rollout_generation=p7b.ratio(a['components']['generation_s'], b['components']['generation_s']),
            qualification=p7b.ratio(a['components']['post_qualification_s'], b['components']['post_qualification_s']),
            teacher=p7b.ratio(a['components']['teacher_forward_s'], b['components']['teacher_forward_s']),
            batched_process_s=wall[REFERENCE], graph_process_s=wall[CANDIDATE],
            process_wall=p7b.ratio(wall[REFERENCE], wall[CANDIDATE]),
            train_tokens=dict(batched=a['train_tokens'], graph=b['train_tokens']),
            qualification_tokens=dict(batched=a['qualification_tokens'], graph=b['qualification_tokens']),
            groups=dict(batched=a['groups'], graph=b['groups']),
            matched_prefix_generation=divergences[str(s)]['matched_prefix_generation'],
            # Projection only: Phase 7C's serial -> batched loop ratio (another session) times this batched -> graph.
            projected_serial_to_graph=(old.get('training_loop') or 0) * p7b.ratio(a['loop_s'], b['loop_s'])
            if old.get('training_loop') else None,
            archived_7c_batched_loop_s=old.get('batched_loop_s'))
    total = lambda key: sum(per_seed[str(s)][key] for s in seeds)  # noqa: E731
    tokens = {arm: sum(measurements[f'{arm}-{s}']['train_tokens'] for s in seeds) for arm, _ in ARMS}
    generation = {arm: sum(measurements[f'{arm}-{s}']['components']['generation_s'] for s in seeds) for arm, _ in ARMS}
    matched = [per_seed[str(s)]['matched_prefix_generation'] for s in seeds]
    totals = dict(
        batched_loop_s=total('batched_loop_s'), graph_loop_s=total('graph_loop_s'), graph_capture_s=total('graph_capture_s'),
        training_loop=total('batched_loop_s') / total('graph_loop_s'),
        training_loop_including_capture=total('batched_loop_s') / (total('graph_loop_s') + total('graph_capture_s')),
        process_wall=total('batched_process_s') / total('graph_process_s'),
        batched_process_s=total('batched_process_s'), graph_process_s=total('graph_process_s'),
        rollout_generation=generation[REFERENCE] / generation[CANDIDATE], generation_s=generation,
        train_tokens=tokens, realized_generation_ms_per_token={arm: 1e3 * generation[arm] / tokens[arm] for arm in tokens},
        matched_prefix_generation=dict(groups=sum(m['groups'] for m in matched),
                                       batched_s=sum(m['serial_s'] for m in matched),
                                       graph_s=sum(m['batched_s'] for m in matched)),
        per_seed_training_loop=[per_seed[str(s)]['training_loop'] for s in seeds])
    m = totals['matched_prefix_generation']
    m['speedup'] = m['batched_s'] / m['graph_s'] if m['graph_s'] else None
    old = archived['speedups'].get('totals') or {}
    totals['projected_serial_to_graph'] = (old.get('training_loop') or 0) * totals['training_loop'] or None
    return dict(per_seed=per_seed, totals=totals)


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--archives', type=Path, required=True, help='Phase 7C run directory with batched-SEED runs')
    parser.add_argument('--archived-summary', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    import arithmetic_v2
    bank = p7b.read(args.bank)
    archived = p7b.read(args.archived_summary)
    spans = p7b.windows(args.runs / 'campaign.txt')
    gates, runs, measurements, divergences, info, reproduction = {}, {}, {}, {}, {}, {}
    for s in SEEDS:
        for arm, _ in ARMS:
            name = f'{arm}-{s}'
            if not (args.runs / name / 'result.json').exists():
                gates[f'{name}.completed'] = False
                continue
            runs[name] = run = p7b.Run(args.runs / name)
            checks, info[name] = correctness(run, arm, s)
            gates.update({f'{name}.{k}': v for k, v in checks.items()})
            measurements[name] = p7b.measurements(run)
        if f'{REFERENCE}-{s}' in runs:
            try:
                reproduction[str(s)] = p8c.reproduction(runs[f'{REFERENCE}-{s}'], args.archives / f'batched-{s}')
            except (KeyError, FileNotFoundError, ValueError) as exc:
                reproduction[str(s)] = dict(bitwise_reproduction=False, error=repr(exc))
        if f'{REFERENCE}-{s}' in runs and f'{CANDIDATE}-{s}' in runs:
            divergences[str(s)] = p7c.divergence(runs[f'{REFERENCE}-{s}'], runs[f'{CANDIDATE}-{s}'])
    order = [k for k in spans if k.startswith((f'{REFERENCE}-', f'{CANDIDATE}-'))]
    gates['campaign.counterbalanced_order'] = order == expected_order()
    perf = performance(runs, measurements, divergences, spans, archived, SEEDS) if len(divergences) == len(SEEDS) else None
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
        evaluation = evaluation_integrity(args.runs / 'evaluate', bank, arithmetic_v2.grade, runs, SEEDS)
        gates['evaluation.integrity'] = evaluation['passed']
        learning = held_out(args.runs / 'evaluate', bank, SEEDS)
    else:
        gates['evaluation.completed'] = False
    correct = all(gates.values())
    primary = learning['primary']['verdict'] if learning else None
    if not correct:
        outcome = 'NOT QUALIFIED: correctness gate failed'
    elif primary == 'non-inferior':
        outcome = 'QUALIFIED for the tested multi-seed fixed4 configuration'
    elif primary == 'inconclusive':
        outcome = 'INCONCLUSIVE: learning non-inferiority not established'
    else:
        outcome = 'NOT QUALIFIED: graph learning inferior beyond the margin'
    report = dict(
        gates=gates, correctness_passed=correct,
        decision=dict(outcome=outcome, learning_verdict=primary, margin_pp=100 * MARGIN,
                      blockers=[k for k, v in gates.items() if not v]),
        held_out=learning, evaluation_integrity=evaluation, performance=perf, measurements=measurements,
        numerics_pooled=pooled, reproduction_vs_phase7c=reproduction,
        reproduction_summary=dict(seeds=len(reproduction),
                                  bitwise=sum(bool(r.get('bitwise_reproduction')) for r in reproduction.values())),
        divergence=divergences, info=info, board=board(args.runs / 'board.csv', spans),
        process_wall_s={k: (v['stop'] - v['start']).total_seconds() for k, v in spans.items()},
        campaign_exits={k: v['exit'] for k, v in spans.items()}, expected_order=expected_order())
    args.out.write_text(json.dumps(report, indent=1, default=str) + '\n', encoding='utf-8')
    summary = dict(decision=report['decision'], totals=perf and perf['totals'],
                   primary=learning and learning['primary'], reproduction=report['reproduction_summary'],
                   divergence={s: {k: d[k] for k in ('first_token_divergence', 'first_logp_difference',
                                                     'first_reward_difference', 'first_adapter_difference',
                                                     'first_qualification_token_difference')}
                               for s, d in divergences.items()})
    print(json.dumps(summary, indent=1, default=str))
    if not correct:
        return 47
    return 0 if primary == 'non-inferior' else 48


if __name__ == '__main__':
    sys.exit(main())
