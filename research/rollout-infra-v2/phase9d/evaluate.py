"""Phase 9D evaluation (CPU): every frozen arm, execution scenario, cost model and trace (PLAN.md). Predictions only.

Arms per trace and cost model:
  C0 (phase9b/paged_sim), C1/C2/C3 (phase9c/chunked_sim): the unchanged controls;
  D1, D2, D3 under separate execution; C2 and D1 under V-sep (varlen decode attention, separate forwards);
  {C2, D1, D2, D3} x {M-cons, M-int, M-opt, M-pad} mixed execution.
Comparison targets: Phase 9C P1-P4 against C0 under the same cost model (and the same jitter seed).
Required-performance sweep: kappa = 0..1 for {C2, D1, D2, D3}. Sensitivity: FIT9C scaled and jittered.

Usage: python evaluate.py --out results.json
"""

import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(V2 / 'phase9c'), str(HERE)]
import blocks as B  # noqa: E402
import chunked as C  # noqa: E402
import chunked_sim  # noqa: E402
import costs  # noqa: E402
import packed  # noqa: E402
import paged_sim  # noqa: E402
import sim  # noqa: E402
import simulator as sim9a  # noqa: E402
import traces  # noqa: E402

TRACES = traces.HISTORICAL + traces.SYNTHETIC
CONTROLS = dict(C1=('whole', None), C2=('chunked', 128), C3=('chunked', 64))
VARIANTS = ('D1', 'D2', 'D3')
SCHEDULES = ('C2', 'D1', 'D2', 'D3')
MIXED = ('M-cons', 'M-int', 'M-opt', 'M-pad')
KAPPAS = [round(.05 * k, 2) for k in range(21)]
SENS_ARMS = ('C1', 'C2', 'C3', 'D1', 'D2', 'D3', 'C2+M-int', 'D1+M-int', 'D2+M-int', 'D1+M-cons', 'D1+M-opt',
             'D1+M-pad')
P = dict(itl_p99=.80, throughput=.95, ttft_p95=1.20, ttft_inc=.150, e2e_p95=1.05)


def model_factories():
    cp1, fit = costs.cp1(), costs.fit9c()
    sigma = json.loads(costs.FIT_SOURCE.read_text(encoding='utf-8'))['jitter_sigma']
    base = {'CP1': lambda: cp1, 'FIT9C': lambda: fit}
    sens = {'FIT9C x0.90': lambda: costs.scaled(fit, .90, .90), 'FIT9C x1.15': lambda: costs.scaled(fit, 1.15, 1.15),
            'FIT9C fixed x0.85': lambda: costs.scaled(fit, fixed=.85),
            'FIT9C fixed x1.15': lambda: costs.scaled(fit, fixed=1.15),
            'FIT9C variable x0.85': lambda: costs.scaled(fit, variable=.85),
            'FIT9C variable x1.15': lambda: costs.scaled(fit, variable=1.15)}
    for seed in range(1, 6):
        sens[f'FIT9C jitter s{seed}'] = (lambda s=seed: costs.Jitter(fit, sigma, s))
    return base, sens, sigma


def as_paged(cost):
    """The cost model as a PagedCost for the unchanged C0 simulator (a jittered model keeps its own stream)."""
    if isinstance(cost, costs.Jitter):
        wrapped = costs.Jitter(costs.paged(cost.base), cost.sigma, 0)
        wrapped.rng = cost.rng
        return wrapped
    return costs.paged(cost)


# ------------------------------------------------------------------------------------------------ metrics

def concurrency(records):
    """Time-average and maximum number of requests between their first and last token (decoding)."""
    events = []
    for r in records.values():
        if r.token_times:
            events += [(r.token_times[0], 1), (r.token_times[-1], -1)]
    events.sort(key=lambda e: (e[0], e[1]))
    live = peak = 0
    area, last = 0., None
    for t, d in events:
        if last is not None:
            area += live * (t - last)
        live += d
        peak = max(peak, live)
        last = t
    span = (events[-1][0] - events[0][0]) if events else 0.
    return dict(mean_decoding=area / span if span else 0., max_decoding=peak)


def metrics(records, trace, cost, extra):
    s = sim9a.summarize(records, trace['makespan'])
    done = [r for r in records.values() if r.token_times]
    spans = [r.token_times[0] - r.admitted for r in done if r.admitted is not None]
    queue = sorted(r.admitted - r.arrival for r in records.values() if r.admitted is not None)
    firsts = sorted(done, key=lambda r: (r.arrival, r.rid))
    inversions = sum(1 for i, a in enumerate(firsts) for b in firsts[i + 1:] if b.token_times[0] < a.token_times[0])
    reserved = [i.get('reserved_blocks') or 0 for i in trace['iterations']]
    out = dict(
        finished=s['finished'], rejected=s['rejected'], cancelled=s['cancelled'], output_tokens=s['output_tokens'],
        makespan_s=s['makespan_s'], throughput=s['output_tokens_per_s'],
        ttft_p50=s['ttft']['p50'], ttft_p95=s['ttft']['p95'], ttft_p99=s['ttft']['p99'], ttft_max=s['ttft']['max'],
        itl_p50=s['itl']['p50'], itl_p95=s['itl']['p95'], itl_p99=s['itl']['p99'], itl_max=s['itl']['max'],
        e2e_p95=s['e2e']['p95'], e2e_p99=s['e2e']['p99'],
        queue_mean=sum(queue) / len(queue) if queue else None, queue_p95=sim9a.quantile(queue, .95),
        queue_p99=sim9a.quantile(queue, .99), queue_max=max(queue) if queue else None,
        span_mean=sum(spans) / len(spans) if spans else None, span_max=max(spans) if spans else None,
        first_token_inversions=inversions, peak_reserved_blocks=max(reserved) if reserved else 0,
        **concurrency(records), **extra)
    return out


def control_extra(arm, trace, cost):
    """Forward counts and predicted fixed / attention costs of a control run, from its iteration log."""
    its = trace['iterations']
    if arm == 'C0':
        decode = [i for i in its if i.get('step_s')]
        prompts = sum(len(i['admitted']) for i in its)
        padded = sum(cost.step_per_row_token * i['width'] * i['window'] for i in decode)
        varlen = sum(cost.step_per_row_token * (i['kv_tokens'] + i['width']) for i in decode)
        fixed = len(decode) * cost.step_base + prompts * cost.prefill_base
        return dict(decode_forwards=len(decode), prompt_forwards=prompts, mixed_forwards=0, fixed_s=fixed,
                    attention_s=padded, padded_waste_s=padded - varlen, multi_item_iterations=0, extra_items=0)
    decode = [i for i in its if i.get('step_s')]
    work = [i['work'] for i in its if i.get('work')]
    fixed = len(decode) * cost.step_base + sum(cost.prefill_base if w[1] == 'full' else cost.chunk_base
                                               for w in work)
    return dict(decode_forwards=len(decode), prompt_forwards=len(work), mixed_forwards=0, fixed_s=fixed,
                attention_s=None, padded_waste_s=None, multi_item_iterations=0, extra_items=0)


def run_arm(arm, specs, outputs, make_cost):
    cost = make_cost()
    if arm == 'C0':
        records, trace = paged_sim.simulate(specs, B.PagedConfig('reservation', total_blocks=256, max_active=32),
                                            as_paged(cost), outputs)
        return metrics(records, trace, cost, control_extra('C0', trace, cost)), trace
    if arm in CONTROLS:
        mode, budget = CONTROLS[arm]
        records, trace = chunked_sim.simulate(specs, C.ChunkedConfig(mode, budget=budget, total_blocks=256,
                                                                     max_active=32), cost, outputs)
        return metrics(records, trace, cost, control_extra(arm, trace, cost)), trace
    schedule, _, scenario = arm.partition('+')
    scen = costs.kappa(float(scenario[6:])) if scenario.startswith('kappa=') else \
        costs.SCENARIOS[scenario or 'separate']
    records, trace = sim.simulate(specs, packed.PackedConfig(schedule), costs.Execution(cost, scen), outputs)
    acct, st = trace['accounting'], trace['stats']
    extra = dict(decode_forwards=acct['decode_forwards'], prompt_forwards=acct['prompt_forwards'],
                 mixed_forwards=acct['mixed_forwards'], fixed_s=acct['fixed_s'], attention_s=acct['attention_s'],
                 padded_waste_s=acct['padded_waste_s'], multi_item_iterations=st['multi_item_iterations'],
                 extra_items=st['extra_items'], hol_blocked=st['hol_blocked'], behind_partial=st['behind_partial'],
                 bypasses=st['bypasses'], max_bypassed=st['max_bypassed'], over_budget_items=st['over_budget_items'],
                 iterations_with_prompt=st['iterations_with_prompt'], max_items=st['max_items'])
    return metrics(records, trace, cost, extra), trace


def criteria(x, c0):
    r = dict(itl_p99=x['itl_p99'] / c0['itl_p99'], throughput=x['throughput'] / c0['throughput'],
             ttft_p95=x['ttft_p95'] / c0['ttft_p95'], ttft_inc=x['ttft_p95'] - c0['ttft_p95'],
             e2e_p95=x['e2e_p95'] / c0['e2e_p95'])
    r.update(P1=r['itl_p99'] <= P['itl_p99'], P2=r['throughput'] >= P['throughput'],
             P3=r['ttft_p95'] <= P['ttft_p95'] or r['ttft_inc'] <= P['ttft_inc'], P4=r['e2e_p95'] <= P['e2e_p95'])
    r['all'] = r['P1'] and r['P2'] and r['P3'] and r['P4']
    return r


def evaluate(models, arms, names, violations):
    runs, crit = {}, {}
    for model, make in models.items():
        runs[model], crit[model] = {}, {}
        for name in names:
            specs, outputs = traces.load(name)
            runs[model][name], crit[model][name] = {}, {}
            c0, _ = run_arm('C0', specs, outputs, make)
            runs[model][name]['C0'] = c0
            for arm in arms:
                m, trace = run_arm(arm, specs, outputs, make)
                if trace['violations']:
                    violations.append((model, name, arm, trace['violations'][:3]))
                runs[model][name][arm] = m
                crit[model][name][arm] = criteria(m, c0)
    return runs, crit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    t0 = time.perf_counter()
    base, sens, sigma = model_factories()
    violations = []
    arms = (list(CONTROLS) + list(VARIANTS) + ['C2+V-sep', 'D1+V-sep']
            + [f'{s}+{m}' for s in SCHEDULES for m in MIXED])
    runs, crit = evaluate(base, arms, TRACES, violations)
    kappa_arms = [f'{s}+kappa={k:.2f}' for s in SCHEDULES for k in KAPPAS]
    _, kcrit = evaluate(base, kappa_arms, TRACES, violations)
    kappa = {}
    for model in base:
        kappa[model] = {}
        for s in SCHEDULES:
            grid = {k: {name: kcrit[model][name][f'{s}+kappa={k:.2f}'] for name in TRACES} for k in KAPPAS}
            passing = [k for k in KAPPAS if all(grid[k][n]['all'] for n in traces.PRIMARY)]
            prefix = [k for k in KAPPAS if all(all(grid[j][n]['all'] for n in traces.PRIMARY)
                                               for j in KAPPAS if j <= k)]
            kappa[model][s] = dict(
                pass_primary=passing, max_kappa_all_below=max(prefix) if prefix else None,
                per_trace={n: [k for k in KAPPAS if grid[k][n]['all']] for n in TRACES},
                criteria={f'{k:.2f}': {n: grid[k][n] for n in traces.PRIMARY} for k in KAPPAS})
    sruns, scrit = evaluate(sens, SENS_ARMS, TRACES, violations)
    out = dict(note='Phase 9D simulator predictions (CPU only); never GPU measurements or qualifications',
               plan='phase9d/PLAN.md', models=dict(CP1=vars(costs.cp1()), FIT9C=vars(costs.fit9c())),
               jitter_sigma=sigma, thresholds=P, runs=runs, criteria=crit, kappa=kappa,
               sensitivity=dict(runs=sruns, criteria=scrit), violations=violations,
               seconds=time.perf_counter() - t0)
    args.out.write_text(json.dumps(out, indent=1, default=str) + '\n', encoding='utf-8', newline='\n')
    print(f'done in {out["seconds"]:.0f} s; violations: {len(violations)}')


if __name__ == '__main__':
    main()
