"""Phase 9F evaluation (CPU): reconstruction, calibration, grouped predictive checks, prefill-scheduling and
mixed-forward feasibility against the K1 baseline (PLAN.md). Predictions only.

Usage: python evaluate9f.py --out results.json
"""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
import time

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(V2 / 'phase9c'), str(V2 / 'phase9d'), str(HERE)]
import blocks as B  # noqa: E402
import chunked as C  # noqa: E402
import costs as c9d  # noqa: E402
import data  # noqa: E402
import fit  # noqa: E402
import packed  # noqa: E402
import predict  # noqa: E402
import sim9f as sim  # noqa: E402
import workloads as traces  # noqa: E402
from fit_costs import lstsq  # noqa: E402

FAMILIES = ('bursty', 'steady_4', 'pressure', 'uniform')
FAMILY_TRACE = dict(bursty='sampled_bursty', steady_4='sampled_steady_4', pressure='pressure_sampled',
                    uniform='forced_uniform')
BURSTS = dict(sampled_bursty=(5., 10.))
KAPPAS = [round(.05 * k, 2) for k in range(21)]
P = dict(itl=.80, throughput=.95, ttft=1.20, ttft_inc=.150, e2e=1.05)


class Cost:
    """Decode from a Phase 9F model (or a width/window function), prefill from the fitted line, chunks from FIT9C."""

    def __init__(self, decode, prefill, residual, chunk_model):
        self.decode, self._prefill, self.residual, self.chunk_model = decode, prefill, residual, chunk_model

    def prefill(self, tokens):
        return self._prefill[0] + self._prefill[1] * tokens

    def item(self, w):
        if w.kind == 'full':
            return self.prefill(w.size)
        return self.chunk_model.chunk(w.size, w.start) + (self.chunk_model.sample_per_row if w.final else 0.)


def model_decode(params):
    return lambda lens: fit.predict(params, data.features(lens))


def legacy_decode(cost, varlen=False):
    """CP1 / FIT9C width-window pricing (padded), or the Phase 9D C0-varlen variant (alpha 0.95)."""
    def f(lens):
        w, m = len(lens), max(lens)
        step = cost.paged_decode(w, m)
        if varlen:
            step += cost.step_per_row_token * (.95 * sum(lens) - w * m)
        return step
    return f


def criteria(x, base):
    r = dict(itl_p99=x['itl_p99'] / base['itl_p99'], throughput=x['throughput'] / base['throughput'],
             ttft_p95=x['ttft_p95'] / base['ttft_p95'], ttft_inc=x['ttft_p95'] - base['ttft_p95'],
             e2e_p95=x['e2e_p95'] / base['e2e_p95'])
    r.update(P1=r['itl_p99'] <= P['itl'], P2=r['throughput'] >= P['throughput'],
             P3=r['ttft_p95'] <= P['ttft'] or r['ttft_inc'] <= P['ttft_inc'], P4=r['e2e_p95'] <= P['e2e'])
    r['all'] = r['P1'] and r['P2'] and r['P3'] and r['P4']
    return r


# ---------------------------------------------------------------------------------------------- calibration

def calibrate(steps, dev):
    by_arm = {a: [s for s in steps if s['arm'] == a] for a in ('A1', 'K1')}
    out = {}
    for name, m in fit.MODELS.items():
        arm_steps, arm_dev = by_arm[m['arm']], [s for s in dev if s['arm'] == m['arm']]
        res = dict(arm=m['arm'])
        p = fit.fit(name, arm_dev)
        res['H1_dev_to_formal'] = dict(params=fit.describe(p), errors=fit.errors(p, arm_steps),
                                       in_sample_dev=fit.errors(p, arm_dev))
        res['H2'] = {}
        for f in FAMILIES:
            train = [s for s in arm_steps if s['family'] != f]
            test = [s for s in arm_steps if s['family'] == f]
            p = fit.fit(name, train)
            res['H2'][f] = dict(params=fit.describe(p), errors=fit.errors(p, test), raw=p)
        train = [s for s in arm_steps if s['kind'] == 'primary' and s['rep'] in ('0', '1')]
        test = [s for s in arm_steps if s['kind'] == 'primary' and s['rep'] in ('2', '3')]
        p = fit.fit(name, train)
        res['H3_reps'] = dict(params=fit.describe(p), errors=fit.errors(p, test))
        p = fit.fit(name, arm_steps)
        res['in_sample'] = dict(params=fit.describe(p), errors=fit.errors(p, arm_steps), raw=p)
        res['H1_raw'] = fit.fit(name, arm_dev)
        res['H2_median_mape'] = median(res['H2'][f]['errors']['mape'] for f in FAMILIES)
        out[name] = res
    selected = {}
    for arm in ('A1', 'K1'):
        cands = sorted((r['H2_median_mape'], fit.MODELS[n]['rank'], n) for n, r in out.items() if r['arm'] == arm)
        best = cands[0][0]
        tied = [c for c in cands if c[0] <= best + 1.]
        selected[arm] = min(tied, key=lambda c: (c[1], c[0]))[2]
    return out, selected


def fit_prefill(obs):
    def line(rows):
        coef = lstsq([[o['k'], o['tokens']] for o in rows], [o['s'] for o in rows])
        err = [abs(coef[0] * o['k'] + coef[1] * o['tokens'] - o['s']) for o in rows]
        return dict(per_prefill_ms=1e3 * coef[0], per_token_ms=1e3 * coef[1], n=len(rows),
                    mae_ms=1e3 * sum(err) / len(err)), coef
    pooled, coef = line(obs)
    return dict(pooled=pooled, A1=line([o for o in obs if o['arm'] == 'A1'])[0],
                K1=line([o for o in obs if o['arm'] == 'K1'])[0]), coef


# ---------------------------------------------------------------------------------------------- workloads

def formal_workload(trace):
    """Specs (frozen arrivals, prompts, caps) and the Phase 9E realized output lengths (identical in both arms)."""
    specs, _ = predict.requests(trace) if trace != 'forced_uniform' else (None, None)
    if trace == 'forced_uniform':
        bench = json.loads((V2 / 'phase9a/benchmark.json').read_text(encoding='utf-8'))
        source = {r['rid']: r for r in bench['forced']}
        specs = [B.Spec(t['rid'], t['arrival'], len(source[t['rid']]['prompt_ids']),
                        t.get('max_tokens', source[t['rid']].get('max_tokens'))) for t in bench['traces'][trace]['requests']]
    kind = 'primary' if trace in traces.PRIMARY else ('pressure' if trace == 'pressure_sampled' else 'uniform')
    run = json.loads((data.FORMAL / f'{trace}.A1.0.json').read_text(encoding='utf-8'))
    assert run['kind'] == kind
    outputs = {k: len(v) for k, v in run['tokens'].items()}
    return specs, outputs


def measured(trace):
    runs = [json.loads(f.read_text(encoding='utf-8')) for f in sorted(data.FORMAL.glob(f'{trace}.*.json'))]
    out = {}
    for arm in ('A1', 'K1'):
        rs = [r for r in runs if r['arm'] == arm and r['kind'] != 'forced']
        rows = []
        for r in rs:
            s = r['summary']
            row = dict(makespan_s=s['makespan_s'], throughput=s['output_tokens_per_s'], ttft_p95=s['ttft']['p95'],
                       ttft_p99=s['ttft']['p99'], itl_p50=s['itl']['p50'], itl_p99=s['itl']['p99'],
                       e2e_p95=s['e2e']['p95'], decode_steps=r['capacity']['decode_steps'],
                       mean_live=r['capacity']['mean_live'])
            for t in BURSTS.get(trace, ()):
                row[f'decoding_at_{t}'] = sum(1 for ts in r['token_times'].values() if ts and ts[0] <= t < ts[-1])
            rows.append(row)
        out[arm] = {k: median(x[k] for x in rows) for k in rows[0]}
        out[arm]['runs'] = len(rows)
    return out


def simulate_c0(specs, outputs, cost, trace):
    records, tr = sim.simulate_c0(specs, cost, outputs)
    m = sim.metrics(records, tr, BURSTS.get(trace, ()))
    for t in BURSTS.get(trace, ()):
        m[f'decoding_at_{t}'] = m['decoding_at'][str(t)]
    return m


def workload_checks(cal, selected, prefill, residual):
    chunk = c9d.fit9c()
    out = {}
    for fam, trace in FAMILY_TRACE.items():
        specs, outputs = formal_workload(trace)
        meas = measured(trace)
        row = dict(measured=meas, predicted={})
        for label in ('H2', 'H1', 'in_sample'):
            pred = {}
            for arm in ('A1', 'K1'):
                for name in [n for n, m in fit.MODELS.items() if m['arm'] == arm]:
                    params = (cal[name]['H2'][fam]['raw'] if label == 'H2' else
                              cal[name]['H1_raw'] if label == 'H1' else cal[name]['in_sample']['raw'])
                    pred[name] = simulate_c0(specs, outputs, Cost(model_decode(params), prefill, residual, chunk),
                                             trace)
            row['predicted'][label] = pred
        legacy = {}
        for lname, base in (('CP1', c9d.cp1()), ('FIT9C', c9d.fit9c())):
            paged = c9d.paged(base)
            pre = (base.prefill_base + base.sample_per_row, base.prefill_per_token)
            legacy[f'{lname} padded'] = simulate_c0(specs, outputs, Cost(legacy_decode(paged), pre, 0., chunk), trace)
            legacy[f'{lname} varlen'] = simulate_c0(specs, outputs,
                                                    Cost(legacy_decode(paged, True), pre, 0., chunk), trace)
        row['legacy'] = legacy
        out[trace] = row
    reliability = {}
    for trace in traces.PRIMARY:
        row = out[trace]
        pa, pk = row['predicted']['H2'][selected['A1']], row['predicted']['H2'][selected['K1']]
        ma, mk = row['measured']['A1'], row['measured']['K1']
        err = dict(A1_makespan=pa['makespan_s'] / ma['makespan_s'] - 1, K1_makespan=pk['makespan_s'] / mk['makespan_s'] - 1,
                   throughput_ratio=(pk['throughput'] / pa['throughput']) - (mk['throughput'] / ma['throughput']),
                   e2e_ratio=(pk['e2e_p95'] / pa['e2e_p95']) - (mk['e2e_p95'] / ma['e2e_p95']))
        err['passes'] = (abs(err['A1_makespan']) <= .10 and abs(err['K1_makespan']) <= .10
                         and abs(err['throughput_ratio']) <= .10 and abs(err['e2e_ratio']) <= .10)
        reliability[trace] = err
    return out, dict(per_trace=reliability, reliable=all(r['passes'] for r in reliability.values()))


# ---------------------------------------------------------------------------------------------- stage 4 / 5

def schedule(name):
    if name == 'C1':
        return lambda specs: C.ChunkedScheduler(C.ChunkedConfig('whole', total_blocks=256, max_active=32), specs)
    if name in ('C2', 'C3'):
        budget = 128 if name == 'C2' else 64
        return lambda specs: C.ChunkedScheduler(C.ChunkedConfig('chunked', budget=budget, total_blocks=256,
                                                                max_active=32), specs)
    return lambda specs: packed.PackedScheduler(packed.PackedConfig('D1'), specs)


def run_sched(name, specs, outputs, cost, trace, mixed=None):
    records, tr = sim.simulate_sched(schedule(name)(specs), specs, cost, outputs, mixed=mixed)
    if tr['violations']:
        raise RuntimeError(f'violations {name} {trace}')
    m = sim.metrics(records, tr, BURSTS.get(trace, ()))
    m['mixed_iterations'] = sum(1 for i in tr['iterations'] if i['items'] and i['width'])
    return m, tr


def stage4(k1_cost, a1_cost):
    names = traces.HISTORICAL + traces.SYNTHETIC_9D + traces.SENSITIVITY
    out = {}
    for trace in names:
        specs, outputs = traces.load(trace)
        base = simulate_c0(specs, outputs, k1_cost, trace)
        row = dict(C0_K1=base, C0_A1=simulate_c0(specs, outputs, a1_cost, trace), arms={}, criteria={})
        row['criteria']['C0_A1'] = criteria(row['C0_A1'], base)
        for name in ('C1', 'C2', 'C3', 'D1'):
            m, _ = run_sched(name, specs, outputs, k1_cost, trace)
            row['arms'][name] = m
            row['criteria'][name] = criteria(m, base)
        out[trace] = row
    return out


def scenario_delta(kind, chunk, h):
    tau_full, tau_chunk = chunk.prefill_per_token, chunk.chunk_per_token

    def attn(w):
        return chunk.chunk_per_window * (w.start + w.size) + chunk.chunk_per_pair * w.size * (w.start + w.size)

    def delta(items, lens):
        c = sum(w.size for w in items)
        a = sum(attn(w) for w in items)
        if kind == 'M-cons':
            return .5 * chunk.chunk_base + tau_full * c + 1.5 * a + 3.5e-3
        if kind == 'M-int':
            return .25 * chunk.chunk_base + tau_chunk * c + a + 1.25e-3
        return max(0., .93 * tau_chunk * c + a - .3 * h) + .3e-3
    return delta


def stage5(k1_cost, k1_floor_h):
    chunk = c9d.fit9c()
    out = dict(kappa={}, scenarios={})
    base = {t: simulate_c0(*traces.load(t), k1_cost, t) for t in traces.PRIMARY}
    for name in ('C2', 'D1'):
        grid = {}
        sums = []
        for k in KAPPAS:
            def mixed(items, lens, k=k):
                sep = sum(k1_cost.item(w) for w in items)
                if k == 1.:
                    sums.append(sep)          # separate prompt-item cost of each mixed iteration (both traces)
                return k * sep
            grid[f'{k:.2f}'] = {t: criteria(run_sched(name, *traces.load(t), k1_cost, t, mixed)[0], base[t])
                                for t in traces.PRIMARY}
        passing = [k for k in KAPPAS if all(grid[f'{j:.2f}'][t]['all'] for j in KAPPAS if j <= k
                                            for t in traces.PRIMARY)]
        kmax = max(passing) if passing else None
        typical = median(sums) if sums else None
        out['kappa'][name] = dict(
            grid=grid, max_kappa_all_below=kmax,
            any_pass=[k for k in KAPPAS if all(grid[f'{k:.2f}'][t]['all'] for t in traces.PRIMARY)],
            median_separate_item_cost_ms=1e3 * typical if typical else None,
            budget_ms_per_mixed_iteration=1e3 * kmax * typical if kmax is not None and typical else None)
    out['item_cost_reference_ms'] = dict(full_prefill_265=1e3 * k1_cost.prefill(265),
                                         chunk_128_at_0=1e3 * (chunk.chunk(128, 0)),
                                         chunk_128_at_128=1e3 * (chunk.chunk(128, 128)))
    for kind in ('M-cons', 'M-int', 'M-opt'):
        delta = scenario_delta(kind, chunk, k1_floor_h)
        row = {}
        for name in ('C2', 'D1'):
            ratios = []

            def mixed(items, lens):
                d = delta(items, lens)
                sep = sum(k1_cost.item(w) for w in items)
                ratios.append(d / sep)
                return d
            row[name] = {t: criteria(run_sched(name, *traces.load(t), k1_cost, t, mixed)[0], base[t])
                         for t in traces.PRIMARY}
            row[name]['effective_kappa_median'] = median(ratios) if ratios else None
            row[name]['all_primary'] = all(row[name][t]['all'] for t in traces.PRIMARY)
        out['scenarios'][kind] = row
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    t0 = time.perf_counter()
    steps, recon = data.formal_steps()
    dev = data.dev_grid()
    prefill_fit, prefill = fit_prefill(data.prefill_observations())
    residual = data.residual_per_iteration()
    cal, selected = calibrate(steps, dev)
    checks, reliability = workload_checks(cal, selected, prefill, residual)
    chunk = c9d.fit9c()
    k1 = Cost(model_decode(cal[selected['K1']]['in_sample']['raw']), prefill, residual, chunk)
    a1 = Cost(model_decode(cal[selected['A1']]['in_sample']['raw']), prefill, residual, chunk)
    floor = cal['K1-floor']['in_sample']['raw']['h']
    s4 = stage4(k1, a1)
    s5 = stage5(k1, floor)
    lengths_9b_vs_9e = {}
    for trace in traces.HISTORICAL:
        _, o9b = traces.load(trace)
        try:
            _, o9e = formal_workload(trace)
            lengths_9b_vs_9e[trace] = o9b == o9e
        except Exception as exc:
            lengths_9b_vs_9e[trace] = f'{type(exc).__name__}'
    strip = lambda r: {k: v for k, v in r.items() if k not in ('H1_raw',)}
    out = dict(note='Phase 9F CPU predictions and descriptive statistics; never GPU measurements or qualifications',
               reconstruction=dict(per_run=recon, kept=sum(r['kept'] for r in recon.values()),
                                   decode_steps=sum(r['decode_steps'] for r in recon.values())),
               prefill=prefill_fit, residual_s=residual,
               calibration={n: {k: (v if k != 'H2' else {f: {x: y for x, y in g.items() if x != 'raw'}
                                                          for f, g in v.items()})
                                for k, v in strip(r).items() if k != 'in_sample'} | dict(
                   in_sample=dict(params=r['in_sample']['params'], errors=r['in_sample']['errors']))
                   for n, r in cal.items()},
               selected=selected, workload_checks=checks, reliability=reliability, stage4=s4, stage5=s5,
               k1_floor_ms=1e3 * floor if floor else None, lengths_9b_equal_9e=lengths_9b_vs_9e,
               seconds=time.perf_counter() - t0)
    args.out.write_text(json.dumps(out, indent=1, default=str) + '\n', encoding='utf-8', newline='\n')
    print(f'done in {out["seconds"]:.0f} s; selected {selected}; reliable {reliability["reliable"]}')


if __name__ == '__main__':
    main()
