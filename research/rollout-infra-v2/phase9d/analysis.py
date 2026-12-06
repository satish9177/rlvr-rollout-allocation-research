"""Phase 9D post-hoc analysis (CPU; written after results.json was produced, disclosed as post-hoc in the report).
None of it changes a frozen arm, threshold or trace; it adds controls and summaries needed to answer PLAN.md G.

1. C0-varlen control: the unchanged Phase 9B scheduler (blocks.PagedScheduler) in a line-for-line copy of
   phase9b/paged_sim.simulate whose decode step is priced with varlen attention (sum of row windows, alpha_d
   0.95, as V-sep and M-opt). With padded pricing the copy reproduces paged_sim exactly (checked here). Arms with
   varlen decode attention (V-sep, M-int, M-opt) are then also compared against a baseline that has the same
   attention kernel, so mixing is not credited with the kernel's decode gain.
2. Effective kappa of each mixed scenario: (mixed forward - the decode step it replaces) / sum of the separate
   prompt-item costs, over every mixed iteration of the primary runs (median, p10, p90).
3. Stalls from packing separate forwards, head-of-line measures, bypass effects, per trace.
4. Sensitivity robustness (verdict counts) against the PADDED C0 only: results['sensitivity'] was produced by
   evaluate.py against padded C0. The C0-varlen control (1.) is evaluated under CP1 and FIT9C only, so these
   counts say nothing about robustness against the varlen baseline (clarified in Phase 9E, Stage 1).

Usage: python analysis.py --results results.json --out analysis.json
"""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(V2 / 'phase9c'), str(HERE)]
import blocks as B  # noqa: E402
import costs  # noqa: E402
import evaluate  # noqa: E402
import packed  # noqa: E402
import paged_sim  # noqa: E402
import sim  # noqa: E402
import simulator as sim9a  # noqa: E402
import traces  # noqa: E402

ALPHA_VARLEN = .95
VARLEN_ARMS = ('C2+V-sep', 'D1+V-sep', 'C2+M-int', 'D1+M-int', 'D2+M-int', 'C2+M-opt', 'D1+M-opt', 'D2+M-opt')


def c0_simulate(specs, cost, outputs, varlen):
    """phase9b/paged_sim.simulate (reservation), with optional varlen decode pricing."""
    sched = B.PagedScheduler(B.PagedConfig('reservation', total_blocks=256, max_active=32), specs)
    records = {s.rid: sim9a.Record(s.rid, s.arrival, s.prompt, outputs[s.rid]) for s in specs}
    now, iterations = 0., []
    while sched.busy():
        for rid in sched.arrive(now):
            records[rid].status = 'rejected'
        for rid in sched.cancel(now):
            records[rid].status, records[rid].finished = 'cancelled', now
        if not sched.queue and not sched.running:
            nxt = sched.next_arrival()
            if nxt is None:
                break
            now = max(now, nxt)
            continue
        entry = dict(start=now, admitted=[], prefill_tokens=0, recompute_tokens=0)
        prefill_s = 0.
        while True:
            got = sched.admit_next()
            if got is None:
                break
            rid, tokens = got
            rec = records[rid]
            if rec.admitted is None:
                rec.admitted, rec.status = now + prefill_s, 'running'
            else:
                entry['recompute_tokens'] += tokens
            prefill_s += cost.prefill(tokens)
            rec.token_times.append(now + prefill_s)
            entry['admitted'].append(rid)
            entry['prefill_tokens'] += tokens
            done = len(rec.token_times) == rec.output
            sched.emitted(rid, done, decoded=False)
            if done:
                rec.status, rec.finished = 'finished', now + prefill_s
        now += prefill_s
        entry['prefill_s'] = prefill_s
        if not sched.running:
            iterations.append(dict(entry, width=0))
            continue
        rows, preempted = sched.prepare_decode()
        if not rows:
            iterations.append(dict(entry, width=0))
            continue
        window = max(p for _, p in rows) + 1
        step = cost.paged_decode(len(rows), window)
        if varlen:
            step += cost.step_per_row_token * (ALPHA_VARLEN * sum(p + 1 for _, p in rows) - len(rows) * window)
        now += step
        entry.update(sched.snapshot(), width=len(rows), window=window, step_s=step)
        for rid, _ in rows:
            rec = records[rid]
            rec.token_times.append(now)
            done = len(rec.token_times) == rec.output
            sched.emitted(rid, done, decoded=True)
            if done:
                rec.status, rec.finished = 'finished', now
        iterations.append(entry)
    return records, dict(makespan=now, iterations=iterations, violations=sched.violations)


def c0_varlen(results, models):
    out = {}
    for model, make in models.items():
        out[model] = {}
        for name in evaluate.TRACES:
            specs, outputs = traces.load(name)
            cost = make()
            r_pad, t_pad = c0_simulate(specs, costs.paged(cost), outputs, varlen=False)
            ref, _ = paged_sim.simulate(specs, B.PagedConfig('reservation', total_blocks=256, max_active=32),
                                        costs.paged(cost), outputs)
            same = all(ref[k].token_times == r_pad[k].token_times for k in ref)
            r, t = c0_simulate(specs, costs.paged(cost), outputs, varlen=True)
            base = evaluate.metrics(r, t, cost, {})
            crit = {arm: evaluate.criteria(results['runs'][model][name][arm], base) for arm in VARLEN_ARMS}
            c0 = results['runs'][model][name]['C0']
            out[model][name] = dict(copy_reproduces_paged_sim=same, c0_varlen=base,
                                    c0_varlen_vs_c0=evaluate.criteria(base, c0), criteria=crit)
    return out


def effective_kappa(models):
    out = {}
    for model, make in models.items():
        out[model] = {}
        for scen in ('M-cons', 'M-int', 'M-opt', 'M-pad'):
            out[model][scen] = {}
            for name in traces.PRIMARY:
                specs, outputs = traces.load(name)
                cost = make()
                ex = costs.Execution(cost, costs.SCENARIOS[scen])
                sep = costs.Execution(cost, costs.SCENARIOS['separate'])
                ks = _kappas(specs, outputs, cost, ex, sep)
                out[model][scen][name] = dict(n=len(ks), median=median(k for k, _ in ks),
                                              p10=sorted(k for k, _ in ks)[len(ks) // 10],
                                              p90=sorted(k for k, _ in ks)[9 * len(ks) // 10],
                                              incremental_ms_median=1e3 * median(i for _, i in ks))
    return out


def _kappas(specs, outputs, cost, ex, sep):
    """Per mixed iteration: kappa_eff and the incremental seconds over the padded decode step."""
    found = []

    class Probe(costs.Execution):
        def mixed(self, rows, items):
            seconds = super().mixed(rows, items)
            if rows and items:
                dec = sep.decode(rows)
                found.append(((seconds - dec) / sum(sep.item(w) for w in items), seconds - dec))
            return seconds

    sim.simulate(specs, packed.PackedConfig('D1'), Probe(cost, ex.s), outputs)
    return found


def packing_and_bypass(results):
    out = {}
    for model in ('CP1', 'FIT9C'):
        out[model] = {}
        for name in evaluate.TRACES:
            runs = results['runs'][model][name]
            row = {}
            for arm in ('C2', 'D1', 'D2', 'D3', 'D1+M-int', 'D2+M-int'):
                m = runs[arm]
                row[arm] = {k: m.get(k) for k in ('itl_p99', 'itl_max', 'ttft_p95', 'ttft_p99', 'ttft_max',
                                                  'queue_mean', 'queue_p99', 'queue_max', 'span_mean',
                                                  'throughput', 'multi_item_iterations', 'extra_items',
                                                  'max_items', 'hol_blocked', 'behind_partial', 'bypasses',
                                                  'max_bypassed', 'first_token_inversions',
                                                  'iterations_with_prompt', 'mean_decoding', 'max_decoding',
                                                  'peak_reserved_blocks', 'decode_forwards', 'prompt_forwards',
                                                  'mixed_forwards', 'fixed_s', 'attention_s', 'padded_waste_s',
                                                  'over_budget_items')}
            out[model][name] = row
    return out


def robustness(results):
    """Verdict counts over the 11 FIT9C sensitivity variants, each against the padded C0 of that variant."""
    s = results['sensitivity']['criteria']
    out = {}
    for arm in evaluate.SENS_ARMS:
        out[arm] = {name: sum(s[v][name][arm]['all'] for v in s) for name in evaluate.TRACES}
        out[arm]['both_primary'] = sum(all(s[v][n][arm]['all'] for n in traces.PRIMARY) for v in s)
        out[arm]['variants'] = len(s)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding='utf-8'))
    base, _, _ = evaluate.model_factories()
    out = dict(note='post-hoc analysis of results.json (predictions)', c0_varlen=c0_varlen(results, base),
               effective_kappa=effective_kappa(base), packing_and_bypass=packing_and_bypass(results),
               robustness=robustness(results))
    args.out.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
