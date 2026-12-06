"""Phase 9D CPU tests: controls reproduce, C2 equivalence, scheduler-variant invariants, cost-model properties.

Run: python test_phase9d.py
"""

from math import ceil
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(V2 / 'phase9c'), str(HERE)]
import blocks as B  # noqa: E402
import chunked as C  # noqa: E402
import chunked_sim  # noqa: E402
import costs  # noqa: E402
import packed  # noqa: E402
import sim  # noqa: E402
import traces  # noqa: E402

ALL = traces.HISTORICAL + traces.SYNTHETIC
EXECUTIONS = ('separate', 'M-int', 'M-cons', 'M-pad')


def random_trace(seed, cancel=True):
    r = random.Random(seed)
    n = r.randint(5, 30)
    specs, outputs = [], {}
    t = 0.
    for k in range(n):
        t += r.choice([0., 0., r.expovariate(4.)])
        prompt = r.choice([r.randint(1, 40), r.randint(100, 300), r.randint(1, 400)])
        cap = r.randint(1, 200)
        c = t + r.uniform(0., 3.) if cancel and r.random() < .15 else None
        specs.append(B.Spec(f'r{k:02d}', round(t, 4), prompt, cap, c))
        outputs[f'r{k:02d}'] = r.randint(1, cap)
    return specs, outputs


def run(specs, outputs, mode, scenario='separate', cost=None, total_blocks=256):
    cost = cost or costs.cp1()
    cfg = packed.PackedConfig(mode, total_blocks=total_blocks)
    return sim.simulate(specs, cfg, costs.Execution(cost, costs.SCENARIOS[scenario]), outputs)


class Controls(unittest.TestCase):
    def test_phase9c_predictions_reproduce(self):
        import predict
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'p.json'
            argv = sys.argv
            sys.argv = ['predict.py', '--calibration', str(costs.CP1_SOURCE), '--out', str(out)]
            try:
                import contextlib
                import io
                with contextlib.redirect_stdout(io.StringIO()):
                    predict.main()
            finally:
                sys.argv = argv
            self.assertEqual(json.loads(out.read_text(encoding='utf-8')),
                             json.loads((V2 / 'phase9c/predictions.json').read_text(encoding='utf-8')))

    def test_c2_mode_equals_phase9c_scheduler(self):
        for cost in (costs.cp1(), costs.fit9c()):
            for name in ALL:
                specs, outputs = traces.load(name)
                r1, t1 = chunked_sim.simulate(specs, C.ChunkedConfig('chunked', budget=128), cost, outputs)
                r2, t2 = run(specs, outputs, 'C2', cost=cost)
                self.assertEqual(t1['events'], t2['events'], name)
                for rid in r1:
                    self.assertEqual(r1[rid].token_times, r2[rid].token_times, (name, rid))
                    self.assertEqual(r1[rid].admitted, r2[rid].admitted, (name, rid))

    def test_traces_frozen(self):
        self.assertEqual((HERE / 'traces.json').read_text(encoding='utf-8'),
                         json.dumps(traces.generate(), indent=1) + '\n')


class Variants(unittest.TestCase):
    def check_run(self, specs, outputs, records, trace, total_blocks=256):
        self.assertEqual(trace['violations'], [])
        spec = {s.rid: s for s in specs}
        for rid, rec in records.items():
            self.assertIn(rec.status, ('finished', 'cancelled', 'rejected'), rid)
            if rec.status == 'finished':
                self.assertEqual(len(rec.token_times), outputs[rid], rid)
                self.assertEqual(trace['chunks'][rid] >= 1, True)
            if rec.status == 'rejected':
                self.assertGreater(B.blocks_for(spec[rid].prompt + spec[rid].max_tokens - 1), total_blocks)
            self.assertEqual(rec.token_times, sorted(rec.token_times))
        # Prompt cursor: the work items of every request cover [0, P) contiguously, once.
        cover = {}
        for it in trace['iterations']:
            for rid, kind, start, size, final in it['work']:
                self.assertEqual(start, cover.get(rid, 0), rid)
                cover[rid] = start + size
                self.assertEqual(final, cover[rid] == spec[rid].prompt)
        for rid, rec in records.items():
            if rec.token_times:
                self.assertEqual(cover[rid], spec[rid].prompt, rid)
        # Admission (first prompt work) is FIFO in every variant.
        admitted = sorted((r for r in records.values() if r.admitted is not None),
                          key=lambda r: (r.admitted, spec[r.rid].arrival, r.rid))
        self.assertEqual([r.rid for r in admitted],
                         [r.rid for r in sorted(admitted, key=lambda r: (spec[r.rid].arrival, r.rid))])
        last = trace['iterations'][-1] if trace['iterations'] else None
        if last:
            self.assertEqual(last['reserved_blocks'], 0)
            self.assertEqual(last['free_blocks'], total_blocks)

    def test_random_traces_all_variants_and_executions(self):
        for seed in range(30):
            for total in (256, 64):
                specs, outputs = random_trace(seed)
                for mode in packed.MODES:
                    for scenario in EXECUTIONS:
                        records, trace = run(specs, outputs, mode, scenario, total_blocks=total)
                        with self.subTest(seed=seed, total=total, mode=mode, scenario=scenario):
                            self.check_run(specs, outputs, records, trace, total)

    def test_budget_and_d3_idle_rule(self):
        for name in ALL:
            specs, outputs = traces.load(name)
            for mode in ('D1', 'D2', 'D3'):
                _, trace = run(specs, outputs, mode)
                for it in trace['iterations']:
                    allowance = 128 - it['decode_width'] if it['decode_width'] else 128
                    planned = sum(w[3] for w in it['work'])
                    if planned > allowance:
                        self.assertEqual((mode, it['decode_width']), ('D3', 0), name)
                    if mode != 'D3' or it['decode_width']:
                        self.assertLessEqual(planned, allowance)
                    # A long head starts chunking only as the first item of an iteration, and nothing follows it.
                    for k, w in enumerate(it['work']):
                        if w[1] == 'chunk' and w[2] == 0:
                            self.assertEqual((k, len(it['work'])), (0, 1), (name, mode))

    def test_d1_strict_fifo_first_tokens(self):
        for name in ALL:
            specs, outputs = traces.load(name)
            for mode in ('D1', 'D3'):
                records, _ = run(specs, outputs, mode)
                firsts = sorted((r for r in records.values() if r.token_times),
                                key=lambda r: (r.token_times[0], r.arrival, r.rid))
                order = sorted(firsts, key=lambda r: (r.arrival, r.rid))
                self.assertEqual([r.rid for r in firsts], [r.rid for r in order], (name, mode))

    def test_d2_bypass_bounds_and_progress(self):
        for name in ALL:
            specs, outputs = traces.load(name)
            spec = {s.rid: s for s in specs}
            _, trace = run(specs, outputs, 'D2')
            self.assertTrue(all(v <= packed.BYPASS_LIMIT for v in trace['bypassed'].values()))
            for it in trace['iterations']:
                allowance = 128 - it['decode_width'] if it['decode_width'] else 128
                chunks = [w for w in it['work'] if w[1] == 'chunk' and w[2] > 0]
                for rid, kind, start, size, final in chunks:
                    need = min(spec[rid].prompt - start, ceil(allowance * packed.BYPASS_FLOOR))
                    self.assertGreaterEqual(size, need, (name, rid))
                    k = [w[0] for w in it['work']].index(rid)
                    # Only whole-prompt bypassers run before the partial chunk; an unfinished chunk ends the plan.
                    self.assertTrue(all(w[1] == 'full' for w in it['work'][:k]))
                    if not final:
                        self.assertEqual(k, len(it['work']) - 1)

    def test_cancellation_during_partial_prefill(self):
        specs = [B.Spec('d', 0., 10, 50), B.Spec('long', 0.001, 300, 32, .06), B.Spec('s1', .002, 20, 8),
                 B.Spec('s2', .003, 30, 8)]
        outputs = dict(d=50, long=32, s1=8, s2=8)
        for mode in packed.MODES:
            for scenario in EXECUTIONS:
                records, trace = run(specs, outputs, mode, scenario)
                self.assertEqual(records['long'].status, 'cancelled', (mode, scenario))
                self.assertEqual(records['long'].token_times, [], (mode, scenario))
                self.assertGreater(trace['chunks']['long'], 0, (mode, scenario))
                for rid in ('d', 's1', 's2'):
                    self.assertEqual(records[rid].status, 'finished')
                self.assertEqual(trace['violations'], [])
                self.assertEqual(trace['iterations'][-1]['free_blocks'], 256)

    def test_determinism(self):
        specs, outputs = traces.load('hol_long_first')
        for mode in packed.MODES:
            a = run(specs, outputs, mode, 'M-int')
            b = run(specs, outputs, mode, 'M-int')
            self.assertEqual({k: v.token_times for k, v in a[0].items()}, {k: v.token_times for k, v in b[0].items()})

    def test_d1_packs_and_d2_bypasses_on_hol_trace(self):
        specs, outputs = traces.load('hol_long_first')
        _, t1 = run(specs, outputs, 'D1')
        _, t2 = run(specs, outputs, 'D2')
        self.assertGreater(t2['stats']['bypasses'], 0)
        self.assertGreater(t1['stats']['behind_partial'], 0)


class CostModel(unittest.TestCase):
    def test_decode_only_iterations(self):
        cost = costs.cp1()
        rows = [40, 300, 120]
        sep = costs.Execution(cost, costs.SCENARIOS['separate'])
        for name in ('M-cons', 'M-pad'):
            self.assertAlmostEqual(costs.Execution(cost, costs.SCENARIOS[name]).decode(rows), sep.decode(rows))
        varlen = costs.Execution(cost, costs.SCENARIOS['M-int']).decode(rows)
        self.assertLess(varlen, sep.decode(rows))

    def test_kappa_limits(self):
        cost = costs.cp1()
        rows = [40, 300, 120]
        items = [C.Work('a', 'chunk', 0, 125, False)]
        sep = costs.Execution(cost, costs.SCENARIOS['separate'])
        one = costs.Execution(cost, costs.kappa(1.)).mixed(rows, items)
        zero = costs.Execution(cost, costs.kappa(0.)).mixed(rows, items)
        self.assertAlmostEqual(one, sep.decode(rows) + sep.item(items[0]))
        self.assertAlmostEqual(zero, sep.decode(rows))

    def test_scenario_ordering(self):
        """For a typical iteration, the ceiling is cheapest and the conservative scenario dearest; every mixed
        forward costs more than its scenario's decode step alone."""
        for cost in (costs.cp1(), costs.fit9c()):
            rows = list(range(60, 460, 50))
            items = [C.Work('a', 'chunk', 128, 120, False)]
            m = {n: costs.Execution(cost, costs.SCENARIOS[n]).mixed(rows, items)
                 for n in ('M-cons', 'M-int', 'M-opt')}
            self.assertLess(m['M-opt'], m['M-int'])
            self.assertLess(m['M-int'], m['M-cons'])
            for n in m:   # never cheaper than the same scenario's decode step alone
                self.assertGreater(m[n], costs.Execution(cost, costs.SCENARIOS[n]).decode(rows))

    def test_jitter_deterministic(self):
        a = costs.Jitter(costs.cp1(), .1, 3)
        b = costs.Jitter(costs.cp1(), .1, 3)
        self.assertEqual([a.prefill(100) for _ in range(5)], [b.prefill(100) for _ in range(5)])


if __name__ == '__main__':
    unittest.main()
