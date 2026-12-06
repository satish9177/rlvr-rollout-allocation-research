"""Phase 9F CPU tests (pure Python): simulator equivalence, fitting, reconstruction checks, frozen traces.

Run: python test_phase9f.py
"""

import json
from pathlib import Path
import random
import sys
import unittest

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(V2 / 'phase9c'), str(V2 / 'phase9d'), str(HERE)]
import blocks as B  # noqa: E402
import chunked as C  # noqa: E402
import chunked_sim  # noqa: E402
import costs as c9d  # noqa: E402
import data  # noqa: E402
import evaluate9f as ev  # noqa: E402
import fit  # noqa: E402
import paged_sim  # noqa: E402
import sim9f as sim  # noqa: E402
import workloads as traces  # noqa: E402


def legacy_cost(base):
    return ev.Cost(ev.legacy_decode(c9d.paged(base)), (base.prefill_base + base.sample_per_row, base.prefill_per_token),
                   0., base)


class Equivalence(unittest.TestCase):
    """Same schedule and token counts; times equal up to floating-point summation order (the prefill line adds
    the sampling constant in a different order than the historical CostModel)."""

    def same(self, a, b, msg):
        self.assertEqual(len(a), len(b), msg)
        for x, y in zip(a, b):
            self.assertLessEqual(abs(x - y), 1e-12, msg)

    def test_c0_loop_reproduces_paged_sim(self):
        base = c9d.cp1()
        for name in traces.HISTORICAL:
            specs, outputs = traces.load(name)
            ref, _ = paged_sim.simulate(specs, B.PagedConfig('reservation', total_blocks=256, max_active=32),
                                        c9d.paged(base), outputs)
            got, _ = sim.simulate_c0(specs, legacy_cost(base), outputs)
            for rid in ref:
                self.same(ref[rid].token_times, got[rid].token_times, (name, rid))

    def test_sched_loop_reproduces_chunked_sim(self):
        base = c9d.cp1()
        for name in traces.HISTORICAL:
            specs, outputs = traces.load(name)
            for mode, budget in (('whole', None), ('chunked', 128), ('chunked', 64)):
                cfg = C.ChunkedConfig(mode, budget=budget, total_blocks=256, max_active=32)
                ref, _ = chunked_sim.simulate(specs, cfg, base, outputs)
                got, _ = sim.simulate_sched(C.ChunkedScheduler(cfg, specs), specs, legacy_cost(base), outputs)
                for rid in ref:
                    self.same(ref[rid].token_times, got[rid].token_times, (name, mode, budget, rid))


class Fitting(unittest.TestCase):
    def synth(self, floor=None, n=400, seed=1):
        r = random.Random(seed)
        out = []
        for _ in range(n):
            lens = [r.randint(1, 450) for _ in range(r.randint(1, 32))]
            f = data.features(lens)
            d = .02 + .0005 * f['w'] + 4e-6 * f['S']
            if floor is not None:
                d = max(floor, d)
            out.append(dict(f, d=d))
        return out

    def test_ols_recovers_exact_linear_costs(self):
        p = fit.fit('K1-sum', self.synth())
        for got, want in zip(p['coef'], (.02, .0005, 4e-6)):
            self.assertAlmostEqual(got, want, places=9)

    def test_floor_model_recovers_floor(self):
        p = fit.fit('K1-floor', self.synth(floor=.03))
        self.assertAlmostEqual(p['h'], .03, places=4)
        e = fit.errors(p, self.synth(floor=.03, seed=2))
        self.assertLess(e['mae_ms'], .05)

    def test_errors_and_prediction(self):
        p = dict(model='K1-sum', x='S', h=None, coef=[.01, 0., 1e-6], n=1)
        self.assertAlmostEqual(fit.predict(p, data.features([100, 50])), .01 + 150e-6)
        self.assertAlmostEqual(fit.errors(p, [dict(data.features([100]), d=.01 + 100e-6)])['mae_ms'], 0.)


class Reconstruction(unittest.TestCase):
    def test_rejects_inconsistent_steps(self):
        plen = dict(a=10, b=20)
        run = dict(trace='sampled_bursty', arm='K1', rep=0, kind='primary', summary=dict(output_tokens=5),
                   token_times=dict(a=[.1, .2, .3], b=[.1, .4]),
                   iterations=[dict(start=.15, prefill_s=0., plan_s=0., width=2, window=21, kv_tokens=30,
                                    allocated_blocks=3, decode_s=.02),
                               dict(start=.25, prefill_s=0., plan_s=0., width=2, window=21, kv_tokens=30,
                                    allocated_blocks=3, decode_s=.02)])
        steps, report = data.reconstruct(run, plen)
        # step 1: a has 1 token (T = 11), b has 1 token (T = 21): sum 32 - 2 = 30, blocks 1 + 2 = 3 -> kept
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]['lens'], [21, 11])
        self.assertEqual(report['rejected']['window'] + report['rejected']['kv_tokens'] + report['rejected']['width']
                         + report['rejected']['blocks'], 1)
        self.assertTrue(report['tokens_match'])

    def test_dev_grid_rebuild(self):
        rows = data.dev_grid()
        self.assertEqual(len(rows), 40)
        self.assertEqual({r['arm'] for r in rows}, {'A1', 'K1'})


class TracesAndCriteria(unittest.TestCase):
    def test_traces_frozen(self):
        self.assertEqual((HERE / 'traces.json').read_text(encoding='utf-8'),
                         json.dumps(traces.generate(), indent=1) + '\n')

    def test_criteria(self):
        base = dict(itl_p99=.1, throughput=100., ttft_p95=.5, e2e_p95=10.)
        ok = ev.criteria(dict(itl_p99=.07, throughput=99., ttft_p95=.6, e2e_p95=10.4), base)
        self.assertTrue(ok['all'])
        bad = ev.criteria(dict(itl_p99=.07, throughput=99., ttft_p95=.7, e2e_p95=10.4), base)
        self.assertFalse(bad['P3'])


if __name__ == '__main__':
    unittest.main()
