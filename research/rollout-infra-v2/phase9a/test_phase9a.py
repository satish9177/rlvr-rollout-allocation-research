"""Phase 9A CPU tests: the scheduler simulator (invariants, a hand-computed schedule, budgets, cancellation,
deterministic replay) and the slot engine on a tiny Qwen3 (against the qualified Phase 7 decoder, stale-slot
poisoning, orderings, per-request random streams, cancellation, policy agreement with the simulator)."""

from dataclasses import asdict
from pathlib import Path
import random
import sys
import unittest

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase7a'), str(HERE)]

import torch  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

import batched  # noqa: E402
import engine  # noqa: E402
import simulator as sim  # noqa: E402

UNIT = sim.CostModel(prefill_base=1, prefill_per_token=0, step_base=1, step_per_row=0, step_per_row_token=0,
                     sample_per_row=0, copy_per_row=0)


def random_trace(seed, n=40, cancel=True):
    rng = random.Random(seed)
    t, out = 0., []
    for i in range(n):
        t += rng.choice((0., 0., .5, 2.))
        prompt, output = rng.choice((8, 40, 200)), rng.choice((1, 4, 16, 120))
        c = t + rng.uniform(0, 30) if cancel and rng.random() < .15 else None
        out.append(sim.Request(f'r{i:03}', t, prompt, output, c))
    out.append(sim.Request('huge', 1., 400, 200))  # beyond the slot length: rejected
    return out


class Simulator(unittest.TestCase):
    def test_invariants_all_policies(self):
        cost = sim.CostModel()
        for seed in range(6):
            trace = random_trace(seed)
            for policy in sim.POLICIES:
                for budget in (None, 256):
                    cfg = sim.Config(policy, max_active=4, slot_tokens=512, prefill_token_budget=budget,
                                     memory_tokens=1200)
                    records, log = sim.simulate(trace, cfg, cost)
                    checks = sim.check(trace, records, log, cfg)
                    self.assertTrue(all(checks.values()), (seed, policy, budget, checks))
                    self.assertEqual(records['huge'].status, 'rejected')

    def test_hand_computed_schedule(self):
        reqs = [sim.Request('A', 0, 4, 3), sim.Request('B', 0, 4, 2), sim.Request('C', 0, 4, 2)]
        expected = dict(serial=(7, [1, 1, 1, 1]), static=(6, [2, 2, 1]), static_compact=(6, [2, 1, 1]),
                        continuous=(5, [2, 2]))
        for policy, (makespan, widths) in expected.items():
            records, log = sim.simulate(reqs, sim.Config(policy, max_active=2), UNIT)
            self.assertEqual(log['makespan'], makespan, policy)
            self.assertEqual([i['width'] for i in log['iterations'] if i['width']], widths, policy)
            self.assertTrue(all(r.status == 'finished' for r in records.values()))
        records, _ = sim.simulate(reqs, sim.Config('continuous', max_active=2), UNIT)
        self.assertEqual(records['C'].token_times, [4, 5])
        self.assertEqual(records['C'].admitted - records['C'].arrival, 3)

    def test_deterministic_replay(self):
        trace = random_trace(11)
        for policy in sim.POLICIES:
            cfg = sim.Config(policy, max_active=4)
            a, la = sim.simulate(trace, cfg, sim.CostModel())
            b, lb = sim.simulate(trace, cfg, sim.CostModel())
            self.assertEqual({k: asdict(v) for k, v in a.items()}, {k: asdict(v) for k, v in b.items()})
            self.assertEqual(la, lb)

    def test_token_accounting_and_metrics(self):
        trace = random_trace(3, cancel=False)
        records, log = sim.simulate(trace, sim.Config('continuous', max_active=4), sim.CostModel())
        summary = sim.summarize(records, log['makespan'])
        self.assertEqual(summary['output_tokens'], sum(r.output for r in trace if r.rid != 'huge'))
        self.assertEqual(summary['finished'], len(trace) - 1)
        self.assertLessEqual(summary['ttft']['p50'], summary['e2e']['p50'])

    def test_cancellation_queued_and_running(self):
        reqs = [sim.Request('A', 0, 4, 10, cancel=3.5), sim.Request('B', 0, 4, 2, cancel=.5)]
        records, _ = sim.simulate(reqs, sim.Config('serial'), UNIT)
        self.assertEqual(records['A'].status, 'cancelled')
        self.assertEqual(len(records['A'].token_times), 4)     # prefill at 1, decodes at 2, 3, 4; cancelled at 4
        self.assertEqual(records['B'].status, 'cancelled')       # cancelled while queued behind A
        self.assertEqual(records['B'].token_times, [])

    def test_prefill_budget_and_fifo_no_skipping(self):
        reqs = [sim.Request('A', 0, 300, 2), sim.Request('B', 0, 300, 2), sim.Request('C', 0, 10, 2)]
        _, log = sim.simulate(reqs, sim.Config('continuous', max_active=4, prefill_token_budget=400), UNIT)
        self.assertEqual(log['iterations'][0]['admitted'], ['A'])          # B exceeds the budget; C may not skip
        self.assertEqual(log['iterations'][1]['admitted'], ['B', 'C'])

    def test_memory_budget_limits_concurrency(self):
        reqs = [sim.Request(f'r{i}', 0, 100, 100) for i in range(4)]
        _, log = sim.simulate(reqs, sim.Config('continuous', max_active=4, memory_tokens=400), UNIT)
        self.assertEqual(max(i['width'] for i in log['iterations']), 2)


# -------------------------------------------------------------------------------------------------- engine

VOCAB, EOS, PAD = 32, {3, 4}, 4
PROMPTS = ([5, 9, 11, 2], [6, 7, 8, 9, 10, 12, 13], [14, 2, 2], [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
           [7, 7], [9, 8, 7, 6, 5])
SEEDS = (8906495762086087703, 3400519638024627331, 5849480418908364049, 8914580267815719033,
         1234567890123456789, 987654321987654321)


def tiny():
    torch.manual_seed(7)
    config = Qwen3Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
                         tie_word_embeddings=True, attn_implementation='sdpa', eos_token_id=sorted(EOS),
                         pad_token_id=PAD)
    model = Qwen3ForCausalLM(config).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(4.)  # Sharper distributions so both EOS stops and cap stops occur.
    return model


MODEL = tiny()
CAPS = (12, 5, 9, 14, 3, 7)


def jobs(arrivals=(0, 0, 1, 2, 4, 6), seeds=SEEDS, **kw):
    return [engine.Job(f'q{i}', PROMPTS[i], CAPS[i], seed=seeds[i], arrival=arrivals[i], **kw)
            for i in range(len(PROMPTS))]


class Logits:
    def __init__(self):
        self.rows = {}

    def __call__(self, rid, step, logits):
        self.rows.setdefault(rid, []).append(logits.detach().clone())


def serial(prompt, cap, seed):
    recorder = batched_recorder()
    rows, _ = batched.decode(MODEL, [prompt], cap, EOS, PAD, seeds=[seed], observe=recorder)
    return rows[0], recorder.logits[0]


def batched_recorder():
    class R:
        def __init__(self):
            self.logits = [[]]

        def __call__(self, step, active, logits):
            self.logits[0].append(logits[0].clone())
    return R()


class Engine(unittest.TestCase):
    def run_engine(self, policy='continuous', slots=3, length=32, job_list=None, fill=0., **kw):
        eng = engine.SlotEngine(MODEL, slots, length, EOS, PAD)
        eng.fill(fill)
        observe = Logits()
        results, log = eng.run(job_list or jobs(), sim.Config(policy, max_active=slots if policy != 'serial' else 1,
                                                              slot_tokens=length),
                               clock='iteration', observe=observe, **kw)
        return results, log, observe

    def test_continuous_matches_serial_requests(self):
        results, log, observe = self.run_engine()
        self.assertGreater(log['moves'], 0)                                  # slots were vacated and refilled
        self.assertTrue(any(len(r.rows) > 1 for r in results.values()))      # someone moved rows
        for i, rid in enumerate(sorted(results)):
            row, logits = serial(PROMPTS[i], CAPS[i], SEEDS[i])
            r = results[rid]
            self.assertEqual(r.status, 'finished')
            self.assertEqual(r.generated_ids, row.generated_ids, rid)
            self.assertTrue(torch.equal(observe.rows[rid][0], logits[0]), rid)  # B = 1 prefill: bitwise
            got = torch.stack(observe.rows[rid]).log_softmax(-1)
            ref = torch.stack(logits).log_softmax(-1)
            self.assertLess((got - ref).abs().max().item(), 1e-5, rid)
            self.assertEqual(r.truncated, row.truncated)
            self.assertLess(max(abs(a - b) for a, b in zip(r.behavior_logp, r.phase1_logp)), 1e-5)

    def test_poisoned_slots_and_replay_are_bitwise(self):
        clean, _, a = self.run_engine()
        poisoned, _, b = self.run_engine(fill=1e3)
        again, _, c = self.run_engine()
        for rid in clean:
            self.assertEqual(clean[rid].generated_ids, poisoned[rid].generated_ids)
            self.assertEqual(clean[rid].behavior_logp, poisoned[rid].behavior_logp)
            self.assertEqual(clean[rid].behavior_logp, again[rid].behavior_logp)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.rows[rid], b.rows[rid])))

    def test_orderings_and_rng_independence(self):
        base, _, _ = self.run_engine()
        shuffled, _, _ = self.run_engine(job_list=jobs(arrivals=(6, 4, 2, 1, 0, 0)))
        other_seeds = list(SEEDS)
        other_seeds[1], other_seeds[2] = 1, 2
        reseeded, _, _ = self.run_engine(job_list=jobs(seeds=other_seeds))
        for rid in base:
            self.assertEqual(base[rid].generated_ids, shuffled[rid].generated_ids, rid)
            for a, b in zip(base[rid].behavior_logp, shuffled[rid].behavior_logp):
                self.assertLess(abs(a - b), 1e-5)
            if rid not in ('q1', 'q2'):
                self.assertEqual(base[rid].generated_ids, reseeded[rid].generated_ids, rid)

    def test_policies_agree_per_request(self):
        outputs = {p: self.run_engine(policy=p)[0] for p in sim.POLICIES}
        for rid in outputs['serial']:
            for p in sim.POLICIES:
                self.assertEqual(outputs[p][rid].generated_ids, outputs['serial'][rid].generated_ids, (p, rid))

    def test_cancellation(self):
        base, _, _ = self.run_engine()
        job_list = jobs()
        job_list[0].cancel = 3          # running when cancelled (iteration clock)
        job_list[5].cancel = 2          # past due on arrival (iteration 6): cancelled from the queue
        results, _, _ = self.run_engine(job_list=job_list)
        self.assertEqual(results['q0'].status, 'cancelled')
        self.assertEqual(results['q0'].generated_ids, base['q0'].generated_ids[:len(results['q0'].generated_ids)])
        self.assertLess(len(results['q0'].generated_ids), len(base['q0'].generated_ids))
        self.assertEqual(results['q5'].status, 'cancelled')
        self.assertEqual(results['q5'].generated_ids, [])
        for rid in ('q1', 'q2', 'q3', 'q4'):
            self.assertEqual(results[rid].generated_ids, base[rid].generated_ids)

    def test_capacity_and_identity(self):
        job_list = jobs()
        job_list.append(engine.Job('big', list(range(5, 30)), 20, seed=1))
        results, _, _ = self.run_engine(job_list=job_list)
        self.assertEqual(results['big'].status, 'rejected')
        with self.assertRaises(ValueError):
            self.run_engine(job_list=jobs() + [engine.Job('q0', [5], 2, seed=1)])

    def test_schedule_matches_simulator(self):
        """Forced lengths (EOS ignored), all arrivals at 0: the engine's decode widths per iteration equal the
        simulator's under every policy (the two implement one policy)."""
        job_list = [engine.Job(f'q{i}', PROMPTS[i], CAPS[i], seed=SEEDS[i], ignore_eos=True) for i in range(6)]
        reqs = [sim.Request(j.rid, 0., len(j.prompt_ids), j.max_tokens) for j in job_list]
        for policy in sim.POLICIES:
            cfg = sim.Config(policy, max_active=3, slot_tokens=32)
            results, log, _ = self.run_engine(policy=policy, job_list=job_list)
            _, trace = sim.simulate(reqs, cfg, UNIT)
            self.assertEqual([i['width'] for i in log['iterations']], [i['width'] for i in trace['iterations']],
                             policy)
            self.assertEqual({k: len(v.generated_ids) for k, v in results.items()}, {r.rid: r.output for r in reqs})

    def test_forced_replay_matches_batched_decoder(self):
        histories = [serial(PROMPTS[i], CAPS[i], SEEDS[i])[0].generated_ids for i in range(6)]
        job_list = [engine.Job(f'q{i}', PROMPTS[i], CAPS[i], forced=histories[i], arrival=i % 3) for i in range(6)]
        _, _, observe = self.run_engine(job_list=job_list, mode='forced')
        for i in range(6):
            rec = batched_recorder()
            batched.decode(MODEL, [PROMPTS[i]], CAPS[i], EOS, PAD, mode='forced', forced=[histories[i]], observe=rec)
            got = torch.stack(observe.rows[f'q{i}']).log_softmax(-1)
            ref = torch.stack(rec.logits[0]).log_softmax(-1)
            self.assertEqual(got.shape, ref.shape)
            self.assertLess((got - ref).abs().max().item(), 1e-5)


if __name__ == '__main__':
    unittest.main()
