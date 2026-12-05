"""Phase 9B CPU tests: block pool, frozen paged policy, paged simulator, and the A1 paged engine on a tiny Qwen3
(against the Phase 9A slot engine and the qualified batched decoder; poisoning, reordering, cancellation,
preemption with recomputation and exact random-stream continuation)."""

from pathlib import Path
import random
import sys
import unittest

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase7a'), str(V2 / 'phase9a'), str(HERE)]

import torch  # noqa: E402

import blocks as B  # noqa: E402
import paged_sim  # noqa: E402
import simulator as sim9a  # noqa: E402

UNIT = paged_sim.PagedCost(prefill_base=1, prefill_per_token=0, step_base=1, step_per_row=0, step_per_row_token=0,
                           sample_per_row=0, copy_per_row=0, gather_per_row_token=0)


def specs_of(rows):
    return [B.Spec(r[0], r[1], r[2], r[3], r[4] if len(r) > 4 else None) for r in rows]


class Pool(unittest.TestCase):
    def test_ownership_conservation_and_reuse(self):
        pool = B.BlockPool(8)
        pool.allocate('a', 3)
        pool.allocate('b', 2)
        self.assertEqual(pool.tables, {'a': [0, 1, 2], 'b': [3, 4]})
        self.assertTrue(all(pool.check().values()))
        pool.release('a')
        self.assertEqual(list(pool.free), [5, 6, 7, 0, 1, 2])      # freed pages join the tail
        pool.allocate('c', 4)
        self.assertEqual(pool.tables['c'], [5, 6, 7, 0])             # and are reused after older free pages
        self.assertTrue(all(pool.check().values()))
        with self.assertRaises(MemoryError):
            pool.allocate('d', 3)

    def test_block_boundaries(self):
        self.assertEqual([B.blocks_for(n) for n in (1, 15, 16, 17, 32, 33)], [1, 1, 1, 2, 2, 3])
        sched = B.PagedScheduler(B.PagedConfig('optimistic', total_blocks=8), specs_of([('a', 0, 16, 20)]))
        sched.arrive(0)
        self.assertEqual(sched.admit_next(), ('a', 16))
        self.assertEqual(len(sched.pool.tables['a']), 1)            # 16 prompt tokens: one full block
        sched.emitted('a', False, decoded=False)
        rows, _ = sched.prepare_decode()
        self.assertEqual(rows, [('a', 16)])                         # position 16 starts block 2
        self.assertEqual(len(sched.pool.tables['a']), 2)
        sched.emitted('a', False, decoded=True)
        sched.prepare_decode()
        self.assertEqual(len(sched.pool.tables['a']), 2)            # position 17: same block

    def test_fragmentation_below_one_block_per_request(self):
        trace = [('r%d' % i, 0., 5 + 7 * i, 9 + i) for i in range(6)]
        records, log = paged_sim.simulate(specs_of(trace), B.PagedConfig('optimistic', total_blocks=64), UNIT,
                                          {t[0]: t[3] for t in trace})
        for i in log['iterations']:
            if i.get('width'):
                self.assertLess(i['allocated_blocks'] * B.BLOCK - i['kv_tokens'], i['width'] * B.BLOCK + 1)


class Policy(unittest.TestCase):
    def run_sim(self, policy, total, trace, outputs=None, max_active=32):
        outputs = outputs or {t[0]: t[3] for t in trace}
        cfg = B.PagedConfig(policy, total_blocks=total, max_active=max_active)
        records, log = paged_sim.simulate(specs_of(trace), cfg, UNIT, outputs)
        self.assertEqual(log['violations'], [])
        return records, log

    def test_rejection_of_impossible_requests(self):
        records, _ = self.run_sim('optimistic', 4, [('ok', 0, 20, 30), ('big', 0, 40, 40)])
        self.assertEqual(records['big'].status, 'rejected')           # blocks(79) = 5 > 4
        self.assertEqual(records['ok'].status, 'finished')

    def test_reservation_never_preempts_and_respects_budget(self):
        trace = [(f'r{i}', 0., 20, 60) for i in range(10)]              # each reserves blocks(79) = 5
        records, log = self.run_sim('reservation', 16, trace)
        self.assertEqual(log['preemptions'], 0)
        self.assertEqual(max(i['width'] for i in log['iterations'] if i.get('width')), 3)
        self.assertTrue(all(r.status == 'finished' and len(r.token_times) == 60 for r in records.values()))

    def test_optimistic_admits_more_and_preempts_youngest(self):
        trace = [(f'r{i}', 0., 20, 60) for i in range(10)]
        records, log = self.run_sim('optimistic', 16, trace)
        self.assertGreater(max(i['width'] for i in log['iterations'] if i.get('width')), 3)
        self.assertGreater(log['preemptions'], 0)
        self.assertEqual(records['r0'].preemptions, 0)                  # the oldest is never preempted
        self.assertTrue(all(r.status == 'finished' and len(r.token_times) == 60 for r in records.values()))
        first = next(e for e in log['events'] if e[0] == 'preempt')
        running_then = {e[1] for e in log['events'][:log['events'].index(first)] if e[0] == 'admit'}
        self.assertEqual(first[1], max(running_then, key=lambda r: int(r[1:])))   # youngest admitted request
        self.assertGreater(log['recomputed_tokens'], 0)

    def test_progress_under_memory_pressure(self):
        for seed in range(25):
            rng = random.Random(seed)
            trace = [(f'r{i:02}', rng.choice((0., 0., 1., 3.)) + i * rng.random(), rng.randint(1, 40),
                      rng.randint(1, 60), rng.choice((None, None, None, rng.uniform(0, 80)))) for i in range(30)]
            total = rng.choice((6, 8, 12, 20))
            for policy in B.POLICIES:
                records, log = self.run_sim(policy, total, trace, max_active=rng.choice((2, 8, 32)))
                for r in records.values():
                    self.assertIn(r.status, ('finished', 'cancelled', 'rejected'))
                    if r.status == 'finished':
                        self.assertEqual(len(r.token_times), r.output)
                    self.assertEqual(sorted(r.token_times), r.token_times)
                # Bounded work: every preemption recomputes at most the request's whole history once.
                self.assertLess(log['preemptions'], 30 * 60)

    def test_deterministic(self):
        trace = [(f'r{i}', i * .3, 10 + i, 25) for i in range(12)]
        a = self.run_sim('optimistic', 10, trace)
        b = self.run_sim('optimistic', 10, trace)
        self.assertEqual(a[1]['events'], b[1]['events'])
        self.assertEqual({k: v.token_times for k, v in a[0].items()}, {k: v.token_times for k, v in b[0].items()})

    def test_generator_state_roundtrip(self):
        g = torch.Generator().manual_seed(5)
        torch.rand(3, generator=g)
        state = g.get_state().clone()
        expected = torch.rand(4, generator=g)
        g.set_state(state)
        self.assertTrue(torch.equal(torch.rand(4, generator=g), expected))


# -------------------------------------------------------------------------------------------------- engine

from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

import batched  # noqa: E402
import engine as engine9a  # noqa: E402
import paged_engine  # noqa: E402

VOCAB, EOS, PAD = 32, {3, 4}, 4
PROMPTS = ([5, 9, 11, 2], [6, 7, 8, 9, 10, 12, 13], [14, 2, 2], [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
           [7, 7], [9, 8, 7, 6, 5], list(range(5, 24)), [11, 12])
SEEDS = (8906495762086087703, 3400519638024627331, 5849480418908364049, 8914580267815719033,
         1234567890123456789, 987654321987654321, 555555555555555555, 42424242424242)
CAPS = (20, 5, 18, 14, 3, 17, 12, 22)


def tiny():
    torch.manual_seed(7)
    config = Qwen3Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
                         tie_word_embeddings=True, attn_implementation='sdpa', eos_token_id=sorted(EOS),
                         pad_token_id=PAD)
    model = Qwen3ForCausalLM(config).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(4.)
    return model


MODEL = tiny()


def jobs(arrivals=(0, 0, 1, 2, 4, 6, 6, 7), seeds=SEEDS, **kw):
    return [paged_engine.Job(f'q{i}', PROMPTS[i], CAPS[i], seed=seeds[i], arrival=arrivals[i], **kw)
            for i in range(len(PROMPTS))]


class Logits:
    def __init__(self):
        self.rows = {}

    def __call__(self, rid, step, logits):
        self.rows.setdefault(rid, []).append(logits.detach().clone())


def paged(policy='reservation', total=64, max_active=4, job_list=None, fill=0., watermark=B.WATERMARK, **kw):
    eng = paged_engine.PagedEngine(MODEL, total, EOS, PAD)
    eng.fill(fill)
    observe = Logits()
    results, log = eng.run(job_list or jobs(), B.PagedConfig(policy, total_blocks=total, max_active=max_active,
                                                        watermark=watermark),
                           clock='iteration', observe=observe, **kw)
    return results, log, observe


class Engine(unittest.TestCase):
    def test_matches_slot_engine_and_serial(self):
        results, log, observe = paged()
        slot = engine9a.SlotEngine(MODEL, 4, 64, EOS, PAD)
        sobs = Logits()
        sresults, _ = slot.run(jobs(), sim9a.Config('continuous', max_active=4, slot_tokens=64), clock='iteration',
                               observe=sobs)
        self.assertEqual(log['relocations'], 0)
        self.assertTrue(all(log['final_check'].values()))
        self.assertEqual(log['free_at_end'], 64)
        for i, rid in enumerate(sorted(results)):
            self.assertEqual(results[rid].generated_ids, sresults[rid].generated_ids, rid)
            got, ref = torch.stack(observe.rows[rid]), torch.stack(sobs.rows[rid])
            self.assertLess((got.log_softmax(-1) - ref.log_softmax(-1)).abs().max().item(), 1e-5)
            rows, _ = batched.decode(MODEL, [PROMPTS[i]], CAPS[i], EOS, PAD, seeds=[SEEDS[i]])
            self.assertEqual(results[rid].generated_ids, rows[0].generated_ids, rid)
            self.assertTrue(torch.equal(observe.rows[rid][0], sobs.rows[rid][0]))   # same B = 1 prefill

    def test_preemption_recompute_and_rng_continuation(self):
        base, _, _ = paged(policy='reservation', total=64, max_active=8)
        tight, log, _ = paged(policy='optimistic', total=4, max_active=8, watermark=0)
        self.assertGreater(log['preemptions'], 0)
        self.assertGreater(log['recompute_tokens'], 0)
        self.assertEqual(log['violations'], [])
        for rid, r in tight.items():
            self.assertEqual(r.status, 'finished', rid)
            self.assertEqual(r.generated_ids, base[rid].generated_ids, rid)       # no duplicated or lost tokens
            self.assertTrue(all(r.rng_roundtrip))
            self.assertEqual(len(r.rng_roundtrip), r.preemptions)
            self.assertLess(max(abs(a - b) for a, b in zip(r.behavior_logp, base[rid].behavior_logp)), 1e-5)
        self.assertTrue(any(r.preemptions for r in tight.values()))

    def test_poisoned_and_freed_blocks_are_bitwise(self):
        clean, _, a = paged(policy='optimistic', total=4, max_active=8, watermark=0)
        dirty, _, b = paged(policy='optimistic', total=4, max_active=8, watermark=0, fill=1e3, poison_freed=True)
        for rid in clean:
            self.assertEqual(clean[rid].generated_ids, dirty[rid].generated_ids)
            self.assertEqual(clean[rid].behavior_logp, dirty[rid].behavior_logp)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.rows[rid], b.rows[rid])))

    def test_reordering_cancellation_rejection(self):
        base, _, _ = paged()
        shuffled, _, _ = paged(job_list=jobs(arrivals=(7, 6, 6, 4, 2, 1, 0, 0)))
        for rid in base:
            self.assertEqual(base[rid].generated_ids, shuffled[rid].generated_ids, rid)
        job_list = jobs()
        job_list[0].cancel = 3
        job_list[7].cancel = 1
        job_list.append(paged_engine.Job('big', list(range(5, 30)), 60, seed=1))
        cut, _, _ = paged(total=4, job_list=job_list, policy='optimistic')
        self.assertEqual(cut['big'].status, 'rejected')                     # blocks(84) = 6 > 4
        self.assertEqual(cut['q0'].status, 'cancelled')
        self.assertEqual(cut['q0'].generated_ids, base['q0'].generated_ids[:len(cut['q0'].generated_ids)])
        self.assertEqual(cut['q7'].status, 'cancelled')
        self.assertEqual(cut['q7'].generated_ids, [])

    def test_engine_matches_simulator_schedule(self):
        """Forced lengths (EOS ignored), arrivals at 0: identical decode widths and preemption events."""
        job_list = [paged_engine.Job(f'q{i}', PROMPTS[i], CAPS[i], seed=SEEDS[i], ignore_eos=True) for i in range(8)]
        specs = [B.Spec(j.rid, 0., len(j.prompt_ids), j.max_tokens) for j in job_list]
        for policy, total in (('reservation', 12), ('optimistic', 4)):
            results, log, _ = paged(policy=policy, total=total, max_active=8, job_list=job_list, watermark=0)
            _, trace = paged_sim.simulate(specs, B.PagedConfig(policy, total_blocks=total, max_active=8, watermark=0), UNIT,
                                          {j.rid: j.max_tokens for j in job_list})
            self.assertEqual([i['width'] for i in log['iterations']], [i['width'] for i in trace['iterations']])
            self.assertEqual(log['preemptions'], trace['preemptions'])
            self.assertEqual(log['preemptions'] > 0, policy == 'optimistic')
            self.assertEqual({k: len(v.generated_ids) for k, v in results.items()}, {j.rid: j.max_tokens for j in job_list})


if __name__ == '__main__':
    unittest.main()
