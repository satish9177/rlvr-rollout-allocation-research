"""Phase 9C CPU tests: the decode-first scheduler (whole and chunked prompt work), its simulator, and the chunked
engine on a tiny Qwen3 against the unchanged Phase 9B engine (C0) and the qualified batched decoder."""

from pathlib import Path
import random
import sys
import unittest

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase7a'), str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(HERE)]

import torch  # noqa: E402

import chunked as C  # noqa: E402
import chunked_sim  # noqa: E402

UNIT = chunked_sim.ChunkCost(prefill_base=1, prefill_per_token=0, step_base=1, step_per_row=0, step_per_row_token=0,
                             sample_per_row=0, copy_per_row=0, gather_per_row_token=0, chunk_base=1,
                             chunk_per_token=0, chunk_per_window=0, chunk_per_pair=0)


def specs_of(rows):
    return [C.Spec(r[0], r[1], r[2], r[3], r[4] if len(r) > 4 else None) for r in rows]


def simulate(mode, trace, budget=None, total=64, max_active=4, outputs=None):
    cfg = C.ChunkedConfig(mode, budget=budget, total_blocks=total, max_active=max_active)
    records, log = chunked_sim.simulate(specs_of(trace), cfg, UNIT, outputs or {t[0]: t[3] for t in trace})
    return records, log


class Scheduler(unittest.TestCase):
    def test_chunk_sequence_and_ledger(self):
        records, log = simulate('chunked', [('a', 0, 25, 3)], budget=10)
        works = [e for e in log['events'] if e[0] == 'work']
        self.assertEqual([(w[2], w[3], w[4]) for w in works], [('chunk', 0, 10), ('chunk', 10, 10), ('chunk', 20, 5)])
        self.assertEqual(log['chunks'], {'a': 3})
        self.assertEqual(records['a'].token_times, [3, 4, 5])     # first token after the third chunk, then decodes
        self.assertEqual(log['violations'], [])

    def test_allowance_boundaries_route_to_full_prefill(self):
        for prompt, kind in ((9, 'full'), (10, 'full'), (11, 'chunk')):
            _, log = simulate('chunked', [('a', 0, prompt, 2)], budget=10)
            first = next(e for e in log['events'] if e[0] == 'work')
            self.assertEqual(first[2], kind, prompt)

    def test_allowance_shrinks_with_decoding_rows_and_budget_holds(self):
        trace = [('d1', 0, 3, 30), ('d2', 0, 3, 30), ('d3', 0, 3, 30), ('long', 0, 40, 2)]
        _, log = simulate('chunked', trace, budget=10)
        for i in log['iterations']:
            if i.get('work') and i['work'][1] == 'chunk':
                self.assertLessEqual(i['width'] + i['work'][3], 10)
        sizes = [w[4] for w in log['events'] if w[0] == 'work' and w[1] == 'long']
        self.assertIn(7, sizes)                                     # 10 - 3 decoding rows

    def test_whole_mode_one_prompt_per_iteration_fifo(self):
        trace = [(f'r{i}', 0, 50 + i, 3) for i in range(4)]
        _, log = simulate('whole', trace, total=64, max_active=4)
        works = [e for e in log['events'] if e[0] == 'work']
        self.assertEqual([w[1] for w in works], ['r0', 'r1', 'r2', 'r3'])
        self.assertTrue(all(w[2] == 'full' and w[3] == 0 for w in works))
        self.assertEqual(len({w[5] for w in works}), 4)            # one per iteration

    def test_block_allocation_and_boundaries(self):
        for prompt in (15, 16, 17, 31, 32, 33):
            sched = C.ChunkedScheduler(C.ChunkedConfig('chunked', budget=10, total_blocks=16, max_active=4),
                                       specs_of([('a', 0, prompt, 20)]))
            sched.arrive(0)
            work = sched.plan_prompt(0)
            self.assertEqual(len(sched.pool.tables['a']), C.blocks_for(prompt))
            self.assertEqual(sched.state['a'].reservation, C.blocks_for(prompt + 19))
            while True:
                sched.complete(work)
                if work.final:
                    break
                work = sched.plan_prompt(0)
            sched.emitted('a', False, decoded=False)
            rows = sched.prepare_decode()
            self.assertEqual(rows, [('a', prompt)])
            self.assertEqual(len(sched.pool.tables['a']), C.blocks_for(prompt + 1))
            self.assertEqual(sched.violations, [])

    def test_cancellation_during_partial_prefill(self):
        trace = [('a', 0, 40, 5, 1.5), ('b', 0, 8, 3)]
        records, log = simulate('chunked', trace, budget=10, total=8)
        self.assertEqual(records['a'].status, 'cancelled')
        self.assertEqual(records['a'].token_times, [])
        self.assertEqual(records['b'].status, 'finished')
        self.assertEqual(log['violations'], [])

    def test_progress_ownership_and_release_random(self):
        for seed in range(30):
            rng = random.Random(seed)
            trace = [(f'r{i:02}', rng.choice((0., 0., 1., 4.)) + i * rng.random(), rng.randint(1, 70),
                      rng.randint(1, 40), rng.choice((None, None, None, rng.uniform(0, 60)))) for i in range(25)]
            trace.append(('huge', 2., 200, 200))            # blocks(399) = 25 > every pool
            for mode, budget in (('whole', None), ('chunked', 12), ('chunked', 7)):
                records, log = simulate(mode, trace, budget=budget, total=rng.choice((8, 12, 20)),
                                        max_active=rng.choice((2, 4, 6)))
                self.assertEqual(log['violations'], [], (seed, mode))
                self.assertEqual(records['huge'].status, 'rejected')
                for r in records.values():
                    self.assertIn(r.status, ('finished', 'cancelled', 'rejected'))
                    if r.status == 'finished':
                        self.assertEqual(len(r.token_times), r.output)
                    self.assertEqual(sorted(r.token_times), r.token_times)

    def test_deterministic_replay(self):
        trace = [(f'r{i}', i * .4, 5 + 3 * i, 12) for i in range(10)]
        a = simulate('chunked', trace, budget=9)
        b = simulate('chunked', trace, budget=9)
        self.assertEqual(a[1]['events'], b[1]['events'])
        self.assertEqual({k: v.token_times for k, v in a[0].items()}, {k: v.token_times for k, v in b[0].items()})

    def test_config_guard(self):
        with self.assertRaises(ValueError):
            C.ChunkedConfig('chunked', budget=32, max_active=32)


# -------------------------------------------------------------------------------------------------- engine

from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

import batched  # noqa: E402
import blocks as B  # noqa: E402
import chunked_engine  # noqa: E402
import paged_engine  # noqa: E402

VOCAB, EOS, PAD = 32, {3, 4}, 4
PROMPTS = ([5, 9, 11, 2], list(range(5, 24)), [14, 2, 2], [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
           [7, 7], list(range(6, 22)), list(range(8, 25)), [11, 12])
SEEDS = (8906495762086087703, 3400519638024627331, 5849480418908364049, 8914580267815719033,
         1234567890123456789, 987654321987654321, 555555555555555555, 42424242424242)
CAPS = (20, 15, 18, 14, 3, 17, 12, 22)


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


def jobs(arrivals=(0, 0, 1, 2, 4, 6, 6, 7), **kw):
    return [chunked_engine.Job(f'q{i}', PROMPTS[i], CAPS[i], seed=SEEDS[i], arrival=arrivals[i], **kw)
            for i in range(len(PROMPTS))]


class Logits:
    def __init__(self):
        self.rows = {}

    def __call__(self, rid, step, logits):
        self.rows.setdefault(rid, []).append(logits.detach().clone())


def run_chunked(mode='chunked', budget=6, job_list=None, fill=0., **kw):
    eng = chunked_engine.ChunkedEngine(MODEL, 64, EOS, PAD)
    eng.fill(fill)
    observe = Logits()
    results, log = eng.run(job_list or jobs(), C.ChunkedConfig(mode, budget=budget, total_blocks=64, max_active=4),
                           clock='iteration', observe=observe, **kw)
    return results, log, observe


def run_c0(job_list=None):
    eng = paged_engine.PagedEngine(MODEL, 64, EOS, PAD)
    observe = Logits()
    results, _ = eng.run(job_list or jobs(), B.PagedConfig('reservation', total_blocks=64, max_active=4),
                         clock='iteration', observe=observe)
    return results, observe


def serial(i):
    class R:
        logits = []

        def __call__(self, step, active, logits):
            self.logits.append(logits[0].clone())
    rec = R()
    rec.logits = []
    rows, _ = batched.decode(MODEL, [PROMPTS[i]], CAPS[i], EOS, PAD, seeds=[SEEDS[i]], observe=rec)
    return rows[0], rec.logits


class Engine(unittest.TestCase):
    def test_c1_matches_c0_and_serial(self):
        c0, o0 = run_c0()
        c1, log, o1 = run_chunked('whole', budget=None)
        self.assertEqual(log['chunk_items'], 0)
        for i, rid in enumerate(sorted(c0)):
            row, ref = serial(i)
            self.assertEqual(c1[rid].generated_ids, c0[rid].generated_ids, rid)
            self.assertEqual(c1[rid].generated_ids, row.generated_ids, rid)
            self.assertTrue(torch.equal(o1.rows[rid][0], o0.rows[rid][0]))     # same B = 1 prefill: bitwise
            got = torch.stack(o1.rows[rid]).log_softmax(-1)
            self.assertLess((got - torch.stack(ref).log_softmax(-1)).abs().max().item(), 1e-5)

    def test_c2_chunked_prompts_match_serial(self):
        results, log, observe = run_chunked('chunked', budget=6)
        self.assertGreater(log['chunk_items'], 0)
        self.assertEqual(log['violations'], [])
        self.assertTrue(all(log['final_check'].values()))
        self.assertEqual(log['free_at_end'], 64)
        chunked = [r for r in results if results[r].chunks > 1]
        self.assertTrue(chunked)
        for i, rid in enumerate(sorted(results)):
            row, ref = serial(i)
            r = results[rid]
            self.assertEqual(r.generated_ids, row.generated_ids, rid)
            self.assertTrue(r.rng_untouched_before_first)
            self.assertEqual(len(r.generated_ids), len(r.token_times))
            got = torch.stack(observe.rows[rid]).log_softmax(-1)
            self.assertLess((got - torch.stack(ref).log_softmax(-1)).abs().max().item(), 1e-5, rid)
            if r.chunks == 1:
                self.assertTrue(torch.equal(observe.rows[rid][0], ref[0]), rid)   # historical full prefill
            self.assertLess(max(abs(a - b) for a, b in zip(r.behavior_logp, r.phase1_logp)), 1e-5)

    def test_chunked_kv_matches_full_prefill(self):
        eng = chunked_engine.ChunkedEngine(MODEL, 64, EOS, PAD)
        prompt = PROMPTS[1]
        table = list(range(B.blocks_for(len(prompt))))
        with torch.inference_mode():
            for start in range(0, len(prompt), 5):
                eng._chunk(prompt[start:start + 5], start, table)
            cache = DynamicCache(config=MODEL.config)
            ids = torch.tensor([prompt])
            batched._forward(MODEL, ids, torch.ones_like(ids), torch.arange(len(prompt)).unsqueeze(0), cache, 0)
            for layer, own in zip(eng.layers, cache.layers):
                got = layer.flat_keys[:len(prompt)]
                self.assertLess((got - own.keys[0].transpose(0, 1)).abs().max().item(), 1e-5)

    def test_poisoned_blocks_and_future_positions_are_bitwise(self):
        clean, _, a = run_chunked('chunked', budget=6)
        dirty, _, b = run_chunked('chunked', budget=6, fill=1e3, poison_freed=True)
        for rid in clean:
            self.assertEqual(clean[rid].generated_ids, dirty[rid].generated_ids)
            self.assertEqual(clean[rid].behavior_logp, dirty[rid].behavior_logp)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.rows[rid], b.rows[rid])))

    def test_cancellation_during_partial_prefill(self):
        base, _, _ = run_chunked('chunked', budget=5)
        job_list = jobs()
        job_list[1].cancel = 2                    # q1 (19 tokens) starts chunking at iteration 1
        cut, log, _ = run_chunked('chunked', budget=5, job_list=job_list)
        self.assertEqual(cut['q1'].status, 'cancelled')
        self.assertEqual(cut['q1'].generated_ids, [])
        self.assertTrue(cut['q1'].work)           # it had started prefilling
        self.assertEqual(log['violations'], [])
        self.assertEqual(log['free_at_end'], 64)
        for rid in base:
            if rid != 'q1':
                self.assertEqual(cut[rid].generated_ids, base[rid].generated_ids, rid)

    def test_engine_matches_simulator_events(self):
        job_list = [chunked_engine.Job(f'q{i}', PROMPTS[i], CAPS[i], seed=SEEDS[i], ignore_eos=True,
                                       arrival=(0, 0, 1, 2, 4, 6, 6, 7)[i]) for i in range(8)]
        specs = [C.Spec(j.rid, j.arrival, len(j.prompt_ids), j.max_tokens) for j in job_list]
        for mode, budget in (('whole', None), ('chunked', 6), ('chunked', 9)):
            _, log, _ = run_chunked(mode, budget=budget, job_list=job_list)
            _, trace = chunked_sim.simulate(specs, C.ChunkedConfig(mode, budget=budget, total_blocks=64,
                                                                    max_active=4), UNIT,
                                            {j.rid: j.max_tokens for j in job_list})
            self.assertEqual([(i['width'], i['work']) for i in log['iterations']],
                             [(i['width'], i['work']) for i in trace['iterations']], (mode, budget))


if __name__ == '__main__':
    unittest.main()
