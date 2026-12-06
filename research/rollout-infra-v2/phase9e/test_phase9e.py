"""Phase 9E CPU tests. K1 runs under Triton's CPU interpreter (TRITON_INTERPRET=1, set before Triton is
imported), so the kernel itself is tested without a GPU against the independent FP64 oracle and the real A1 code.

Run (WSL venv, no GPU visible): CUDA_VISIBLE_DEVICES= python test_phase9e.py
"""

import os
os.environ['TRITON_INTERPRET'] = '1'

from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import unittest  # noqa: E402

import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase7a'), str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(V2 / 'phase9c'), str(HERE)]
import cases  # noqa: E402
import oracle  # noqa: E402
import varlen  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def k1(c):
    return varlen.k1_attention(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale'])


def a1(c):
    return varlen.a1_attention(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale'])


def ref(c):
    return oracle.oracle(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale'])


class Kernel(unittest.TestCase):
    def test_suite_against_oracle_and_a1(self):
        for c in cases.suite(large=os.environ.get('PHASE9E_LARGE') == '1'):
            with self.subTest(case=c['name']):
                truth = ref(c)
                got, control = k1(c), a1(c)
                e_k1, e_a1 = oracle.errors(got, truth), oracle.errors(control, truth)
                self.assertTrue(e_k1['passed'], (c['name'], e_k1))
                self.assertTrue(e_a1['passed'], (c['name'], 'A1', e_a1))
                self.assertTrue(oracle.errors(got, control)['passed'], c['name'])

    def test_unread_positions_cannot_matter(self):
        for c in cases.suite(large=False)[:4]:
            clean = k1(c)
            for value in (1e3, float('nan'), float('inf')):
                with self.subTest(case=c['name'], value=value):
                    self.assertTrue(torch.equal(clean, k1(cases.poisoned(c, value))))
            self.assertTrue(torch.equal(a1(c), a1(cases.poisoned(c, 1e3))))   # A1's mask also excludes them

    def test_page_reuse_across_batches(self):
        first, second = cases.reuse_sequence()
        for c in (first, second):
            self.assertTrue(oracle.errors(k1(c), ref(c))['passed'], c['name'])

    def test_online_softmax_rescaling(self):
        # The dominant score sits in the last valid position (last block) of each row: earlier blocks' partial
        # sums must be rescaled; and in the first position of a long row (all later blocks are rescaled away).
        c = cases.make('dominant_first', [97, 160], seed=21)
        for r in range(2):
            page = int(c['tables'][r, 0])
            c['keys'][page, 0] = c['q'][r].view(8, 2, 128)[:, 0] * 4.
        for case in (c, cases.suite(large=False)[8]):
            out, truth = k1(case), ref(case)
            self.assertTrue(oracle.errors(out, truth)['passed'], case['name'])
            self.assertTrue(torch.isfinite(out).all())

    def test_strided_query_view(self):
        c = cases.make('strided', [17, 40], seed=22)
        wide = torch.randn(2, 16, 256)                   # head stride 256, row stride 4096: not contiguous
        wide[:, :, :128] = c['q']
        view = wide[:, :, :128]
        self.assertFalse(view.is_contiguous())
        self.assertTrue(torch.equal(varlen.k1_attention(view, c['keys'], c['values'], c['tables'], c['lens'],
                                                        c['scale']), k1(c)))

    def test_input_contract(self):
        c = cases.make('contract', [5], seed=23)
        with self.assertRaises(ValueError):
            varlen.k1_attention(c['q'].double(), c['keys'], c['values'], c['tables'], c['lens'], c['scale'])
        with self.assertRaises(ValueError):
            varlen.k1_attention(c['q'], c['keys'], c['values'], c['tables'].long(), c['lens'], c['scale'])
        with self.assertRaises(ValueError):
            varlen.k1_attention(c['q'][:, :12], c['keys'], c['values'], c['tables'], c['lens'], c['scale'])

    def test_extreme_logits_reported(self):
        c = cases.extreme()
        truth = ref(c)
        e_k1, e_a1 = oracle.errors(k1(c), truth), oracle.errors(a1(c), truth)
        self.assertTrue(e_k1['finite'] and e_a1['finite'])     # diagnostic only: never gated
        print(f"\n[diagnostic] extreme_logits: K1 worst/bound {e_k1['worst_fraction_of_bound']:.3g}, "
              f"A1 worst/bound {e_a1['worst_fraction_of_bound']:.3g}")

    def test_oracle_independent_check(self):
        # The oracle against a dense float64 softmax written from scratch on a contiguous layout.
        c = cases.make('dense', [5, 21], heads=(4, 2, 8), seed=24)
        truth = ref(c)
        for r, n in enumerate(c['lens'].tolist()):
            pages = c['tables'][r].tolist()
            k = torch.cat([c['keys'][pages[b]] for b in range(-(-n // 16))])[:n].double()   # [n, Hkv, D]
            v = torch.cat([c['values'][pages[b]] for b in range(-(-n // 16))])[:n].double()
            for h in range(4):
                s = (k[:, h // 2] @ c['q'][r, h].double()) * c['scale']
                p = torch.softmax(s, 0)
                self.assertTrue(torch.allclose(p @ v[:, h // 2], truth[r, h], atol=1e-12, rtol=0))

    def test_k0_feasibility_cpu(self):
        c = cases.make('k0', [5, 21, 40], seed=25)
        out = {}
        for gqa in ('enable', 'repeat'):
            try:
                got = varlen.k0_attention(c['q'], c['keys'], c['values'], c['tables'], c['lens'], c['scale'], gqa=gqa)
                out[gqa] = oracle.errors(got, ref(c))['passed']
            except Exception as exc:                          # recorded, not forced
                out[gqa] = f'{type(exc).__name__}: {str(exc)[:160]}'
        print(f'\n[diagnostic] K0 on CPU: {out}')


# ------------------------------------------------------------------------------------------------ engine

from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

import blocks as B  # noqa: E402
import engine as engine9a  # noqa: E402
import paged_engine  # noqa: E402
import varlen_engine  # noqa: E402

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


class Logits:
    def __init__(self):
        self.rows = {}

    def __call__(self, rid, step, logits):
        self.rows.setdefault(rid, []).append(logits.detach().clone())


def jobs(mode='sample', arrivals=(0, 0, 1, 2, 4, 6, 6, 7), cancel=None):
    return [engine9a.Job(f'q{i}', PROMPTS[i], CAPS[i], seed=SEEDS[i] if mode == 'sample' else None,
                         arrival=arrivals[i], cancel=(cancel or {}).get(f'q{i}')) for i in range(len(PROMPTS))]


def run(kind, mode='sample', fill=0., poison=False, job_list=None, total=64, probe=None):
    eng = (paged_engine.PagedEngine(MODEL, total, EOS, PAD) if kind == 'a1'
           else varlen_engine.VarlenEngine(MODEL, total, EOS, PAD, kernel=kind))
    eng.fill(fill)
    if probe is not None:
        eng.probe = probe
    observe = Logits()
    results, log = eng.run(job_list or jobs(mode), B.PagedConfig('reservation', total_blocks=total, max_active=4),
                           mode=mode, clock='iteration', observe=observe, poison_freed=poison)
    return results, log, observe


class Engine(unittest.TestCase):
    def test_k1_engine_matches_a1(self):
        for mode in ('sample', 'greedy'):
            a, la, oa = run('a1', mode)
            k, lk, ok = run('k1', mode)
            self.assertEqual(MODEL.config._attn_implementation, 'sdpa')      # restored after every decode
            for rid in a:
                self.assertEqual(a[rid].generated_ids, k[rid].generated_ids, (mode, rid))
                self.assertTrue(torch.equal(oa.rows[rid][0], ok.rows[rid][0]), 'prefill path must be unchanged')
                for x, y in zip(oa.rows[rid], ok.rows[rid]):
                    self.assertLessEqual((x - y).abs().max().item(), 1e-5)
                if mode == 'sample':
                    self.assertEqual(len(a[rid].behavior_logp), len(k[rid].behavior_logp))
            for log in (la, lk):
                self.assertEqual(log['violations'], [])
                self.assertTrue(all(log['final_check'].values()))
                self.assertEqual(log['free_at_end'], 64)
                self.assertEqual(log['relocations'], 0)
            self.assertEqual(lk['gather_bytes'], 0)

    def test_k1_engine_poisoning_and_replay_bitwise(self):
        base, _, _ = run('k1')
        again, _, _ = run('k1')
        dirty, _, _ = run('k1', fill=1e3, poison=True)
        for rid in base:
            for other in (again, dirty):
                self.assertEqual(base[rid].generated_ids, other[rid].generated_ids)
                self.assertEqual(base[rid].behavior_logp, other[rid].behavior_logp)

    def test_k1_engine_cancellation_and_rejection(self):
        cancel = {'q1': 3, 'q7': 7, 'q0': 1}
        res, log, _ = run('k1', job_list=jobs(cancel=cancel))
        full, _, _ = run('k1')
        for rid in cancel:
            self.assertEqual(res[rid].status, 'cancelled')
            self.assertEqual(res[rid].generated_ids, full[rid].generated_ids[:len(res[rid].generated_ids)])
        self.assertEqual(log['free_at_end'], 64)
        big = engine9a.Job('big', list(range(5, 30)) * 6, 10, seed=1)
        res, log, _ = run('k1', job_list=jobs()[:2] + [big], total=8)
        self.assertEqual(res['big'].status, 'rejected')
        self.assertEqual(log['free_at_end'], 8)

    def test_per_layer_probe_on_model_states(self):
        """Every decode attention call of the tiny model, checked against the FP64 oracle under the frozen gate."""
        seen = []

        def probe(layer, q, keys, values, tables, lens, scale, out):
            seen.append(oracle.errors(out, oracle.oracle(q, keys, values, tables, lens, scale))['passed'])
        run('k1', probe=probe)
        self.assertTrue(seen and all(seen), (len(seen), seen.count(False)))


if __name__ == '__main__':
    unittest.main()
