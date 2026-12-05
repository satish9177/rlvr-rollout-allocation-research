"""Phase 8B CPU tests: the static-cache decoder (graphs=False, the same code the CUDA graphs capture) against the
qualified Phase 7 batched decoder on a tiny Qwen3. Graph capture itself needs the GPU (gpu_check.py)."""

from dataclasses import asdict
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase4c'), str(V2 / 'phase7a'), str(HERE)]

import torch  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

import common  # noqa: E402,F401  (adds the historical phase paths)
import batched  # noqa: E402
from graph_decode import GraphDecoder  # noqa: E402

VOCAB, EOS, PAD, CAP, LENGTH = 32, {3, 4}, 4, 12, 24
SEEDS = (8906495762086087703, 3400519638024627331, 5849480418908364049, 8914580267815719033)
PROMPTS = ([5, 9, 11, 2], [6, 7, 8, 9, 10, 12, 13], [14, 2, 2])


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


class Recorder:
    def __init__(self, n):
        self.logits = [[] for _ in range(n)]

    def __call__(self, step, active, logits):
        for j, r in enumerate(active):
            self.logits[r].append(logits[j].clone())


def reference(prompt, width, **kwargs):
    recorder = Recorder(width)
    rows, trace = batched.decode(MODEL, [prompt] * width, CAP, EOS, PAD, observe=recorder, **kwargs)
    return rows, trace, recorder


def static(decoder, prompt, width, **kwargs):
    recorder = Recorder(width)
    rows, trace = decoder.decode([prompt] * width, CAP, EOS, PAD, observe=recorder, **kwargs)
    return rows, trace, recorder


def as_dicts(rows):
    return [asdict(r) for r in rows]


class StaticCacheDecoding(unittest.TestCase):
    def setUp(self):
        self.decoder = GraphDecoder(MODEL, LENGTH, graphs=False)

    def assert_close_logits(self, a, b, tol=1e-5):
        for x, y in zip(a.logits, b.logits, strict=True):
            self.assertEqual(len(x), len(y))
            for p, q in zip(x, y):
                self.assertLessEqual((p - q).abs().max().item(), tol)

    def test_forced_histories_match_the_batched_decoder_per_step(self):
        forced = [[7, 8, 9], [10, 11, 12, 13, 14, 15], [16], [17, 18, 19, 20, 21, 22, 23, 24, 25, 26]]
        for prompt in PROMPTS:
            ref = reference(prompt, 4, mode='forced', forced=forced)
            got = static(self.decoder, prompt, 4, mode='forced', forced=forced)
            self.assertEqual(as_dicts(got[0]), as_dicts(ref[0]))
            self.assertEqual(got[1].widths, ref[1].widths)  # width transitions 4 -> 3 -> 2 -> 1
            self.assertEqual(got[1].widths, [4, 3, 3, 2, 2, 2, 1, 1, 1, 1])
            self.assert_close_logits(got[2], ref[2])

    def test_first_step_is_the_bitwise_shared_prefill(self):
        for prompt in PROMPTS:
            ref = reference(prompt, 4, mode='forced', forced=[[1]] * 4)
            got = static(self.decoder, prompt, 4, mode='forced', forced=[[1]] * 4)
            for a, b in zip(got[2].logits, ref[2].logits):
                self.assertTrue(torch.equal(a[0], b[0]))

    def test_sampled_groups_match_with_eos_compaction_and_capture(self):
        transitions = 0
        for prompt in PROMPTS:
            for width in (1, 2, 3, 4):
                ref = reference(prompt, width, seeds=list(SEEDS[:width]))
                got = static(self.decoder, prompt, width, seeds=list(SEEDS[:width]))
                for a, b in zip(got[0], ref[0], strict=True):
                    self.assertEqual(a.generated_ids, b.generated_ids)
                    self.assertEqual(a.truncated, b.truncated)
                    for x, y in zip(a.behavior_logp + a.phase1_logp, b.behavior_logp + b.phase1_logp):
                        self.assertLess(abs(x - y), 1e-5)
                    for x, y in zip(a.behavior_logp, a.phase1_logp):
                        self.assertLess(abs(x - y), 1e-5)  # behavior capture vs log-softmax of the same logits
                self.assertEqual(got[1].widths, ref[1].widths)
                transitions += len(set(got[1].widths)) > 1
        self.assertGreater(transitions, 0)

    def test_greedy_groups_match(self):
        for prompt in PROMPTS:
            ref = reference(prompt, 2, mode='greedy')
            got = static(self.decoder, prompt, 2, mode='greedy')
            self.assertEqual(as_dicts(got[0]), as_dicts(ref[0]))

    def test_unused_and_future_cache_positions_are_masked(self):
        clean = static(self.decoder, PROMPTS[1], 4, seeds=list(SEEDS))
        with torch.inference_mode():
            for t in self.decoder.keys + self.decoder.values:
                t.fill_(1e3)
        poisoned = static(self.decoder, PROMPTS[1], 4, seeds=list(SEEDS))
        self.assertEqual(as_dicts(poisoned[0]), as_dicts(clean[0]))
        for a, b in zip(poisoned[2].logits, clean[2].logits):
            for p, q in zip(a, b):
                self.assertTrue(torch.equal(p, q))

    def test_no_state_leaks_between_groups_or_decoder_instances(self):
        first = static(self.decoder, PROMPTS[1], 4, seeds=list(SEEDS))
        static(self.decoder, PROMPTS[2], 3, seeds=list(SEEDS[:3]))
        again = static(self.decoder, PROMPTS[1], 4, seeds=list(SEEDS))
        fresh = static(GraphDecoder(MODEL, LENGTH, graphs=False), PROMPTS[1], 4, seeds=list(SEEDS))
        self.assertEqual(as_dicts(again[0]), as_dicts(first[0]))
        self.assertEqual(as_dicts(fresh[0]), as_dicts(first[0]))

    def test_in_place_weight_changes_are_used(self):
        forced = [[7, 8, 9]] * 2
        before = static(self.decoder, PROMPTS[0], 2, mode='forced', forced=forced)
        weight = MODEL.model.layers[1].self_attn.v_proj.weight
        saved = weight.detach().clone()
        try:
            with torch.no_grad():
                weight.add_(.05)
            after = static(self.decoder, PROMPTS[0], 2, mode='forced', forced=forced)
            ref = reference(PROMPTS[0], 2, mode='forced', forced=forced)
            self.assert_close_logits(after[2], ref[2])
            self.assertGreater((after[2].logits[0][2] - before[2].logits[0][2]).abs().max().item(), 1e-3)
        finally:
            with torch.no_grad():
                weight.copy_(saved)

    def test_parameter_storage_replacement_changes_the_fingerprint(self):
        weight = MODEL.model.layers[0].mlp.up_proj.weight
        before = self.decoder.signature()
        original = weight.data
        try:
            weight.data = original.clone()
            self.assertNotEqual(self.decoder.signature(), before)
        finally:
            weight.data = original
        self.assertEqual(self.decoder.signature(), before)

    def test_contract_violations_are_rejected(self):
        with self.assertRaises(ValueError):
            self.decoder.decode([PROMPTS[0], PROMPTS[1]], CAP, EOS, PAD, seeds=list(SEEDS[:2]))
        with self.assertRaises(ValueError):
            self.decoder.decode([PROMPTS[0]] * 5, CAP, EOS, PAD, seeds=list(SEEDS) + [1])
        with self.assertRaises(ValueError):
            self.decoder.decode([PROMPTS[1]], LENGTH, EOS, PAD, seeds=[1])
        with self.assertRaises(ValueError):
            GraphDecoder(MODEL, LENGTH, graphs=True)


if __name__ == '__main__':
    unittest.main()
