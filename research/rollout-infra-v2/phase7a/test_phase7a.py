"""Phase 7A CPU tests: the batched decoder against the historical serial Transformers path on a tiny Qwen3."""

from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase4c'), str(HERE)]

import torch  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

import common  # noqa: E402,F401  (adds the historical phase paths)
import batched  # noqa: E402
from contract import Policy  # noqa: E402
import reference  # noqa: E402
from rollout_policy import generate_batch, score_response  # noqa: E402

VOCAB, EOS, PAD, CAP = 32, {3, 4}, 4, 12
POLICY = Policy(0, 'base', 'adapter')
SEEDS = (8906495762086087703, 3400519638024627331, 5849480418908364049, 8914580267815719033, 17, 99)


class Tokenizer:
    pad_token_id, eos_token_id = PAD, 3

    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(map(str, ids))


def tiny():
    torch.manual_seed(7)
    config = Qwen3Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
                         tie_word_embeddings=True, attn_implementation='sdpa', eos_token_id=sorted(EOS),
                         pad_token_id=PAD)
    model = Qwen3ForCausalLM(config).eval()
    model.generation_config.eos_token_id = sorted(EOS)
    model.generation_config.pad_token_id = PAD
    with torch.no_grad():
        model.lm_head.weight.mul_(4.)  # Sharper distributions so both EOS stops and cap stops occur.
    return model


MODEL, TOK = tiny(), Tokenizer()
PROMPTS = ([5, 9, 11, 2], [6, 7, 8, 9, 10, 12, 13], [14, 2, 2], [20, 21, 22, 23, 24, 25])


def serial(prompt, seed):
    return reference.draw(MODEL, TOK, list(prompt), seed, POLICY, CAP)


def rows_of(prompts, seeds, **kwargs):
    rows, _ = batched.decode(MODEL, prompts, CAP, EOS, PAD, seeds=seeds, **kwargs)
    return rows


class SerialEquivalence(unittest.TestCase):
    def test_single_request_reproduces_the_historical_draw_bitwise(self):
        for prompt in PROMPTS:
            for seed in SEEDS[:4]:
                old = serial(prompt, seed)
                new, = rows_of([prompt], [seed])
                self.assertEqual(new.generated_ids, old['generated_ids'])
                self.assertEqual(new.behavior_logp, old['behavior_logp'])
                self.assertEqual(new.phase1_logp, old['phase1_logp'])
                self.assertEqual(new.truncated, old['truncated'])

    def test_greedy_single_request_matches_transformers(self):
        for prompt in PROMPTS:
            old, = generate_batch(MODEL, TOK, [list(prompt)], CAP, 1, greedy=True)
            (new,), _ = batched.decode(MODEL, [prompt], CAP, EOS, PAD, mode='greedy')
            self.assertEqual(new.generated_ids, list(old.token_ids))
            self.assertEqual(new.truncated, old.truncated)

    def test_both_stop_kinds_are_exercised(self):
        rows = [serial(p, s) for p in PROMPTS for s in SEEDS[:4]]
        self.assertTrue(any(r['truncated'] for r in rows) and not all(r['truncated'] for r in rows))


class Batched(unittest.TestCase):
    def assert_close_to_serial(self, prompts, seeds):
        rows = rows_of(prompts, seeds)
        for prompt, seed, row in zip(prompts, seeds, rows, strict=True):
            old = serial(prompt, seed)
            self.assertEqual(row.generated_ids, old['generated_ids'])
            self.assertEqual(row.truncated, old['truncated'])
            for a, b in zip(row.behavior_logp, old['behavior_logp'], strict=True):
                self.assertAlmostEqual(a, b, delta=1e-5)
            for a, b in zip(row.behavior_logp, row.phase1_logp, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-5)
        return rows

    def test_shared_prompt_group_matches_serial_draws(self):
        self.assert_close_to_serial([PROMPTS[0]] * 4, SEEDS[:4])

    def test_left_padded_mixed_prompts_match_serial_draws(self):
        self.assert_close_to_serial(list(PROMPTS), SEEDS[:4])

    def test_joint_padded_prefill_also_matches_serial_draws(self):
        rows = rows_of(list(PROMPTS), SEEDS[:4], prefill='joint')
        for prompt, seed, row in zip(PROMPTS, SEEDS, rows):
            self.assertEqual(row.generated_ids, serial(prompt, seed)['generated_ids'])

    def test_separate_prefill_gives_each_row_the_serial_first_distribution(self):
        seen = []
        batched.decode(MODEL, list(PROMPTS), 1, EOS, PAD, mode='forced', forced=[[1]] * len(PROMPTS),
                       observe=lambda step, active, logits: seen.append(logits.clone()))
        for prompt, logits in zip(PROMPTS, seen[0]):
            alone = []
            batched.decode(MODEL, [prompt], 1, EOS, PAD, mode='forced', forced=[[1]],
                           observe=lambda step, active, l: alone.append(l.clone()))
            self.assertTrue(torch.equal(logits, alone[0][0]))

    def test_request_streams_are_independent_of_batch_order_and_neighbours(self):
        prompts, seeds = list(PROMPTS), list(SEEDS[:4])
        forward = rows_of(prompts, seeds)
        backward = rows_of(prompts[::-1], seeds[::-1])[::-1]
        self.assertEqual([r.generated_ids for r in forward], [r.generated_ids for r in backward])
        changed = rows_of(prompts, [seeds[0], 1234567, *seeds[2:]])
        self.assertEqual([r.generated_ids for i, r in enumerate(changed) if i != 1],
                         [r.generated_ids for i, r in enumerate(forward) if i != 1])

    def test_eos_finishes_rows_and_compaction_wastes_no_row_steps(self):
        rows, trace = batched.decode(MODEL, list(PROMPTS) * 2, CAP, EOS, PAD, seeds=list(SEEDS[:4]) * 2)
        for row in rows:
            ids = row.generated_ids
            self.assertTrue(0 < len(ids) <= CAP)
            self.assertFalse(any(t in EOS for t in ids[:-1]))
            self.assertEqual(row.truncated, ids[-1] not in EOS)
            if row.truncated:
                self.assertEqual(len(ids), CAP)
        self.assertEqual(trace.row_steps, sum(len(r.generated_ids) for r in rows))
        self.assertEqual(trace.steps, max(len(r.generated_ids) for r in rows))
        self.assertEqual(trace.widths, sorted(trace.widths, reverse=True))

    def test_greedy_batch_matches_serial_greedy(self):
        rows, _ = batched.decode(MODEL, list(PROMPTS), CAP, EOS, PAD, mode='greedy')
        for prompt, row in zip(PROMPTS, rows, strict=True):
            old, = generate_batch(MODEL, TOK, [list(prompt)], CAP, 1, greedy=True)
            self.assertEqual(row.generated_ids, list(old.token_ids))


class Diagnostics(unittest.TestCase):
    def test_forced_replay_reproduces_generation_logits_and_the_exponential_draw(self):
        prompt, seed = PROMPTS[1], SEEDS[0]
        row, = rows_of([prompt], [seed])
        seen = []
        batched.decode(MODEL, [prompt], CAP, EOS, PAD, mode='forced', forced=[row.generated_ids],
                       observe=lambda step, active, logits: seen.append(logits.clone()))
        self.assertEqual(len(seen), len(row.generated_ids))
        for step, (logits, token) in enumerate(zip(seen, row.generated_ids, strict=True)):
            probs = torch.softmax(logits, dim=-1)
            self.assertEqual(float(probs[0, token].log()), row.behavior_logp[step])
            choice, _ = batched.exponential_choice(probs, seed, step)
            self.assertEqual(choice, token)

    def test_batched_teacher_matches_serial_teacher(self):
        prompts = [list(PROMPTS[0])] * 2 + [list(PROMPTS[1]), list(PROMPTS[2])]
        rows = rows_of(prompts, SEEDS[:4])
        with torch.no_grad():
            scored = batched.score_group(MODEL, prompts, [r.generated_ids for r in rows])
            for prompt, row, got in zip(prompts, rows, scored, strict=True):
                want, _ = score_response(MODEL, prompt, row.generated_ids)
                self.assertLessEqual((got - want).abs().max().item(), 1e-5)
                self.assertLessEqual((got - torch.tensor(row.behavior_logp)).abs().max().item(), 1e-5)

    def test_contract_violations_are_rejected(self):
        with self.assertRaises(ValueError):
            batched.decode(MODEL, [PROMPTS[0]], CAP, EOS, PAD)
        with self.assertRaises(ValueError):
            batched.decode(MODEL, [PROMPTS[0]] * 2, CAP, EOS, PAD, seeds=[1])
        with self.assertRaises(ValueError):
            batched.decode(MODEL, [PROMPTS[0]], CAP, EOS, PAD, mode='forced', forced=[[1] * (CAP + 1)])
        with self.assertRaises(ValueError):
            batched.decode(MODEL, [PROMPTS[0]], CAP, EOS, PAD, mode='greedy', seeds=[1])


if __name__ == '__main__':
    unittest.main()
