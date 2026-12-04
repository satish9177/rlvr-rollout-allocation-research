"""CPU replay, admission, cap and reward regression tests."""

from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from common import V2
from contract import Policy
from numerics import cached, full, replay_rows
from reference import ORDER_TASKS, TASKS, choose_cap, equation_answer, validate_row, verify_group


class ReferenceContract(unittest.TestCase):
    def test_pilot_selection_preserves_declared_ties(self):
        self.assertEqual(choose_cap([dict(cap=16, mixed_groups=1, truncated=0),
                                     dict(cap=32, mixed_groups=2, truncated=7)]), 32)
        self.assertEqual(choose_cap([dict(cap=16, mixed_groups=2, truncated=7),
                                     dict(cap=32, mixed_groups=2, truncated=1)]), 32)
        self.assertEqual(choose_cap([dict(cap=16, mixed_groups=2, truncated=1),
                                     dict(cap=32, mixed_groups=2, truncated=1)]), 16)

    def test_real_verifier_drives_mixed_and_homogeneous_advantage(self):
        rows = [dict(text=x) for x in ('Answer: 12', 'Answer: 13', 'Answer: 12', 'bare 12')]
        self.assertTrue(verify_group(rows, TASKS[0]))
        self.assertEqual([row['reward'] for row in rows], [1, 0, 1, 0])
        self.assertGreater(rows[0]['advantage'], 0.)
        self.assertLess(rows[1]['advantage'], 0.)
        zeros = [dict(text='Answer: 13') for _ in range(4)]
        self.assertFalse(verify_group(zeros, TASKS[0]))
        self.assertEqual([row['advantage'] for row in zeros], [0., 0., 0., 0.])
        with self.assertRaises(ValueError):
            verify_group(rows[:3], TASKS[0])

    def test_policy_and_terminal_token_are_checked(self):
        p = Policy(1, 'base', 'a')
        row = dict(policy=p.receipt(), generated_ids=[3, 9], behavior_logp=[-.3, -.5], truncated=False)
        validate_row(row, p, {9}, 8)
        validate_row(dict(row, generated_ids=[3, 4], truncated=True), p, {9}, 2)
        for changes in (dict(truncated=True), dict(generated_ids=[9, 3]), dict(behavior_logp=[-.3]),
                        dict(policy=Policy(0, 'base', 'a').receipt())):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_row(dict(row, **changes), p, {9}, 8)

    def test_order_parser_accepts_only_a_marked_terminal_integer(self):
        self.assertEqual(equation_answer('Answer: 5 + 3 × 4 = 5 + 12 = 17'), 17)
        self.assertEqual(equation_answer('Answer: 8 - 12 = -4'), -4)
        self.assertIsNone(equation_answer('5 + 3 × 4 = 17'))
        self.assertIsNone(equation_answer('Answer: guess = 17'))
        self.assertIsNone(equation_answer('Answer: 5 + 3 × 4 = 17 I think'))
        rows = [dict(text=x) for x in ('Answer: 5 + 3 × 4 = 17', 'Answer: 17',
                                      'Answer: 5 + 3 × 4 = 32', 'unnamed 17')]
        self.assertTrue(verify_group(rows, ORDER_TASKS[0], equations=True))
        self.assertEqual([row['reward'] for row in rows], [1, 1, 0, 0])
        self.assertFalse(verify_group([dict(text='Answer: 5 + 3 × 4 = 17') for _ in rows], ORDER_TASKS[0]))


class ReplayTests(unittest.TestCase):
    def test_causal_alignment_for_full_and_cached(self):
        class CumulativeModel:
            def __call__(self, input_ids, attention_mask, use_cache, past_key_values=None):
                previous = torch.zeros((len(input_ids), 1)) if past_key_values is None else past_key_values
                sequence = input_ids.cumsum(dim=-1) + previous
                return SimpleNamespace(logits=sequence.unsqueeze(-1), past_key_values=sequence[:, -1:])

        ids = torch.tensor([[1, 2, 3, 4, 5], [5, 1, 3, 5, 8]])
        expected = torch.tensor([[[3.], [6.], [10.]], [[6.], [9.], [14.]]])
        torch.testing.assert_close(full(CumulativeModel(), ids, 2, 3), expected)
        torch.testing.assert_close(cached(CumulativeModel(), ids, 2, 3), expected)

    def test_archived_seed_and_actual_token_location(self):
        prior = V2 / 'phase4b/evidence/phase4b-local-v1-rank8'
        if not (prior / 'generate-smoke/serial.json').exists():
            self.skipTest('Run archive validation from the repository checkout')
        from tempfile import TemporaryDirectory
        from shutil import copyfile
        with TemporaryDirectory() as directory:
            paths = Path(directory)
            copyfile(prior / 'generate-smoke/serial.json', paths / 'serial.json')
            copyfile(prior / 'score-smoke/numerics.json', paths / 'numerics.json')
            rows, suspect, result = replay_rows(paths)
        self.assertEqual(rows[suspect]['generated_ids'][2], 7138)
        self.assertGreater(result['max_error'], .05)


if __name__ == '__main__':
    unittest.main()
