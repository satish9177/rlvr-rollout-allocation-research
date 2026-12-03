from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

import torch

from collector import Group, Prompt
from grpo_update import clipped_objective, compute_group_advantages, parameter_delta_norm, update
from rollout_policy import Response, score_response


class TablePolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor(0.0))
        self.config = SimpleNamespace(attention_dropout=0.0)

    def forward(self, input_ids, attention_mask, use_cache):
        row = torch.stack((self.theta * 0, self.theta))
        return SimpleNamespace(logits=row.expand(*input_ids.shape, 2))


def example_groups():
    prompt = Prompt('mixed', 'Level 3', '#### 1', (0, 0))

    def response(ids):
        return Response(ids, '', False, (-math.log(2),) * len(ids), 2)

    mixed = Group(prompt, tuple(map(response, [(1, 1, 1), (1,), (0, 0), (0,)])), (1, 1, 0, 0))
    homogeneous = Group(prompt, (response((0,)),) * 4, (0, 0, 0, 0))
    return mixed, homogeneous


class MathTests(unittest.TestCase):
    def test_population_normalization(self):
        advantages = compute_group_advantages([1, 0, 0, 0])
        for actual, expected in zip(advantages, [math.sqrt(3)] + [-1 / math.sqrt(3)] * 3):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertAlmostEqual(sum(advantages), 0)
        self.assertAlmostEqual(sum(a * a for a in advantages) / 4, 1, places=6)
        self.assertEqual(compute_group_advantages([1] * 4), [0.0] * 4)

    def test_clip_both_advantage_signs_and_gradients(self):
        positive_ratios = torch.tensor([0.5, 1.0, 1.5]).log().requires_grad_()
        negative_ratios = positive_ratios.detach().clone().requires_grad_()
        positive = clipped_objective(positive_ratios, 1.0, 0.2)
        negative = clipped_objective(negative_ratios, -1.0, 0.2)
        torch.testing.assert_close(positive, torch.tensor([0.5, 1.0, 1.2]))
        torch.testing.assert_close(negative, torch.tensor([-0.8, -1.0, -1.5]))
        (positive.sum() + negative.sum()).backward()
        torch.testing.assert_close(positive_ratios.grad, torch.tensor([0.5, 1.0, 0.0]))
        torch.testing.assert_close(negative_ratios.grad, torch.tensor([0.0, -1.0, -1.5]))
        self.assertLess(clipped_objective(torch.tensor(12.0), -1.0, 0.2).item(), -math.exp(11))

    def test_scoring_aligns_last_prompt_and_response_logits_only(self):
        model = TablePolicy()
        logits = torch.tensor([[[30., -30.], [0., math.log(3)], [math.log(3), 0.], [-30., 30.]]])
        model.forward = lambda **kwargs: SimpleNamespace(logits=logits)
        logp, entropy = score_response(model, (0, 0), (1, 0), entropy=True)
        torch.testing.assert_close(logp, torch.full((2,), math.log(0.75)))
        self.assertAlmostEqual(entropy, -2 * (0.75 * math.log(0.75) + 0.25 * math.log(0.25)), places=6)

    def test_response_token_mean_includes_homogeneous_tokens(self):
        model = TablePolicy()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
        stats = update(model, optimizer, example_groups(), policy_version=2, logprob_atol=1e-6, ppo_epochs=1)
        expected = 0.2 * 0.5 * 7 / 11
        self.assertAlmostEqual(model.theta.item(), expected, places=6)
        self.assertAlmostEqual(stats['trainable_parameter_delta_l2'], expected, places=6)
        self.assertEqual((stats['response_tokens'], stats['active_response_tokens']), (11, 7))
        self.assertAlmostEqual(stats['generation_train_mean_ratio'], 1.0)

    def test_delta_is_nonzero_when_parameter_norm_is_unchanged(self):
        before = [torch.tensor([3., 4.]), torch.tensor([1.])]
        after = [torch.tensor([4., 3.]), torch.tensor([3.])]
        self.assertEqual(before[0].norm(), after[0].norm())
        self.assertAlmostEqual(parameter_delta_norm(after[:1], before[:1]), math.sqrt(2))
        self.assertAlmostEqual(parameter_delta_norm(after, before), math.sqrt(6))

    def test_empty_and_homogeneous_batches_do_not_step(self):
        model = TablePolicy()
        optimizer = torch.optim.AdamW(model.parameters())
        for groups in ([], example_groups()[1:]):
            stats = update(model, optimizer, groups, policy_version=2, logprob_atol=1e-6)
            self.assertEqual((stats['optimizer_steps'], stats['trainable_parameter_delta_l2']), (0, 0))
            self.assertFalse(optimizer.state)

    def test_stale_or_mismatched_batch_fails_before_any_optimizer_mutation(self):
        model = TablePolicy()
        optimizer = torch.optim.AdamW(model.parameters())
        mixed, homogeneous = example_groups()
        last = homogeneous.responses[-1]
        cases = [
            (replace(last, policy_version=1), 'Stale'),
            (replace(last, old_logprobs=(-4.0,)), 'Generation/train'),
            (replace(last, old_logprobs=(float('nan'),)), 'Invalid sampled'),
            (replace(last, old_logprobs=()), 'Invalid sampled'),
        ]
        for bad, message in cases:
            with self.subTest(message=message):
                invalid = replace(homogeneous, responses=homogeneous.responses[:-1] + (bad,))
                with self.assertRaisesRegex(RuntimeError, message):
                    update(model, optimizer, (mixed, invalid), policy_version=2, logprob_atol=1e-6)
                self.assertFalse(optimizer.state)
                self.assertIsNone(model.theta.grad)
                self.assertEqual(model.theta.item(), 0)

    def test_ppo_reuses_snapshot_across_inner_epochs_only(self):
        model = TablePolicy()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
        groups = example_groups()
        result = update(model, optimizer, groups, policy_version=2, logprob_atol=1e-6)
        self.assertEqual(result['optimizer_steps'], 2)
        self.assertGreater(result['approx_kl_active'], 0)
        with self.assertRaisesRegex(RuntimeError, 'Stale'):
            update(model, optimizer, groups, policy_version=3, logprob_atol=1e-6)

    def test_mean_probability_error_gate_rejects_consistent_drift(self):
        model = TablePolicy()
        optimizer = torch.optim.AdamW(model.parameters())
        mixed, _ = example_groups()
        original = mixed.responses[-1]
        drifted = replace(original, old_logprobs=(original.old_logprobs[0] - 0.03,))
        invalid = replace(mixed, responses=mixed.responses[:-1] + (drifted,))
        with self.assertRaisesRegex(RuntimeError, 'mean 0.03'):
            update(model, optimizer, [invalid], policy_version=2, logprob_atol=0.05)
        self.assertFalse(optimizer.state)
