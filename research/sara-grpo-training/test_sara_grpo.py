"""CPU unit tests for SARA GRPO core math, masking, selection rules, and data disjointness."""
import json
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path('research/sara-grpo-training').resolve()))
from grpo_core import beta_mixed_prob, build_response_batch, compute_group_advantages, grpo_clipped_loss


class SaraGrpoTests(unittest.TestCase):
    def test_group_advantages_invariants(self):
        self.assertEqual(compute_group_advantages([0.0, 0.0, 0.0, 0.0]), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(compute_group_advantages([1.0, 1.0, 1.0, 1.0]), [0.0, 0.0, 0.0, 0.0])
        adv = compute_group_advantages([1.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(sum(adv), 0.0, places=6)
        self.assertGreater(adv[0], 0.0)
        self.assertTrue(all(x < 0.0 for x in adv[1:]))

    def test_response_mask_excludes_prompt_and_padding(self):
        inp, am, rm = build_response_batch([[10, 11, 12], [10, 11]], [[20, 21, 99], [30, 99]], pad_token_id=0, device=torch.device('cpu'))
        # Seq 0: len(p)=3, len(r)=3 -> full len=6, target positions 3,4,5 predicted by logits 2,3,4
        self.assertEqual(rm[0].tolist(), [0.0, 0.0, 1.0, 1.0, 1.0])
        # Seq 1: len(p)=2, len(r)=2 -> full len=4, padded to 6 -> target positions 2,3 predicted by logits 1,2; positions 3,4 are pad!
        self.assertEqual(rm[1].tolist(), [0.0, 1.0, 1.0, 0.0, 0.0])
        self.assertEqual(am[1].tolist(), [1, 1, 1, 1, 0, 0])

    def test_clipped_loss_ignores_prompt_positions(self):
        rm = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        old_lp = torch.tensor([[-1.0, -2.0, -0.5, -0.4]])
        new_lp = torch.tensor([[-5.0, -9.0, -0.5, -0.4]], requires_grad=True)
        loss, st = grpo_clipped_loss(new_lp, old_lp, rm, torch.tensor([1.0]), clip_eps=0.2)
        loss.backward()
        self.assertEqual(new_lp.grad[0, 0].item(), 0.0)
        self.assertEqual(new_lp.grad[0, 1].item(), 0.0)
        self.assertNotEqual(new_lp.grad[0, 2].item(), 0.0)
        self.assertAlmostEqual(st['max_abs_logdiff'], 0.0, places=6)

    def test_sara_n23_stopping_boundaries(self):
        self.assertAlmostEqual(beta_mixed_prob([0, 0], 4), 0.40, places=9)
        self.assertAlmostEqual(beta_mixed_prob([1, 1], 4), 0.40, places=9)
        self.assertAlmostEqual(beta_mixed_prob([0, 0, 0], 4), 0.20, places=9)
        self.assertAlmostEqual(beta_mixed_prob([1, 1, 1], 4), 0.20, places=9)
        self.assertEqual(beta_mixed_prob([0, 1], 4), 1.0)
        self.assertEqual(beta_mixed_prob([0, 0, 1], 4), 1.0)

    def test_manifest_zero_overlap_with_prior_studies(self):
        prior = json.loads(Path('research/hard-math/manifest.json').read_text())
        prior_ids = {r['id'] for r in prior['splits']['smoke']} | {r['id'] for r in prior['splits']['validation']}
        new_m = json.loads(Path('research/sara-grpo-training/manifest.json').read_text())
        tr = {r['id'] for r in new_m['splits']['train']}
        ev = {r['id'] for r in new_m['splits']['eval']}
        self.assertEqual(len(tr), 500)
        self.assertEqual(len(ev), 100)
        self.assertFalse(tr & ev)
        self.assertFalse(tr & prior_ids)
        self.assertFalse(ev & prior_ids)


if __name__ == '__main__':
    unittest.main()
