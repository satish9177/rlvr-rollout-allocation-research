import unittest
import torch
from sampling_contract import TRAIN_SAMPLING, EVAL_SAMPLING, chosen_logprobs, compare_chosen_logprobs

class SamplingContractTests(unittest.TestCase):
    def test_train_full_support_config(self):
        self.assertEqual((TRAIN_SAMPLING['temperature'], TRAIN_SAMPLING['top_p'], TRAIN_SAMPLING['top_k']), (1.,1.,0))
        self.assertEqual(EVAL_SAMPLING['top_k'], 20)
    def test_equal_logits_pass(self):
        x = torch.tensor([[1.,2.,3.],[3.,2.,1.]])
        ids = torch.tensor([2,0])
        p = chosen_logprobs(x, ids)
        self.assertTrue(compare_chosen_logprobs(p,p)['passed'])
    def test_temperature_mismatch_fails(self):
        x = torch.tensor([[0.,1.,2.]])
        ids = torch.tensor([2])
        self.assertFalse(compare_chosen_logprobs(chosen_logprobs(x/.7,ids), chosen_logprobs(x,ids))['passed'])
    def test_topk_mismatch_fails(self):
        x = torch.tensor([[0.,1.,2.]])
        ids = torch.tensor([2])
        filtered = torch.tensor([[float('-inf'),float('-inf'),2.]])
        self.assertFalse(compare_chosen_logprobs(chosen_logprobs(filtered,ids), chosen_logprobs(x,ids))['passed'])
    def test_nonfinite_rejected(self):
        self.assertFalse(compare_chosen_logprobs(torch.tensor([float('-inf')]), torch.tensor([-1.]))['passed'])
    def test_shape_rejected(self):
        with self.assertRaises(ValueError):
            chosen_logprobs(torch.ones(2,3),torch.tensor([1]))

if __name__ == '__main__':
    unittest.main()
