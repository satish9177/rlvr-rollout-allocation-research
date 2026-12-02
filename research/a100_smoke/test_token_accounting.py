"""Targeted EOS, padding, and cap checks for the smoke record builder."""
import unittest
import torch
from benchmark import finish_record


class Tokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return '#### 1'


class TokenAccountingTests(unittest.TestCase):
    def setUp(self):
        self.item = {'id': 'abc', 'answer': '#### 1'}
        self.tokenizer = Tokenizer()

    def record(self, ids):
        return finish_record(self.item, 0, torch.tensor(ids), self.tokenizer, {9})

    def test_eos_and_padding(self):
        record = self.record([5, 9, 9, 9])
        self.assertEqual(record['generated_tokens'], 2)
        self.assertFalse(record['truncated'])
        self.assertTrue(record['correct'])

    def test_cap_without_eos(self):
        record = self.record([5] * 512)
        self.assertEqual(record['generated_tokens'], 512)
        self.assertTrue(record['truncated'])

    def test_eos_at_cap_is_not_truncated(self):
        record = self.record([5] * 511 + [9])
        self.assertEqual(record['generated_tokens'], 512)
        self.assertFalse(record['truncated'])


if __name__ == '__main__':
    unittest.main()
