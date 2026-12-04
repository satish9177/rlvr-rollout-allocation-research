"""Adversarial CPU tests for the V2 statement verifier, frozen before any V2 generation."""

from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'phase4d'), str(Path(__file__).resolve().parent)]
from arithmetic_v2 import grade  # noqa: E402


class StatementVerifier(unittest.TestCase):
    def check(self, text, expected, status, correct=None):
        result = grade(text, Fraction(expected))
        self.assertEqual(result.status, status, (text, result))
        if correct is not None:
            self.assertEqual(result.correct, correct, (text, result))

    def test_true_statement_chains(self):
        self.check('Answer: 52 + 68 = 120. 120 modulo 18 = 12.', 12, 'parsed', True)
        self.check('Answer: 52 + 68 = 120, and 120 modulo 18 is 12 (since 18*6=108 and 120-108=12). '
                   'So the least nonnegative remainder is 12.', 12, 'parsed', True)
        self.check('Answer: 68 + 69 = 137, 137 modulo 9 is 137 - 9*15 = 137 - 135 = 2. '
                   'So the least nonnegative remainder is 2. Answer: 2.', 2, 'parsed', True)
        self.check('Answer: 137 ≡ 2 (mod 9)', 2, 'parsed', True)
        self.check('Answer: -3 mod 5 = 2', 2, 'parsed', True)
        self.check('Answer: x = 3/2', '3/2', 'parsed', True)
        self.check('Answer: 3/4 = 0.75', '3/4', 'parsed', True)
        self.check('Answer: 1,000', 1000, 'parsed', True)
        self.check('Answer: the remainder is 12', 12, 'parsed', True)
        self.check('Answer: 12, 12', 12, 'parsed', True)

    def test_harmless_formatting(self):
        self.check('Answer: <18>.', 18, 'parsed', True)
        self.check('Answer: <17/3>.', '17/3', 'parsed', True)
        self.check('Answer: 16 - 6 * 5. An exact fraction is allowed.', -14, 'parsed', True)
        self.check('Answer: $\\frac{9}{1}$', 9, 'parsed', True)
        self.check('Answer: **-7/12**', '-7/12', 'parsed', True)
        self.check('Answer: \\boxed{5}', 5, 'parsed', True)
        self.check('Working first.\nAnswer: 7', 7, 'parsed', True)
        self.check('Answer: 7.0000000', 7, 'parsed', True)

    def test_wrong_but_well_formed_is_parsed_incorrect(self):
        self.check('Answer: 65.', 12, 'parsed', False)
        self.check('Answer: 0.333333', '1/3', 'parsed', False)
        self.check('Answer: 137 ≡ 11 (mod 9)', 2, 'parsed', False)

    def test_false_statements_are_rejected(self):
        self.check('Answer: 68 + 69 = 137, 137 mod 9 = 6.', 6, 'invalid')
        self.check('Answer: 120 modulo 18 = 12 = 13', 13, 'invalid')
        self.check('Answer: 12 (since 18*6=100)', 12, 'invalid')
        self.check('Answer: 137 ≡ 3 (mod 9)', 3, 'invalid')
        self.check('Answer: 52 + 68 = 121. 120 modulo 18 = 12.', 12, 'invalid')

    def test_ambiguity_and_extraction_are_rejected(self):
        self.check('Answer: 12 or 13', 12, 'invalid')
        self.check('Answer: 5 apples', 5, 'invalid')
        self.check('I think it is 12', 12, 'invalid')
        self.check('The sum is 120.\nThe remainder is 12.', 12, 'missing')
        self.check('Answer: <3><1/17>', '31/17', 'invalid')
        self.check('Answer: 12 An exact fraction is allowed', 12, 'invalid')
        self.check('Answer: 2.5 mod 2 = 0.5', '1/2', 'invalid')
        self.check('Answer: 7 mod 0 = 7', 7, 'invalid')
        self.check('Answer: 120 mod 18 mod 5', 2, 'invalid')
        self.check('Answer: 1 2', 12, 'invalid')
        self.check('Answer: y = 3', 3, 'invalid')
        self.check('Answer: 3/0', 0, 'invalid')

    def test_contradictions_are_rejected(self):
        self.check('Answer: 12. Answer: 13.', 12, 'contradictory')
        self.check('Answer: 12, 13', 12, 'contradictory')
        self.check('Answer: the remainder is 12. 13', 13, 'contradictory')

    def test_missing_and_limits(self):
        self.check('Step 1: add.\nStep 2: divide', 1, 'missing')
        self.check('Answer: ' + '1+' * 3000 + '1', 1, 'too-long')
        self.check('Answer: An exact fraction is allowed.', 1, 'missing')


if __name__ == '__main__':
    unittest.main()
