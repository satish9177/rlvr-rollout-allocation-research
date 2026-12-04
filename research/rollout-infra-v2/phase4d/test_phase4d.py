"""Independent reward-contract, frozen assignment and paired-panel invariants."""

from fractions import Fraction
import json
from pathlib import Path
import re
import unittest

from arithmetic_v1 import expression, grade

HERE = Path(__file__).resolve().parent


class ArithmeticTests(unittest.TestCase):
    def test_accepts_equivalent_formats_separately_from_compliance(self):
        for text in ('Answer: 1/2', '**Answer:** **0.50**.', 'Final answer: 2/4!', '\\boxed{0.5}',
                     'Answer: 3 × (2 + 1) / 18 = .5', 'We can divide both sides.\nAnswer: `1/2`',
                     'the answer is 1/2', '## Reasoning\nI computed it.\n**Answer: ½**',
                     'Answer: \\boxed{\\frac{2}{4}}', 'Answer: *1/2*', '```text\nAnswer: 1/2\n```'):
            with self.subTest(text=text):
                self.assertTrue(grade(text, '1/2').correct)
                self.assertEqual(grade(text, '1/2').compliant, text == 'Answer: 1/2')
        self.assertEqual(expression('1,234.5 - 234.5'), Fraction(1000))
        self.assertEqual(expression('24 ÷ 3 ÷ 2'), Fraction(4))

    def test_wrong_answers_can_parse_and_comply(self):
        row = grade('Answer: 18', '17')
        self.assertEqual((row.status, row.value, row.correct, row.compliant), ('parsed', '18', False, True))

    def test_false_positives_and_ambiguous_alternatives(self):
        for text in ('I saw 17 in the question.', 'Answer: 1 7', 'Answer: 16 or 17', 'Answer: 16/0',
                     'Answer: 7 + 9 = 17', 'Answer: [17]', 'Answer: 17, 18', 'Answer: 17 kg',
                     'Answer: 17\nActually it is 18.', 'Answer: 17\n18', 'Answer: 17\nAnswer: 18',
                     'Answer: 18\n\\boxed{17}', '\\boxed{18} and \\boxed{17}',
                     'Answer: 17 +', 'Reasoning: x=17\nI can guess later.'):
            with self.subTest(text=text):
                self.assertFalse(grade(text, 17).correct)
        self.assertEqual(grade('Answer: 17\nFinal answer: 18', 17).status, 'contradictory')
        self.assertTrue(grade('Answer: 17\nFinal answer: 34 / 2', 17).correct)


class ManifestTests(unittest.TestCase):
    def test_arithmetic_splits_and_training_seed_namespaces_are_disjoint(self):
        m = json.loads((HERE / 'learning_manifest.json').read_text(encoding='utf-8'))
        sizes = {name: len(rows) for name, rows in m['banks'].items()}
        self.assertEqual(sizes, {'dev': 16, 'train': 32, 'eval': 24})
        tasks = [row for bank in m['banks'].values() for row in bank]
        self.assertEqual(len({r['question'] for r in tasks}), len(tasks))
        self.assertEqual(len({r['id'] for r in tasks}), len(tasks))
        seeds = [s for r in m['development'] for s in r['seeds']]
        for plan in m['training']:
            seeds.extend(s for r in plan['groups'] for s in r['seeds'])
        for row in m['evaluation']:
            seeds.extend([row['greedy_seed'], *row['sampled_seeds']])
        self.assertEqual(len(set(seeds)), len(seeds))

    def test_alignment_width_lengths_and_seeds_are_balanced(self):
        from collections import Counter
        m = json.loads((HERE / 'alignment_manifest.json').read_text(encoding='utf-8'))
        bands = {r['id']: r['band'] for r in m['prompts']}
        seeds = []
        for panel in m['panels']:
            rows = panel['requests']
            self.assertEqual(Counter((r['width'], bands[r['prompt']]) for r in rows),
                             {(1, 'short'): 16, (1, 'long'): 16, (4, 'short'): 16, (4, 'long'): 16})
            seeds.extend(r['seed'] for r in rows)
        self.assertNotIn(m['barrier_seed'], seeds)
        self.assertEqual(len(set(seeds)), 128)

    def test_answer_only_refinement_changes_only_the_declared_instruction(self):
        original = json.loads((HERE / 'learning_manifest.json').read_text(encoding='utf-8'))
        changed = json.loads((HERE / 'learning_manifest_answer_v2.json').read_text(encoding='utf-8'))
        self.assertNotEqual(original.pop('protocol'), changed.pop('protocol'))
        self.assertNotEqual(original.pop('prompt_suffix'), changed.pop('prompt_suffix'))
        self.assertEqual(original, changed)

    def test_all_frozen_gold_values_match_their_questions(self):
        manifest = json.loads((HERE / 'learning_manifest.json').read_text(encoding='utf-8'))
        for split in manifest['banks'].values():
            for task in split:
                question = task['question']
                numbers = [int(n) for n in re.findall(r'[0-9]+', question)]
                if task['family'] == 'story':
                    actual = sum(numbers) if task['difficulty'] == 'easy' else numbers[0]*numbers[1]-numbers[2]
                else:
                    equation = question.removeprefix('Compute ').split(' using ')[0].removesuffix(' exactly.').rstrip('.')
                    actual = expression(equation)
                with self.subTest(task=task['id']):
                    self.assertEqual(actual, Fraction(task['answer']))
