import collections
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path('phase2a-repo/research/rollout-infra-v2/phase3/cap-calibration')
VERSION = 'phase3-cap-calibration-v2-budget-amendment'


class BudgetAmendmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = json.loads((ROOT / 'manifest.json').read_text())
        cls.amended = json.loads((ROOT / 'manifest-budget-v2.json').read_text())
        cls.partial = [json.loads(line) for line in Path('qualia-phase2a/results/phase3-cap-calibration/bank.jsonl').read_text().splitlines() if line]

    def test_balanced_fresh_sample_and_four_draw_groups(self):
        rows = [self.amended['smoke'], *self.amended['calibration']]
        partial_ids = {r['prompt_id'] for r in self.partial}
        self.assertEqual(len(self.amended['calibration']), 6)
        self.assertEqual(len({r['id'] for r in rows}), 7)
        self.assertFalse(partial_ids & {r['id'] for r in rows})
        self.assertEqual(collections.Counter(r['level'] for r in self.amended['calibration']),
                         {'Level 3': 2, 'Level 4': 2, 'Level 5': 2})
        self.assertTrue(all(len(r['sample_seeds']) == 4 for r in self.amended['calibration']))

    def test_ids_and_new_seed_namespace_are_frozen(self):
        original_ids = {r['id'] for r in self.original['calibration']}
        for row in [self.amended['smoke'], *self.amended['calibration']]:
            self.assertIn(row['id'], original_ids)
            self.assertEqual(hashlib.sha256(row['question'].strip().encode()).hexdigest(), row['id'])
        for row in self.amended['calibration']:
            expected = [int.from_bytes(hashlib.sha256(f'{row["id"]}:{j}:{VERSION}'.encode()).digest()[:4], 'big') for j in range(4)]
            self.assertEqual(row['sample_seeds'], expected)

    def test_caps_and_model_snapshot_unchanged(self):
        self.assertEqual(self.amended['policy']['caps'], [256, 512, 1024, 2048])
        self.assertEqual(self.amended['policy']['samples_per_prompt'], 4)
        self.assertEqual(self.amended['model_file_sha256'], self.original['model_file_sha256'])
        self.assertEqual(self.amended['source_sha256'], self.original['source_sha256'])


if __name__ == '__main__':
    unittest.main()
