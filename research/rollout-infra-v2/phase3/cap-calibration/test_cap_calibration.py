import collections
import hashlib
import json
import unittest
from pathlib import Path

from prepare_plan import file_sha

ROOT = Path('phase2a-repo/research/rollout-infra-v2/phase3/cap-calibration')


class CapPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((ROOT / 'manifest.json').read_text())

    def test_sample_is_fresh_and_balanced(self):
        rows = [self.plan['smoke'], *self.plan['calibration']]
        self.assertEqual(len(self.plan['calibration']), 12)
        self.assertEqual(len({r['id'] for r in rows}), 13)
        self.assertEqual(collections.Counter(r['level'] for r in self.plan['calibration']),
                         {'Level 3': 4, 'Level 4': 4, 'Level 5': 4})

    def test_prompt_ids_and_seeds_are_frozen(self):
        for row in [self.plan['smoke'], *self.plan['calibration']]:
            self.assertEqual(hashlib.sha256(row['question'].strip().encode()).hexdigest(), row['id'])
        for row in self.plan['calibration']:
            self.assertEqual(len(row['sample_seeds']), 4)
            expected = [int.from_bytes(hashlib.sha256(f'{row["id"]}:{j}:phase3-cap-calibration-v1'.encode()).digest()[:4], 'big') for j in range(4)]
            self.assertEqual(row['sample_seeds'], expected)

    def test_local_dataset_and_model_hashes_match(self):
        source = Path('research/hard-math/source')
        for name, expected in self.plan['source_sha256'].items():
            self.assertEqual(file_sha(source / name), expected)
        model = Path('qualia-phase2a/inputs/primary')
        for name, expected in self.plan['model_file_sha256'].items():
            self.assertEqual(file_sha(model / name), expected)
        self.assertEqual(self.plan['policy']['caps'], [256, 512, 1024, 2048])
        self.assertEqual(self.plan['policy']['samples_per_prompt'], 4)


if __name__ == '__main__':
    unittest.main()
