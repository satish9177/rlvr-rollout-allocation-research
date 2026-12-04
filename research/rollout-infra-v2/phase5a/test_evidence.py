import json
from fractions import Fraction
from math import isclose
from pathlib import Path
import sys
import unittest

from analyze_archives import DIRECT, PROXY, archive, pair, read, summarize, weights
from freeze_hf_bank import FAMILIES, SEEDS, build


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase4d"))
from arithmetic_v1 import grade


class ArchiveTests(unittest.TestCase):
    def assert_same_evidence(self, actual, expected, path="archive"):
        if isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys(), path)
            for key, value in expected.items():
                self.assert_same_evidence(actual[key], value, f"{path}.{key}")
        elif isinstance(expected, list):
            self.assertEqual(len(actual), len(expected), path)
            for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
                self.assert_same_evidence(a, b, f"{path}[{index}]")
        elif isinstance(expected, float):
            # The OS math library can differ in the last bits of exp and fsum.
            self.assertTrue(isclose(actual, expected, rel_tol=1e-13, abs_tol=1e-15), path)
        else:
            self.assertEqual(actual, expected, path)

    def test_weights_and_prefix_accumulation(self):
        weights_out = weights([0, 1])
        self.assertAlmostEqual(weights_out["ess"], 1.6480542737)
        row = dict(id="test", ids=list(range(9)), q=[-1.0]*9, p=[-1.0]*9,
                   raw=[-1.0]*9, finish="cap", excluded_mass=None)
        row["p"][8] -= 0.1
        out = summarize([row], DIRECT, gate=(0.05, 0.02))
        self.assertEqual(out["scored_tokens"], 9)
        self.assertEqual(out["comparison_gate"]["violations"][0]["id"], "test")
        prefix = out["matched_prefix_path_weights"]["8"]
        self.assertEqual(prefix["prefix"]["log_weight"]["mean"], 0)
        self.assertAlmostEqual(prefix["full"]["log_weight"]["mean"], -0.1)
        self.assertEqual(summarize([row], PROXY)["weight_status"], "unverified_behavior_proxy")
        self.assertIsNone(summarize([row], DIRECT, filtered=True)["path_weights"])

    def test_pair_rejects_wrong_tokens_or_missing_request(self):
        row = dict(request_id="a", generated_ids=[42], behavior_logp=[-1.0])
        score = dict(request_id="a", generated_ids=[43], forward=[-1.0])
        fields = dict(ids="generated_ids", q="behavior_logp", p="forward")
        with self.assertRaisesRegex(ValueError, "token IDs"):
            pair([row], [score], **fields)
        with self.assertRaisesRegex(ValueError, "coverage"):
            pair([row], [], **fields)

    def test_archive_reproduces_with_kept_failure(self):
        actual = archive()
        self.assert_same_evidence(actual, read(HERE / "evidence" / "archived_metrics.json.gz"))
        found = [cohort for key, cohort in actual["cohorts"].items()
                 if "phase4e/" in key and key.endswith("#pre-update")]
        self.assertEqual([num["scored_tokens"] for num in found], [250, 250])
        self.assertTrue(all(len(num["comparison_gate"]["violations"]) == 1 for num in found))


class FrozenBankTests(unittest.TestCase):
    def test_frozen_manifest_and_disjoint_schedules(self):
        bank = json.loads(json.dumps(build()))
        self.assertEqual(bank, read(HERE / "hf_arithmetic_bank_v3.json"))
        groups = bank["banks"]
        rows = [row for group in groups.values() for row in group]
        self.assertEqual({key: len(value) for key, value in groups.items()},
                         dict(development=32, training=192, held_out=96))
        self.assertEqual(len(rows), len({row["question"] for row in rows}))
        self.assertEqual(len(rows), len({row["id"] for row in rows}))
        all_training_ids = {row["id"] for row in groups["training"]}
        all_development_ids = {row["id"] for row in groups["development"]}
        all_held_out_ids = {row["id"] for row in groups["held_out"]}
        self.assertEqual({row["id"] for row in bank["calibration"]}, all_development_ids)
        self.assertEqual({row["id"] for row in bank["evaluation"]["greedy"]}, all_held_out_ids)
        sampled = bank["evaluation"]["sampled"]
        self.assertEqual(len(sampled), 32)
        self.assertTrue({row["id"] for row in sampled} <= all_held_out_ids)
        seeds = [value for row in bank["calibration"] for value in row["seeds"]]
        seeds.extend(value for row in sampled for value in row["seeds"])
        seeds.extend(row["seed"] for row in bank["evaluation"]["greedy"])
        for seed in SEEDS:
            schedule = bank["training"][str(seed)]
            self.assertEqual({row["id"] for row in schedule}, all_training_ids)
            seeds.extend(value for row in schedule for value in row["seeds"])
            cell_by_id = {row["id"]: (row["family"], row["level"]) for row in groups["training"]}
            for start in range(0, len(schedule), 8):
                cells = {cell_by_id[row["id"]] for row in schedule[start:start + 8]}
                self.assertEqual(cells, {(family, level) for family in FAMILIES for level in (1, 2)})
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_exact_gold_and_existing_format_independent_verifier(self):
        for rows in build()["banks"].values():
            for row in rows:
                answer = Fraction(row["answer_numerator"], row["answer_denominator"])
                equivalent = f"{answer.numerator * 2}/{answer.denominator * 2}"
                with self.subTest(row=row["id"]):
                    self.assertTrue(grade(f"Answer: {answer}", answer).correct)
                    self.assertTrue(grade(f"**Answer: {equivalent}**.", answer).correct)
                    self.assertFalse(grade(f"Answer: {answer + 1}", answer).correct)
                    self.assertFalse(grade(f"Answer: {answer}\nAnswer: {answer + 1}", answer).correct)


if __name__ == "__main__":
    unittest.main()
