import unittest

from design import CAPS, manifest, grade_group, select_cap, token_admission


def cells():
    return [dict(cap=cap, groups=32, responses=128, informative=8, parseable=96, cap_stops=32)
            for cap in CAPS]


class DesignTests(unittest.TestCase):
    def test_frozen_input_has_all_development_seeds_and_only_pilot_training_schedule(self):
        data = manifest()
        self.assertEqual(len(data["development"]), 32)
        self.assertEqual(len(data["train_schedule"]), 192)
        self.assertEqual(len({seed for item in data["calibration"] for seed in item["seeds"]}), 128)
        self.assertNotIn("held_out", data)

    def test_calibration_requires_all_panels_and_selects_shortest(self):
        panels = cells()
        self.assertEqual(select_cap(panels), 32)
        panels[0]["informative"] = 7
        self.assertEqual(select_cap(panels), 48)
        panels[1]["parseable"] = 95
        self.assertEqual(select_cap(panels), 64)
        panels[2]["cap_stops"] = 33
        self.assertIsNone(select_cap(panels))
        with self.assertRaisesRegex(ValueError, "three panels"):
            select_cap(panels[:-1])
        panels[2]["responses"] = 127
        with self.assertRaisesRegex(ValueError, "incomplete"):
            select_cap(panels)

    def test_grade_distinguishes_math_format_and_homogeneous_groups(self):
        gold = dict(answer_numerator=1, answer_denominator=2)
        rows = [dict(text=text) for text in ("**Answer: 2/4**", "Answer: 1/3",
                                            "Answer: 1/2", "Answer: 1/2\nAnswer: 1")]
        self.assertTrue(grade_group(rows, gold))
        self.assertEqual([row["reward"] for row in rows], [1, 0, 1, 0])
        self.assertEqual([row["grading"]["status"] for row in rows],
                         ["parsed", "parsed", "parsed", "contradictory"])
        self.assertFalse(rows[0]["grading"]["compliant"])
        self.assertFalse(grade_group([dict(text="Answer: 1/3") for _ in range(4)], gold))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            grade_group(rows[:-1], gold)

    def test_group_reserves_full_worst_case(self):
        token_admission(744, 256, 1000)
        with self.assertRaisesRegex(RuntimeError, "allowance"):
            token_admission(745, 256, 1000)


if __name__ == "__main__":
    unittest.main()
