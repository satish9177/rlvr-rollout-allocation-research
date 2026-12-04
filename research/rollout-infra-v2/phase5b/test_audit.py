import json
from pathlib import Path
import unittest

from audit_calibration import audit


EVIDENCE = Path(__file__).resolve().parent / "evidence" / "phase5b-calibration-003"


class CalibrationEvidenceTests(unittest.TestCase):
    def test_independent_replay_agrees_with_published_audit(self):
        expected = json.loads((EVIDENCE / "audit.json").read_text(encoding="utf-8"))
        observed = audit(EVIDENCE / "calibration")
        self.assertEqual(observed, expected)
        self.assertEqual(sum(panel["groups"] for panel in observed["panels"]), 96)
        self.assertEqual(sum(panel["responses"] for panel in observed["panels"]), 384)
        self.assertLessEqual(observed["max_capture_comparison_error"], 1e-5)


if __name__ == "__main__":
    unittest.main()
