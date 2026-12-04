"""Frozen Phase 5B limits, development grading and admission."""

from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys


V2 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(V2 / "phase4d"), str(V2 / "phase5a")]
from arithmetic_v1 import grade


VERSION = "phase5b-hf-fp32-feasibility-v1"
MANIFEST = V2 / "phase5a" / "hf_arithmetic_bank_v3.json"
MANIFEST_SHA = "919a0d1b8a3d3b6c82a22bedb6e1710ff374577e856dcddcf93a0360fd8b9b70"
SEED = 84121
CAPS = (32, 48, 64)
DEVELOPMENT_GROUPS = 32
GROUP = 4
CALIBRATION_TOKENS = DEVELOPMENT_GROUPS * GROUP * sum(CAPS)
WALL_SECONDS = 90 * 60
MAX_TRIAL_TOKENS = 170_000


def manifest():
    raw = MANIFEST.read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Frozen manifest bytes differ")
    original = json.loads(raw)
    return {
        "instruction": original["instruction"],
        "development": {row["id"]: row for row in original["banks"]["development"]},
        "training": {row["id"]: row for row in original["banks"]["training"]},
        "calibration": original["calibration"],
        "train_schedule": original["training"][str(SEED)],
    }


def grade_answer(row, task):
    answer = Fraction(task["answer_numerator"], task["answer_denominator"])
    outcome = grade(row["text"], answer)
    row.update(grading=asdict(outcome), reward=int(outcome.correct))


def grade_group(rows, task):
    if len(rows) != GROUP:
        raise ValueError("Incomplete reward group")
    for row in rows:
        grade_answer(row, task)
    return len({row["reward"] for row in rows}) > 1


def summarize_groups(groups):
    responses = [row for group in groups for row in group["rows"]]
    return dict(groups=len(groups), responses=len(responses),
                informative=sum(group["mixed"] for group in groups),
                correct=sum(row["grading"]["correct"] for row in responses),
                parseable=sum(row["grading"]["status"] == "parsed" for row in responses),
                compliant=sum(row["grading"]["compliant"] for row in responses),
                cap_stops=sum(row["truncated"] for row in responses),
                tokens=sum(len(row["generated_ids"]) for row in responses))


def select_cap(cells):
    """Require all frozen panels before selecting even a passing smaller cap."""
    if sorted(cell["cap"] for cell in cells) != list(CAPS):
        raise ValueError("Calibration requires all three panels")
    for cell in cells:
        if cell["groups"] != DEVELOPMENT_GROUPS or cell["responses"] != DEVELOPMENT_GROUPS * GROUP:
            raise ValueError("Calibration panel is incomplete")
        cell["criteria"] = dict(informative=cell["informative"] >= 8,
                                parseable=4 * cell["parseable"] >= 3 * cell["responses"],
                                cap_stops=4 * cell["cap_stops"] <= cell["responses"])
        cell["passed"] = all(cell["criteria"].values())
    return min((cell["cap"] for cell in cells if cell["passed"]), default=None)


def token_admission(charged, worst_case, ceiling):
    if worst_case <= 0 or charged < 0 or charged + worst_case > ceiling:
        raise RuntimeError("Generation admission exceeds the frozen token allowance")
