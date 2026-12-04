"""Freeze the HF FP32 arithmetic bank and seeded request schedule."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path


VERSION = "hf-arithmetic-calculation-v3"
SEEDS = (84121, 84143, 84163)
FAMILIES = ("modular", "precedence", "signed_fraction", "linear_equation")
INSTRUCTION = "Give your final answer as Answer: followed by an integer or fraction."


def derived_seed(*parts):
    data = json.dumps([VERSION, *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big") % (2**63 - 1)


def number(identity, label, start, stop):
    return start + derived_seed(identity, label) % (stop - start + 1)


def task(identity, family, level):
    def draw(label, start, stop):
        return number(identity, label, start, stop)

    if family == "modular":
        a, b = draw("a", 12, 79), draw("b", 17, 81)
        m = draw("m", 7, 19)
        if level == 1:
            a, b = sorted((a, b))
            return f"What is the least nonnegative remainder of {a} + {b} modulo {m}?", Fraction((a+b) % m)
        c = draw("c", 3, 12)
        return f"What is the least nonnegative remainder of {a} * {c} - {b} modulo {m}?", Fraction((a*c-b) % m)
    if family == "precedence":
        a, b, c = draw("a", 3, 18), draw("b", 3, 17), draw("c", 3, 9)
        if level == 1:
            return f"Compute {a} - {b} * {c}.", Fraction(a-b*c)
        d, e = draw("d", 3, 11), draw("e", 3, 9)
        return f"Compute ({a} - {b}) * ({c} + {d}) - {e}^2.", Fraction((a-b)*(c+d)-e**2)
    if family == "signed_fraction":
        a, b, c, d = draw("a", 2, 13), draw("b", 3, 17), draw("c", 2, 13), draw("d", 4, 19)
        if level == 1:
            return f"Compute -{a}/{b} + {c}/{b}.", Fraction(c-a, b)
        e = draw("e", 2, 9)
        return f"Compute (-{a}/{b} + {c}/{d}) / {e}.", (Fraction(-a,b) + Fraction(c,d)) / e
    if family == "linear_equation":
        a, b = draw("a", 2, 13), draw("b", 2, 19)
        c = draw("c", -30, 30)
        if level == 1:
            return f"Solve for x over the rationals: {a}x - {b} = {c}.", Fraction(c+b,a)
        # This construction always has a unique solution.
        d, e = a + draw("d", 2, 8), draw("e", 2, 19)
        return f"Solve for x over the rationals: {a}(x - {b}) = {d}x + ({c} - {e}).", Fraction(c-e+a*b,a-d)
    raise ValueError("Unknown arithmetic family")


def build():
    banks = {key: [] for key in ("development", "training", "held_out")}
    seen = set()
    evaluation = {"greedy": [], "sampled": []}
    for split, count in zip(banks, (4, 24, 12), strict=True):
        for family in FAMILIES:
            for level in (1, 2):
                for index in range(count):
                    identity = f"{split}-{family}-{level}-{index:02}"
                    for attempt in range(1000):
                        question, answer = task(f"{identity}-{attempt}", family, level)
                        if question not in seen:
                            break
                    else:
                        raise ValueError(f"Failed to produce a unique question for {identity}")
                    seen.add(question)
                    banks[split].append(dict(id=identity, family=family, level=level, question=question,
                                             answer_numerator=answer.numerator,
                                             answer_denominator=answer.denominator))
                    if split == "held_out":
                        evaluation["greedy"].append(dict(id=identity, seed=derived_seed("greedy", identity)))
                        if index < 4:
                            evaluation["sampled"].append(dict(
                                id=identity, seeds=[derived_seed("evaluation", identity, draw) for draw in range(2)]))

    calibration = [{"id": row["id"], "seeds": [derived_seed("development", row["id"], draw)
                                               for draw in range(4)]} for row in banks["development"]]
    training = {}
    for seed in SEEDS:
        # Each eight-question wave visits all family/level cells once.
        cells = {f"{family}-{level}": sorted(
            [row["id"] for row in banks["training"] if (row["family"], row["level"]) == (family, level)],
            key=lambda key: derived_seed("order", seed, key))
                 for family in FAMILIES for level in (1, 2)}
        schedule = [identity for wave in zip(*cells.values(), strict=True) for identity in wave]
        training[str(seed)] = [{"id": identity, "seeds": [derived_seed("train", seed, identity, draw)
                                                          for draw in range(4)]} for identity in schedule]
    return dict(version=VERSION, instruction=INSTRUCTION, training_seeds=SEEDS,
                banks=banks, calibration=calibration, training=training, evaluation=evaluation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes((json.dumps(build(), indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
