"""Recompute Phase 5B development outcomes from durable rows without a GPU."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from design import CAPS, GROUP, MANIFEST_SHA, grade_group, manifest, select_cap, summarize_groups


def read_rows(path):
    suffix = path.with_suffix(path.suffix + ".gz")
    if suffix.exists():
        with gzip.open(suffix, "rt", encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(out):
    data = manifest()
    calibration = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    design = json.loads((out / "design.json").read_text(encoding="utf-8"))
    prompts = json.loads((out / "development_prompts.json").read_text(encoding="utf-8"))
    require(design["manifest_sha256"] == MANIFEST_SHA, "Manifest provenance differs")
    prompt_bytes = json.dumps(prompts, sort_keys=True, ensure_ascii=False,
                              separators=(",", ":")).encode()
    require(sha256(prompt_bytes).hexdigest() == calibration["prompt_digest"], "Prompt digest differs")
    model_config = (out / "model_generation_config.json").read_bytes()
    environment = json.loads((out / "identity.json").read_text(encoding="utf-8"))
    require(sha256(model_config).hexdigest() == environment["model"]["files"]["generation_config.json"],
            "Pinned generation configuration differs")
    eos = set(json.loads(model_config)["eos_token_id"])
    groups = read_rows(out / "development.jsonl")
    draws = iter(read_rows(out / "draws.jsonl"))
    identity = calibration["policy"]
    cases = []
    breakdown = {}
    generated_ids = {}
    captured_error = 0.0
    prompt_order = data["calibration"]
    require(len(groups) == len(CAPS) * len(prompt_order), "Development groups are incomplete")
    for index, cap in enumerate(CAPS):
        start = index * len(prompt_order)
        matching = groups[start:start + len(prompt_order)]
        for receipt, plan in zip(matching, prompt_order, strict=True):
            task = data["development"][plan["id"]]
            require(receipt["task"] == task and receipt["cap"] == cap, "Question or cap order differs")
            require(len(receipt["rows"]) == GROUP, "Incorrect request count")
            regrade = []
            for draw_index, (row, seed) in enumerate(zip(receipt["rows"], plan["seeds"], strict=True)):
                req = f"cal-{cap}/{task['id']}/{draw_index}"
                require(row["seed"] == seed and row["request_id"] == req
                        and row["prompt_ids"] == prompts[task["id"]] and row["policy"] == identity,
                        f"Frozen request identity differs for {req}")
                require(0 < len(row["generated_ids"]) <= cap and
                        (not row["truncated"] or len(row["generated_ids"]) == cap),
                        f"Length semantics differ for {req}")
                ids = row["generated_ids"]
                did_stop = ids[-1] in eos
                require(not any(token in eos for token in ids[:-1]) and row["truncated"] != did_stop
                        and row["finish_reason"] == ("eos" if did_stop else "cap"),
                        f"Native EOS semantics differ for {req}")
                require(len(row["generated_ids"]) == len(row["behavior_logp"]) == len(row["phase1_logp"]),
                        f"Token probability count differs for {req}")
                error = max(abs(a - b) for a, b in zip(row["behavior_logp"], row["phase1_logp"], strict=True))
                require(error <= 1e-5 and row["capture"]["passed"], f"Sampler capture failed for {req}")
                captured_error = max(captured_error, error)
                raw = {key: value for key, value in row.items() if key not in ("grading", "reward")}
                require(next(draws, None) == raw, f"Raw rollout does not match graded row {req}")
                generated_ids[cap, task["id"], draw_index] = row["generated_ids"]
                regrade.append(raw)
            require(grade_group(regrade, task) == receipt["mixed"] and regrade == receipt["rows"],
                    f"Reward or parser evidence differs for {task['id']}")
        cases.append(dict(cap=cap, **summarize_groups(matching)))
        breakdown[str(cap)] = {
            "by_family": {family: summarize_groups([g for g in matching if g["task"]["family"] == family])
                          for family in sorted({g["task"]["family"] for g in matching})},
            "grading_status": dict(Counter(r["grading"]["status"] for g in matching for r in g["rows"])),
            "grading_by_finish": {
                finish: dict(Counter(r["grading"]["status"] for g in matching for r in g["rows"]
                                     if r["finish_reason"] == finish))
                for finish in ("eos", "cap")
            },
            "generation_s": sum(g["generation_s"] for g in matching),
            "verification_s": sum(g["verification_s"] for g in matching),
            "min_free_device_bytes": min(g["memory"]["free"] for g in matching),
            "peak_allocated_device_bytes": max(g["memory"]["peak_allocated"] for g in matching),
            "peak_reserved_device_bytes": max(g["memory"]["peak_reserved"] for g in matching),
            "min_guest_available_kib": min(g["memory"]["guest_available_kib"] for g in matching),
            "max_worker_rss_kib": max(g["memory"]["peak_rss_kib"] for g in matching),
        }
    require(next(draws, None) is None, "Unexpected additional development draws")
    selected = select_cap(cases)
    require(calibration["selected_cap"] == selected, "Cap selection differs")
    require(calibration["generated_tokens"] == sum(cell["tokens"] for cell in cases), "Token charge differs")
    for recomputed, recorded in zip(cases, calibration["cells"], strict=True):
        require(all(recorded[key] == value for key, value in recomputed.items()), "Panel summary differs")
    prefixes = {}
    for cap in CAPS[:-1]:
        total = len(prompt_order) * GROUP
        matching = 0
        for item in prompt_order:
            for index in range(GROUP):
                small = generated_ids[cap, item["id"], index]
                long = generated_ids[CAPS[-1], item["id"], index]
                matching += small == long[:len(small)]
        prefixes[str(cap)] = {"matching": matching, "compared": total, "against_cap": CAPS[-1]}
    return dict(selected_cap=selected, panels=cases, breakdown=breakdown, prefixes=prefixes,
                max_capture_comparison_error=captured_error)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("calibration", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    result = json.dumps(audit(args.calibration), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_bytes(result.encode())
    else:
        print(result, end="")
