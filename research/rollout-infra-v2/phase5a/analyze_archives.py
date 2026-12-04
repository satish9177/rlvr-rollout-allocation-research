"""Recompute selected-token and path statistics from the existing evidence."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1]
LENGTHS = (8, 32, 128, math.inf)
CONFIDENCE = (0.1, 0.5, 0.9, 0.99, math.inf)
DIRECT = "captured_sampler"
PROXY = "exported_selected_score_without_independent_sampler_capture"


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def distribution(values):
    if not values:
        return None
    ordered = sorted(values)
    percentiles = {}
    for quantile in (0, 0.01, 0.05, 0.5, 0.95, 0.99, 1):
        index = (len(ordered) - 1) * quantile
        lower = int(index)
        fraction = index - lower
        percentiles[str(quantile)] = (
            ordered[lower] * (1 - fraction) + ordered[math.ceil(index)] * fraction
        )
    return {"n": len(values), "mean": fmean(values), "quantiles": percentiles}


def weights(log_weights):
    if not log_weights:
        return None
    maximum = max(log_weights)
    scaled = [math.exp(value - maximum) for value in log_weights]
    ess = math.fsum(scaled) ** 2 / math.fsum(value**2 for value in scaled)
    return {
        "log_weight": distribution(log_weights),
        "weight": distribution([math.exp(value) for value in log_weights]),
        "ess": ess,
        "ess_fraction": ess / len(scaled),
    }


def response(row, scores, ids, q, p, raw=None):
    return {
        "id": row.get("request_id", f"{row.get('question_id', row.get('prompt_id'))}:"
                                     f"{row.get('draw', row.get('rollout'))}:"
                                     f"{row.get('requested_seed', row.get('seed'))}"),
        "finish": row.get("finish_reason", row.get("finish", "cap" if row.get("truncated") else None)),
        "ids": row[ids],
        "q": row[q],
        "p": scores[p],
        "raw": row[raw] if raw else None,
        "excluded_mass": row.get("excluded_raw_mass"),
    }


def pair(rows, scores, **fields):
    indexed = {row["request_id"]: row for row in scores}
    if len(indexed) != len(scores) or len(indexed) != len(rows):
        raise ValueError("Scoring and generation panels have different request coverage")
    if set(indexed) != {row["request_id"] for row in rows}:
        raise ValueError("Scoring and generation request IDs differ")
    for row in rows:
        score = indexed[row["request_id"]]
        for field in ("generated_ids", "token_ids"):
            if field in score and score[field] != row[fields["ids"]]:
                raise ValueError(f"Scored token IDs differ for {row['request_id']}")
    return [response(row, indexed[row["request_id"]], **fields) for row in rows]


def bin_values(pairs, bounds, statistic):
    result = {}
    lower = None
    for upper in bounds:
        values = [value for key, value in pairs
                  if (lower is None or lower < key) and key <= upper]
        if values:
            result[f"{lower}..{upper}"] = statistic(values)
        lower = upper
    return result


def summarize(rows, kind, gate=None, filtered=False):
    tokens, trajectories, omitted, violations = [], [], [], []
    gate_errors, prefixes, removed_mass = [], {}, []
    for row in rows:
        ids, q, p, raw = (row[key] for key in ("ids", "q", "p", "raw"))
        if len(ids) != len(q) or len(ids) != len(p) or (raw is not None and len(raw) != len(ids)):
            raise ValueError(f"Misaligned selected token vector for {row['id']}")
        if not ids or any(value is None or not math.isfinite(value)
                          for values in (q, p, raw or []) for value in values):
            omitted.append(row["id"])
            continue
        errors = [b - a for a, b in zip(q, p, strict=True)]
        path = math.fsum(errors)
        absolute = math.fsum(map(abs, errors))
        trajectories.append((len(ids), path, absolute, row["finish"]))
        for index, (token, score_q, score_p, delta) in enumerate(zip(ids, q, p, errors, strict=True), 1):
            tokens.append({"request": row["id"], "position": index, "token": token,
                           "q": score_q, "p": score_p, "delta": delta, "path_delta": path})
        for length in LENGTHS:
            if len(ids) >= length:
                initial, full = prefixes.setdefault(str(length), ([], []))
                initial.append(math.fsum(errors[:length]))
                full.append(path)
        if raw is not None or gate:
            error = [abs(b - a) for a, b in zip(raw if raw is not None else q, p, strict=True)]
            largest, average = max(error), fmean(error)
            gate_errors.append((largest, average))
            if gate and (largest > gate[0] or average > gate[1]):
                violations.append({"id": row["id"], "maximum": largest, "mean": average})
        if row["excluded_mass"] is not None:
            removed_mass.extend(row["excluded_mass"])
    deltas = [row["delta"] for row in tokens]
    path_logs = [path for _, path, _, _ in trajectories]
    result = {
        "denominator": kind,
        "weight_status": ("invalid_for_full_support_target" if filtered else
                          "unverified_behavior_proxy" if kind == PROXY else "captured_behavior"),
        "omitted_nonfinite_or_empty_responses": omitted,
        "scored_responses": len(trajectories),
        "scored_tokens": len(tokens),
        "token_abs_delta": distribution(list(map(abs, deltas))),
        "response_length": distribution([length for length, _, _, _ in trajectories]),
        "path_abs_delta": distribution(list(map(abs, path_logs))),
        "path_cancellation_fraction": distribution(
            [1 - min(1, abs(path) / absolute) for _, path, absolute, _ in trajectories if absolute]
        ),
        "abs_delta_by_position": bin_values(
            [(row["position"], abs(row["delta"])) for row in tokens], LENGTHS, distribution),
        "abs_delta_by_behavior_confidence": bin_values(
            [(math.exp(row["q"]), abs(row["delta"])) for row in tokens], CONFIDENCE, distribution),
        "abs_path_delta_by_length": bin_values(
            [(length, abs(path)) for length, path, _, _ in trajectories], LENGTHS, distribution),
        "largest_token_outliers": sorted(tokens, key=lambda row: abs(row["delta"]), reverse=True)[:3],
        "largest_path_outliers": sorted(
            [{"id": row["id"], "length": len(row["ids"]),
              "path_delta": math.fsum(b - a for a, b in zip(row["q"], row["p"]))}
             for row in rows if row["id"] not in omitted],
            key=lambda row: abs(row["path_delta"]), reverse=True
        )[:3],
        "token_weights": None if filtered else weights(deltas),
        "path_weights": None if filtered else weights(path_logs),
        "matched_prefix_path_weights": {} if filtered else {
            length: {"prefix": weights(initial), "full": weights(full)}
            for length, (initial, full) in prefixes.items()
        },
    }
    if gate_errors:
        result["comparison_max_per_response"] = distribution([item[0] for item in gate_errors])
        result["comparison_mean_per_response"] = distribution([item[1] for item in gate_errors])
    if gate:
        result["comparison_gate"] = dict(maximum=gate[0], mean=gate[1], violations=violations)
    if removed_mass:
        result["excluded_raw_mass"] = distribution(removed_mass)
    return result


def archive():
    cohorts = {}
    paired_scorers = {}

    def add(path, name, rows, *, kind=DIRECT, gate=None, filtered=False, generation=None):
        key = f"{path.relative_to(ROOT).as_posix()}#{name}"
        if key in cohorts:
            raise ValueError(f"Duplicate cohort {key}")
        cohorts[key] = summarize(rows, kind, gate, filtered)
        if generation and generation != path:
            cohorts[key]["generation_source"] = generation.relative_to(ROOT).as_posix()

    def geometry(name, score1, score4):
        left = {row["id"]: row for row in score1}
        right = {row["id"]: row for row in score4}
        if left.keys() != right.keys():
            raise ValueError("Geometry comparison requires identical requests")
        deltas = []
        for identity, row in left.items():
            other = right[identity]
            if row["ids"] != other["ids"]:
                raise ValueError("Geometry comparison requires identical generated IDs")
            for position, (a, b) in enumerate(zip(row["p"], other["p"], strict=True), 1):
                deltas.append(dict(request=identity, position=position,
                                   token=row["ids"][position - 1], delta_width4_minus_width1=b-a))
        by_abs_delta = sorted(deltas, key=lambda row: abs(row["delta_width4_minus_width1"]), reverse=True)
        paired_scorers[name] = {
            "abs_delta": distribution([abs(row["delta_width4_minus_width1"]) for row in by_abs_delta]),
            "top_outliers": by_abs_delta[:3],
        }

    for pattern in ("evidence/phase_01b_cuda/*/preflight.json",
                    "phase2a/local_evidence/numerics-cuda-smoke/*/preflight.json",
                    "phase2a/qualia_results/numerics/cases/*/preflight.json"):
        for path in sorted(ROOT.glob(pattern)):
            data = read(path)
            runs = [("default", data)] if "generation_rows" in data else [
                (name, data[name]) for name in ("fp32_pre_update", "fp32_update", "bf16_post_fp32_update")
                if data.get(name)
            ]
            for name, run in runs:
                if "logprob_atol" in run:
                    gate = (run["logprob_atol"], run["logprob_mean_atol"])
                else:
                    # The mixed-precision receipt omits per-lane thresholds.
                    # Use the documented Phase 1B protocol for those comparisons.
                    gate = (0.05, 0.02) if name.startswith("bf16") else (0.0001, 0.0001)
                for label, panel in (("before", run), ("after", run.get("post_update_sampling"))):
                    if not panel or not panel.get("generation_rows"):
                        continue
                    rows = [response(row, row, "token_ids", "captured_logprobs", "forward_logprobs")
                            for row in panel["generation_rows"]]
                    add(path, f"{name}/{label}", rows, gate=gate)

    for path in sorted(ROOT.glob("phase2a/qualia_results/backend-audit*2engine/backend_scores.json")):
        data = read(path)
        for engine, panel in data["engines"].items():
            if "rows" in panel:
                add(path, engine, [response(row, row, "token_ids", "selected_logprobs", "forward_logprobs")
                                   for row in panel["rows"]], kind=PROXY,
                    gate=(data["max_tolerance"], data["mean_tolerance"]))

    for pattern in ("phase2b/results/fp16-replication/score-*.json",
                    "phase2b/results/fp16-fresh-audit/score-*.json"):
        for path in sorted(ROOT.glob(pattern)):
            data = read(path)
            payload = data["payload"]
            rows = payload if isinstance(payload, list) else payload["rows"]
            add(path, "engine-export", [response(row, row, "token_ids", "selected_logprobs",
                                                 "forward_logprobs") for row in rows],
                kind=PROXY, gate=(0.05, 0.02))

    base = ROOT / "phase4b/evidence/phase4b-local-v1-rank8"
    path = base / "score-smoke/numerics.json"
    for lane, configurations in read(path)["original_lanes"].items():
        generate = base / f"generate-smoke/{lane}.json"
        by_width = {}
        for width, panel in configurations["scoring"].items():
            by_width[width] = pair(read(generate)["rows"], panel["records"],
                                   ids="generated_ids", q="behavior_logp", p="forward_logp", raw="raw_logp")
            add(path, f"{lane}/scorer-{width}", by_width[width],
                gate=(0.05, 0.02), filtered=lane == "filtered", generation=generate)
        if set(by_width) == {"1", "4"}:
            geometry(f"4B/{lane}", by_width["1"], by_width["4"])
    filtered = base / "generate-smoke/filtered.json"
    add(filtered, "actual-filtered-versus-raw-inference", [
        response(row, row, "generated_ids", "behavior_logp", "raw_logp")
        for row in read(filtered)["rows"]
    ], filtered=True)

    base = ROOT / "phase4c/evidence/phase4c-numerics-v1/raw"
    generate = base / "replay-packet.json"
    replay = read(generate)["rows"]
    for path in sorted(base.glob("float*.json")):
        if "synthetic" not in path.name:
            add(path, "fixed-4B-serial-replay", pair(replay, read(path)["scores"],
                ids="generated_ids", q="behavior_logp", p="logp", raw="raw_logp"),
                gate=(0.05, 0.02), generation=generate)

    base = ROOT / "phase4d/evidence/phase4d-alignment-v1"
    for policy in (0, 1):
        generate = next((base / f"generate-{policy}").glob("panel.json*"))
        generated = read(generate)["rows"]
        score_by_config = {}
        for path in sorted((base / f"score-{policy}").glob("fp*.json*")):
            panel = read(path)
            configurations = {"diagnostic": panel} if "records" in panel else panel
            for name, results in configurations.items():
                widths = sorted({row["group"].split("-")[0] for row in generated})
                for width in widths:
                    seeds = [row for row in generated if row["group"].split("-")[0] == width]
                    keys = {row["request_id"] for row in seeds}
                    scores = [row for row in results["records"] if row["request_id"] in keys]
                    paired = pair(seeds, scores, ids="generated_ids", q="behavior_logp",
                                  p="forward_logp", raw="raw_logp")
                    add(path, f"{name}/generation-width-{width}", paired,
                        gate=(0.05, 0.02), generation=generate)
                    length_by_id = {row["request_id"]: row["group"].split("-")[1][0] for row in seeds}
                    for short_code, category in (("s", "short"), ("l", "long")):
                        add(path, f"{name}/generation-width-{width}/{category}-prompt",
                            [row for row in paired if length_by_id[row["id"]] == short_code],
                            gate=(0.05, 0.02), generation=generate)
                    score_by_config[(path.name.split("-")[0], name.split("-")[0], width,
                                     path.name.split("-")[1].split(".")[0])] = paired
        for dtype, name, generated_width, scoring_width in sorted(score_by_config):
            if scoring_width == "1" and (dtype, name, generated_width, "4") in score_by_config:
                geometry(f"4D/policy-{policy}/{dtype}/{name}/generation-width-{generated_width}",
                         score_by_config[dtype, name, generated_width, "1"],
                         score_by_config[dtype, name, generated_width, "4"])

    for pattern in ("phase4c/evidence/phase4c-reference-order-v2/raw/qualify-*.json",
                    "phase4d/evidence/phase4d-learning-answer-v2/train-*/qualified-*.json"):
        for path in sorted(ROOT.glob(pattern)):
            add(path, "hf-fp32-reference", [response(row, row, "generated_ids", "behavior_logp",
                "forward_logp") for row in read(path)["rows"]], gate=(0.0001, 0.0001))

    base = ROOT / "phase4e/evidence/phase4e-local-v1"
    generate = base / "pre-generate/result.json"
    by_width = {}
    for path in sorted((base / "pre-score").glob("width-*.json")):
        by_width[path.stem] = pair(read(generate)["rows"], read(path)["rows"],
                                   ids="generated_ids", q="behavior_logp", p="forward_logp", raw="raw_logp")
        add(path, "pre-update", by_width[path.stem],
            gate=(0.05, 0.02), generation=generate)
        for width in (1, 4):
            add(path, f"pre-update/generation-width-{width}",
                [row for row in by_width[path.stem] if row["id"].startswith(f"pre-w{width}-")],
                gate=(0.05, 0.02), generation=generate)
    geometry("4E/pre-update", by_width["width-1"], by_width["width-4"])
    return {"analysis_version": "archive-selected-logp-v1", "cohorts": cohorts,
            "paired_scorers": paired_scorers}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    content = (json.dumps(archive(), indent=2, allow_nan=False) + "\n").encode()
    if output.suffix == ".gz":
        with output.open("wb") as compressed, gzip.GzipFile(
            filename="", mode="wb", fileobj=compressed, mtime=0
        ) as stream:
            stream.write(content)
    else:
        output.write_bytes(content)
