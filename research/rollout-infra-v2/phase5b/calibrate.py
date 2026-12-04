"""Phase 5B frozen development calibration using the qualified HF draw path."""

import argparse
import json
from pathlib import Path
import sys
from time import monotonic, perf_counter

from design import (CALIBRATION_TOKENS, CAPS, GROUP, MANIFEST_SHA, VERSION, WALL_SECONDS,
                    grade_group, manifest, select_cap, summarize_groups, token_admission)

V2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V2 / "phase4c"))
from common import GIB, append, digest, load_model, memory, setup, write_json
from contract import Admission, Policy
from grpo_update import assert_deterministic_forward
from reference import draw, validate_row

import torch
from transformers import AutoTokenizer


def snapshot():
    report = memory(torch)
    with open("/proc/meminfo", encoding="ascii") as source:
        report["guest_available_kib"] = next(int(line.split()[1]) for line in source
                                             if line.startswith("MemAvailable:"))
    return report


def boundary(started, deadline=WALL_SECONDS):
    report = snapshot()
    if monotonic() - started >= deadline:
        raise TimeoutError("Stage wall budget exhausted")
    if report["free"] < 1.25 * GIB or report["guest_available_kib"] < 4 * GIB // 1024:
        raise MemoryError(f"Frozen memory boundary failed: {report}")
    return report


def prompt_ids(tokenizer, task, instruction):
    text = f"{task['question']}\n{instruction}"
    return list(tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, return_dict=False,
        add_generation_prompt=True, enable_thinking=False))


def run(args):
    started = monotonic()
    args.out.mkdir(exist_ok=False)
    data = manifest()
    paths = args.out
    write_json(paths / "design.json", dict(version=VERSION, manifest_sha256=MANIFEST_SHA,
               stage="development_calibration", caps=CAPS, wall_limit_s=args.wall_limit,
               token_limit=CALIBRATION_TOKENS, adapter="frozen_base"))
    log, base = setup(torch, args, VERSION)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = load_model(torch, args.model, torch.float32, log)
    assert_deterministic_forward(model)
    policy = Policy(0, base, digest({"placement": "base_only"}))
    eos_id = model.generation_config.eos_token_id
    eos = set(eos_id if isinstance(eos_id, list) else [eos_id])
    admission = Admission()
    admission.activate(policy)
    prompts = {ident: prompt_ids(tokenizer, task, data["instruction"])
               for ident, task in data["development"].items()}
    write_json(paths / "development_prompts.json", prompts)
    charged = 0
    cells = []
    for cap in CAPS:
        cap_start = perf_counter()
        groups = []
        for item in data["calibration"]:
            task = data["development"][item["id"]]
            samples = []
            group_start = perf_counter()
            token_admission(charged, GROUP * cap, CALIBRATION_TOKENS)
            boundary(started, args.wall_limit)
            generation_seconds = 0.
            for index, seed in enumerate(item["seeds"]):
                request = f"cal-{cap}/{item['id']}/{index}"
                admission.submit(request, policy)
                draw_start = perf_counter()
                sample = draw(model, tokenizer, prompts[item["id"]], seed, policy, cap)
                generation_seconds += perf_counter() - draw_start
                sample.update(request_id=request, cap=cap, task_id=item["id"],
                              finish_reason="cap" if sample["truncated"] else "eos")
                charged += len(sample["generated_ids"])
                append(paths / "draws.jsonl", sample)
                validate_row(sample, policy, eos, cap)
                if not sample["capture"]["passed"]:
                    raise RuntimeError("Actual FP32 multinomial capture failed")
                admission.finish(request)
                samples.append(sample)
            grade_start = perf_counter()
            mixed = grade_group(samples, task)
            receipt = dict(cap=cap, task=task, mixed=mixed, rows=samples, generation_s=generation_seconds,
                           verification_s=perf_counter() - grade_start, elapsed_s=perf_counter() - group_start,
                           memory=boundary(started, args.wall_limit))
            append(paths / "development.jsonl", receipt)
            groups.append(receipt)
            if len(groups) % 8 == 0:
                partial = summarize_groups(groups)
                print(json.dumps(dict(cap=cap, **partial)), flush=True)
        cell = dict(cap=cap, seconds=perf_counter() - cap_start, **summarize_groups(groups))
        append(paths / "panels.jsonl", cell)
        cells.append(cell)
    cap = select_cap(cells)
    write_json(paths / "calibration.json", dict(
        selected_cap=cap, cells=cells, policy=policy.receipt(), generated_tokens=charged,
        elapsed_s=monotonic() - started, memory=boundary(started, args.wall_limit),
        prompt_digest=digest(prompts)))
    print(f"Selected cap: {cap}", flush=True)
    return 0 if cap is not None else 42


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wall-limit", type=int, default=WALL_SECONDS, choices=range(1, WALL_SECONDS + 1),
                        metavar="SECONDS")
    sys.exit(run(parser.parse_args()))
