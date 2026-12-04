from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import qualia

ROOT = Path.cwd()
BASE = ROOT / "phase2a-repo/research/rollout-infra-v2/phase3/results"
RATE_EXPECTED = 2.87


def receipt(log_path: Path) -> dict:
    text = log_path.read_text()
    start = re.search(r"Started UTC ([^,]+), wall limit (\d+)s, GPU (GPU-[^\s]+)", text)
    finish = re.search(r"Finished UTC ([^,]+), launcher seconds ([0-9.]+), exit (-?\d+)", text)
    if not start or not finish:
        raise ValueError(f"Missing runner boundaries in {log_path}")
    return {
        "started_utc": start.group(1),
        "finished_utc": finish.group(1),
        "wall_limit_seconds": int(start.group(2)),
        "launcher_seconds": float(finish.group(2)),
        "runner_exit_code": int(finish.group(3)),
        "gpu_uuid": start.group(3),
    }


cap_dir = BASE / "cap-vllm-v1-a100"
cap_attempts = sorted(cap_dir.glob("attempt-*.json"))
if len(cap_attempts) != 1:
    raise ValueError(f"Expected one cap attempt receipt, found {len(cap_attempts)}")
cap_attempt = json.loads(cap_attempts[0].read_text())
cap_receipt = receipt(BASE / "cap-vllm-v1-a100.runner.oWf6Lq")
cap_waves = sorted(cap_dir.glob("wave-*.json"))
if cap_attempt["status"] != "started" or len(cap_waves) != 0 or cap_receipt["runner_exit_code"] != 124:
    raise ValueError("Cap timeout artifacts differ from expected incomplete attempt")
cap_rate = float(cap_attempt["rate_usd_per_hour"])

cache_dir = BASE / "cache-trace-ops-v1-smoke"
cache_config = json.loads((cache_dir / "configuration.json").read_text())
cache_receipt = receipt(BASE / "cache-trace-ops-v1-smoke.runner.Jner4H")
cache_summary_path = cache_dir / "summary.json"
cache_startup = json.loads((cache_dir / "startup-20261203-cache0.json").read_text())
if cache_config["mode"] != "smoke" or cache_receipt["runner_exit_code"] != 124 or cache_summary_path.exists():
    raise ValueError("Cache smoke artifacts differ from expected incomplete attempt")
cache_rate = float(cache_config["rate_usd_per_hour"])
if cap_rate != RATE_EXPECTED or cache_rate != RATE_EXPECTED:
    raise ValueError("Runner rates differ from the authorized campaign rate")
if cap_receipt["gpu_uuid"] != cache_receipt["gpu_uuid"]:
    raise ValueError("Cap and cache smoke used different GPU UUIDs")

run_records = []
for attempt_id, lane, phase, status, run_receipt, rate, durable_count, unit in [
    ("cap-vllm-v1-a100", "cap", "calibration", "incomplete_timeout", cap_receipt,
     cap_rate, len(cap_waves), "committed_waves"),
    ("cache-trace-ops-v1-smoke", "cache_trace", "smoke", "incomplete_timeout", cache_receipt,
     cache_rate, int(cache_summary_path.exists()), "summary_files"),
]:
    run_records.append({
        "attempt_id": attempt_id,
        "lane": lane,
        "phase": phase,
        "status": status,
        "started_utc": run_receipt["started_utc"],
        "finished_utc": run_receipt["finished_utc"],
        "wall_limit_seconds": run_receipt["wall_limit_seconds"],
        "launcher_seconds": run_receipt["launcher_seconds"],
        "rate_usd_per_hour": rate,
        "estimated_process_window_usd": round(run_receipt["launcher_seconds"] * rate / 3600, 6),
        "gpu_uuid": run_receipt["gpu_uuid"],
        "runner_exit_code": run_receipt["runner_exit_code"],
        "summary_present": cache_summary_path.exists() if lane == "cache_trace" else False,
        "accepted_complete": False,
        "durable_result_count": durable_count,
        "durable_result_unit": unit,
    })

startup = cache_startup
cache_diagnostics = [{
    "seed": int(startup["block"]["seed"]),
    "cache": bool(startup["block"]["cache"]),
    "worker_preflight_seconds": float(startup["worker_preflight_seconds"]),
    "controller_preflight_seconds": float(cache_config["preflight_seconds"]),
    "board_used_before_engine_bytes": int(startup["board_used_before_engine_bytes"]),
    "engine_receipt_present": (cache_dir / "engine-20261203-cache0.json").exists(),
    "summary_present": cache_summary_path.exists(),
}]

(BASE / "partial-run-ledger.json").write_text(json.dumps(run_records, indent=2) + "\n")
(BASE / "partial-cache-startup-diagnostics.json").write_text(json.dumps(cache_diagnostics, indent=2) + "\n")

async def write_tables():
    run_table = qualia.table("phase3-v1-attempt-ledger-20261204", title="Phase 3 attempt timing and status")
    run_receipt = await run_table.write(run_records, row_ids=[r["attempt_id"] for r in run_records])
    startup_table = qualia.table("phase3-v1-cache-startup-20261204", title="Phase 3 cache startup diagnostics")
    startup_receipt = await startup_table.write(
        cache_diagnostics,
        row_ids=[f"{cache_diagnostics[0]['seed']}:cache{int(cache_diagnostics[0]['cache'])}"],
    )
    print("attempt_table", run_receipt)
    print("startup_table", startup_receipt)

asyncio.run(write_tables())
print(json.dumps({"attempts": run_records, "cache_startup": cache_diagnostics}, indent=2))
