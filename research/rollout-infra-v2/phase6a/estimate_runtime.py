"""Runtime and token estimate for the frozen Phase 6B comparison, from measured Phase 5D timings and the replay.

Replay figures hold the archived policy trajectory fixed, so these are planning estimates, not results.
"""

from datetime import datetime
import json
from pathlib import Path

from archive import RUN, SEEDS, jsonl
from replay import run as replay_run

HERE = Path(__file__).resolve().parent
UPDATES = 24
TOKEN_BUDGET = 3000


def campaign_walls():
    stamps = {}
    for line in (RUN / 'campaign.txt').read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if 'start' in parts or any(p.startswith('exit=') for p in parts):
            stamps[(' '.join(parts[:-2]), parts[-2].split('=')[0])] = datetime.fromisoformat(parts[-1].replace('Z', '+00:00'))
    walls = {}
    for (name, kind), when in stamps.items():
        if kind == 'start' and (name, 'exit') in stamps:
            walls[name] = (stamps[(name, 'exit')] - when).total_seconds()
    return walls


def main():
    walls = campaign_walls()
    replay = replay_run()
    summary, cost = replay['summary'], replay['cost_model']
    seed_wall = [walls[f'seed d {s}'] for s in SEEDS]
    # Seed 84121's continuation wall excludes its pilot; add the pilot to compare whole seeds.
    whole_seed = [seed_wall[0] + walls['pilot d'], *seed_wall[1:]]
    fixed_loop = summary['fixed4']['estimated_loop_minutes'] * 60 / len(SEEDS)
    startup = sum(w for w in whole_seed) / len(SEEDS) - fixed_loop
    evaluation = walls['evaluate d']
    curve_records = len(jsonl(RUN / 'evaluate-d/evaluate/curve.jsonl'))
    per_endpoint = evaluation / 4  # control plus three endpoints, curves included
    arms = {}
    for name in ('fixed4', 'until_mixed', 'cellskip3'):
        s = summary[name]
        scale = UPDATES * len(SEEDS) / s['updates']  # groups needed to reach 24 updates, at the replayed rate
        loop = s['estimated_loop_minutes'] * 60 / len(SEEDS) * scale
        total_tokens = s['total_tokens'] / len(SEEDS) * scale
        arms[name] = dict(per_seed_loop_s=round(loop, 1), per_seed_process_s=round(loop + startup, 1),
                          per_seed_total_tokens_to_v24=round(total_tokens),
                          per_seed_training_tokens_to_v24=round(s['tokens'] / len(SEEDS) * scale),
                          updates_within_token_budget=round(TOKEN_BUDGET / total_tokens * UPDATES, 1))
    endpoints = 1 + 3 * len(SEEDS) * 2
    training_s = sum(a['per_seed_process_s'] for a in arms.values()) * len(SEEDS)
    out = dict(measured=dict(phase5d_process_walls_s=walls, whole_seed_walls_s=whole_seed,
                             estimated_startup_s=round(startup, 1), evaluation_wall_s=evaluation,
                             curve_records=curve_records, per_endpoint_evaluation_s=round(per_endpoint, 1)),
               cost_model=cost, arms=arms, token_budget=TOKEN_BUDGET,
               evaluation_endpoints=endpoints, estimated_training_minutes=round(training_s / 60, 1),
               estimated_evaluation_minutes=round(endpoints * per_endpoint / 60, 1),
               estimated_total_minutes=round((training_s + endpoints * per_endpoint) / 60, 1),
               hardware='local RTX 5050 (Ubuntu WSL2), no paid GPU',
               note='Planning estimate from Phase 5D timings and archived-stream replay; not a result.')
    (HERE / 'runtime_estimate.json').write_bytes((json.dumps(out, indent=2) + '\n').encode())
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
