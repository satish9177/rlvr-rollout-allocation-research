#!/usr/bin/env python3
"""Compute verified Seed 0 derived diagnostics from saved run artifacts and record to Qualia table."""
import asyncio
import json
import math
from pathlib import Path

import qualia

ROOT = Path('research/sara-grpo-training')
ARMS = ['fixed_grpo', 'dapo_ds_grpo', 'sara_n23_grpo']
TOKEN_BUDGET = 360000


def compute_arm_diagnostics(arm: str, base_eval: dict) -> dict:
    rdir = ROOT / 'runs' / f'{arm}_seed0'
    rs = json.loads((rdir / 'run_summary.json').read_text())
    em = json.loads((rdir / 'eval_mid.json').read_text())
    ef = json.loads((rdir / 'eval_final.json').read_text())
    steps = [json.loads(line) for line in (rdir / 'steps.jsonl').read_text().splitlines() if line.strip()]

    active_steps = [s for s in steps if s['useful_groups'] > 0]
    n_active = len(active_steps)
    zero_grad_steps = len(steps) - n_active

    mean_active_grad_norm = sum(s['grad_norm'] for s in active_steps) / max(1, n_active)
    mean_active_entropy = sum(s['mean_entropy'] for s in active_steps) / max(1, n_active)
    mean_active_kl = sum(s['approx_kl'] for s in active_steps) / max(1, n_active)
    mean_active_clip_frac = sum(s['clip_frac'] for s in active_steps) / max(1, n_active)
    sum_lora_delta_norm = sum(s['lora_delta_norm'] for s in steps)
    max_step0_logdiff = max(s['max_step0_logdiff'] for s in steps)

    # Midpoint step record
    mid_step = next((s for s in steps if s.get('eval_avg2_acc') is not None), None)
    mid_tokens = int(mid_step['cum_tokens']) if mid_step else 0
    mid_wall_s = float(mid_step['cum_wall_s']) if mid_step else 0.0

    # Rollout & truncation accounting
    total_tokens = int(rs['total_tokens'])
    total_rollouts = int(rs['total_rollouts'])
    useful_groups = int(rs['useful_groups'])
    gen_calls = int(rs['gen_calls'])
    gen_wall_s = float(rs['gen_wall_s'])
    train_wall_s = float(rs['train_wall_s'])
    sched_wall_s = float(rs['sched_verify_wall_s'])
    total_train_wall_s = float(rs['total_train_wall_s'])
    total_proc_wall_s = float(rs['total_process_wall_s'])

    last_step = steps[-1]
    prev_tok = steps[-2]['cum_tokens'] if len(steps) > 1 else 0
    prev_roll = steps[-2]['cum_rollouts'] if len(steps) > 1 else 0
    zero_update_tail_tokens = int(last_step['cum_tokens'] - prev_tok) if last_step['useful_groups'] == 0 else 0
    zero_update_tail_rollouts = int(last_step['cum_rollouts'] - prev_roll) if last_step['useful_groups'] == 0 else 0

    if arm == 'dapo_ds_grpo':
        dropped_excess_mixed_groups = int((total_rollouts // 4) - useful_groups - int(rs['discarded_groups']))
    elif arm == 'sara_n23_grpo':
        # Rollouts before an incomplete tail step: 4 * completed mixed groups + 3 * abandoned prompts
        pre_tail_rollouts = total_rollouts - zero_update_tail_rollouts
        residual_rollouts = pre_tail_rollouts - 4 * useful_groups - 3 * int(rs['abandoned_prompts'])
        dropped_excess_mixed_groups = int(residual_rollouts // 4)
    else:
        dropped_excess_mixed_groups = 0

    lc = rs.get('level_counts', {})
    l3_cnt = int(lc.get('Level 3', 0))
    l4_cnt = int(lc.get('Level 4', 0))
    l5_cnt = int(lc.get('Level 5', 0))

    return {
        'arm': arm,
        'seed': 0,
        'source_artifact': str(rdir),
        'total_tokens': total_tokens,
        'token_overshoot': int(total_tokens - TOKEN_BUDGET),
        'token_overshoot_pct': float((total_tokens - TOKEN_BUDGET) / TOKEN_BUDGET * 100.0),
        'total_rollouts': total_rollouts,
        'optimizer_steps': int(rs['optimizer_steps']),
        'active_grad_steps': int(n_active),
        'zero_grad_steps': int(zero_grad_steps),
        'gen_calls': gen_calls,
        'mean_gen_s_per_call': float(gen_wall_s / max(1, gen_calls)),
        'gen_tokens_per_s': float(total_tokens / max(1e-6, gen_wall_s)),
        'gen_wall_pct': float(gen_wall_s / max(1e-6, total_train_wall_s) * 100.0),
        'train_wall_pct': float(train_wall_s / max(1e-6, total_train_wall_s) * 100.0),
        'sched_wall_pct': float(sched_wall_s / max(1e-6, total_train_wall_s) * 100.0),
        'total_train_wall_min': float(total_train_wall_s / 60.0),
        'total_process_wall_min': float(total_proc_wall_s / 60.0),
        'process_cost_est_usd': float((total_proc_wall_s / 3600.0) * 2.87),
        'useful_groups': useful_groups,
        'useful_groups_per_100k_tok': float(useful_groups / (total_tokens / 100000.0)),
        'useful_groups_per_gpu_hr': float(useful_groups / max(1e-6, total_train_wall_s / 3600.0)),
        'dropped_excess_mixed_groups': dropped_excess_mixed_groups,
        'zero_update_tail_tokens': zero_update_tail_tokens,
        'zero_update_tail_rollouts': zero_update_tail_rollouts,
        'mix_1of4_share': float(rs['mix_1of4_count'] / max(1, useful_groups)),
        'mix_2of4_share': float(rs['mix_2of4_count'] / max(1, useful_groups)),
        'mix_3of4_share': float(rs['mix_3of4_count'] / max(1, useful_groups)),
        'level3_groups': l3_cnt,
        'level4_groups': l4_cnt,
        'level5_groups': l5_cnt,
        'level5_group_share': float(rs['level5_group_share']),
        'mean_active_grad_norm': float(mean_active_grad_norm),
        'mean_active_entropy': float(mean_active_entropy),
        'mean_active_kl': float(mean_active_kl),
        'mean_active_clip_frac': float(mean_active_clip_frac),
        'sum_lora_delta_norm': float(sum_lora_delta_norm),
        'max_step0_logdiff': float(max_step0_logdiff),
        'mid_tokens': mid_tokens,
        'mid_wall_min': float(mid_wall_s / 60.0),
        'mid_greedy_acc': float(em['greedy_acc']),
        'mid_avg2_acc': float(em['avg2_acc']),
        'mid_pass2_acc': float(em['pass2_acc']),
        'mid_level5_avg2_acc': float(em['level5_avg2_acc']),
        'final_greedy_acc': float(ef['greedy_acc']),
        'final_avg2_acc': float(ef['avg2_acc']),
        'final_pass2_acc': float(ef['pass2_acc']),
        'final_level5_greedy_acc': float(ef['level5_greedy_acc']),
        'final_level5_avg2_acc': float(ef['level5_avg2_acc']),
        'delta_level5_avg2': float(ef['level5_avg2_acc'] - base_eval['level5_avg2_acc']),
        'final_samp_parsed_rate': float(ef['samp_parsed_rate']),
        'final_samp_truncated_rate': float(ef['samp_truncated_rate']),
        'final_samp_mean_tokens': float(ef['samp_mean_tokens']),
    }


async def main():
    base_eval = json.loads((ROOT / 'baseline_eval.json').read_text())
    rows = [compute_arm_diagnostics(arm, base_eval) for arm in ARMS]
    row_ids = [f'{r["arm"]}-seed0-diag' for r in rows]

    tbl = qualia.table(
        'rlvr-sara-grpo-diagnostics-2026',
        title='Seed 0 GRPO rollout, overhead, selection, and optimization diagnostics',
        replace_own=True,
    )
    receipt = await tbl.write(rows, row_ids=row_ids)
    out = {'table_id': receipt['claim_id'], 'rows': rows}
    (ROOT / 'seed0-diagnostics.json').write_text(json.dumps(out, indent=2) + '\n')
    print('DIAGNOSTICS_TABLE_ID', receipt['claim_id'], flush=True)
    for r in rows:
        print(
            f"{r['arm']:14s} tok={r['total_tokens']} (+{r['token_overshoot_pct']:.1f}%) "
            f"calls={r['gen_calls']} s/call={r['mean_gen_s_per_call']:.1f} tok/s={r['gen_tokens_per_s']:.1f} "
            f"useful/100k={r['useful_groups_per_100k_tok']:.2f} useful/hr={r['useful_groups_per_gpu_hr']:.2f} "
            f"dropped_mix={r['dropped_excess_mixed_groups']} tail_tok={r['zero_update_tail_tokens']} "
            f"gn={r['mean_active_grad_norm']:.4f} L5={r['level5_group_share']*100:.1f}% "
            f"mid_avg2={r['mid_avg2_acc']:.3f} fin_avg2={r['final_avg2_acc']:.3f} fin_greedy={r['final_greedy_acc']:.3f}",
            flush=True,
        )


if __name__ == '__main__':
    asyncio.run(main())
