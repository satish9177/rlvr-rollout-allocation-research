#!/usr/bin/env python3
"""Pre-create shared Qualia tables with explicit nullable schemas before parallel runs."""
import asyncio
import json
from pathlib import Path
import qualia


async def main():
    steps_cols = [
        {'name': 'arm', 'type': 'str', 'nullable': False},
        {'name': 'seed', 'type': 'int', 'nullable': False},
        {'name': 'step', 'type': 'int', 'nullable': False},
        {'name': 'cum_tokens', 'type': 'int', 'nullable': False},
        {'name': 'cum_rollouts', 'type': 'int', 'nullable': False},
        {'name': 'cum_wall_s', 'type': 'float', 'nullable': False},
        {'name': 'gen_s', 'type': 'float', 'nullable': False},
        {'name': 'sched_verify_s', 'type': 'float', 'nullable': False},
        {'name': 'train_s', 'type': 'float', 'nullable': False},
        {'name': 'useful_groups', 'type': 'int', 'nullable': False},
        {'name': 'zero_adv_groups', 'type': 'int', 'nullable': False},
        {'name': 'abandoned_prompts', 'type': 'int', 'nullable': False},
        {'name': 'level5_groups', 'type': 'int', 'nullable': False},
        {'name': 'mean_entropy', 'type': 'float', 'nullable': True},
        {'name': 'grad_norm', 'type': 'float', 'nullable': True},
        {'name': 'lora_delta_norm', 'type': 'float', 'nullable': True},
        {'name': 'eval_greedy_acc', 'type': 'float', 'nullable': True},
        {'name': 'eval_avg2_acc', 'type': 'float', 'nullable': True},
        {'name': 'eval_pass2_acc', 'type': 'float', 'nullable': True},
    ]
    runs_cols = [
        {'name': 'arm', 'type': 'str', 'nullable': False},
        {'name': 'seed', 'type': 'int', 'nullable': False},
        {'name': 'total_tokens', 'type': 'int', 'nullable': False},
        {'name': 'total_rollouts', 'type': 'int', 'nullable': False},
        {'name': 'optimizer_steps', 'type': 'int', 'nullable': False},
        {'name': 'useful_groups', 'type': 'int', 'nullable': False},
        {'name': 'zero_adv_groups', 'type': 'int', 'nullable': False},
        {'name': 'abandoned_prompts', 'type': 'int', 'nullable': False},
        {'name': 'discarded_groups', 'type': 'int', 'nullable': False},
        {'name': 'gen_calls', 'type': 'int', 'nullable': False},
        {'name': 'level5_group_share', 'type': 'float', 'nullable': False},
        {'name': 'mix_1of4_count', 'type': 'int', 'nullable': False},
        {'name': 'mix_2of4_count', 'type': 'int', 'nullable': False},
        {'name': 'mix_3of4_count', 'type': 'int', 'nullable': False},
        {'name': 'gen_wall_s', 'type': 'float', 'nullable': False},
        {'name': 'sched_verify_wall_s', 'type': 'float', 'nullable': False},
        {'name': 'train_wall_s', 'type': 'float', 'nullable': False},
        {'name': 'total_train_wall_s', 'type': 'float', 'nullable': False},
        {'name': 'total_process_wall_s', 'type': 'float', 'nullable': False},
        {'name': 'gpu_hours_est', 'type': 'float', 'nullable': False},
        {'name': 'cost_est_usd', 'type': 'float', 'nullable': False},
        {'name': 'baseline_greedy', 'type': 'float', 'nullable': False},
        {'name': 'final_greedy', 'type': 'float', 'nullable': False},
        {'name': 'delta_greedy', 'type': 'float', 'nullable': False},
        {'name': 'baseline_avg2', 'type': 'float', 'nullable': False},
        {'name': 'final_avg2', 'type': 'float', 'nullable': False},
        {'name': 'delta_avg2', 'type': 'float', 'nullable': False},
        {'name': 'baseline_pass2', 'type': 'float', 'nullable': False},
        {'name': 'final_pass2', 'type': 'float', 'nullable': False},
        {'name': 'delta_pass2', 'type': 'float', 'nullable': False},
        {'name': 'final_level5_avg2', 'type': 'float', 'nullable': False},
        {'name': 'delta_avg2_per_100k_tok', 'type': 'float', 'nullable': False},
        {'name': 'delta_avg2_per_gpu_hr', 'type': 'float', 'nullable': False},
    ]
    t_steps = await qualia.Table.create(title='Live GRPO training steps across rollout arms', columns=steps_cols)
    t_runs = await qualia.Table.create(title='SARA GRPO real training arm comparison', columns=runs_cols)
    ids = {'steps_table_id': t_steps.table_id, 'runs_table_id': t_runs.table_id}
    Path('research/sara-grpo-training/table_ids.json').write_text(json.dumps(ids, indent=2) + '\n')
    print('CREATED_TABLES', json.dumps(ids, indent=2), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
