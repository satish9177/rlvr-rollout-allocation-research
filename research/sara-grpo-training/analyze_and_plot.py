#!/usr/bin/env python3
"""Analyze completed SARA GRPO training arms and generate themed comparison figures."""
import asyncio
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import qualia
from qualia import colors

OUT_DIR = Path('research/sara-grpo-training/figures')
RUNS_DIR = Path('research/sara-grpo-training/runs')

ARM_ORDER = ['fixed_grpo', 'dapo_ds_grpo', 'sara_n23_grpo']
ARM_LABELS = {
    'fixed_grpo': 'Fixed GRPO (G=4)',
    'dapo_ds_grpo': 'Dynamic Sampling (DAPO)',
    'sara_n23_grpo': 'Sequential Probing (SARA n=2->3)',
}
ARM_COLORS = {
    'fixed_grpo': colors.theme_blue,
    'dapo_ds_grpo': colors.theme_orange,
    'sara_n23_grpo': colors.theme_green,
}
ARM_MARKERS = {
    'fixed_grpo': 'o',
    'dapo_ds_grpo': 's',
    'sara_n23_grpo': '^',
}


def load_all_runs():
    runs = []
    for p in sorted(RUNS_DIR.glob('*/run_summary.json')):
        d = json.loads(p.read_text())
        steps_p = p.parent / 'steps.jsonl'
        d['steps'] = [json.loads(line) for line in steps_p.read_text().splitlines() if line.strip()] if steps_p.exists() else []
        mid_p = p.parent / 'eval_mid.json'
        fin_p = p.parent / 'eval_final.json'
        d['eval_mid'] = json.loads(mid_p.read_text()) if mid_p.exists() else None
        d['eval_final'] = json.loads(fin_p.read_text()) if fin_p.exists() else None
        runs.append(d)
    return runs


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_all_runs()
    if not runs:
        print('No completed runs found yet.')
        return

    by_arm = defaultdict(list)
    for r in runs:
        by_arm[r['arm']].append(r)

    seeds = sorted({r['seed'] for r in runs})
    seed_label = f'n={len(seeds)} seed(s): {seeds}'

    # Figure 1: Held-out accuracy trajectory vs generated tokens and vs training wall-clock time
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True, constrained_layout=True)
    for arm in ARM_ORDER:
        arm_runs = sorted(by_arm.get(arm, []), key=lambda x: x['seed'])
        if not arm_runs:
            continue
        for idx, r in enumerate(arm_runs):
            xs_tok = [0.0]
            xs_min = [0.0]
            ys_avg2 = [r['baseline_avg2']]
            if r['eval_mid'] is not None:
                mid_step = next((s for s in r['steps'] if s.get('eval_avg2_acc') is not None), None)
                if mid_step:
                    xs_tok.append(mid_step['cum_tokens'] / 1000.0)
                    xs_min.append(mid_step['cum_wall_s'] / 60.0)
                    ys_avg2.append(mid_step['eval_avg2_acc'])
            xs_tok.append(r['total_tokens'] / 1000.0)
            xs_min.append(r['total_train_wall_s'] / 60.0)
            ys_avg2.append(r['final_avg2'])
            lbl = ARM_LABELS[arm] if idx == 0 else None
            ls = '-' if r['seed'] == 0 else '--'
            axes[0].plot(xs_tok, ys_avg2, color=ARM_COLORS[arm], marker=ARM_MARKERS[arm], linestyle=ls, linewidth=2.0, markersize=6, label=lbl)
            axes[1].plot(xs_min, ys_avg2, color=ARM_COLORS[arm], marker=ARM_MARKERS[arm], linestyle=ls, linewidth=2.0, markersize=6, label=lbl)

    axes[0].set_title('Held-out avg@2 vs generated tokens')
    axes[0].set_xlabel('Cumulative generated tokens (thousands)')
    axes[0].set_ylabel('Held-out avg@2 accuracy (100 untouched MATH L3-5)')
    axes[0].set_xlim(left=0)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].grid(True, alpha=0.25)

    axes[1].set_title('Held-out avg@2 vs training wall time')
    axes[1].set_xlabel('Cumulative training wall time (minutes)')
    axes[1].set_xlim(left=0)
    axes[1].grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.suptitle(f'GRPO learning curves across rollout allocators ({seed_label})')
    qualia.style(fig)
    qualia.save_figure(fig, str(OUT_DIR / 'learning_curves.svg'))
    fig.savefig(OUT_DIR / 'learning_curves.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    # Figure 2: Wall-clock overhead breakdown + effective groups + selection bias (reward mix)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), constrained_layout=True)
    arms_present = [a for a in ARM_ORDER if by_arm.get(a)]
    x = np.arange(len(arms_present))
    short_names = ['Fixed\nGRPO', 'Dynamic\nSampling', 'SARA\nn=2->3'][:len(arms_present)]

    # Panel A: Mean wall-clock breakdown (gen vs sched/verify vs train) in minutes
    gen_m = [np.mean([r['gen_wall_s'] / 60.0 for r in by_arm[a]]) for a in arms_present]
    sch_m = [np.mean([r['sched_verify_wall_s'] / 60.0 for r in by_arm[a]]) for a in arms_present]
    trn_m = [np.mean([r['train_wall_s'] / 60.0 for r in by_arm[a]]) for a in arms_present]
    axes[0].bar(x, gen_m, width=0.55, label='GPU generation', color=colors.theme_blue)
    axes[0].bar(x, trn_m, width=0.55, bottom=gen_m, label='GRPO backward/step', color=colors.theme_orange)
    axes[0].bar(x, sch_m, width=0.55, bottom=np.array(gen_m) + np.array(trn_m), label='Sched + verify', color=colors.theme_red)
    axes[0].set_xticks(x, short_names)
    axes[0].set_ylabel('Training wall time (minutes)')
    axes[0].set_title('Wall-clock breakdown')
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(True, axis='y', alpha=0.25)

    # Panel B: Useful mixed groups per 100k tokens vs optimizer steps
    ug_rate = [np.mean([r['useful_groups'] / (r['total_tokens'] / 100000.0) for r in by_arm[a]]) for a in arms_present]
    bar_cols = [ARM_COLORS[a] for a in arms_present]
    bars = axes[1].bar(x, ug_rate, width=0.55, color=bar_cols)
    for b, val in zip(bars, ug_rate):
        axes[1].text(b.get_x() + b.get_width() / 2.0, val + 0.3, f'{val:.1f}', ha='center', va='bottom', fontsize=9)
    axes[1].set_xticks(x, short_names)
    axes[1].set_ylabel('Effective mixed groups per 100k tokens')
    axes[1].set_title('Effective-group token yield')
    axes[1].set_ylim(0, max(ug_rate) * 1.25)
    axes[1].grid(True, axis='y', alpha=0.25)

    # Panel C: Selection bias - reward-count composition (1/4, 2/4, 3/4) & Level-5 share
    w = 0.22
    m1 = [np.mean([r['mix_1of4_count'] / max(1, r['useful_groups']) for r in by_arm[a]]) for a in arms_present]
    m2 = [np.mean([r['mix_2of4_count'] / max(1, r['useful_groups']) for r in by_arm[a]]) for a in arms_present]
    m3 = [np.mean([r['mix_3of4_count'] / max(1, r['useful_groups']) for r in by_arm[a]]) for a in arms_present]
    axes[2].bar(x - w, m1, width=w, label='1/4 correct', color=colors.theme_purple)
    axes[2].bar(x, m2, width=w, label='2/4 correct', color=colors.theme_green)
    axes[2].bar(x + w, m3, width=w, label='3/4 correct', color=colors.theme_cyan)
    axes[2].set_xticks(x, short_names)
    axes[2].set_ylabel('Share of effective update groups')
    axes[2].set_title('Adaptive selection mix (1/4, 2/4, 3/4)')
    axes[2].set_ylim(0.0, 1.0)
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(True, axis='y', alpha=0.25)

    fig.suptitle(f'Live overhead, effective-group yield, and selection composition ({seed_label})')
    qualia.style(fig)
    qualia.save_figure(fig, str(OUT_DIR / 'overhead_and_selection.svg'))
    fig.savefig(OUT_DIR / 'overhead_and_selection.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    # Print clean comparison summary
    for a in arms_present:
        rs = by_arm[a]
        print(
            f"{a:14s} n={len(rs)} tok={np.mean([r['total_tokens'] for r in rs]):.0f} "
            f"wall_m={np.mean([r['total_train_wall_s']/60 for r in rs]):.1f} "
            f"useful={np.mean([r['useful_groups'] for r in rs]):.1f} "
            f"steps={np.mean([r['optimizer_steps'] for r in rs]):.1f} "
            f"greedy={np.mean([r['final_greedy'] for r in rs]):.3f} "
            f"avg2={np.mean([r['final_avg2'] for r in rs]):.3f} (d={np.mean([r['delta_avg2'] for r in rs]):+.3f}) "
            f"pass2={np.mean([r['final_pass2'] for r in rs]):.3f} "
            f"L5_share={np.mean([r['level5_group_share'] for r in rs]):.3f}",
            flush=True,
        )


if __name__ == '__main__':
    main()
