#!/usr/bin/env python3
"""Generate publication-quality themed figures for the SARA GRPO Seed 0 study."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import qualia
from qualia import colors

ROOT = Path('research/sara-grpo-training')
FIG_DIR = ROOT / 'figures'

ARM_ORDER = ['fixed_grpo', 'dapo_ds_grpo', 'sara_n23_grpo']
ARM_LABELS = {
    'fixed_grpo': 'Fixed GRPO (G=4)',
    'dapo_ds_grpo': 'Dynamic Sampling (DAPO)',
    'sara_n23_grpo': 'Sequential Probing (SARA n=2→3)',
}
ARM_SHORT = {
    'fixed_grpo': 'Fixed\nGRPO',
    'dapo_ds_grpo': 'Dynamic\nSampling',
    'sara_n23_grpo': 'SARA\nn=2→3',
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


def load_data():
    base = json.loads((ROOT / 'baseline_eval.json').read_text())
    diag = json.loads((ROOT / 'seed0-diagnostics.json').read_text())['rows']
    diag_by_arm = {r['arm']: r for r in diag}
    steps_by_arm = {}
    runs_by_arm = {}
    for arm in ARM_ORDER:
        rdir = ROOT / 'runs' / f'{arm}_seed0'
        runs_by_arm[arm] = json.loads((rdir / 'run_summary.json').read_text())
        steps_by_arm[arm] = [
            json.loads(line)
            for line in (rdir / 'steps.jsonl').read_text().splitlines()
            if line.strip()
        ]
    return base, diag_by_arm, runs_by_arm, steps_by_arm


def save_both(fig, stem: str):
    qualia.style(fig)
    qualia.save_figure(fig, str(FIG_DIR / f'{stem}.svg'))
    fig.savefig(FIG_DIR / f'{stem}.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_accuracy_comparison(base, diag_by_arm, runs_by_arm):
    """Figure 1: Held-out accuracy levels and deltas vs Step-0 baseline (Seed 0, 100 prompts)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), constrained_layout=True)

    metrics = [
        ('Greedy\npass@1', 'greedy_acc', 'final_greedy_acc'),
        ('Sampled\navg@2', 'avg2_acc', 'final_avg2_acc'),
        ('Sampled\npass@2', 'pass2_acc', 'final_pass2_acc'),
        ('Level 5\navg@2', 'level5_avg2_acc', 'final_level5_avg2_acc'),
    ]
    x = np.arange(len(metrics)) * 1.35
    bar_w = 0.23
    step_w = 0.27

    # Panel A: Absolute accuracy on full [0, 100%] scale
    base_vals = [base[m[1]] * 100.0 for m in metrics]
    b0 = axes[0].bar(x - 1.5 * step_w, base_vals, width=bar_w, color=colors.theme_gray, label='Step-0 Base Model')
    for b, v in zip(b0, base_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1.4, f'{v:.1f}', ha='center', va='bottom', fontsize=7.2)

    offsets = [-0.5 * step_w, 0.5 * step_w, 1.5 * step_w]
    for arm, off in zip(ARM_ORDER, offsets):
        vals = [diag_by_arm[arm][m[2]] * 100.0 for m in metrics]
        bars = axes[0].bar(x + off, vals, width=bar_w, color=ARM_COLORS[arm], label=ARM_LABELS[arm])
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 1.4, f'{v:.1f}', ha='center', va='bottom', fontsize=7.2)

    axes[0].set_xticks(x, [m[0] for m in metrics])
    axes[0].set_ylabel('Held-out accuracy (%)')
    axes[0].set_title('Final held-out accuracy (100 MATH L3–5 prompts)')
    axes[0].set_ylim(0, 100)
    axes[0].grid(True, axis='y', alpha=0.25)

    # Panel B: Delta vs Step-0 baseline (percentage points)
    x2 = np.arange(len(metrics)) * 1.15
    bar_w2 = 0.24
    step_w2 = 0.28
    offsets2 = [-step_w2, 0.0, step_w2]
    axes[1].axhline(0.0, color=colors.theme_gray, linewidth=1.1, linestyle='--')
    for arm, off in zip(ARM_ORDER, offsets2):
        deltas = [(diag_by_arm[arm][m[2]] - base[m[1]]) * 100.0 for m in metrics]
        bars = axes[1].bar(x2 + off, deltas, width=bar_w2, color=ARM_COLORS[arm], label=ARM_LABELS[arm])
        for b, d in zip(bars, deltas):
            va = 'bottom' if d >= 0 else 'top'
            pad = 0.22 if d >= 0 else -0.22
            axes[1].text(b.get_x() + b.get_width() / 2, d + pad, f'{d:+.1f}', ha='center', va=va, fontsize=8.0)

    axes[1].set_xticks(x2, [m[0] for m in metrics])
    axes[1].set_ylabel('Change vs Step-0 baseline (percentage points)')
    axes[1].set_title('Held-out accuracy delta at ~360k tokens (Seed 0)')
    axes[1].set_ylim(-4.5, 8.0)
    axes[1].grid(True, axis='y', alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.07), frameon=False, fontsize=9)
    fig.suptitle('Exploratory Seed 0 held-out accuracy: divergent sampled avg@2 vs greedy ordering')
    save_both(fig, 'seed0_accuracy_comparison')


def plot_wallclock_and_yield(diag_by_arm, runs_by_arm, steps_by_arm):
    """Figure 2: Wall-clock overhead, effective-group yield, and generation throughput."""
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.5), constrained_layout=True)
    x = np.arange(len(ARM_ORDER))
    short_names = [ARM_SHORT[a] for a in ARM_ORDER]

    # Panel A: Training wall-clock breakdown + generation calls
    gen_m = [runs_by_arm[a]['gen_wall_s'] / 60.0 for a in ARM_ORDER]
    trn_m = [runs_by_arm[a]['train_wall_s'] / 60.0 for a in ARM_ORDER]
    sch_m = [runs_by_arm[a]['sched_verify_wall_s'] / 60.0 for a in ARM_ORDER]
    tot_m = [runs_by_arm[a]['total_train_wall_s'] / 60.0 for a in ARM_ORDER]
    calls = [runs_by_arm[a]['gen_calls'] for a in ARM_ORDER]

    axes[0].bar(x, gen_m, width=0.54, label='GPU generation', color=colors.theme_blue)
    axes[0].bar(x, trn_m, width=0.54, bottom=gen_m, label='GRPO backward/step', color=colors.theme_orange)
    axes[0].bar(x, sch_m, width=0.54, bottom=np.array(gen_m) + np.array(trn_m), label='Sched + verify (<0.01%)', color=colors.theme_red)
    for xi, tm, gc in zip(x, tot_m, calls):
        axes[0].text(xi, tm + 1.5, f'{tm:.1f} min\n({gc} calls)', ha='center', va='bottom', fontsize=8.5)
    axes[0].set_xticks(x, short_names)
    axes[0].set_ylabel('Training wall time (minutes)')
    axes[0].set_title('Training wall-clock & generation calls')
    axes[0].set_ylim(0, max(tot_m) * 1.24)
    axes[0].legend(frameon=False, fontsize=8, loc='upper left')
    axes[0].grid(True, axis='y', alpha=0.25)

    # Panel B: Cumulative generated tokens vs training wall time (slope = throughput)
    for arm in ARM_ORDER:
        xs = [0.0] + [s['cum_wall_s'] / 60.0 for s in steps_by_arm[arm]]
        ys = [0.0] + [s['cum_tokens'] / 1000.0 for s in steps_by_arm[arm]]
        tps = diag_by_arm[arm]['gen_tokens_per_s']
        axes[1].plot(
            xs, ys,
            color=ARM_COLORS[arm], marker=ARM_MARKERS[arm], linewidth=2.0, markersize=5,
            label=f"{ARM_LABELS[arm]} ({tps:.0f} tok/s)",
        )
    axes[1].axhline(360.0, color=colors.theme_gray, linestyle=':', linewidth=1.2)
    axes[1].text(2.0, 368.0, '360k target budget', fontsize=8, color=colors.theme_gray)
    axes[1].set_xlabel('Cumulative training wall time (minutes)')
    axes[1].set_ylabel('Cumulative generated tokens (thousands)')
    axes[1].set_title('Token generation trajectory vs wall time')
    axes[1].set_xlim(0, 78)
    axes[1].set_ylim(0, 420)
    axes[1].legend(frameon=False, fontsize=8, loc='lower right')
    axes[1].grid(True, alpha=0.25)

    # Panel C: Effective mixed groups per 100k tokens vs per GPU-hour (spaced paired bars)
    bar_w = 0.29
    offset = 0.18
    per_100k = [diag_by_arm[a]['useful_groups_per_100k_tok'] for a in ARM_ORDER]
    per_hr = [diag_by_arm[a]['useful_groups_per_gpu_hr'] for a in ARM_ORDER]
    ax_r = axes[2].twinx()
    b1 = axes[2].bar(x - offset, per_100k, width=bar_w, color=colors.theme_blue, label='Useful groups / 100k tok')
    b2 = ax_r.bar(x + offset, per_hr, width=bar_w, color=colors.theme_purple, label='Useful groups / GPU-hr')
    for b, v in zip(b1, per_100k):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.25, f'{v:.2f}', ha='center', va='bottom', fontsize=8.0)
    for b, v in zip(b2, per_hr):
        ax_r.text(b.get_x() + b.get_width() / 2, v + 1.1, f'{v:.1f}', ha='center', va='bottom', fontsize=8.0)
    axes[2].set_xticks(x, short_names)
    axes[2].set_ylabel('Effective groups per 100k tokens')
    ax_r.set_ylabel('Effective groups per GPU-hour')
    axes[2].set_title('Effective-group yield (token & wall-time)')
    axes[2].set_ylim(0, 12.2)
    ax_r.set_ylim(0, 54.0)
    axes[2].grid(True, axis='y', alpha=0.25)
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc='upper right')

    fig.suptitle('Real A100 generation overhead, throughput gap, and effective-group yield (Seed 0)')
    save_both(fig, 'seed0_wallclock_and_yield')


def plot_selection_and_optimization(diag_by_arm, steps_by_arm):
    """Figure 3: Selection-bias composition (reward mix & MATH level) and optimizer dynamics."""
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.8), constrained_layout=True)
    x = np.arange(len(ARM_ORDER))
    short_names = [ARM_SHORT[a] for a in ARM_ORDER]

    # Panel A: Reward-count mix (1/4, 2/4, 3/4) with clean inter-bar spacing
    bar_w = 0.21
    step_w = 0.25
    m1 = [diag_by_arm[a]['mix_1of4_share'] * 100.0 for a in ARM_ORDER]
    m2 = [diag_by_arm[a]['mix_2of4_share'] * 100.0 for a in ARM_ORDER]
    m3 = [diag_by_arm[a]['mix_3of4_share'] * 100.0 for a in ARM_ORDER]
    bars1 = axes[0].bar(x - step_w, m1, width=bar_w, label='1/4 correct', color=colors.theme_purple)
    bars2 = axes[0].bar(x, m2, width=bar_w, label='2/4 correct', color=colors.theme_green)
    bars3 = axes[0].bar(x + step_w, m3, width=bar_w, label='3/4 correct', color=colors.theme_cyan)
    for grp in (bars1, bars2, bars3):
        for b in grp:
            v = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, v + 1.5, f'{v:.0f}%', ha='center', va='bottom', fontsize=7.5)
    axes[0].set_xticks(x, short_names)
    axes[0].set_ylabel('Share of effective update groups (%)')
    axes[0].set_title('Reward-mix selection shift', pad=22)
    axes[0].set_ylim(0, 100)
    axes[0].legend(frameon=False, fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.2, columnspacing=0.9)
    axes[0].grid(True, axis='y', alpha=0.25)

    # Panel B: Difficulty composition (Level 3, 4, 5) with legend cleanly outside above axes
    l3 = [diag_by_arm[a]['level3_groups'] / diag_by_arm[a]['useful_groups'] * 100.0 for a in ARM_ORDER]
    l4 = [diag_by_arm[a]['level4_groups'] / diag_by_arm[a]['useful_groups'] * 100.0 for a in ARM_ORDER]
    l5 = [diag_by_arm[a]['level5_groups'] / diag_by_arm[a]['useful_groups'] * 100.0 for a in ARM_ORDER]
    axes[1].bar(x, l3, width=0.52, label='Level 3', color=colors.theme_cyan)
    axes[1].bar(x, l4, width=0.52, bottom=l3, label='Level 4', color=colors.theme_orange)
    axes[1].bar(x, l5, width=0.52, bottom=np.array(l3) + np.array(l4), label='Level 5', color=colors.theme_red)
    for xi, v3, v4, v5 in zip(x, l3, l4, l5):
        axes[1].text(xi, v3 + v4 + v5 / 2, f'L5: {v5:.1f}%', ha='center', va='center', fontsize=8.5, color='white', fontweight='bold')
    axes[1].set_xticks(x, short_names)
    axes[1].set_ylabel('Share of effective update groups (%)')
    axes[1].set_title('MATH difficulty shift in updates', pad=22)
    axes[1].set_ylim(0, 100)
    axes[1].legend(frameon=False, fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.2, columnspacing=0.9)
    axes[1].grid(True, axis='y', alpha=0.25)

    # Panel C: Per-step LoRA gradient norm vs cumulative tokens
    for arm in ARM_ORDER:
        pts = [(s['cum_tokens'] / 1000.0, s['grad_norm']) for s in steps_by_arm[arm]]
        axes[2].plot(
            [p[0] for p in pts], [p[1] for p in pts],
            color=ARM_COLORS[arm], marker=ARM_MARKERS[arm], linewidth=1.8, markersize=5,
            label=ARM_LABELS[arm],
        )
    axes[2].set_xlabel('Cumulative generated tokens (thousands)')
    axes[2].set_ylabel('Mean LoRA L2 gradient norm')
    axes[2].set_title('Per-step gradient norm trajectory', pad=22)
    axes[2].set_xlim(0, 400)
    axes[2].set_ylim(0, 0.18)
    axes[2].legend(frameon=False, fontsize=7.8, loc='upper left')
    axes[2].grid(True, alpha=0.25)

    fig.suptitle('Selection bias (reward balance & Level 5 share) and optimizer gradient dilution (Seed 0)')
    save_both(fig, 'seed0_selection_and_optimization')


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    base, diag_by_arm, runs_by_arm, steps_by_arm = load_data()
    plot_accuracy_comparison(base, diag_by_arm, runs_by_arm)
    plot_wallclock_and_yield(diag_by_arm, runs_by_arm, steps_by_arm)
    plot_selection_and_optimization(diag_by_arm, steps_by_arm)
    print('GENERATED_FIGURES', sorted(p.name for p in FIG_DIR.glob('seed0_*')), flush=True)


if __name__ == '__main__':
    main()
