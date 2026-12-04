"""Frozen Phase 6B decision rules: bootstrap, Holm-adjusted P1, P2 and the four-way research outcome.

All thresholds come from ALLOCATION_COMPARISON_PROTOCOL_V1 and EXECUTION_SUPPLEMENT_V1; none depend on
outcomes. Inputs are per-seed, per-prompt paired differences (candidate minus fixed4) on held-out greedy
exact match, keyed by prompt with its family/level stratum.
"""

import numpy as np

REPLICATES = 10_000
BOOTSTRAP_SEED = 86011
ALPHA = .05
P1_MIN_GAIN = .03
P2_MIN_SAVING = .10
P2_MARGIN = -.03
UPDATES = 24


def bootstrap(diff, strata, seeds_axis=True, replicates=REPLICATES, seed=BOOTSTRAP_SEED):
    """diff: array [seeds, prompts] of paired differences (draws already averaged per prompt).
    Resamples prompts within strata and, jointly, the seeds. Each call uses its own fixed generator."""
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(np.asarray(strata) == s) for s in sorted(set(strata))]
    estimates = np.empty(replicates)
    for b in range(replicates):
        chosen = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        rows = rng.integers(0, diff.shape[0], diff.shape[0]) if seeds_axis else np.arange(diff.shape[0])
        estimates[b] = diff[rows][:, chosen].mean()
    return dict(estimate=float(diff.mean()), per_seed=[float(x) for x in diff.mean(axis=1)],
                replicates=estimates, p_one_sided=float((1 + np.sum(estimates <= 0)) / (1 + replicates)))


def percentile(result, q):
    return float(np.percentile(result['replicates'], q))


def holm_p1(results):
    """results: {candidate: bootstrap result at E_tok}. Holm step-down over the candidates, two-sided
    family alpha 0.05: the j-th smallest one-sided p (0-based) is tested with lower bound at percentile
    100 * ALPHA / (2 * (m - j)); testing stops at the first non-rejection. P1 additionally requires the
    unadjusted estimate >= +3 pp and at least two of three seeds positive."""
    m = len(results)
    order = sorted(results, key=lambda c: (results[c]['p_one_sided'], c))
    decisions, still_testing = {}, True
    for j, name in enumerate(order):
        r = results[name]
        q = 100 * ALPHA / (2 * (m - j))
        bound = percentile(r, q)
        rejected = still_testing and bound > 0
        still_testing = still_testing and rejected
        positive = sum(x > 0 for x in r['per_seed'])
        decisions[name] = dict(holm_rank=j, lower_percentile=q, lower_bound=bound, holm_rejected=rejected,
                               estimate=r['estimate'], per_seed=r['per_seed'], p_one_sided=r['p_one_sided'],
                               seeds_positive=positive,
                               passed=rejected and r['estimate'] >= P1_MIN_GAIN and positive >= 2)
    return decisions


def p2(candidate, control, ni):
    """candidate/control: per-seed dicts with reached_v24, tokens_to_v24, loop_s_to_v24.
    ni: bootstrap result of the paired greedy difference at E_upd (None if any run missed v24)."""
    reached = all(c['reached_v24'] for c in candidate) and all(f['reached_v24'] for f in control)
    if not reached:
        return dict(reached_all=False, passed=False, cost_passed=False, non_inferior=None,
                    note='P2 requires every compared run to reach 24 qualified updates')
    tokens = [c['tokens_to_v24'] <= (1 - P2_MIN_SAVING) * f['tokens_to_v24'] for c, f in zip(candidate, control)]
    loop = [c['loop_s_to_v24'] <= (1 - P2_MIN_SAVING) * f['loop_s_to_v24'] for c, f in zip(candidate, control)]
    lower = percentile(ni, 2.5)
    non_inferior = lower >= P2_MARGIN
    cost = all(tokens) and all(loop)
    return dict(reached_all=True, token_saving_each_seed=tokens, loop_saving_each_seed=loop,
                token_ratio=[c['tokens_to_v24'] / f['tokens_to_v24'] for c, f in zip(candidate, control)],
                loop_ratio=[c['loop_s_to_v24'] / f['loop_s_to_v24'] for c, f in zip(candidate, control)],
                ni_estimate=ni['estimate'], ni_lower_bound=lower, non_inferior=non_inferior,
                cost_passed=cost, passed=cost and non_inferior)


def outcome(p1_passed, p2_result):
    if p1_passed:
        return '1: higher learning at matched token budget'
    if p2_result['passed']:
        return '2: lower compute cost at statistically non-inferior learning'
    if p2_result.get('cost_passed'):
        return '3: compute savings without established learning non-inferiority'
    return '4: no demonstrated efficiency improvement'
