"""Exact objectives induced by rollout-allocation rules, by enumeration, using stdlib only.

Binary-reward model. For one prompt let p(theta) be the success probability. A response's score
satisfies E[grad log pi(y) 1{r=1}] = grad p and E[grad log pi(y) 1{r=0}] = -grad p, so for any rule that
decides from rewards alone, E[g | rewards] = sum_i A_i (r_i/p - (1-r_i)/(1-p)) grad p. The expected
update is therefore W(p) grad p, an ascent direction on that prompt's success probability whenever
W(p) > 0, and the rule's induced objective is sum_x Phi(p_x) with Phi' = W. Rules differ only through W,
which is the prompt weighting each one applies. Fixed-group GRPO is the reference W.

Token normalization is not reward-only: a group's token total correlates with its rewards. That case is
enumerated separately on the Phase 5A finite trajectory toy (lengths 1, 2, 3, 3), where the surrogate
gradient of each rule is computed exactly and checked against finite differences.
"""

from itertools import product
from math import fsum, prod, sqrt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase5a'))
from estimators import PATHS, REWARD, probabilities  # noqa: E402

G = 4
EPS = 1e-8


def advantages(rewards):
    m = sum(rewards) / len(rewards)
    s = sqrt(sum((r - m) ** 2 for r in rewards) / len(rewards))
    return [(r - m) / (s + EPS) for r in rewards]


# A rule maps the ordered potential rewards (r1..r4) to (draws taken, indices entering the update or None).
# It may only use rewards at indices smaller than the draw it is deciding to take; tests check this.
def fixed4(r):
    return 4, (0, 1, 2, 3)


def seq23(r):
    if r[0] != r[1]:
        return 4, (0, 1, 2, 3)
    if r[2] != r[0]:
        return 4, (0, 1, 2, 3)
    return 3, None


def screen2(r):
    return (4, (0, 1, 2, 3)) if r[0] != r[1] else (2, None)


def until_mixed(r):
    """Variable group size: stop at the first mixed prefix (n >= 2), else at four; use what was drawn."""
    for n in (2, 3, 4):
        if len(set(r[:n])) > 1:
            return n, tuple(range(n))
    return 4, (0, 1, 2, 3)


RULES = dict(fixed4=fixed4, seq23=seq23, screen2=screen2, until_mixed=until_mixed)


def weight(rule, p):
    """W(p) and expected draws D(p) under group-size (1/n) normalization."""
    w, d = [], []
    for r in product((0, 1), repeat=G):
        mass = prod(p if x else 1 - p for x in r)
        n, used = rule(r)
        d.append(mass * n)
        if used:
            rs = [r[i] for i in used]
            a = advantages(rs)
            w.append(mass * fsum(ai * (ri / p - (1 - ri) / (1 - p)) for ai, ri in zip(a, rs)) / len(used))
    return fsum(w), fsum(d)


def fixed4_closed_form(p):
    """W_fixed4(p) = E[std_k] / (p(1-p)) with k ~ Bin(4, p), std_k = sqrt(k/4 (1 - k/4)) (EPS ignored)."""
    from math import comb
    return fsum(comb(4, k) * p**k * (1 - p)**(4 - k) * sqrt(k / 4 * (1 - k / 4)) for k in range(5)) / (p * (1 - p))


# ---- Finite trajectory toy with token normalization (Phase 5A PATHS). ----

def masses(policy):
    return [prod(probabilities(path, policy)) for path in PATHS]


def score(index, policy):
    vector = [0.] * len(policy)
    for h, action in PATHS[index]:
        vector[h] += action - policy[h]
    return vector


def toy_gradient(rule, policy, normalize='tokens'):
    """Exact expected update over ordered four-draw groups: E[1{used} sum_i A_i grad log pi(y_i) / N]."""
    m = masses(policy)
    total = [0.] * len(policy)
    for group in product(range(len(PATHS)), repeat=G):
        rewards = tuple(REWARD[i] for i in group)
        _, used = rule(rewards)
        if not used:
            continue
        members = [group[i] for i in used]
        a = advantages([REWARD[i] for i in members])
        norm = sum(len(PATHS[i]) for i in members) if normalize == 'tokens' else len(members)
        mass = prod(m[i] for i in group)
        for ai, i in zip(a, members):
            for h, v in enumerate(score(i, policy)):
                total[h] += mass * ai * v / norm
    return total


def toy_surrogate(rule, frozen, policy, normalize='tokens'):
    """Frozen-sampling surrogate whose gradient at policy == frozen is the rule's expected update."""
    from math import log
    m0, m = masses(frozen), masses(policy)
    value = 0.
    for group in product(range(len(PATHS)), repeat=G):
        rewards = tuple(REWARD[i] for i in group)
        _, used = rule(rewards)
        if not used:
            continue
        members = [group[i] for i in used]
        a = advantages([REWARD[i] for i in members])
        norm = sum(len(PATHS[i]) for i in members) if normalize == 'tokens' else len(members)
        value += prod(m0[i] for i in group) * fsum(ai * log(m[i]) for ai, i in zip(a, members)) / norm
    return value


def reward_gradient(policy):
    """True gradient of expected reward in the toy, for the ascent check."""
    m = masses(policy)
    total = [0.] * len(policy)
    for i, (mass, r) in enumerate(zip(m, REWARD)):
        for h, v in enumerate(score(i, policy)):
            total[h] += mass * r * v
    return total


def compare(x, ref):
    dot = fsum(a * b for a, b in zip(x, ref))
    nx, nr = sqrt(fsum(a * a for a in x)), sqrt(fsum(b * b for b in ref))
    diff = sqrt(fsum((a - b) ** 2 for a, b in zip(x, ref)))
    return dict(cosine=dot / (nx * nr), relative_bias_l2=diff / nr, norm_ratio=nx / nr)


def toy_moments(rule, policy, normalize='tokens'):
    """Exact mean, total second moment and variance trace of the per-group update, and expected draws."""
    m = masses(policy)
    mean = [0.] * len(policy)
    second = draws = updates = 0.
    for group in product(range(len(PATHS)), repeat=G):
        mass = prod(m[i] for i in group)
        rewards = tuple(REWARD[i] for i in group)
        n, used = rule(rewards)
        draws += mass * n
        vector = [0.] * len(policy)
        if used:
            members = [group[i] for i in used]
            a = advantages([REWARD[i] for i in members])
            if any(a):
                updates += mass
            norm = sum(len(PATHS[i]) for i in members) if normalize == 'tokens' else len(members)
            for ai, i in zip(a, members):
                for h, v in enumerate(score(i, policy)):
                    vector[h] += ai * v / norm
        mean = [x + mass * v for x, v in zip(mean, vector)]
        second += mass * fsum(v * v for v in vector)
    variance = second - fsum(x * x for x in mean)
    signal = fsum(x * x for x in mean)
    return dict(mean_norm=sqrt(signal), variance_trace=variance, expected_draws=draws, update_probability=updates,
                signal_per_draw=sqrt(signal) / draws, snr_per_update=signal / variance)


def report(policy=(.65, .40, .70), grid=(.05, .1, .2, .3, .5, .7, .8, .9, .95)):
    out = dict(weights={}, toy={})
    for name, rule in RULES.items():
        rows = []
        for p in grid:
            w, d = weight(rule, p)
            w0, d0 = weight(fixed4, p)
            rows.append(dict(p=p, W=w, draws=d, W_ratio_to_fixed4=w / w0, W_per_draw_ratio=(w / d) / (w0 / d0)))
        out['weights'][name] = rows
    ref = toy_gradient(fixed4, policy)
    truth = reward_gradient(policy)
    for name, rule in RULES.items():
        for normalize in ('tokens', 'group'):
            g = toy_gradient(rule, policy, normalize)
            out['toy'][f'{name}/{normalize}'] = dict(vs_fixed4_tokens=compare(g, ref), vs_reward_gradient=compare(g, truth),
                                                     moments=toy_moments(rule, policy, normalize))
    return out


if __name__ == '__main__':
    import json
    print(json.dumps(report(), indent=1))
