"""Finite-support gradient oracles and seeded Monte Carlo, using stdlib only."""

import argparse
from dataclasses import dataclass
from itertools import product
import json
from math import exp, fsum, isfinite, prod, sqrt
from pathlib import Path
from random import Random

PATHS = (((0, 0),), ((0, 1), (1, 0)), ((0, 1), (1, 1), (2, 0)), ((0, 1), (1, 1), (2, 1)))
REWARD = (0, 1, 0, 1)
G = 4
C = 2.
SEEDS = (50011, 50023, 50047, 50051, 50069, 50077, 50101, 50111)
SAMPLES = 4096
TARGET = (.65, .40, .70)
SCENARIOS = {'nearby': (.61, .44, .67), 'rare_success_under_behavior': (.24, .77, .09)}


@dataclass(frozen=True)
class Sample:
    gradient: tuple
    weights: tuple


def probabilities(path, policy):
    return tuple(policy[h] if action else 1-policy[h] for h, action in path)


def check_policy(p, q):
    if len(p) != 3 or len(q) != 3 or any(not isfinite(x) or not 0 <= x <= 1 for x in (*p, *q)):
        raise ValueError('Expected three valid Bernoulli transitions')
    for path in PATHS:
        if prod(probabilities(path, p)) > 0 and prod(probabilities(path, q)) == 0:
            raise ValueError('Target support is missing from the actual behavior')
    # This toy also needs target log scores for every behavior draw.
    if any(not 0 < x < 1 for x in (*p, *q)):
        raise ValueError('The score experiment requires two interior full-support policies')


def cis_weight(p, q):
    """Yu et al. Algorithm 1, lambda=1 and the published uncertainty floor."""
    return min(p/q, 1+max(1-p, .005))


def score(path, p, factors):
    vector = [0.] * len(p)
    for (h, action), factor in zip(path, factors, strict=True):
        vector[h] = factor * (action-p[h])
    return tuple(vector)


def combine(vectors):
    return tuple(fsum(xs) for xs in zip(*vectors, strict=True))


def scale(x, amount):
    return tuple(amount*v for v in x)


def member(p, q, method, index):
    path = PATHS[index]
    ps, qs = probabilities(path, p), probabilities(path, q)
    ratios = tuple(a/b for a,b in zip(ps, qs, strict=True))
    if method in ('onpolicy', 'uncorrected'):
        multipliers, weights = (1.,)*len(path), (1.,)
    elif method in ('exact_trajectory', 'sequence_tis'):
        weight = prod(ratios)
        if method == 'sequence_tis':
            weight = min(weight, C)
        multipliers, weights = (weight,)*len(path), (weight,)
    elif method == 'token_tis':
        weights = multipliers = tuple(min(v, C) for v in ratios)
    elif method == 'token_cis':
        weights = multipliers = tuple(cis_weight(a,b) for a,b in zip(ps, qs, strict=True))
    else:
        raise ValueError(method)
    return Sample(score(path,p,multipliers), weights)


def continuation_value(p, prefix):
    matching = [(prod(probabilities(path,p)), REWARD[i]) for i,path in enumerate(PATHS)
                if path[:len(prefix)] == prefix]
    return fsum(mass*r for mass,r in matching)/fsum(mass for mass,_ in matching)


def oracle(p,q,index):
    path = PATHS[index]
    weights = tuple(prod(probabilities(path[:t],p))/prod(probabilities(path[:t],q)) for t in range(1,len(path)+1))
    factors = (w*continuation_value(p,path[:i]) for i,w in enumerate(weights,start=1))
    return Sample(score(path,p,factors), weights)


def group_advantages(group):
    rewards = [REWARD[i] for i in group]
    avg = sum(rewards)/len(rewards)
    std = sqrt(sum((r-avg)**2 for r in rewards)/len(rewards))
    return [(r-avg)/(std+1e-8) for r in rewards]


def conditional_group_advantages(p):
    """Integrate the other G-1 members under the target, including the token denominator."""
    masses = distribution(p, False)
    values = []
    for member_id in range(len(PATHS)):
        terms = []
        for rest in product(range(len(PATHS)), repeat=G-1):
            group = (member_id, *rest)
            token_count = sum(len(PATHS[i]) for i in group)
            terms.append(prod(masses[i] for i in rest) * group_advantages(group)[0] / token_count)
        values.append(fsum(terms))
    return values


def grouped(p,q,method,group,conditional=None):
    if method == 'group_oracle':
        draws = [member(p, q, 'exact_trajectory', i) for i in group]
        return Sample(combine(scale(draw.gradient, conditional[i])
                              for i, draw in zip(group, draws, strict=True)),
                      tuple(draw.weights[0] for draw in draws))
    advantage = group_advantages(group)
    tokens = sum(len(PATHS[i]) for i in group)
    if method in ('joint_exact', 'joint_tis'):
        weight = prod(member(p,q,'exact_trajectory',i).weights[0] for i in group)
        if method == 'joint_tis':
            weight = min(weight, C)
        grad = combine(scale(member(p,q,'uncorrected',i).gradient, a*weight/tokens)
                       for i,a in zip(group,advantage,strict=True))
        return Sample(grad,(weight,))
    samples = [member(p,q,method,i) for i in group]
    gradient = combine(scale(s.gradient,a/tokens) for s,a in zip(samples,advantage,strict=True))
    return Sample(gradient,tuple(w for s in samples for w in s.weights))


def distribution(p, grouped_objective):
    masses = [prod(probabilities(path,p)) for path in PATHS]
    return [prod(masses[i] for i in g) for g in product(range(len(PATHS)), repeat=G)] if grouped_objective else masses


def dot(a,b):
    return fsum(x*y for x,y in zip(a,b,strict=True))


def compare(mean, reference):
    bias = tuple(a-b for a,b in zip(mean,reference,strict=True))
    mag, ref = sqrt(dot(mean,mean)), sqrt(dot(reference,reference))
    return dict(gradient=mean,bias=bias,bias_l2=sqrt(dot(bias,bias)), relative_bias_l2=sqrt(dot(bias,bias))/ref,
                cosine=dot(mean,reference)/(mag*ref) if mag else None,
                relative_norm_error=abs(mag-ref)/ref)


def moments(samples, masses, reference=None):
    avg = combine(scale(x.gradient,m) for x,m in zip(samples,masses,strict=True))
    variance = fsum(m*fsum((v-u)**2 for v,u in zip(x.gradient,avg,strict=True))
                    for x,m in zip(samples,masses,strict=True))
    n = fsum(m*len(x.weights) for x,m in zip(samples,masses,strict=True))
    w = fsum(m*fsum(x.weights) for x,m in zip(samples,masses,strict=True))
    w2 = fsum(m*dot(x.weights,x.weights) for x,m in zip(samples,masses,strict=True))
    return dict(gradient=avg,variance_trace=variance,ess_fraction=w*w/(n*w2)) | (
        compare(avg, reference) if reference is not None else {})


def approx(samples,masses,reference,expected,draws):
    rows = []
    for seed in SEEDS:
        counts = [0]*len(samples)
        for i in Random(seed).choices(range(len(samples)),weights=masses,k=draws):
            counts[i] += 1
        got = moments(samples,[count/draws for count in counts],reference)
        rows.append(dict(seed=seed,**got,mean_to_enumeration_l2=sqrt(fsum(
            (a-b)**2 for a,b in zip(got['gradient'],expected['gradient'],strict=True)))))
    return dict(per_seed=rows,rmse_to_reference=sqrt(fsum(x['bias_l2']**2 for x in rows)/len(rows)),
                rmse_to_enumeration=sqrt(fsum(x['mean_to_enumeration_l2']**2 for x in rows)/len(rows)),
                expected_mc_rms=sqrt(expected['variance_trace']/draws))


def experiment(p,q,grouped_objective,draws=SAMPLES):
    check_policy(p,q)
    events = list(product(range(len(PATHS)),repeat=G)) if grouped_objective else list(range(len(PATHS)))
    conditional = conditional_group_advantages(p) if grouped_objective else None
    method_names = ['onpolicy','uncorrected','sequence_tis','token_tis','token_cis','exact_trajectory']
    method_names += ['joint_exact','joint_tis','group_oracle'] if grouped_objective else ['prefix_oracle']
    p_mass, q_mass = distribution(p,grouped_objective), distribution(q,grouped_objective)
    results = {}
    for method in method_names:
        if grouped_objective:
            samples = [grouped(p,q,method,event,conditional) for event in events]
        elif method == 'prefix_oracle':
            samples = [oracle(p,q,event) for event in events]
        else:
            members = [member(p,q,method,event) for event in events]
            samples = [Sample(scale(s.gradient,REWARD[i]),s.weights) for i,s in enumerate(members)]
        masses = p_mass if method == 'onpolicy' else q_mass
        if method == 'onpolicy':
            reference = moments(samples,masses)['gradient']
        exact = moments(samples,masses,reference)
        exact['mse_at_mc_n'] = exact['bias_l2']**2+exact['variance_trace']/draws
        unit = {'token_tis':'token', 'token_cis':'token', 'prefix_oracle':'prefix token',
                'joint_exact':'group','joint_tis':'group'}.get(method,'trajectory')
        if grouped_objective and method in ('onpolicy','uncorrected'):
            unit = 'group'
        results[method] = dict(weight_unit=unit,enumeration=exact,
                               monte_carlo=approx(samples,masses,reference,exact,draws))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    data = dict(target=TARGET,behavior=SCENARIOS,paths=PATHS,rewards=REWARD,
                samples_per_seed=SAMPLES,seeds=SEEDS,group_size=G,cap=C,
                experiments={name:{kind:experiment(TARGET,q,kind=='group')
                             for kind in ('terminal','group')} for name,q in SCENARIOS.items()})
    args.output.write_bytes((json.dumps(data,indent=2,allow_nan=False)+'\n').encode())


if __name__ == '__main__':
    main()
