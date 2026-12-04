"""Causal replay of rollout-allocation rules over the archived Phase 5D draw stream.

Each rule sees a draw's reward and length only after deciding to take it, and sees earlier groups
only through what it actually drew. Homogeneous groups produce no update, so skipping or truncating
them leaves the archived policy trajectory unchanged. A replay is therefore exact up to the first
group whose update decision differs from the archived run (its first divergence). After that the
archived draws no longer come from the policy the rule would have produced, and the remaining figures
are an approximation that holds the archived policy trajectory fixed. Replay never measures learning.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from archive import SEEDS, qualification_tokens, stream

HERE = Path(__file__).resolve().parent
GROUP = 4


class Draws:
    """Reveals one archived draw at a time, in sampling order, and records exactly what was revealed."""

    def __init__(self, group):
        self._draws = group['draws']
        self.revealed = []

    def take(self):
        if len(self.revealed) == GROUP:
            raise IndexError('A group has only four archived draws')
        draw = self._draws[len(self.revealed)]
        self.revealed.append(draw)
        return draw['reward']


class Fixed4:
    """Phase 5D control: four draws, one update per mixed group, homogeneous groups charged and skipped."""
    name = 'fixed4'

    def skip(self, cell, history):
        return False

    def collect(self, draws):
        rewards = [draws.take() for _ in range(GROUP)]
        return len(set(rewards)) > 1


class Sequential23(Fixed4):
    """SARA-style n=2 -> 3 probing completed to G=4: abandon when the first three rewards agree."""
    name = 'seq23'

    def collect(self, draws):
        rewards = [draws.take(), draws.take()]
        if rewards[0] == rewards[1]:
            rewards.append(draws.take())
            if len(set(rewards)) == 1:
                return False
        rewards += [draws.take() for _ in range(GROUP - len(rewards))]
        return len(set(rewards)) > 1


class Screen2(Fixed4):
    """Abandon whenever the first two rewards agree (strongest reward-based stopping)."""
    name = 'screen2'

    def collect(self, draws):
        rewards = [draws.take(), draws.take()]
        if rewards[0] == rewards[1]:
            return False
        rewards += [draws.take(), draws.take()]
        return True


class UntilMixed(Fixed4):
    """Variable group size: stop at the first mixed prefix (n >= 2) and update on the drawn responses;
    homogeneous groups still take four draws and no update."""
    name = 'until_mixed'

    def collect(self, draws):
        rewards = [draws.take(), draws.take()]
        while len(set(rewards)) == 1 and len(rewards) < GROUP:
            rewards.append(draws.take())
        return len(set(rewards)) > 1


class CellSkip(Fixed4):
    """Skip a scheduled prompt before drawing when the last K visits of its family/level cell were all
    homogeneous; always re-probe after skipping K prompts of that cell. Uses only earlier groups."""

    def __init__(self, k=2):
        self.k = k
        self.name = f'cellskip{k}'

    def skip(self, cell, history):
        visits = history[cell]
        recent = [v for v in visits if v != 'skipped'][-self.k:]
        skipped_run = 0
        for v in reversed(visits):
            if v != 'skipped':
                break
            skipped_run += 1
        return len(recent) == self.k and not any(recent) and skipped_run < self.k


RULES = {'fixed4': Fixed4, 'seq23': Sequential23, 'screen2': Screen2, 'until_mixed': UntilMixed,
         'cellskip2': lambda: CellSkip(2),
         'cellskip3': lambda: CellSkip(3)}


def replay(rule, groups, qual_tokens, cost):
    history = defaultdict(list)
    out = dict(rule=rule.name, groups=len(groups), skipped=0, draws=0, tokens=0, updates=0, informative_complete=0,
               lost_updates=0, extra_updates=0, first_divergence=None)
    exact = None
    for g in groups:
        cell = (g['family'], g['level'])
        if rule.skip(cell, history):
            history[cell].append('skipped')
            out['skipped'] += 1
            updated = False
            revealed = []
        else:
            draws = Draws(g)
            updated = rule.collect(draws)
            revealed = draws.revealed
            if revealed != g['draws'][:len(revealed)]:
                raise AssertionError('Draws revealed out of order')
            history[cell].append(len({d['reward'] for d in revealed}) > 1)
        out['draws'] += len(revealed)
        out['tokens'] += sum(d['tokens'] for d in revealed)
        out['updates'] += updated
        out['informative_complete'] += updated
        if updated and g['update'] and len(revealed) < GROUP and out['first_divergence'] is None:
            out['first_divergence'] = g['group']
            exact = dict(groups=g['group'], draws=out['draws'] - len(revealed),
                         tokens=out['tokens'] - sum(d['tokens'] for d in revealed), updates=out['updates'] - 1)
        if updated != g['update']:
            out['lost_updates' if g['update'] else 'extra_updates'] += 1
            if out['first_divergence'] is None:
                out['first_divergence'] = g['group']
                exact = dict(groups=g['group'], draws=out['draws'] - len(revealed),
                             tokens=out['tokens'] - sum(d['tokens'] for d in revealed),
                             updates=out['updates'] - updated)
    # Qualification follows each update; charge the measured tokens of the same archived version count.
    versions = sorted(qual_tokens)
    out['qualification_tokens'] = sum(qual_tokens[v] for v in versions[:out['updates'] + 1])
    out['total_tokens'] = out['tokens'] + out['qualification_tokens']
    seconds = (cost['seconds_per_draw'] * out['draws'] + cost['seconds_per_token'] * out['tokens']
               + cost['forward_per_draw'] * out['draws'] + cost['per_update'] * out['updates'])
    out['estimated_loop_minutes'] = seconds / 60
    out['updates_per_1k_training_tokens'] = 1000 * out['updates'] / out['tokens']
    out['updates_per_1k_total_tokens'] = 1000 * out['updates'] / out['total_tokens']
    out['updates_per_loop_minute'] = out['updates'] / out['estimated_loop_minutes']
    out['exact_prefix'] = exact or dict(groups=len(groups), draws=out['draws'], tokens=out['tokens'],
                                        updates=out['updates'])
    return out


def costs(groups):
    from analyze import linear_fit
    a, b = linear_fit([(GROUP, sum(d['tokens'] for d in g['draws'])) for g in groups],
                      [g['timing']['generation_s'] for g in groups])
    updates = [g for g in groups if g['update']]
    per_update = mean(sum(g['timing'][k] for k in ('autograd_forward_s', 'backward_s', 'optimizer_s', 'publication_s',
                                                   'qualification_s')) for g in updates)
    return dict(seconds_per_draw=a, seconds_per_token=b, forward_per_draw=mean(g['timing']['forward_s'] for g in groups) / GROUP,
                per_update=per_update)


def run():
    streams = {seed: stream(seed) for seed in SEEDS}
    cost = costs([g for s in streams.values() for g in s])
    results = defaultdict(dict)
    for name, factory in RULES.items():
        for seed in SEEDS:
            results[name][seed] = replay(factory(), streams[seed], qualification_tokens(seed), cost)
    summary = {}
    for name, rows in results.items():
        rows = list(rows.values())
        summary[name] = {k: round(sum(r[k] for r in rows), 3) for k in ('draws', 'tokens', 'updates', 'skipped',
                                                                      'lost_updates', 'qualification_tokens', 'total_tokens',
                                                                      'estimated_loop_minutes')}
        summary[name].update(
            updates_per_1k_training_tokens=round(1000 * summary[name]['updates'] / summary[name]['tokens'], 3),
            updates_per_1k_total_tokens=round(1000 * summary[name]['updates'] / summary[name]['total_tokens'], 3),
            updates_per_loop_minute=round(summary[name]['updates'] / summary[name]['estimated_loop_minutes'], 3),
            exact_prefix_groups=[r['exact_prefix']['groups'] for r in rows],
            exact_prefix_updates_per_1k_training_tokens=round(
                1000 * sum(r['exact_prefix']['updates'] for r in rows) / max(1, sum(r['exact_prefix']['tokens'] for r in rows)), 3))
    return dict(cost_model=cost, summary=summary, per_seed=results,
                note='Replay predictions over archived draws; exact only up to each first divergence; not learning.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'replay_results.json')
    args = parser.parse_args()
    result = run()
    args.out.write_bytes((json.dumps(result, indent=2, default=str) + '\n').encode())
    print(json.dumps(dict(cost_model=result['cost_model'], summary=result['summary']), indent=1))


if __name__ == '__main__':
    main()
