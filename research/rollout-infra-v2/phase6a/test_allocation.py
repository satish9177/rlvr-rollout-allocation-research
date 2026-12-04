"""Exact-enumeration and causality tests for Phase 6A rollout allocation (CPU, stdlib only)."""

from itertools import product
from math import exp, fsum, log
import unittest

import allocation_math as am
import replay as rp

GRID = (.05, .1, .2, .3, .5, .7, .8, .9, .95)
POLICY = (.65, .40, .70)


def success(policy):
    return fsum(m * r for m, r in zip(am.masses(policy), am.REWARD))


class InducedObjective(unittest.TestCase):
    def test_fixed4_matches_closed_form(self):
        for p in GRID:
            self.assertAlmostEqual(am.weight(am.fixed4, p)[0], am.fixed4_closed_form(p), places=6)

    def test_reward_only_rules_scale_the_reward_gradient(self):
        """With 1/n normalization, every reward-only rule's exact expected update is W(p) * grad p."""
        truth = am.reward_gradient(POLICY)
        p = success(POLICY)
        for name, rule in am.RULES.items():
            g = am.toy_gradient(rule, POLICY, normalize='group')
            w = am.weight(rule, p)[0]
            for a, b in zip(g, truth):
                self.assertAlmostEqual(a, w * b, places=6, msg=name)

    def test_every_rule_is_an_ascent_direction_but_none_equals_fixed4(self):
        for name, rule in am.RULES.items():
            ratios = []
            for p in GRID:
                w, _ = am.weight(rule, p)
                self.assertGreater(w, 0, name)
                ratios.append(w / am.weight(am.fixed4, p)[0])
            if name != 'fixed4':
                # A constant ratio would only rescale the step; a varying ratio reweights prompts.
                self.assertGreater(max(ratios) - min(ratios), .02, name)

    def test_expected_draws_closed_forms(self):
        for p in GRID:
            q = 1 - p
            self.assertAlmostEqual(am.weight(am.seq23, p)[1], 4 - p**3 - q**3, places=12)
            self.assertAlmostEqual(am.weight(am.screen2, p)[1], 4 - 2 * (p**2 + q**2), places=12)
            self.assertAlmostEqual(am.weight(am.fixed4, p)[1], 4, places=12)

    def test_per_draw_signal_ordering(self):
        for p in GRID:
            base = am.weight(am.fixed4, p)
            per = {n: am.weight(r, p) for n, r in am.RULES.items()}
            ratio = {n: (w / d) / (base[0] / base[1]) for n, (w, d) in per.items()}
            self.assertLess(ratio['seq23'], 1)
            self.assertLess(ratio['screen2'], 1)
            self.assertGreater(ratio['until_mixed'], 1)

    def test_token_normalized_surrogate_gradient_matches_enumeration(self):
        """The rule's induced (frozen-sampling) objective has exactly the enumerated expected update."""
        logits = [log(x / (1 - x)) for x in POLICY]
        for rule in (am.fixed4, am.seq23, am.until_mixed):
            enumerated = am.toy_gradient(rule, POLICY, 'tokens')
            for j in range(3):
                values = []
                for step in (-1e-5, 1e-5):
                    z = [x + step if i == j else x for i, x in enumerate(logits)]
                    values.append(am.toy_surrogate(rule, POLICY, [1 / (1 + exp(-x)) for x in z], 'tokens'))
                self.assertAlmostEqual((values[1] - values[0]) / 2e-5, enumerated[j], places=7)

    def test_normalization_and_stopping_change_the_expectation(self):
        ref = am.toy_gradient(am.fixed4, POLICY, 'tokens')
        self.assertGreater(am.compare(am.toy_gradient(am.fixed4, POLICY, 'group'), ref)['relative_bias_l2'], .1)
        for rule in (am.seq23, am.screen2, am.until_mixed):
            self.assertGreater(am.compare(am.toy_gradient(rule, POLICY, 'tokens'), ref)['relative_bias_l2'], .05)

    def test_until_mixed_keeps_every_informative_group_but_raises_per_update_variance(self):
        base, fast = am.toy_moments(am.fixed4, POLICY), am.toy_moments(am.until_mixed, POLICY)
        self.assertAlmostEqual(base['update_probability'], fast['update_probability'], places=12)
        self.assertLess(fast['expected_draws'], base['expected_draws'])
        self.assertGreater(fast['signal_per_draw'], base['signal_per_draw'])
        self.assertGreater(fast['variance_trace'], base['variance_trace'])

    def test_rules_only_read_the_drawn_prefix(self):
        for rule in am.RULES.values():
            for r in product((0, 1), repeat=4):
                n, used = rule(r)
                for tail in product((0, 1), repeat=4 - n):
                    self.assertEqual(rule(r[:n] + tail), (n, used))


def synthetic(rewards_by_group, tokens=5):
    return [dict(seed=0, group=i, id=f'q{i}', family='f', level=1, version=0, mixed=len(set(r)) > 1,
                 update=len(set(r)) > 1, timing={},
                 draws=[dict(index=j, reward=x, tokens=tokens + j, truncated=False, status='parsed', seed=j)
                        for j, x in enumerate(r)]) for i, r in enumerate(rewards_by_group)]


class ReplayCausality(unittest.TestCase):
    def test_draws_are_revealed_in_order_and_bounded(self):
        draws = rp.Draws(synthetic([(1, 1, 1, 1)])[0])
        for _ in range(4):
            draws.take()
        with self.assertRaises(IndexError):
            draws.take()

    def test_stopping_points(self):
        cases = {(1, 1, 1, 1): dict(seq23=3, screen2=2, until_mixed=4, fixed4=4),
                 (1, 0, 1, 1): dict(seq23=4, screen2=4, until_mixed=2, fixed4=4),
                 (0, 0, 1, 0): dict(seq23=4, screen2=2, until_mixed=3, fixed4=4),
                 (0, 0, 0, 1): dict(seq23=3, screen2=2, until_mixed=4, fixed4=4)}
        for rewards, expected in cases.items():
            for name, n in expected.items():
                draws = rp.Draws(synthetic([rewards])[0])
                rp.RULES[name]().collect(draws)
                self.assertEqual(len(draws.revealed), n, (rewards, name))

    def test_decisions_ignore_unrevealed_draws(self):
        for name in ('seq23', 'screen2', 'until_mixed'):
            for r in product((0, 1), repeat=4):
                draws = rp.Draws(synthetic([r])[0])
                updated = rp.RULES[name]().collect(draws)
                n = len(draws.revealed)
                for tail in product((0, 1), repeat=4 - n):
                    other = rp.Draws(synthetic([r[:n] + tail])[0])
                    self.assertEqual((rp.RULES[name]().collect(other), len(other.revealed)), (updated, n))

    def test_cell_skip_uses_only_earlier_groups(self):
        rule = rp.CellSkip(2)
        history = {('f', 1): [False, False]}
        self.assertTrue(rule.skip(('f', 1), history))
        history[('f', 1)] += ['skipped', 'skipped']
        self.assertFalse(rule.skip(('f', 1), history))
        self.assertFalse(rule.skip(('g', 1), {('g', 1): [False, True]}))

    def test_fixed4_replay_reproduces_the_archive_exactly(self):
        from archive import SEEDS, qualification_tokens, stream
        for seed in SEEDS:
            groups = stream(seed)
            out = rp.replay(rp.Fixed4(), groups, qualification_tokens(seed), dict(
                seconds_per_draw=0, seconds_per_token=0, forward_per_draw=0, per_update=1))
            self.assertIsNone(out['first_divergence'])
            self.assertEqual(out['updates'], 24)
            self.assertEqual(out['tokens'], sum(d['tokens'] for g in groups for d in g['draws']))


if __name__ == '__main__':
    unittest.main()
