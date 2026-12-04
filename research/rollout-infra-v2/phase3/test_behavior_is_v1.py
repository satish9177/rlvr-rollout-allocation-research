"""Exact CPU oracles for the separately versioned off-policy estimator proposal."""

from fractions import Fraction as F
from itertools import product
import math
import unittest


# Three variable-length trajectories, with stop represented as an action. Each tuple
# contains the actual conditional probabilities along its sampled path.
BEHAVIOR = {'stop': (F(3, 5),), 'continue/stop': (F(2, 5), F(3, 4)),
            'continue/answer': (F(2, 5), F(1, 4))}
TARGET = {'stop': (F(1, 5),), 'continue/stop': (F(4, 5), F(1, 2)),
          'continue/answer': (F(4, 5), F(1, 2))}
REWARD = {'stop': 0, 'continue/stop': 0, 'continue/answer': 1}


def trajectory_weights(target, behavior):
    if target.keys() != behavior.keys():
        raise ValueError('Full action support audit is required')
    weights = {}
    for key, p in target.items():
        q = behavior[key]
        if any(prob is None or not 0 <= prob <= 1 for prob in q + p):
            raise ValueError('Missing or invalid behavior/target probability')
        if len(p) != len(q) or not p:
            raise ValueError('Probability positions differ')
        p_mass, q_mass = math.prod(p), math.prod(q)
        if p_mass and not q_mass:
            raise ValueError('Target support is absent from behavior')
        if q_mass:
            weights[key] = p_mass / q_mass
    return weights


def expectation(paths, values):
    return sum(math.prod(probabilities) * values[key] for key, probabilities in paths.items())


class BehaviorImportanceSamplingTests(unittest.TestCase):
    def test_trajectory_is_and_unit_ratios(self):
        self.assertEqual(sum(map(math.prod, BEHAVIOR.values())), 1)
        self.assertEqual(sum(map(math.prod, TARGET.values())), 1)
        weights = trajectory_weights(TARGET, BEHAVIOR)
        self.assertEqual(weights['continue/answer'], 4)
        self.assertEqual(expectation(BEHAVIOR, weights), 1)
        self.assertEqual(expectation(BEHAVIOR, {k: weights[k] * REWARD[k] for k in weights}),
                         expectation(TARGET, REWARD))
        self.assertEqual(set(trajectory_weights(BEHAVIOR, BEHAVIOR).values()), {1})

    def test_per_decision_uses_the_prefix_and_token_local_weight_is_biased(self):
        # Reward when continuation is selected, plus four for a final answer.
        step_rewards = {'stop': (0,), 'continue/stop': (1, 0), 'continue/answer': (1, 4)}
        target_reward = expectation(TARGET, {k: sum(r) for k, r in step_rewards.items()})
        per_decision, local = {}, {}
        for key, rewards in step_rewards.items():
            ratios = [p / q for p, q in zip(TARGET[key], BEHAVIOR[key], strict=True)]
            per_decision[key] = sum(r * math.prod(ratios[:i + 1]) for i, r in enumerate(rewards))
            local[key] = sum(r * w for r, w in zip(rewards, ratios, strict=True))
        self.assertEqual(expectation(BEHAVIOR, per_decision), target_reward)
        self.assertNotEqual(expectation(BEHAVIOR, local), target_reward)

    def test_truncation_masking_and_raw_denominator_are_not_exact(self):
        weights = trajectory_weights(TARGET, BEHAVIOR)
        capped = {k: min(w, 2) * REWARD[k] for k, w in weights.items()}
        band = {k: w * REWARD[k] if F(1, 2) <= w <= 2 else 0 for k, w in weights.items()}
        # This could be a raw pre-temperature/top-k/top-p denominator. Actual draws still come from q.
        wrong = trajectory_weights(TARGET, TARGET)
        self.assertEqual(expectation(BEHAVIOR, capped), F(1, 5))
        self.assertEqual(expectation(BEHAVIOR, band), 0)
        self.assertEqual(expectation(BEHAVIOR, {k: wrong[k] * REWARD[k] for k in wrong}), F(1, 10))
        self.assertEqual(expectation(TARGET, REWARD), F(2, 5))

    def test_support_audit_missing_and_zero_probabilities(self):
        for bad in ({**BEHAVIOR, 'continue/answer': (F(2, 5), 0)},
                    {**BEHAVIOR, 'continue/answer': (F(2, 5), None)},
                    {**BEHAVIOR, 'continue/answer': (F(2, 5),)},
                    {k: q for k, q in BEHAVIOR.items() if k != 'continue/answer'}):
            with self.assertRaises(ValueError):
                trajectory_weights(TARGET, bad)

    def test_post_filter_normalization_and_common_support(self):
        raw = {'a': (F(1, 2),), 'b': (F(3, 10),), 'c': (F(1, 5),)}
        retained = ('a', 'b')
        normalizer = sum(raw[k][0] for k in retained)
        processed = {k: (p[0] / normalizer if k in retained else F(0),) for k, p in raw.items()}
        self.assertEqual(processed, {'a': (F(5, 8),), 'b': (F(3, 8),), 'c': (F(0),)})
        with self.assertRaisesRegex(ValueError, 'support'):
            trajectory_weights(raw, processed)
        common = {'a': (F(3, 4),), 'b': (F(1, 4),), 'c': (F(0),)}
        weights = trajectory_weights(common, processed)
        self.assertEqual(sum(processed[k][0] * w for k, w in weights.items()), 1)
        self.assertNotEqual(processed['a'][0] * (common['a'][0] / raw['a'][0]), common['a'][0])

    def test_selected_action_gradient_uses_detached_weight_once(self):
        # Bernoulli terminal bandit. The target logit derivative is p(1-p).
        q = 0.2
        p = 0.65
        weight = p / q
        exact_gradient = p * (1 - p)
        self.assertAlmostEqual(q * weight * (1 - p), exact_gradient)
        self.assertNotAlmostEqual(q * weight**2 * (1 - p), exact_gradient)
        logit = math.log(p / (1 - p))
        sigmoid = lambda z: 1 / (1 + math.exp(-z))
        step = 1e-5
        self.assertAlmostEqual((sigmoid(logit + step) - sigmoid(logit - step)) / (2 * step),
                               exact_gradient, places=9)
        prox = 0.4
        self.assertAlmostEqual((p / prox) * (prox / q), weight)
        self.assertNotAlmostEqual((p / q) * (prox / q), weight)

    def test_joint_group_estimand_needs_joint_change_of_measure(self):
        # Binary "different rewards" is a function of two draws. A single-response
        # weight leaves the other draw distributed according to q.
        q, p = (F(9, 10), F(1, 10)), (F(3, 5), F(2, 5))
        pairs = list(product(range(2), repeat=2))
        mixed = lambda i, j: int(i != j)
        expected = sum(p[i] * p[j] * mixed(i, j) for i, j in pairs)
        joint = sum(q[i] * q[j] * (p[i] / q[i]) * (p[j] / q[j]) * mixed(i, j) for i, j in pairs)
        single = sum(q[i] * q[j] * (p[i] / q[i]) * mixed(i, j) for i, j in pairs)
        self.assertEqual(joint, expected)
        self.assertNotEqual(single, expected)


if __name__ == '__main__':
    unittest.main()
