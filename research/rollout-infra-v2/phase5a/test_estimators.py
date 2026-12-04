"""Gradient identities independent of the benchmark's reporting layer."""

from itertools import product
from math import exp, fsum, log, prod
import unittest

from estimators import (G, PATHS, REWARD, SCENARIOS, TARGET, check_policy, cis_weight,
                        experiment, group_advantages, probabilities)


def mass(index,p):
    return prod(probabilities(PATHS[index],p))


def finite_difference(fn):
    logits = [log(x/(1-x)) for x in TARGET]
    result = []
    for j in range(len(logits)):
        values = []
        for step in (-1e-5,1e-5):
            z = [x+step if i==j else x for i,x in enumerate(logits)]
            values.append(fn([1/(1+exp(-x)) for x in z]))
        result.append((values[1]-values[0])/2e-5)
    return result


class EstimatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.terminal = experiment(TARGET,SCENARIOS['rare_success_under_behavior'],False,2048)
        cls.group = experiment(TARGET,SCENARIOS['rare_success_under_behavior'],True,2048)

    def test_terminal_exact_and_prefix_oracle_agree_with_fd(self):
        fd = finite_difference(lambda p: fsum(mass(i,p)*r for i,r in enumerate(REWARD)))
        for key in ('onpolicy','exact_trajectory','prefix_oracle'):
            for actual,expected in zip(self.terminal[key]['enumeration']['gradient'],fd,strict=True):
                self.assertAlmostEqual(actual,expected,places=9)

    def test_group_requires_joint_weight_and_matches_frozen_surrogate_fd(self):
        def frozen_surrogate(p):
            return fsum(prod(mass(i,TARGET) for i in group) *
                        fsum(a*log(mass(i,p)) for i,a in zip(group,group_advantages(group),strict=True)) /
                        sum(len(PATHS[i]) for i in group) for group in product(range(len(PATHS)),repeat=G))
        fd = finite_difference(frozen_surrogate)
        for key in ('onpolicy','joint_exact','group_oracle'):
            for actual,expected in zip(self.group[key]['enumeration']['gradient'],fd,strict=True):
                self.assertAlmostEqual(actual,expected,places=9)
        self.assertGreater(self.group['exact_trajectory']['enumeration']['relative_bias_l2'],.01)
        self.assertLess(self.group['group_oracle']['enumeration']['variance_trace'],
                        self.group['joint_exact']['enumeration']['variance_trace'])

    def test_clipping_changes_expectation_and_designated_weight_unit(self):
        for key in ('token_tis','sequence_tis','token_cis'):
            self.assertGreater(self.terminal[key]['enumeration']['bias_l2'],.01)
        self.assertEqual(self.group['joint_exact']['weight_unit'],'group')
        self.assertLess(self.group['joint_exact']['enumeration']['ess_fraction'],
                        self.terminal['exact_trajectory']['enumeration']['ess_fraction'])
        self.assertGreater(self.group['joint_tis']['enumeration']['bias_l2'],.01)

    def test_cis_is_upper_only_and_based_on_trainer_probability(self):
        self.assertAlmostEqual(cis_weight(.9,.4),1.1)
        self.assertAlmostEqual(cis_weight(.999,.2),1.005)
        self.assertAlmostEqual(cis_weight(.2,.4),.5)

    def test_full_stop_path_support_and_seeded_mc(self):
        with self.assertRaisesRegex(ValueError,'support'):
            check_policy(TARGET,(0.,.5,.5))
        near = experiment(TARGET,SCENARIOS['nearby'],True,1024)['joint_exact']['monte_carlo']
        self.assertEqual(len({item['seed'] for item in near['per_seed']}),8)
        self.assertLess(near['rmse_to_enumeration'],2*near['expected_mc_rms'])


if __name__ == '__main__':
    unittest.main()
