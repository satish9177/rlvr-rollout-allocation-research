"""Phase 6B CPU tests: variable-size steps, stopping, skipping, accounting, resume and decisions."""

from itertools import product
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase4c'), str(V2 / 'phase6a'), str(HERE)]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402,F401  (adds the historical phase paths)
import allocation  # noqa: E402
import allocation_math as am  # noqa: E402
import decide  # noqa: E402
from contract import Policy  # noqa: E402
from grpo_core import compute_group_advantages  # noqa: E402
from grpo_update import clipped_objective, parameter_delta_norm  # noqa: E402
import reference  # noqa: E402

EOS = {6}
CAP = 8
POLICY = Policy(3, 'base', 'adapter')


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor([.1, -.2, .3, 0., .05, -.1, .2]))
        self.frozen = torch.nn.Parameter(torch.ones(2), requires_grad=False)


def score(model, prompt, response):
    """Position-dependent categorical policy over seven tokens; differentiable in theta only."""
    logits = torch.stack([model.theta * (1 + .1 * t) + .01 * len(prompt) for t in range(len(response))])
    logp = torch.log_softmax(logits, dim=-1)
    return logp[torch.arange(len(response)), torch.tensor(response)], 0.


def rows_for(responses, rewards, model):
    with torch.no_grad():
        behavior = [score(model, [1, 2], r)[0].double().tolist() for r in responses]
    advantages = compute_group_advantages(rewards)
    return [dict(seed=1000 + i, prompt_ids=[1, 2], generated_ids=list(r), truncated=r[-1] not in EOS,
                 behavior_logp=b, capture=dict(passed=True), numerics=dict(passed=True), policy=POLICY.receipt(),
                 advantage=a, reward=w) for i, (r, b, a, w) in enumerate(zip(responses, behavior, advantages, rewards))]


RESPONSES = ([0, 3, 6], [2, 2, 5, 6], [4, 6], [1, 0, 3, 3, 6])


class Recorder:
    """Optimizer stand-in that records the clipped gradient and takes a tiny SGD step."""

    def __init__(self, parameters):
        self.parameters, self.grads = list(parameters), None

    def zero_grad(self, set_to_none=True):
        for p in self.parameters:
            p.grad = None

    def step(self):
        self.grads = [p.grad.detach().clone() for p in self.parameters]
        with torch.no_grad():
            for p in self.parameters:
                p -= 1e-3 * p.grad


def call_step_group(model, optimizer, rows):
    return allocation.step_group(torch, model, optimizer, [model.theta], rows, POLICY, EOS, CAP, score=score,
                                 objective=clipped_objective, validate=reference.validate_row,
                                 delta_norm=parameter_delta_norm)


class VariableStep(unittest.TestCase):
    def test_n4_matches_reference_step_exactly(self):
        rewards = [1, 0, 0, 1]
        a, b = Tiny(), Tiny()
        rows = rows_for(RESPONSES, rewards, a)
        oa = torch.optim.AdamW([a.theta], lr=5e-5, betas=(.9, .999), eps=1e-8, weight_decay=0.)
        ob = torch.optim.AdamW([b.theta], lr=5e-5, betas=(.9, .999), eps=1e-8, weight_decay=0.)
        original_score, original_sync = reference.score_response, torch.cuda.synchronize
        reference.score_response, torch.cuda.synchronize = score, (lambda: None)
        try:
            ra = reference.step(a, oa, [a.theta], rows, POLICY, EOS, CAP)
        finally:
            reference.score_response, torch.cuda.synchronize = original_score, original_sync
        rb = call_step_group(b, ob, rows_for(RESPONSES, rewards, b))
        self.assertTrue(torch.equal(a.theta, b.theta))
        self.assertEqual(ra['gradient_l2_preclip'], rb['gradient_l2_preclip'])
        self.assertEqual(rb['group_size'], 4)

    def test_variable_size_gradient_is_the_token_normalized_objective(self):
        for n, rewards in ((2, [1, 0]), (3, [0, 0, 1]), (4, [1, 1, 0, 1])):
            model = Tiny()
            responses = RESPONSES[:n]
            rows = rows_for(responses, rewards, model)
            recorder = Recorder([model.theta])
            # Scale theta's influence down so the 1.0 norm clip stays inactive and the raw gradient is visible.
            result = call_step_group(model, recorder, rows)
            check = Tiny()
            total = sum(len(r) for r in responses)
            expected = sum(-a * score(check, [1, 2], r)[0].sum() for a, r in
                           zip(compute_group_advantages(rewards), responses)) / total
            expected.backward()
            clip = min(1., 1. / (float(check.theta.grad.norm()) + 1e-6))
            self.assertTrue(torch.allclose(recorder.grads[0], check.theta.grad * clip, atol=1e-6), n)
            self.assertEqual(result['group_tokens'], total)

    def test_rejects_homogeneous_stale_and_oversized_groups(self):
        model = Tiny()
        with self.assertRaises(ValueError):
            call_step_group(model, Recorder([model.theta]), rows_for(RESPONSES[:3], [1, 1, 1], model))
        stale = rows_for(RESPONSES[:2], [1, 0], model)
        stale[0]['policy'] = Policy(2, 'base', 'adapter').receipt()
        with self.assertRaises(ValueError):
            call_step_group(model, Recorder([model.theta]), stale)
        with self.assertRaises(ValueError):
            call_step_group(model, Recorder([model.theta]), rows_for(RESPONSES[:1], [1], model))
        dup = rows_for(RESPONSES[:2], [1, 0], model)
        dup[1]['seed'] = dup[0]['seed']
        with self.assertRaises(ValueError):
            call_step_group(model, Recorder([model.theta]), dup)


def drawn(rule, rewards):
    """Draw sequentially, letting the rule see only revealed rewards."""
    revealed = []
    while allocation.continue_drawing(rule, list(revealed)):
        revealed.append(rewards[len(revealed)])
    return revealed


class Decisions(unittest.TestCase):
    def test_stopping_matches_the_phase6a_analysis(self):
        for r in product((0, 1), repeat=4):
            self.assertEqual(len(drawn('fixed4', r)), 4)
            self.assertEqual(len(drawn('cellskip3', r)), 4)
            self.assertEqual(len(drawn('until_mixed', r)), am.until_mixed(r)[0])
            self.assertEqual(drawn('until_mixed', r), list(r[:am.until_mixed(r)[0]]))

    def test_homogeneous_group_draws_four_and_cannot_update(self):
        self.assertEqual(drawn('until_mixed', (1, 1, 1, 1)), [1, 1, 1, 1])
        self.assertEqual(compute_group_advantages([1, 1, 1, 1]), [0., 0., 0., 0.])

    def test_skip_rule_matches_the_phase6a_replay_on_the_archive(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('replay6a', V2 / 'phase6a/replay.py')
        replay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(replay)
        from archive import SEEDS, stream
        for seed in SEEDS:
            reference_rule, visits = replay.CellSkip(3), {}
            ours = []
            for g in stream(seed):
                cell = f"{g['family']}-{g['level']}"
                history = visits.setdefault(cell, [])
                skip = allocation.skip_row('cellskip3', history)
                self.assertEqual(skip, reference_rule.skip(cell, {cell: history}))
                history.append('skipped' if skip else g['mixed'])
                ours.append(skip)
            self.assertGreater(sum(ours), 0)

    def test_skip_history_round_trips_through_resume_state(self):
        state = dict(cell_history={'word-2': [False, False, False], 'addsub-1': [False, 'skipped', True]})
        restored = json.loads(json.dumps(state))
        for cell, visits in state['cell_history'].items():
            self.assertEqual(allocation.skip_row('cellskip3', visits),
                             allocation.skip_row('cellskip3', restored['cell_history'][cell]))
        self.assertTrue(allocation.skip_row('cellskip3', [False, False, False]))
        self.assertFalse(allocation.skip_row('cellskip3', [False, False, False, 'skipped', 'skipped', 'skipped']))
        self.assertFalse(allocation.skip_row('fixed4', [False, False, False]))

    def test_endpoint_accounting(self):
        tokens = {0: 32, 1: 180, 2: 330, 3: 2990, 4: 3001}
        self.assertEqual(allocation.endpoint_versions(tokens, updates=4), dict(e_tok=3, e_upd=4, last=4))
        self.assertEqual(allocation.endpoint_versions({0: 3001, 1: 3200}, updates=24),
                         dict(e_tok=None, e_upd=None, last=1))
        self.assertEqual(allocation.endpoint_versions({0: 30, 1: 3100}, updates=24)['e_tok'], 0)


class Statistics(unittest.TestCase):
    def test_holm_orders_and_stops(self):
        strata = ['a'] * 20 + ['b'] * 20
        strong = np.full((3, 40), .2)
        weak = np.zeros((3, 40))
        weak[:, :4] = .5
        res = decide.holm_p1({'x': decide.bootstrap(strong, strata, replicates=500),
                              'y': decide.bootstrap(weak, strata, replicates=500)})
        self.assertEqual(res['x']['holm_rank'], 0)
        self.assertEqual(res['x']['lower_percentile'], 1.25)
        self.assertTrue(res['x']['passed'])
        self.assertEqual(res['y']['lower_percentile'], 2.5)
        none = decide.holm_p1({'x': decide.bootstrap(np.zeros((3, 40)), strata, replicates=500),
                               'y': decide.bootstrap(strong, strata, replicates=500)})
        self.assertTrue(none['y']['passed'])
        self.assertFalse(none['x']['holm_rejected'])

    def test_p2_requires_every_run_to_reach_v24(self):
        ok = [dict(reached_v24=True, tokens_to_v24=100, loop_s_to_v24=100)] * 3
        cheap = [dict(reached_v24=True, tokens_to_v24=85, loop_s_to_v24=89)] * 3
        ni = decide.bootstrap(np.zeros((3, 40)), ['a'] * 40, replicates=200)
        self.assertTrue(decide.p2(cheap, ok, ni)['passed'])
        short = [dict(reached_v24=False, tokens_to_v24=50, loop_s_to_v24=50)] + cheap[1:]
        self.assertFalse(decide.p2(short, ok, ni)['passed'])
        bad = decide.bootstrap(np.full((3, 40), -.1), ['a'] * 40, replicates=200)
        result = decide.p2(cheap, ok, bad)
        self.assertTrue(result['cost_passed'])
        self.assertFalse(result['passed'])
        self.assertTrue(decide.outcome(False, result).startswith('3'))


class Admission(unittest.TestCase):
    def test_heldout2_inherits_phase5d_admission_only(self):
        sys.path.insert(0, str(V2 / 'phase5c'))
        import run
        self.assertTrue(run.admission_equivalent(V2 / 'phase5d/workload_c_v2.json',
                                                 V2 / 'phase6a/workload_c_v2_heldout2.json'))
        self.assertFalse(run.admission_equivalent(V2 / 'phase5c/workload_c_easy_v1.json',
                                                  V2 / 'phase6a/workload_c_v2_heldout2.json'))


if __name__ == '__main__':
    unittest.main()
