import tempfile
import unittest
from pathlib import Path

from qualify import expected_adapter, plans
from adapter import attach, inspect, publish
from contract import Admission, Policy, score_delta, stable_prefix, validate_records
from infra_v1 import write_json
from rollout import fidelity


class ContractTests(unittest.TestCase):
    def test_policy_barrier_admits_only_current_once(self):
        old, new = Policy(0, 'base', 'a'), Policy(1, 'base', 'b')
        admission = Admission()
        admission.activate(old)
        admission.submit('r', old)
        with self.assertRaises(ValueError):
            admission.activate(new)
        admission.finish('r')
        with self.assertRaises(ValueError):
            admission.submit('r', old)
        admission.activate(new)
        with self.assertRaises(ValueError):
            admission.submit('s', old)
        with self.assertRaises(ValueError):
            admission.activate(Policy(2, 'another-base', 'b'))
        with self.assertRaises(ValueError):
            admission.activate(Policy(3, 'base', 'c'))
        admission.submit('s', new)
        admission.finish('s')

    def test_records_include_sampled_eos_and_require_exact_identity(self):
        policy = Policy(0, 'base', 'a')
        expected = {'r': dict(prompt_ids=[10, 11], seed=7, sampler='raw', group='four')}
        row = dict(expected['r'], request_id='r', policy=policy.receipt(), generated_ids=[24, 98],
                   behavior_logp=[-.3, -.2], raw_logp=[-.3, -.2], engine_logp=[-.3, -.2], finish_reason='stop')
        validate_records([row], policy, expected, [98])
        bad = [dict(row, finish_reason='length'), dict(row, generated_ids=[98, 24]), dict(row, seed=8),
               dict(row, policy=Policy(1, 'base', 'b').receipt()), dict(row, behavior_logp=[-.3]),
               dict(row, behavior_logp=[-.3, float('nan')])]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(ValueError):
                validate_records([record], policy, expected, [98])
        with self.assertRaises(ValueError):
            validate_records([row, row], policy, expected, [98])

    def test_maximum_and_mean_fail_independently(self):
        self.assertTrue(score_delta([-1.] * 4, [-1.019] * 4)['passed'])
        self.assertFalse(score_delta([-1.] * 4, [-1.051, -1., -1., -1.])['passed'])
        self.assertFalse(score_delta([-1.] * 4, [-1.021] * 4)['passed'])
        result = score_delta([-1., -2.], [-.99, -1.99])
        self.assertAlmostEqual(result['token_ratios'][0] * result['token_ratios'][1], result['trajectory_ratio'])

    def test_processed_denominator_stays_distinct_from_raw_when_filtered(self):
        filtered = dict(sampler='filtered', behavior_logp=[-.2], raw_logp=[-1.2], engine_logp=[-.2])
        self.assertTrue(fidelity([filtered])['passed'])
        self.assertFalse(fidelity([dict(filtered, engine_logp=filtered['raw_logp'])])['passed'])
        self.assertFalse(fidelity([dict(filtered, sampler='raw')])['passed'])

    def test_expansion_has_64_new_seeds_and_smoke_pair_shares_its_seeds(self):
        tokens = {'short': [1], 'long': [2, 3]}
        smoke = list(plans('smoke', tokens))
        self.assertEqual(list(smoke[0][2].values())[0]['seed'], list(smoke[1][2].values())[0]['seed'])
        keys = {r['seed'] for _, _, lane in plans('expand', tokens) for r in lane.values()}
        self.assertEqual(len(keys), 64)
        for _, _, lane in smoke:
            self.assertTrue(keys.isdisjoint(r['seed'] for r in lane.values()))
        self.assertEqual(stable_prefix(dict(generated_ids=[2, 3, 4]), dict(generated_ids=[2, 9, 4])), 1)

    def test_later_worker_cannot_select_older_policy(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, 'Stale or incorrectly versioned'):
                expected_adapter(Path(temporary), 'generate', 'cycle2', 0, 'base')


class AdapterTests(unittest.TestCase):
    def test_fresh_reference_validates_and_opens_the_synthetic_version(self):
        import torch

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'synthetic').mkdir()
            (root / 'generate-smoke').mkdir()
            path, policy = publish(torch, root / 'synthetic', 'base', 1)
            write_json(root / 'generate-smoke/synchronize.json', {'after': {'policy': policy.receipt()}})
            self.assertEqual(expected_adapter(root, 'fresh', 'smoke', 1, 'base'), path)
            with self.assertRaises(ValueError):
                expected_adapter(root, 'fresh', 'smoke', 0, 'base')

    def test_published_bytes_and_base_cannot_change(self):
        import torch

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, policy = publish(torch, root, 'base', 0)
            self.assertEqual(inspect(path, 'base'), policy)
            with self.assertRaises(FileExistsError):
                publish(torch, root, 'base', 0)
            with self.assertRaises(ValueError):
                inspect(path, 'other-base')
            with (path / 'adapter_model.safetensors').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(ValueError):
                inspect(path, 'base')

    def test_hf_adapter_forward_zero_fixture_and_trainable_gradients(self):
        import torch

        model = torch.nn.Module()
        model.model = torch.nn.Module()
        layer = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([layer])
        layer.self_attn = torch.nn.Module()
        layer.self_attn.q_proj = torch.nn.Linear(1024, 2048, bias=False)
        features = torch.ones(1, 1024)
        expected = layer.self_attn.q_proj(features).detach()
        with tempfile.TemporaryDirectory() as temporary:
            path, policy = publish(torch, Path(temporary), 'base', 0)
            self.assertEqual(attach(torch, model, path, 'base', trainable=True)[0], policy)
            received = layer.self_attn.q_proj(features)
            torch.testing.assert_close(expected, received, rtol=0., atol=0.)
            received.sum().backward()
            projection = layer.self_attn.q_proj
            self.assertGreater(projection.b.grad.norm().item(), 0.)
            self.assertIsNone(projection.base.weight.grad)


if __name__ == '__main__':
    unittest.main()
