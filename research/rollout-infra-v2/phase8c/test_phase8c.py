"""Phase 8C CPU tests: run.py graph-backend refusals and receipts, static-cache reset, and the analysis gates."""

import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(HERE), str(V2 / 'phase5c'), str(V2 / 'phase8b')]
sys.argv = sys.argv[:1]
spec = importlib.util.spec_from_file_location('phase8c_analyze', HERE / 'analyze.py')
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)

import torch  # noqa: E402

import run  # noqa: E402
import batched  # noqa: E402
from contract import Policy  # noqa: E402
from graph_decode import GraphDecoder  # noqa: E402
import test_phase8b as tiny  # noqa: E402  (the Phase 8B tiny Qwen3)

POLICY = Policy(0, 'base', 'adapter')


class Tokenizer:
    pad_token_id = tiny.PAD

    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(map(str, ids))


class RunIntegration(unittest.TestCase):
    def test_unsupported_workloads_and_lengths_are_refused(self):
        self.assertEqual(run.graph_refusals('fixed4', 32, 71), [])
        self.assertTrue(run.graph_refusals('until_mixed', 32, 71))
        self.assertTrue(run.graph_refusals('fixed4', 32, run.GRAPH_LENGTH - 31))
        self.assertTrue(run.graph_refusals('fixed4', 32, 71, group=5))

    def test_until_mixed_is_refused_before_any_work(self):
        args = argparse.Namespace(rollout_backend='graph', allocation='until_mixed', seed=84143,
                                  workload=run.WORKLOAD)
        with self.assertRaises(ValueError):
            run.train(args)

    def test_graph_backend_is_refused_outside_training_and_evaluation(self):
        with tempfile.TemporaryDirectory() as home:
            for action in ('qualify', 'infra', 'screen', 'confirm'):
                sys.argv = ['run.py', action, '--out', str(Path(home) / action), '--rollout-backend', 'graph']
                try:
                    with self.assertRaises(SystemExit):
                        run.main()
                finally:
                    sys.argv = sys.argv[:1]
                self.assertFalse((Path(home) / action).exists())

    def test_backend_choices_keep_serial_as_default(self):
        self.assertEqual(run.BACKENDS[0], 'hf-serial')
        self.assertIn('batched', run.BACKENDS)
        self.assertIn('graph', run.BACKENDS)

    def test_graph_receipts_carry_capture_and_tags(self):
        decoder = GraphDecoder(tiny.MODEL, tiny.LENGTH, graphs=False)
        prompt, seeds = tiny.PROMPTS[0], list(tiny.SEEDS)
        decoded, _ = decoder.decode([prompt] * 4, tiny.CAP, tiny.EOS, tiny.PAD, seeds=seeds)
        reference, _ = batched.decode(tiny.MODEL, [prompt] * 4, tiny.CAP, tiny.EOS, tiny.PAD, seeds=seeds)
        rows = run.graph_receipts(Tokenizer(), POLICY, [f'g/{i}' for i in range(4)], [prompt] * 4, seeds, decoded,
                                  tiny.CAP, 'graph', 4)
        for row, ref, seed in zip(rows, reference, seeds):
            self.assertEqual(row['backend'], 'graph')
            self.assertEqual(row['batch_size'], 4)
            self.assertEqual(row['seed'], seed)
            self.assertEqual(row['generated_ids'], ref.generated_ids)
            self.assertTrue(row['capture']['passed'])
            self.assertEqual(row['finish_reason'], 'cap' if row['truncated'] else 'eos')
            self.assertEqual(row['policy'], POLICY.receipt())


class StaticCacheReset(unittest.TestCase):
    def test_reset_keeps_addresses_clears_slots_and_changes_nothing(self):
        decoder = GraphDecoder(tiny.MODEL, tiny.LENGTH, graphs=False)
        seeds = list(tiny.SEEDS)
        first, _ = decoder.decode([tiny.PROMPTS[1]] * 4, tiny.CAP, tiny.EOS, tiny.PAD, seeds=seeds)
        addresses = [t.data_ptr() for t in decoder.keys + decoder.values] + [decoder.mask.data_ptr()]
        decoder.reset()
        self.assertEqual([t.data_ptr() for t in decoder.keys + decoder.values] + [decoder.mask.data_ptr()], addresses)
        self.assertTrue(all(not t.any() for t in decoder.keys + decoder.values))
        self.assertFalse(decoder.mask.any())
        again, _ = decoder.decode([tiny.PROMPTS[1]] * 4, tiny.CAP, tiny.EOS, tiny.PAD, seeds=seeds)
        self.assertEqual([asdict(r) for r in again], [asdict(r) for r in first])

    def test_fingerprint_hash_follows_storage(self):
        decoder = GraphDecoder(tiny.MODEL, tiny.LENGTH, graphs=False)
        weight = tiny.MODEL.model.layers[0].mlp.down_proj.weight
        before = decoder.fingerprint_sha()
        original = weight.data
        try:
            weight.data = original.clone()
            self.assertNotEqual(decoder.fingerprint_sha(), before)
        finally:
            weight.data = original
        self.assertEqual(decoder.fingerprint_sha(), before)


class Fake:
    """A receipt-level stand-in for phase7b.Run."""

    def __init__(self, home, groups, qualification_backend='batched', iterations=None):
        self.home = Path(home)
        self.groups = groups
        self._qualification = [dict(backend=qualification_backend)] * 4
        self.iterations = iterations or [dict(memory=dict(peak_reserved=3 * 2**30))]

    def training_rows(self):
        return [r for g in self.groups for r in g['rows']]

    def qualification_rows(self):
        return self._qualification


def graph_group(fingerprint='f1', recaptures=0, steps=5):
    return dict(rows=[dict(backend='graph')] * 4, generation_s=.3,
                graph=dict(fingerprint=fingerprint, new_captures=recaptures, new_recaptures=recaptures, steps=steps,
                           load_count=1, step_count=steps - 1, reset_host_ms=.1, load_gpu_ms=30., step_gpu_ms=50.,
                           compact_gpu_ms=1., compact_count=1, load_host_ms=25., step_host_ms=2., row_steps=12))


class AnalysisGates(unittest.TestCase):
    def write_events(self, home, events):
        (Path(home) / 'graph.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))

    def test_single_capture_without_recapture_passes(self):
        with tempfile.TemporaryDirectory() as home:
            self.write_events(home, [dict(event='capture', fingerprint='f1', seconds=.8, capture_s=[.7])])
            gates, _ = analyze.lifecycle(Fake(home, [graph_group(), graph_group()]))
            self.assertTrue(all(gates.values()), gates)

    def test_unexplained_recapture_or_fingerprint_change_fails(self):
        with tempfile.TemporaryDirectory() as home:
            self.write_events(home, [dict(event='capture', fingerprint='f1', seconds=.8, capture_s=[.7]),
                                     dict(event='recapture', group=1, fingerprint='f2', capture_s=[.7])])
            gates, _ = analyze.lifecycle(Fake(home, [graph_group(), graph_group('f2', recaptures=1)]))
            self.assertFalse(gates['no_recapture'])
            self.assertFalse(gates['stable_fingerprint'])

    def test_a_group_missing_graph_receipts_fails(self):
        with tempfile.TemporaryDirectory() as home:
            self.write_events(home, [dict(event='capture', fingerprint='f1', seconds=.8, capture_s=[.7])])
            eager = dict(rows=[dict(backend='batched')] * 4, generation_s=.5)
            gates, _ = analyze.lifecycle(Fake(home, [graph_group(), eager]))
            self.assertFalse(gates['every_group_on_graph'])

    def test_memory_gate(self):
        with tempfile.TemporaryDirectory() as home:
            self.assertTrue(analyze.memory_gate(Fake(home, []))['passed'])
            big = Fake(home, [], iterations=[dict(memory=dict(peak_reserved=6 * 2**30))])
            self.assertFalse(analyze.memory_gate(big)['passed'])

    def test_graph_backend_tags_are_checked_per_row_kind(self):
        original = analyze.p7c.correctness
        analyze.p7c.correctness = lambda run, backend, seed: (dict(backend_tag=False, capture=True), {})
        try:
            with tempfile.TemporaryDirectory() as home:
                good = analyze.correctness(Fake(home, [graph_group()]), 'graph')[0]
                bad = analyze.correctness(Fake(home, [graph_group()], qualification_backend='graph'), 'graph')[0]
                untouched = analyze.correctness(Fake(home, [graph_group()]), 'batched')[0]
        finally:
            analyze.p7c.correctness = original
        self.assertTrue(good['backend_tag'])
        self.assertFalse(bad['backend_tag'])
        self.assertFalse(untouched['backend_tag'])  # the batched arm keeps the Phase 7 rule unchanged


if __name__ == '__main__':
    unittest.main()
