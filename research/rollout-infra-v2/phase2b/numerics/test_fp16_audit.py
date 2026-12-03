"""CPU-only tests, including the actual archived failing trajectory."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fp16_audit_core import (
    CAP, MAX_ERROR, N_PROMPTS, ROOT, SEEDS, arithmetic_diagnostic, checked_artifact,
    fresh_prompts, fresh_waves, original_wave, token_match,
)
from common import load_packet, protocol, write_json
from engines import Completion
from run_fp16_audit import ENGINES, identity, saved_original, summarize, wave_rows


WORKSPACE = ROOT.parents[2]
PACKET = WORKSPACE / 'qualia-phase2a' / 'inputs' / 'primary-workload.json'


class FakeEngine:
    def generate(self, prompts, seeds, cap, *, fixed, audit):
        assert not fixed and audit
        return [Completion((2,), 'stop', (-1.0,)) for _ in prompts]


class AuditTests(unittest.TestCase):
    def test_fresh_selection_excludes_ids_and_token_duplicates(self):
        candidates = [{'id': f'p{i}', 'question': i, 'level': 3, 'type': 'Algebra'} for i in range(40)]
        packet = {'warmup': [{'id': 'p0', 'token_ids': [99]}], 'questions': [{'id': 'p1', 'token_ids': [2]}]}
        manifest = {'splits': {'train': candidates}}
        rows = fresh_prompts(manifest, packet, lambda q: [q], 128)
        self.assertEqual(rows, fresh_prompts({'splits': {'train': candidates[::-1]}}, packet, lambda q: [q], 128))
        self.assertEqual(len(rows), N_PROMPTS)
        self.assertFalse({'p0', 'p1', 'p2'}.intersection(row['id'] for row in rows))
        waves = fresh_waves(rows)
        for seed in SEEDS:
            requests = [r for wave in waves.values() if wave['seed'] == seed for r in wave['requests']]
            self.assertEqual([r['question_id'] for r in requests], [row['id'] for row in rows])
            self.assertEqual(len({r['requested_seed'] for r in requests}), N_PROMPTS)
        self.assertTrue(all(wave['cap'] == CAP for wave in waves.values()))

    def test_raw_wave_checks_score_and_token_alignment(self):
        wave = {'cap': 8, 'requests': [{'question_id': 'p', 'draw': 0, 'prompt_token_ids': [1], 'requested_seed': 7}]}
        self.assertEqual(wave_rows(FakeEngine(), wave, {'eos_token_ids': [2]})[0]['token_ids'], [2])
        with self.assertRaises(ValueError):
            wave_rows(FakeEngine(), wave, {'eos_token_ids': [0]})

    def test_resume_does_not_accept_different_identity_or_mutated_payload(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'wave.json'
            self.assertIsNone(checked_artifact(path, {'wave': 1}))
            self.assertEqual(checked_artifact(path, {'wave': 1}, [4]), [4])
            self.assertEqual(checked_artifact(path, {'wave': 1}), [4])
            with self.assertRaises(ValueError):
                checked_artifact(path, {'wave': 2})
            write_json(path, {'identity': {'wave': 1}, 'payload_sha256': 'invalid', 'payload': [3]})
            with self.assertRaises(ValueError):
                checked_artifact(path, {'wave': 1})

    @unittest.skipUnless(PACKET.is_file(), 'Phase 2A workload packet not staged')
    def test_archived_fp16_miss_is_reproduced_by_independent_arithmetic(self):
        plan = protocol()
        packet = load_packet(PACKET, plan)
        wave = original_wave(packet, plan)
        for engine in ENGINES:
            original, old_forward = saved_original(engine, packet, plan, wave)
            failing = []
            for row, scored in zip(original, old_forward, strict=True):
                diagnostic = arithmetic_diagnostic(row['selected_logprobs'], scored['forward_logprobs'])
                self.assertAlmostEqual(diagnostic['fp64_max_abs_diff'], scored['max_abs_diff'], places=6)
                self.assertAlmostEqual(diagnostic['fp64_mean_abs_diff'], scored['mean_abs_diff'], places=6)
                if not scored['passed']:
                    failing.append(diagnostic)
            self.assertEqual(len(failing), int(engine == 'vllm'))
            if failing:
                self.assertGreater(failing[0]['fp64_max_abs_diff'], MAX_ERROR)
                self.assertEqual(failing[0]['tokens_outside_ratio_clip_0p2'], 0)

    def test_token_comparison_distinguishes_early_stop_and_changed_draw(self):
        self.assertEqual(token_match([5], [5]), {'same_tokens': True, 'common_prefix_tokens': 1})
        self.assertEqual(token_match([5, 9], [5]), {'same_tokens': False, 'common_prefix_tokens': 1})
        self.assertEqual(token_match([5, 9], [5, 8]), {'same_tokens': False, 'common_prefix_tokens': 1})

    def test_partial_scoring_cannot_pass_and_original_does_not_count(self):
        request = {'question_id': 'p', 'draw': 0, 'prompt_token_ids': [1], 'requested_seed': 7}
        wave = {'seed': 32, 'requests': [request]}
        config = {'waves': {'fresh-32-0': wave, 'original-regenerated': wave}}
        scored = {**request, 'tokens': 1, 'max_abs_diff': 0.0, 'mean_abs_diff': 0.0, 'passed': True, 'worst_token_index': 0}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            checked_artifact(path / 'score-hf-original-regenerated.json', identity(config, 'hf', 'original-regenerated'), [scored])
            summary, records, _ = summarize(path, config)
            self.assertEqual(summary['hf']['fresh_gate'], 'incomplete')
            self.assertFalse(records)
            checked_artifact(path / 'score-hf-fresh-32-0.json', identity(config, 'hf', 'fresh-32-0'), [scored])
            summary, records, ids = summarize(path, config)
            self.assertEqual(summary['hf']['fresh_gate'], 'pass')
            self.assertEqual(summary['vllm']['fresh_gate'], 'incomplete')
            self.assertEqual(len(records), len(ids))
            self.assertEqual(records[0]['prompt_id'], 'p')


if __name__ == '__main__':
    unittest.main()
