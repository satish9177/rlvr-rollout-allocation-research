from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmark import requests_for, run_suite
from common import digest, load_packet, protocol, runtime_pins, verify_model, write_json
from compare import compare
from engines import Completion, Sglang, Vllm, checked_completion
from numerics import case_status, command_for, matrix
from prepare_inputs import make_packet
from score_backend_audits import check_audit


def question(index):
    return {'id': f'q{index}', 'token_ids': [11, index + 20], 'answer': '#### 1', 'level': 'Level 3'}


def fake_workload():
    plan = protocol()
    packet = {'model_key': 'control', 'manifest_sha256': plan['manifest_sha256_canonical_json'],
              'protocol_sha256': digest(plan), 'eos_token_ids': [0, 1], 'pad_token_id': 0,
              'warmup': [question(i) for i in range(4)], 'questions': [question(i) for i in range(4, 36)]}
    return plan, {**packet, 'workload_sha256': digest(packet)}


class FrozenInputTests(unittest.TestCase):
    def test_prompt_packet_selection_is_order_invariant_and_disjoint(self):
        plan = protocol()
        rows = [{'id': f'q{i}', 'question': str(i), 'answer': '#### 1', 'level': 'Level 3'} for i in range(42)]
        manifest = {'splits': {'train': rows, 'eval': [{'id': 'heldout'}]}}
        tokenizer = Mock(pad_token_id=0)
        tokenizer.apply_chat_template.return_value = [2, 3, 4]
        first = make_packet(plan, manifest, 'control', tokenizer, [2, 1])
        second = make_packet(plan, {'splits': {'train': rows[::-1], 'eval': []}}, 'control', tokenizer, [1, 2])
        self.assertEqual(first['warmup'], second['warmup'])
        self.assertEqual(first['questions'], second['questions'])
        self.assertEqual(first['eos_token_ids'], [1, 2])
        self.assertEqual(len({row['id'] for row in first['warmup'] + first['questions']}), 36)
        self.assertNotIn('heldout', {row['id'] for row in first['questions']})
        self.assertEqual(tokenizer.apply_chat_template.call_args.kwargs['enable_thinking'], False)

    def test_packet_rejects_tampering_and_changed_protocol(self):
        plan, packet = fake_workload()
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'packet.json'
            write_json(path, packet)
            self.assertEqual(load_packet(path, plan), packet)
            with self.assertRaisesRegex(ValueError, 'checksum or protocol'):
                load_packet(path, {**plan, 'seed': 1})
            packet['questions'][0]['token_ids'].append(44)
            write_json(path, packet)
            with self.assertRaisesRegex(ValueError, 'checksum or protocol'):
                load_packet(path, plan)

    def test_model_hash_and_unlisted_weights_are_rejected(self):
        import hashlib

        with TemporaryDirectory() as folder:
            model = Path(folder)
            weight = model / 'model.safetensors'
            weight.write_bytes(b'a')
            config = {'id': 'model', 'files': {weight.name: hashlib.sha256(b'a').hexdigest()}}
            verify_model(model, config)
            weight.write_bytes(b'b')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                verify_model(model, config)
            (model / 'unlisted.bin').write_bytes(b'c')
            with self.assertRaisesRegex(ValueError, 'Unexpected model weight'):
                verify_model(model, config)


class AdapterContractTests(unittest.TestCase):
    def test_token_boundaries_reject_short_fixed_or_sampled_post_eos(self):
        checked_completion(Completion((5, 0, 4), 'length'), 3, fixed=True, eos_ids=[0, 1])
        checked_completion(Completion((5, 1), 'stop', (-2.0, -0.1)), 3, fixed=False, eos_ids=[0, 1], audit=True)
        cases = [
            (Completion((2,), None), True, False, 'exactly'),
            (Completion((4, 0, 2), None), False, False, 'after the first EOS'),
            (Completion((5,), 'stop'), False, False, 'include its EOS'),
            (Completion((4, 0), 'stop', (float('nan'), -1.0)), False, True, 'finite selected'),
            (Completion((5, 0), 'abort'), False, False, 'finish reason'),
        ]
        for completion, fixed, audit, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                checked_completion(completion, 3, fixed=fixed, eos_ids=[0, 1], audit=audit)

    def test_vllm_uses_exact_prompt_ids_and_selected_scores(self):
        plan, packet = fake_workload()
        item = SimpleNamespace(token_ids=[4, 0], logprobs=[{4: SimpleNamespace(logprob=-0.7)},
                                                         {0: SimpleNamespace(logprob=-0.3)}], finish_reason='stop')
        api = Mock()
        api.LLM.return_value.generate.return_value = [SimpleNamespace(prompt_token_ids=[9], outputs=[item])]
        with patch.dict(sys.modules, {'vllm': api}):
            adapter = Vllm('snapshot', 'bfloat16', packet, plan)
            self.assertEqual(adapter.generate([[9]], [13], 4, fixed=False, audit=True),
                             [Completion((4, 0), 'stop', (-0.7, -0.3))])
            self.assertEqual(api.LLM.call_args.kwargs['generation_config'], 'vllm')
            self.assertEqual(api.SamplingParams.call_args.kwargs['logprobs'], 0)
            self.assertEqual(api.LLM.return_value.generate.call_args.args[0], [{'prompt_token_ids': [9]}])
            with self.assertRaisesRegex(ValueError, 'prompt alignment'):
                adapter.generate([[10]], [13], 4, fixed=False, audit=True)

    def test_sglang_rejects_chosen_score_id_mismatch(self):
        plan, packet = fake_workload()
        row = {'output_ids': [4, 0], 'meta_info': {'finish_reason': {'type': 'stop'},
                                                   'output_token_logprobs': [(-0.5, 4, None), (-0.4, 0, None)]}}
        api = Mock()
        api.Engine.return_value.generate.return_value = row
        with patch.dict(sys.modules, {'sglang': api}):
            adapter = Sglang('snapshot', 'bfloat16', packet, plan)
            self.assertEqual(adapter.generate([[9]], [13], 4, fixed=False, audit=True),
                             [Completion((4, 0), 'stop', (-0.5, -0.4))])
            self.assertTrue(api.Engine.call_args.kwargs['disable_radix_cache'])
            self.assertTrue(api.Engine.return_value.generate.call_args.kwargs['sampling_params'][0]['no_stop_trim'])
            row['meta_info']['output_token_logprobs'][1] = (-0.4, 1, None)
            with self.assertRaisesRegex(ValueError, 'do not align'):
                adapter.generate([[9]], [13], 4, fixed=False, audit=True)


class HarnessTests(unittest.TestCase):
    def test_seeded_request_order_and_group_width(self):
        plan, packet = fake_workload()
        profile = plan['suites']['full']['profiles'][-1]
        first = requests_for(profile, packet, plan, 0)
        self.assertEqual(first, requests_for(profile, packet, plan, 0))
        self.assertNotEqual(first, requests_for(profile, packet, plan, 1))
        self.assertEqual(len(first), 64)
        self.assertEqual([draw for _, draw in first[:4]], list(range(4)))
        self.assertEqual(len({prompt['id'] for prompt, _ in first[:4]}), 1)

    def test_warmup_and_audit_are_excluded_from_measured_metrics(self):
        plan, packet = fake_workload()
        engine = Mock()
        engine.generate.side_effect = lambda prompts, seeds, cap, *, fixed, audit: [
            Completion((7,) * cap if fixed else (9 + i % 2, 0), 'length' if fixed else 'stop')
            for i in range(len(prompts))
        ]
        tokenizer = Mock()
        tokenizer.decode.side_effect = lambda ids, **kwargs: '#### 1' if ids[0] == 9 else '#### 0'
        with TemporaryDirectory() as temp, patch('benchmark.perf_counter', side_effect=range(20)):
            out = Path(temp)
            first, second = run_suite(engine, tokenizer, packet, plan, 'smoke', out)
            self.assertEqual((first['requests'], first['completion_tokens'], first['completion_tokens_per_second']),
                             (2, 16, 16))
            self.assertEqual((second['requests'], second['mixed_groups'], second['mixed_groups_per_hour']), (4, 1, 3600))
            records = [json.loads(line) for line in (out / 'batches.jsonl').read_text().splitlines()]
            self.assertEqual([row['stage'] for row in records], ['warmup', 'measure', 'warmup', 'measure'])
            self.assertEqual(len((out / 'requests.jsonl').read_text().splitlines()), 6)

    def test_audit_rejects_mismatched_prompt_ids_or_completion(self):
        plan, packet = fake_workload()
        rows = [{'question_id': q['id'], 'draw': draw, 'prompt_token_ids': q['token_ids'], 'token_ids': [4, 0],
                 'selected_logprobs': [-2.0, -0.2], 'finish': 'stop'}
                for q in packet['questions'][:2] for draw in range(4)]
        model = plan['models']['control']
        audit = {**packet, 'model': model['id'], 'revision': model['revision'], 'rows': rows}
        check_audit(audit, packet, plan)
        rows[0]['prompt_token_ids'] = [9]
        with self.assertRaisesRegex(ValueError, 'prompt tokens or ordering'):
            check_audit(audit, packet, plan)

    def test_precision_matrix_keeps_gate_failures_distinct_from_infrastructure(self):
        settings = protocol()['numerics']
        self.assertEqual(len(matrix(settings, 'full')), 15)
        self.assertEqual(len(matrix(settings, 'smoke')), 5)
        self.assertEqual(case_status(1, {'stage': 'pre_update_sampling'}), 'no_go')
        self.assertEqual(case_status(1, {'stage': 'pre_update_sampling', 'error_type': 'OutOfMemoryError'}),
                         'infrastructure_failed')
        self.assertEqual(case_status(0, {'all_passed': True}), 'passed')
        model = protocol()['models']['control']
        self.assertIn('--no-gen-cache', command_for(Path('out'), Path('model'), model, 8, 'no-cache', 'float16'))
        self.assertIn('--math-sdpa', command_for(Path('out'), Path('model'), model, 8, 'math', 'bfloat16'))

    def test_compare_qualifies_only_matched_runs_with_throughput_and_memory_margin(self):
        plan = protocol()
        primary = plan['models']['primary']
        with TemporaryDirectory() as temp:
            paths = {}
            for engine, scale, peak in [('hf', 1, 10000), ('vllm', 1.5, 65000), ('sglang', 1.5, 74000)]:
                job = Path(temp) / engine
                paths[engine] = job
                for name in ('smoke', 'full'):
                    (job / name).mkdir(parents=True)
                    write_json(job / name / 'status.json', {'status': 'passed'})
                write_json(job / 'job_exit.json', {'exit_code': 0})
                write_json(job / 'hardware.json', {'gpu': {'uuid': engine, 'name': 'NVIDIA A100-SXM4-80GB',
                                                           'driver_version': '570', 'memory.total': '81000',
                                                           'clocks.max.sm': '1410', 'power.limit': '400'},
                                                  'cpu_model': 'cpu', 'cpu_affinity_count': 12, 'machine_arch': 'x86_64',
                                                  'kernel': 'same', 'torch_cuda': '12.8', 'git_commit': 'same',
                                                  'source_tree_clean': True})
                (job / 'full.telemetry.csv').write_text(f'time,{peak},1,40,30\ntime,{peak},1,40,30\n')
                trials = []
                for profile in plan['suites']['full']['profiles']:
                    count = profile['questions'] * (4 if profile['mode'] == 'sample' else 1)
                    for trial in range(3):
                        trials.append({'profile': profile['id'], 'trial': trial, 'request_order_sha256': str(trial),
                                       'requests': count, 'completion_tokens': count * profile['cap'],
                                       'seconds': 3 / scale, 'mixed_groups_per_hour': None})
                pins = runtime_pins(engine)
                summary = {'suite': 'full', 'engine': engine, 'device': 'cuda', 'dtype': 'bfloat16',
                           'engine_version': pins[{'hf': 'transformers'}.get(engine, engine)],
                           'transformers_version': pins['transformers'], 'torch_version': '2.8.0+cu128',
                           'model': primary['id'], 'revision': primary['revision'], 'protocol_sha256': digest(plan),
                           'prefix_cache': False, 'tensor_parallel': 1, 'context_limit': 1024, 'memory_fraction': 0.75,
                           'tokenizers_version': '0.22.2', 'workload_sha256': 'same', 'trials': trials}
                write_json(job / 'full' / 'summary.json', summary)
            result = compare(paths, plan)
            self.assertTrue(result['engines']['vllm']['performance_candidate'])
            self.assertFalse(result['engines']['sglang']['performance_candidate'])
            corrupted = deepcopy(summary)
            corrupted['trials'][0]['request_order_sha256'] = 'different'
            write_json(paths['sglang'] / 'full' / 'summary.json', corrupted)
            with self.assertRaisesRegex(ValueError, 'request order'):
                compare(paths, plan)


if __name__ == '__main__':
    unittest.main()
