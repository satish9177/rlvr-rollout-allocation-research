"""CPU-only contract tests for the calibration, artifacts and cache trace operations."""

import copy
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cap_vllm_v1 as cap
import cache_trace_ops_v1 as trace
from infra_v1 import digest, read_json, require_time, write_json


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.manifest = cap.frozen_manifest()
        smoke, waves = cap.requests(self.manifest)
        self.packet = dict(waves=waves, smoke=smoke, eos=[99, 100], vocab_size=101,
                           prompt_token_ids={r['id']: [10, i] for i, r in
                                             enumerate([self.manifest['smoke'], *self.manifest['calibration']])})

    def rows(self, index):
        return [dict(**row, prompt_sha256=digest(self.packet['prompt_token_ids'][row['prompt_id']]),
                     token_ids=[20, 99], termination='eos', finish_reason='stop', stop_reason=99)
                for row in self.packet['waves'][index]]

    def test_seed_plan_and_budget(self):
        waves = self.packet['waves']
        flat = [r for wave in waves for r in wave]
        self.assertEqual([len(wave) for wave in waves], [8, 8, 8])
        self.assertEqual(len({r['seed'] for r in flat + [self.packet['smoke']]}), 25)
        self.assertFalse({r['seed'] for r in flat} &
                         {s for p in self.manifest['calibration'] for s in p['sample_seeds']})
        self.assertEqual(cap.budget(waves, 2.87)['maximum_calibration_tokens'], 49152)
        self.assertAlmostEqual(cap.budget(waves, 2.87)['active_estimate_seconds'], 475.8)
        self.assertEqual(cap.budget(waves[2:], 2.87)['maximum_calibration_tokens'], 16384)

    def test_eos_short_and_exact_boundary(self):
        classify = lambda ids, finish, reason=None: cap.terminal_kind(ids, finish, reason, [99, 100], 4, 101)
        self.assertEqual(classify([20, 99], 'stop'), 'eos')
        self.assertEqual(classify([20, 100], 'stop', 100), 'eos')
        self.assertEqual(classify([20, 20, 20, 99], 'length'), 'eos')
        self.assertEqual(classify([20] * 4, 'length'), 'cap')
        for args in [([20, 99, 20], 'stop'), ([20], 'stop'), ([99], 'stop', 100), ([20], 'length'),
                     ([99, 20, 20, 20], 'length'), ([20] * 5, 'length'), ([], 'abort'), ([-1, 99], 'stop')]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                classify(*args)

    def test_batched_api_preserves_request_seeds_and_rejects_missing_outputs(self):
        requests = self.packet['waves'][0]

        class FakeEngine:
            def generate(self, prompts, params, *, use_tqdm):
                self.params = params
                self.use_tqdm = use_tqdm
                return [SimpleNamespace(finished=True, prompt_token_ids=p['prompt_token_ids'],
                                        outputs=[SimpleNamespace(token_ids=[20] * 7 + [99],
                                                                 finish_reason='length', stop_reason=None)])
                        for p in prompts]

        engine = FakeEngine()
        rows = cap.generate(engine, dict, requests, self.packet, 8)
        cap.validate_rows(rows, requests, self.packet, 8)
        self.assertEqual([p['seed'] for p in engine.params], [r['seed'] for r in requests])
        self.assertTrue(all(p['stop_token_ids'] == [99, 100] and not p['ignore_eos'] for p in engine.params))
        self.assertFalse(engine.use_tqdm)
        with self.assertRaises(ValueError):
            cap.generate(SimpleNamespace(generate=lambda *a, **kw: []), dict, requests, self.packet, 8)

    def test_resume_committed_wave_and_reject_rewrite_identity_gap_tamper(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            identity = {'gpu': 'same', 'policy': 'same'}
            identity_path = output / 'identity.json'
            cap.admit_identity(identity_path, identity)
            cap.admit_identity(identity_path, identity)
            for different in ({'gpu': 'another', 'policy': 'same'}, {'gpu': 'same', 'policy': 'changed'}):
                with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                    cap.admit_identity(identity_path, different)
            first = dict(index=0, identity_sha256=digest(identity), rows=self.rows(0))
            cap.save_wave(output, 0, first)
            (output / 'attempt-interrupted.json').write_text('{"inflight_wave": 1}', encoding='utf-8')
            self.assertEqual(cap.load_bank(output, identity, self.packet), [first])
            with self.assertRaises(FileExistsError):
                cap.save_wave(output, 0, first)
            cap.save_wave(output, 2, dict(index=2, identity_sha256=digest(identity), rows=self.rows(2)))
            with self.assertRaisesRegex(ValueError, 'out of order'):
                cap.load_bank(output, identity, self.packet)
            (output / 'wave-02.json').unlink()
            path = output / 'wave-00.json'
            corrupted = read_json(path)
            corrupted['payload']['rows'][0]['seed'] += 1
            write_json(path, corrupted)
            with self.assertRaisesRegex(ValueError, 'checksum'):
                cap.load_bank(output, identity, self.packet)
            corrupted['sha256'] = digest(corrupted['payload'])
            write_json(path, corrupted)
            with self.assertRaisesRegex(ValueError, 'seed'):
                cap.load_bank(output, identity, self.packet)

    def test_exact_prefix_readout_and_no_partial_matrix(self):
        rows = [row for index in range(3) for row in self.rows(index)]
        rows[0].update(token_ids=[20] * 255 + [99], termination='eos')
        rows[1].update(token_ids=[20] * 512 + [100], termination='eos')
        rows[2].update(token_ids=[20] * 2048, termination='cap', finish_reason='length', stop_reason=None)
        rows[3].update(token_ids=[20] * 2047 + [99], termination='eos', finish_reason='length', stop_reason=None)
        decode = lambda ids: f'{len(ids)}:{ids[-1]}'
        parse = lambda text: int(text.split(':')[0])
        verify = lambda text, answer: text == '256:99'
        results = cap.score(rows, self.packet, self.manifest, decode, parse, verify)
        self.assertEqual(len(results), 96)
        self.assertEqual(results[0]['prefix_sha256'], digest(rows[0]['token_ids']))
        self.assertFalse(results[0]['truncated'])
        self.assertTrue(results[0]['eos_at_or_before_cap'])
        self.assertTrue(results[4]['truncated'])
        self.assertTrue(results[5]['truncated'])
        self.assertFalse(results[6]['truncated'])
        self.assertTrue(results[11]['truncated'])
        self.assertFalse(results[15]['truncated'])
        self.assertTrue(results[0]['group_mixed'])
        with self.assertRaisesRegex(ValueError, 'Complete'):
            cap.score(rows[:-1], self.packet, self.manifest, decode, parse, verify)

    def test_budget_exact_boundary(self):
        self.assertTrue(require_time(10, 5, clock=lambda: 5))
        self.assertFalse(require_time(10, 5, clock=lambda: 5.01))

    def test_no_writes_to_other_protocol_or_unidentified_bank(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            cap.require_output_namespace(output)
            (output / 'attempt-first.json').touch()
            cap.require_output_namespace(output)
            (output / 'bank.jsonl').touch()
            with self.assertRaisesRegex(ValueError, 'fresh'):
                cap.require_output_namespace(output)
            write_json(output / 'identity.json', {'protocol': 'hf'})
            with self.assertRaisesRegex(ValueError, 'another protocol'):
                cap.require_output_namespace(output)


class TraceTests(unittest.TestCase):
    def test_frozen_manifest_and_startup_budget(self):
        frozen = trace.frozen_trace()
        self.assertEqual(frozen['manifest_sha256'], trace.TRACE_HASH)
        smoke = trace.workload_groups(frozen, 'smoke')
        self.assertEqual(sum(r['length'] for g in smoke for r in g['requests']), 1561)
        self.assertEqual([len(trace.get_order(mode)) for mode in ('smoke', 'full')], [2, 6])
        self.assertEqual(trace.forecast('smoke', 2, 2.87)['launch_estimate_seconds'], 494)
        self.assertEqual(trace.forecast('full', 6, 2.87)['launch_estimate_seconds'], 1482)
        self.assertEqual(trace.needed_from_now('smoke', 2, 200), 449)

    def test_telemetry_only_reads_boundaries_for_fast_cells(self):
        calls = iter([20, 30])
        mem = trace.BoardPeak(SimpleNamespace(used=lambda: next(calls)), interval=60)
        with mem:
            self.assertEqual(mem.peak, 20)
        self.assertEqual((mem.peak, mem.samples), (30, 2))
        self.assertFalse(mem.thread.is_alive())

    def test_smoke_identity_and_both_cache_probe_gate(self):
        order = trace.get_order('smoke')
        rows = [dict(seed=b['seed'], cache=b['cache'], method=m, parity_pass=True)
                for b in order for m in b['methods']]
        engines = [dict(seed=b['seed'], cache=b['cache'], probe=[0, 16 if b['cache'] else 0],
                        startup_probe_seconds=180, block_size=16, gpu_blocks=200) for b in order]
        self.assertTrue(trace.complete_geometry(order, rows, engines))
        self.assertFalse(trace.complete_geometry(order, rows[:-1], engines))
        self.assertFalse(trace.complete_geometry(order, rows, engines[:-1]))
        self.assertFalse(trace.complete_geometry(order, rows[:-1] + [rows[0]], engines))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'summary.json'
            identity = {'gpu': 'some'}
            receipt = dict(protocol=trace.VERSION, trace_sha256=trace.TRACE_HASH, status='smoke_passed',
                           environment=identity, records=rows, engines=engines, allocations_match=True)
            write_json(path, receipt)
            self.assertEqual(trace.smoke_reserve(path, identity), 234)
            with self.assertRaises(ValueError):
                trace.smoke_reserve(path, {'gpu': 'other'})
            changed = copy.deepcopy(receipt)
            changed['engines'][1]['probe'] = [0, 0]
            write_json(path, changed)
            with self.assertRaises(ValueError):
                trace.smoke_reserve(path, identity)

    def test_cli_budget_stop_never_loads_cuda_or_publishes_pair(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / 'out'
            command = [sys.executable, str(trace.HERE / 'cache_trace_ops_v1.py'), 'run',
                       '--seconds', '100', '--model', 'missing', '--out', str(output)]
            result = run(command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 2, result.stderr)
            summary = read_json(output / 'summary.json')
            self.assertEqual(summary['status'], 'insufficient_time_before_preflight')
            self.assertEqual((summary['records'], summary['paired']), ([], []))

    def test_full_trace_replays_same_work_with_both_schedules(self):
        from policy import Result

        class Replay:
            def __init__(self, groups):
                self.groups = groups
                self.ledger = {}
                self.pending = []

            def submit(self, request):
                group = self.groups[request.group]
                row = group['requests'][request.sample]
                self.pending.append((request, group['prompt_ids'], row))

            def step(self):
                request, ids, row = self.pending.pop()
                self.ledger[row['key']] = dict(prompt_sha256=digest(ids), length=row['length'],
                                               reward=row['reward'])
                return [(request, Result((0,) * row['length'], row['reward']))]

        frozen = trace.frozen_trace()
        engines = [Replay(frozen['groups']) for _ in range(2)]
        for method, backend in zip(('round', 'event'), engines, strict=True):
            metrics = trace.run_trace(frozen['groups'], frozen, method, backend)
            self.assertEqual((metrics['requests'], metrics['generated_tokens'], metrics['mixed_groups']),
                             (151, 38054, 4))
        self.assertEqual(engines[0].ledger, engines[1].ledger)

    def test_allocation_mismatch_and_partial_run_expose_no_full_ratios(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            order = trace.get_order('full')
            config = dict(order=order, mode='full', rate_usd_per_hour=2.87)
            for index, block in enumerate(order):
                name = trace.label(block)
                write_json(output / f'engine-{name}.json',
                           dict(**block, probe=[0, 16 if block['cache'] else 0], block_size=16,
                                gpu_blocks=500 if index == 1 else 501, engine_startup_seconds=1))
                for method in block['methods']:
                    write_json(output / f'result-{name}-{method}.json',
                               dict(metrics=dict(seed=block['seed'], cache=block['cache'], method=method,
                                                 parity_pass=True, process_seconds=1)))
            from time import monotonic
            for raw, expected in [('all_blocks_returned', 'allocation_mismatch'), ('worker_timeout', 'worker_timeout')]:
                status = trace.summarize(output, config, raw, monotonic(), [])
                self.assertEqual(status, expected)
                self.assertEqual(read_json(output / 'summary.json')['paired'], [])
            path = output / f'engine-{trace.label(order[1])}.json'
            engine = read_json(path)
            engine['gpu_blocks'] = 501
            write_json(path, engine)
            self.assertEqual(trace.summarize(output, config, 'all_blocks_returned', monotonic(), []), 'complete')
            self.assertEqual(len(read_json(output / 'summary.json')['paired']), 3)


if __name__ == '__main__':
    unittest.main()
