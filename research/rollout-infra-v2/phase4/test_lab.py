from dataclasses import replace
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from lab import HFStreamer, MATCHED, Stream, SUITES, kv_bytes_per_token, make_prompts, workload_metrics
from summarize_lab import summarize


class WorkloadTests(unittest.TestCase):
    def test_frozen_matrix_and_limits(self):
        self.assertEqual([w.width for w in MATCHED if w.name.startswith('batch-')], [1, 2, 4, 8, 16])
        for cell in MATCHED + SUITES['capacity']:
            cell.check(768, 16)
        with self.assertRaises(ValueError):
            SUITES['capacity'][-1].check(767, 16)
        with self.assertRaises(ValueError):
            replace(MATCHED[1], width=2).check(768, 16)

    def test_admission_shares_prompt_ids(self):
        serial, concurrent = SUITES['admission']
        for trial in (-1, 0, 1, 2):
            self.assertEqual(make_prompts(list(range(64)), serial, trial),
                             make_prompts(list(range(64)), concurrent, trial))
        self.assertNotEqual(make_prompts(list(range(64)), serial, 0),
                            make_prompts(list(range(64)), serial, 1))

    def test_prefix_primes_exactly_the_intended_stem(self):
        unique, shared = SUITES['prefix']
        for work in (unique, shared):
            rows, prime = make_prompts(list(range(64)), work, 0)
            self.assertTrue(all(len(ids) == 512 for ids in [*rows, prime]))
            hits = sum(ids[:504] == prime[:504] for ids in rows)
            self.assertEqual(hits, 4 if work is shared else 0)
            self.assertEqual(len({tuple(ids) for ids in [*rows, prime]}), 5)

    def test_shape_cells_hold_the_token_bank_fixed(self):
        short, reference, longer, wide_out, max_out = SUITES['shape']
        pool = list(range(64))
        expected, _ = make_prompts(pool, reference, 1)
        self.assertEqual(make_prompts(pool, wide_out, 1)[0], expected)
        self.assertEqual(make_prompts(pool, max_out, 1)[0], expected)
        self.assertEqual(make_prompts(pool, short, 1)[0], [tokens[:32] for tokens in expected])
        self.assertEqual([tokens[:128] for tokens in make_prompts(pool, longer, 1)[0]], expected)

    def test_delivery_clocks_do_not_invent_multi_token_gaps(self):
        stream = Stream([1, 2], 10)
        stream.push([], 10.1)
        for ids, stamp in [([8], 11), ([8], 12), ([8, 8], 13), ([8], 14), ([8], 14.5)]:
            stream.push(ids, stamp)
        result = stream.finish(6, 15, 0)
        self.assertEqual(result['ttft_s'], 1)
        self.assertEqual(result['inter_token_s'], [1, .5])
        self.assertEqual(result['e2e_s'], 5)
        self.assertEqual(result['cached_prompt_tokens'], 0)
        with self.assertRaises(RuntimeError):
            stream.finish(7, 15)

    def test_hf_stream_drops_prompt_and_shares_observer_clock(self):
        class Tensor(list):
            def tolist(self):
                return list(self)

        clock = iter([10, 11, 12])
        stream = HFStreamer([[1, 2], [3, 4]], 10, lambda: next(clock))
        stream.put(Tensor([[1, 2], [3, 4]]))
        stream.put(Tensor([5, 6]))
        stream.put(Tensor([7, 8]))
        a, b = [r.finish(2, 13) for r in stream.streams]
        self.assertEqual((a['generated_ids'], b['generated_ids']), ([5, 7], [6, 8]))
        self.assertEqual((a['ttft_s'], b['ttft_s']), (1, 1))

    def test_kv_and_throughput_units(self):
        self.assertEqual(kv_bytes_per_token(dict(num_hidden_layers=28, num_key_value_heads=8, head_dim=128), 2),
                         114688)
        row = dict(prompt_ids=[0] * 32, generated_ids=[1] * 32)
        metrics = workload_metrics(MATCHED[0], [row], 2, {})
        self.assertEqual(metrics['prompt_tokens_per_wall_s'], 16)
        self.assertEqual(metrics['generated_tokens_per_wall_s'], 16)

    def test_summary_reads_compressed_incomplete_startup_journals(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            raw = run / 'raw'
            raw.mkdir()
            last = dict(stage='engine.initialize', state='begin')
            rows = [dict(stage='cuda.initialize', state='end', seconds=.25), last]
            with gzip.open(raw / 'startup.1.jsonl.gz', 'wt', encoding='utf-8') as stream:
                for row in rows:
                    stream.write(json.dumps(row) + '\n')
            result = summarize(run)
            self.assertIsNone(result['complete'])
            self.assertEqual(result['last_event'], last)
            self.assertEqual(result['phases'], {'cuda.initialize': [.25]})

    def test_1_7b_capacity_rejects_sixteen_slots_before_cuda(self):
        runner = Path(__file__).with_name('run_lab.py')
        with TemporaryDirectory() as temporary:
            out = Path(temporary) / 'unused'
            result = subprocess.run([sys.executable, '-B', str(runner), '--model', str(out), '--out', str(out),
                                     '--checkpoint', '1.7b', '--backend', 'vllm', '--suite', 'capacity',
                                     '--max-width', '16'], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2)
            self.assertIn('at most eight slots', result.stderr)
            self.assertFalse(out.exists())
