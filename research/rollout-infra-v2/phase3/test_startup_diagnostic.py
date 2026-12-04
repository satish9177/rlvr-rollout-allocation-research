"""CPU checks for timeout evidence, staged files and prompt input identity."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from subprocess import DEVNULL, Popen
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import cap_vllm_v1 as cap
from infra_v1 import digest, verify_snapshot, write_json
from startup_diagnostic import stage_verified_snapshot
from startup_timing import StartupLog, timed_method


class StartupTests(unittest.TestCase):
    def test_unfinished_stage_survives_process_kill(self):
        with TemporaryDirectory() as tmp:
            prefix = Path(tmp) / 'journal'
            code = ('from startup_timing import StartupLog\n'
                    'from pathlib import Path\n'
                    'import sys, time\n'
                    'log=StartupLog("child", sys.argv[1])\n'
                    'with log.span("first"): pass\n'
                    'with log.span("stuck"):\n'
                    '    Path(sys.argv[1]).touch()\n'
                    '    time.sleep(30)\n')
            # The Windows venv redirector has a different PID from the real interpreter.
            child = Popen([sys._base_executable, '-B', '-c', code, str(prefix)],
                          cwd=Path(__file__).resolve().parent, stdout=DEVNULL)
            path = Path(f'{prefix}.{child.pid}.jsonl')
            try:
                deadline = monotonic() + 5
                while monotonic() < deadline:
                    if prefix.exists():
                        break
                    sleep(0.02)
                else:
                    self.fail('Child never reached the blocked startup stage')
            finally:
                child.kill()
                child.wait(timeout=5)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([(r['stage'], r['state']) for r in rows],
                             [('first', 'begin'), ('first', 'end'), ('stuck', 'begin')])

    def test_wrapped_stage_reports_exception_and_preserves_it(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as console:
            log = StartupLog('test', Path(tmp) / 'journal')

            def fail():
                raise LookupError('fixture')

            with self.assertRaisesRegex(LookupError, 'fixture'):
                timed_method(fail, log, 'engine.compile')()
            rows = [json.loads(line) for line in log.path.read_text().splitlines()]
            self.assertEqual([r['state'] for r in rows], ['begin', 'error'])
            self.assertIn('"error":"LookupError"', console.getvalue())

    def test_stage_copy_requires_verified_bytes_then_keeps_runtime_checks(self):
        with TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / 'source', Path(tmp) / 'dest'
            source.mkdir()
            weights = source / 'model.safetensors'
            weights.write_bytes(b'weights')
            expected = {'model.safetensors': hashlib.sha256(b'weights').hexdigest()}
            log = StartupLog('test')
            stage_verified_snapshot(source, dest, expected, log)
            verify_snapshot(dest, expected, log=log)
            with self.assertRaises(FileExistsError):
                stage_verified_snapshot(source, dest, expected, log)
            weights.write_bytes(b'updated')
            rejected = dest.with_name('rejected')
            with self.assertRaisesRegex(ValueError, 'checksum differs'):
                stage_verified_snapshot(source, rejected, expected, log)
            self.assertFalse(rejected.exists())
            self.assertEqual(list(dest.parent.glob('.phase3-model-*')), [])
            (dest / 'model.safetensors').write_bytes(b'mutated')
            with self.assertRaisesRegex(ValueError, 'checksum differs'):
                verify_snapshot(dest, expected, log=log)

    def test_staged_packet_uses_canonical_content_and_rejects_wrong_tokens(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'packet.json'
            original = {'tokens': [1, 2], 'seed': 10}
            with patch.object(cap, 'PACKET_SHA', digest(original)):
                write_json(path, original)
                self.assertEqual(cap.load_staged_packet(path), original)
                path.write_text('{ "seed": 10, "tokens": [1,2] }')
                self.assertEqual(cap.load_staged_packet(path), original)
                write_json(path, {'tokens': [1, 3], 'seed': 10})
                with self.assertRaisesRegex(ValueError, 'canonical digest'):
                    cap.load_staged_packet(path)
