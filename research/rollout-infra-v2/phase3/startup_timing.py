"""Flush startup boundaries to the console and sync one append-only journal per process."""

from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from functools import wraps
import json
import os
from pathlib import Path
import sys
from time import monotonic, time_ns


class StartupLog:
    def __init__(self, scope, base=None, started=None):
        self.scope = scope
        self.base = base or os.environ.get('PHASE3_STARTUP_JOURNAL')
        self.started = monotonic() if started is None else started
        self.sequence = 0

    @property
    def path(self):
        return Path(f'{self.base}.{os.getpid()}.jsonl') if self.base else None

    def use_output(self, output):
        if self.base is None:
            self.base = str(output.with_name(f'{output.name}.startup-{time_ns()}'))
            os.environ['PHASE3_STARTUP_JOURNAL'] = self.base

    def event(self, stage, state, **details):
        if self.base is None:
            return
        self.sequence += 1
        row = dict(sequence=self.sequence, pid=os.getpid(), scope=self.scope, stage=stage, state=state,
                   utc=datetime.now(timezone.utc).isoformat(), elapsed_s=round(monotonic() - self.started, 6),
                   **details)
        line = json.dumps(row, allow_nan=False, separators=(',', ':'))
        print(line, flush=True)
        path = self.path
        if self.sequence == 1:
            path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(line + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        if self.sequence == 1 and sys.platform == 'linux':
            directory = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)

    @contextmanager
    def span(self, stage, **details):
        self.event(stage, 'begin', **details)
        started = monotonic()
        try:
            yield details
        except BaseException as exc:
            self.event(stage, 'error', seconds=round(monotonic() - started, 6), error=type(exc).__name__, **details)
            raise
        else:
            self.event(stage, 'end', seconds=round(monotonic() - started, 6), **details)


def timed_method(original, log, label, *, cache_lookup=False):
    @wraps(original)
    def timed(*args, **kwargs):
        with log.span(label) as details:
            result = original(*args, **kwargs)
            if cache_lookup:
                details['cache_hit'] = result is not None
            return result
    return timed


@contextmanager
def vllm_init_spans(log):
    """Temporarily instrument initialization for pinned, in-process vLLM V1."""
    if log is None or log.base is None:
        yield
        return
    with log.span('vllm.init_instrumentation_imports'):
        from unittest.mock import patch

        from vllm.compilation.backends import CompilerManager, InductorAdaptor, InductorStandaloneAdaptor
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
        from vllm.v1.worker.gpu_worker import Worker

    methods = (
        (Worker, 'init_device', 'device_and_distributed'),
        (Worker, 'load_model', 'weights_load'),
        (Worker, 'determine_available_memory', 'memory_profile'),
        (Worker, 'initialize_from_config', 'kv_cache_allocate'),
        (Worker, 'compile_or_warm_up_model', 'compile_and_warmup'),
        (GPUModelRunner, 'capture_model', 'cuda_graph_capture'),
        (CompilerManager, 'load', 'compile_cache_lookup'),
        (CompilerManager, 'compile', 'compile_or_cache'),
        (InductorAdaptor, 'compile', 'inductor_compile'),
        (InductorStandaloneAdaptor, 'compile', 'inductor_standalone_compile'),
    )
    with ExitStack() as stack:
        for cls, method, label in methods:
            instrumented = timed_method(getattr(cls, method), log, f'vllm.{label}',
                                        cache_lookup=label == 'compile_cache_lookup')
            stack.enter_context(patch.object(cls, method, instrumented))
        yield
