"""Budgeted execution of the archived Phase 2B cache trace with unchanged replay gates."""

import os
from time import monotonic

_STARTED = monotonic()
if __name__ == '__main__' and os.getenv('PHASE3_STARTUP_JOURNAL'):
    print('Phase 3 cache entered Python', flush=True)
from startup_timing import StartupLog, vllm_init_spans

STARTUP_LOG = StartupLog('cache', started=_STARTED)
STARTUP_LOG.event('runner.imports', 'begin')

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from threading import Event, Thread

from infra_v1 import HERE, V2, cost, digest, gpu_environment, positive, read_json, source_sha, verify_snapshot, write_json

TRACE_DIR = V2 / 'phase2b' / 'cache_trace'
PHASE2A = V2 / 'phase2a'
sys.path[:0] = [str(TRACE_DIR), str(PHASE2A)]
from benchmark_trace import NativeBackend, ORDER, ratios, run_trace, workload_groups

STARTUP_LOG.event('runner.imports', 'end')

VERSION = 'phase3-cache-trace-ops-v1'
TRACE_HASH = '1f40a356dc3aaebe2d1ca12d646ba5491254005825012e17523fcfd3593742b4'
STARTUP_PROBE = 200
TRIALS = {'smoke': 12, 'full': 32}  # seconds per two-method block
BLOCK_OVERHEAD = 5
PREFLIGHT = 45
FINALIZE = 15
INTERVAL = 1.0


def frozen_trace():
    trace = read_json(TRACE_DIR / 'frozen-cache-trace.json')
    contents = {k: v for k, v in trace.items() if k != 'manifest_sha256'}
    if trace['manifest_sha256'] != TRACE_HASH or digest(contents) != TRACE_HASH:
        raise ValueError('Checked-in trace payload differs from the frozen archive-derived digest')
    return trace


def get_order(mode):
    return [dict(seed=seed, cache=cache, methods=list(methods))
            for seed, blocks in (ORDER if mode == 'full' else ORDER[:1])
            for cache, methods in blocks]


def forecast(mode, blocks, rate, startup_probe=STARTUP_PROBE, preflight=PREFLIGHT):
    steady = blocks * TRIALS[mode]
    startup = blocks * startup_probe
    overhead = blocks * BLOCK_OVERHEAD + preflight + FINALIZE
    active = startup + steady + overhead
    return dict(blocks=blocks, startup_and_probes_seconds=startup, steady_state_seconds=steady,
                overhead_seconds=overhead, launch_estimate_seconds=active, estimated_active_usd=cost(active, rate))


def needed_from_now(mode, blocks, startup_probe):
    return forecast(mode, blocks, 0, startup_probe, preflight=0)['launch_estimate_seconds']


class BoardPeak:
    """Sample in process. A thread and two boundary reads bracket the timed trial."""

    def __init__(self, board, interval=INTERVAL):
        self.board = board
        self.interval = interval

    def _read(self):
        self.peak = max(self.peak, self.board.used())
        self.samples += 1

    def _poll(self):
        try:
            while not self.stop.wait(self.interval):
                self._read()
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        self.peak = self.samples = 0
        self.error = None
        self.stop = Event()
        self._read()
        self.thread = Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, *_):
        self.stop.set()
        self.thread.join(timeout=3)
        if exc_type is None:
            if self.thread.is_alive():
                raise RuntimeError('NVML sample did not return after the trial')
            if self.error:
                raise self.error
            self._read()


def label(block):
    return f"{block['seed']}-cache{int(block['cache'])}"


def worker(out, model, trace, configuration, block):
    tick = monotonic()
    board, environment, _ = gpu_environment(log=STARTUP_LOG)
    with STARTUP_LOG.span('environment.compare_worker_identity'):
        if environment != configuration['environment']:
            raise ValueError('Worker GPU or runtime differs from the controller preflight')
        name = label(block)
        groups = workload_groups(trace, configuration['mode'])
    before_engine = monotonic()
    with STARTUP_LOG.span('nvml.read_pre_engine_memory'):
        board_bytes = board.used()
    with STARTUP_LOG.span('environment.publish_worker_startup'):
        write_json(out / f'startup-{name}.json', dict(block=block, worker_preflight_seconds=before_engine - tick,
                                                      board_used_before_engine_bytes=board_bytes))
    with STARTUP_LOG.span('vllm.import'):
        from vllm import LLM, SamplingParams  # Resolve lazy entry points before constructor timing.
    with vllm_init_spans(STARTUP_LOG), STARTUP_LOG.span('vllm.construct_engine'):
        backend = NativeBackend(trace, block['cache'], model=model)
    before_probe = monotonic()
    details = dict(**block, block_size=backend.block_size, gpu_blocks=backend.num_gpu_blocks,
                   worker_preflight_seconds=before_engine - tick,
                   engine_startup_seconds=before_probe - before_engine)
    engine_path = out / f'engine-{name}.json'
    with STARTUP_LOG.span('output.publish_engine_identity'):
        write_json(engine_path, details)
    with STARTUP_LOG.span('vllm.first_generation_cache_probe'):
        details['probe'] = backend.check_cache(groups)
    details['probe_seconds'] = monotonic() - before_probe
    details['startup_probe_seconds'] = monotonic() - tick
    write_json(engine_path, details)
    prompt_tokens = sum(len(group['prompt_ids']) * len(group['requests']) for group in groups)
    for method in block['methods']:
        before_reset = monotonic()
        backend.reset(groups)
        reset_seconds = monotonic() - before_reset
        memory = BoardPeak(board)
        with memory:
            metrics = run_trace(groups, trace, method, backend)
        if backend.pending or backend.engine.has_unfinished_requests():
            raise RuntimeError('Trial did not drain native engine')
        cached = metrics.pop('cached_tokens')
        metrics.update(method=method, cache=block['cache'], seed=block['seed'], parity_pass=True,
                       cached_prompt_tokens=cached, submitted_prompt_tokens=prompt_tokens,
                       uncached_prompt_tokens=prompt_tokens - cached, peak_board_bytes=memory.peak,
                       board_memory_samples=memory.samples, cache_reset_seconds=reset_seconds)
        write_json(out / f'result-{name}-{method}.json', dict(metrics=metrics, ledger=backend.ledger))


def complete_geometry(order, records, engines):
    expected = {(b['seed'], b['cache'], method) for b in order for method in b['methods']}
    actual = {(r['seed'], r['cache'], r['method']) for r in records if r['parity_pass'] is True}
    probes = all(len(e.get('probe', [])) == 2 and e['probe'][0] == 0 and
                 ((e['probe'][1] > 0) if e['cache'] else e['probe'][1] == 0) for e in engines)
    engine_keys = {(b['seed'], b['cache']) for b in order}
    return (len(records) == len(expected) and actual == expected and len(engines) == len(engine_keys)
            and {(e['seed'], e['cache']) for e in engines} == engine_keys and probes)


def summarize(out, configuration, status, started, blocks):
    records = [read_json(p)['metrics'] for p in sorted(out.glob('result-*.json'))]
    engines = [read_json(p) for p in sorted(out.glob('engine-*.json'))]
    allocations_match = None
    paired = []
    if status == 'all_blocks_returned':
        if not complete_geometry(configuration['order'], records, engines):
            status = 'incomplete_artifacts'
        else:
            allocations_match = len({(e['block_size'], e['gpu_blocks']) for e in engines}) == 1
            if not allocations_match:
                status = 'allocation_mismatch'
            elif configuration['mode'] == 'smoke':
                status = 'smoke_passed'
            else:
                status = 'complete'
                paired = [ratios(records, seed) for seed, _ in ORDER]
    elapsed = monotonic() - started
    steady = sum(r['process_seconds'] for r in records)
    contrasts = {}
    if paired:
        for name in sorted(paired[0].keys() - {'seed'}):
            values = [pair[name] for pair in paired]
            contrasts[name] = dict(median=median(values), minimum=min(values), maximum=max(values))
    result = dict(protocol=VERSION, status=status, config_sha256=digest(configuration),
                  trace_sha256=TRACE_HASH, environment=configuration.get('environment'), blocks=blocks,
                  records=records, engines=engines, allocations_match=allocations_match, paired=paired,
                  contrasts=contrasts,
                  observed_engine_startup_seconds=sum(e['engine_startup_seconds'] for e in engines),
                  observed_probe_seconds=sum(e.get('probe_seconds', 0) for e in engines),
                  observed_steady_state_seconds=steady, process_with_setup_seconds=elapsed,
                  process_estimated_usd=cost(elapsed, configuration['rate_usd_per_hour']))
    write_json(out / 'summary.json', result)
    return status


def smoke_reserve(path, identity):
    summary = read_json(path)
    if (summary['protocol'] != VERSION or summary['trace_sha256'] != TRACE_HASH
            or summary['status'] != 'smoke_passed' or summary['environment'] != identity
            or not complete_geometry(get_order('smoke'), summary['records'], summary['engines'])
            or summary['allocations_match'] is not True
            or len({(e['block_size'], e['gpu_blocks']) for e in summary['engines']}) != 1):
        raise ValueError('Full execution requires a passing both-cache smoke from the same environment')
    return max(STARTUP_PROBE, max(e['startup_probe_seconds'] for e in summary['engines']) * 1.3)


def launch(args, trace, model_spec, started):
    with STARTUP_LOG.span('output.create_run_directory'):
        args.out.mkdir(parents=True, exist_ok=False)
    with STARTUP_LOG.span('environment.hash_sources'):
        order = get_order(args.mode)
        configuration = dict(protocol=VERSION, mode=args.mode, order=order, trace_sha256=TRACE_HASH,
                             wall_limit_seconds=args.seconds, rate_usd_per_hour=args.rate,
                             model_files=model_spec['files'], telemetry_interval_seconds=INTERVAL,
                             forecast=forecast(args.mode, len(order), args.rate),
                             source_sha256={p.name: source_sha(p) for p in
                                            [Path(__file__), HERE / 'infra_v1.py', HERE / 'startup_timing.py',
                                             TRACE_DIR / 'benchmark_trace.py', V2 / 'phase2b' / 'scheduler' / 'policy.py']})
    config_path = args.out / 'configuration.json'
    with STARTUP_LOG.span('output.publish_configuration'):
        write_json(config_path, configuration)
    status = 'failed'
    blocks = []
    try:
        if args.seconds < configuration['forecast']['launch_estimate_seconds']:
            status = 'insufficient_time_before_preflight'
        else:
            verify_snapshot(args.model, model_spec['files'], log=STARTUP_LOG)
            _, identity, packages = gpu_environment(check_cuda=False, log=STARTUP_LOG)
            configuration['environment'] = identity
            with STARTUP_LOG.span('environment.publish_inventory'):
                write_json(args.out / 'environment-packages.json', packages)
            with STARTUP_LOG.span('input.verify_startup_reserve'):
                reserve = smoke_reserve(args.smoke_summary, identity) if args.mode == 'full' else STARTUP_PROBE
                configuration.update(startup_probe_reserve_seconds=reserve,
                                     preflight_seconds=monotonic() - started)
            with STARTUP_LOG.span('environment.publish_identity'):
                write_json(config_path, configuration)
            status = 'all_blocks_returned'
            for index, block in enumerate(order):
                tick = monotonic()
                remaining = args.seconds - (tick - started)
                if remaining < needed_from_now(args.mode, len(order) - index, reserve):
                    status = 'insufficient_time_before_block'
                    break
                block_record = dict(**block, remaining_before_seconds=remaining,
                                    startup_probe_reserve_seconds=reserve)
                blocks.append(block_record)
                cmd = [sys.executable, '-B', __file__, 'worker', '--mode', args.mode, '--out', str(args.out),
                       '--model', str(args.model), '--block', str(index)]
                try:
                    with STARTUP_LOG.span('worker.process', block=label(block)):
                        subprocess.run(cmd, timeout=remaining - FINALIZE, check=True)
                except subprocess.TimeoutExpired:
                    block_record['status'] = status = 'worker_timeout'
                    break
                except subprocess.CalledProcessError as exc:
                    block_record.update(status='worker_failed', returncode=exc.returncode)
                    status = 'worker_failed'
                    break
                else:
                    block_record['status'] = 'returned'
                    engine = read_json(args.out / f'engine-{label(block)}.json')
                    if engine['startup_probe_seconds'] > reserve:
                        reserve = engine['startup_probe_seconds'] * 1.3
                finally:
                    block_record['wall_seconds'] = monotonic() - tick
                    write_json(args.out / 'block-timing.json', blocks)
    except BaseException as exc:
        status = 'failed'
        write_json(args.out / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        status = summarize(args.out, configuration, status, started, blocks)
        print(status, flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'verify-model', 'run', 'worker'))
    parser.add_argument('--mode', choices=('smoke', 'full'), default='smoke')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--seconds', type=positive)
    parser.add_argument('--rate', type=positive, default=2.87)
    parser.add_argument('--smoke-summary', type=Path)
    parser.add_argument('--block', type=int)
    args = parser.parse_args()
    if args.action in ('run', 'worker') and args.out:
        STARTUP_LOG.use_output(args.out)
        STARTUP_LOG.event('runner.arguments', 'end', action=args.action)
    with STARTUP_LOG.span('input.verify_frozen_trace'):
        trace = frozen_trace()
    with STARTUP_LOG.span('input.read_model_spec'):
        model_spec = read_json(PHASE2A / 'protocol.json')['models']['primary']
    if args.action == 'plan':
        groups = workload_groups(trace, args.mode)
        order = get_order(args.mode)
        tokens = sum(r['length'] for g in groups for r in g['requests'])
        probe_group = max(groups, key=lambda group: len(group['prompt_ids']))
        probe_tokens = 2 * probe_group['requests'][0]['length'] * len(order)
        reserve = STARTUP_PROBE
        if args.smoke_summary is not None:
            reserve = smoke_reserve(args.smoke_summary, read_json(args.smoke_summary)['environment'])
        print(json.dumps(dict(**forecast(args.mode, len(order), args.rate, reserve), trace_sha256=TRACE_HASH,
                              cell_tokens=tokens, total_trial_tokens=tokens * 2 * len(order),
                              total_probe_tokens=probe_tokens, startup_probe_reserve_per_block_seconds=reserve,
                              order=order), indent=2))
        return 0
    if args.model is None:
        parser.error('--model is required')
    if args.action == 'verify-model':
        verify_snapshot(args.model, model_spec['files'])
        print(model_spec['revision'])
        return 0
    if args.out is None:
        parser.error('--out is required')
    if args.action == 'worker':
        with STARTUP_LOG.span('input.read_worker_configuration'):
            configuration = read_json(args.out / 'configuration.json')
        worker(args.out, args.model, trace, configuration, configuration['order'][args.block])
        return 0
    if args.seconds is None or (args.mode == 'full' and args.smoke_summary is None):
        parser.error('--seconds and, for full, --smoke-summary are required')
    status = launch(args, trace, model_spec, _STARTED)
    return 0 if status in ('smoke_passed', 'complete') else 2


if __name__ == '__main__':
    raise SystemExit(main())
