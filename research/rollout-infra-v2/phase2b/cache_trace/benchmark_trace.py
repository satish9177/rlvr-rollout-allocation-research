"""Real vLLM inference with archive-driven decisions and forced lengths."""
import argparse
import asyncio
from importlib.metadata import version
import json
import os
from pathlib import Path
from subprocess import run as subprocess_run
import sys
from time import monotonic

from frozen_trace import HERE, WORKSPACE, load_trace
sys.path.insert(0, str(HERE.parent))
from scheduler.benchmark import BoardMemory
from common import digest, load_json, protocol, runtime_pins, verify_model, write_json
from policy import Result, Schedule, run

MODEL = WORKSPACE / 'qualia-phase2a/inputs/primary'
ROWS = ('method', 'cache', 'seed', 'generated_tokens', 'process_seconds', 'requests',
        'cached_prompt_tokens', 'cache_hit_requests', 'parity_pass')
ORDER = ((20261203, ((False, ('round', 'event')), (True, ('event', 'round')))),
         (20261204, ((True, ('round', 'event')), (False, ('event', 'round')))),
         (20261205, ((False, ('event', 'round')), (True, ('round', 'event')))))


def workload_groups(trace, mode):
    groups = trace['groups']
    if mode == 'full':
        return groups
    def pilot_length(group):
        return max(r['length'] for r in group['requests'][:2])

    for i, first in enumerate(groups):
        for second in groups[i + 1:]:
            if first['decision'] != second['decision'] and pilot_length(first) != pilot_length(second):
                return [first, second]
    raise ValueError('No contrasting real smoke pair with unequal pilot lengths')


def expected_ledger(groups):
    return {r['key']: {'prompt_sha256': digest(g['prompt_ids']), 'length': r['length'], 'reward': r['reward']}
            for g in groups for r in g['requests']}


def run_trace(groups, trace, method, backend, on_progress=lambda _: None):
    requests = expected_ledger(groups)
    # Never bind on budget: this diagnostic replays a frozen whole-group workload.
    state = Schedule(method, len(groups), len(requests) * trace['cap'], trace['cap'], width=trace['width'])
    metrics = run(state, backend, on_progress)
    if len(state.groups) != len(groups) or any(not g.terminal(True) for g in state.groups):
        raise RuntimeError('Trace did not finish every archived group')
    actual = {key: {field: item[field] for field in ('prompt_sha256', 'length', 'reward')}
              for key, item in backend.ledger.items()}
    if actual != requests:
        raise RuntimeError('Request key, prompt, emitted length or archived label differs from the trace')
    if metrics['generated_tokens'] != sum(r['length'] for r in requests.values()):
        raise RuntimeError('Emitted-token total differs from trace')
    mixed = set(metrics.pop('mixed_indices'))
    if mixed != {i for i, g in enumerate(groups) if g['decision'] == 'complete_mixed'}:
        raise RuntimeError('Terminal mixed-group decisions differ from the archive')
    return metrics


class NativeBackend:
    def __init__(self, trace, cache, *, model=MODEL):
        os.environ['VLLM_USE_V1'] = '1'
        os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import RequestOutputKind

        self.cache = cache
        self.params, self.kind = SamplingParams, RequestOutputKind.FINAL_ONLY
        self.llm = LLM(model=str(model), dtype=trace['dtype'], tensor_parallel_size=1,
                       trust_remote_code=False, load_format='safetensors', skip_tokenizer_init=True,
                       generation_config='vllm', max_model_len=trace['context'], max_num_seqs=trace['width'],
                       max_num_batched_tokens=32768, gpu_memory_utilization=trace['memory_fraction'],
                       enable_prefix_caching=cache, enable_chunked_prefill=False)
        self.engine = self.llm.llm_engine
        self.scheduler = self.engine.engine_core.engine_core.scheduler
        config = self.engine.vllm_config.cache_config
        self.block_size, self.num_gpu_blocks = config.block_size, config.num_gpu_blocks
        if config.enable_prefix_caching != cache or not self.block_size or not self.num_gpu_blocks:
            raise RuntimeError('Requested cache or KV allocation unavailable')
        self.pending = {}
        self.ledger = {}

    def reset(self, groups):
        if self.pending or self.engine.has_unfinished_requests():
            raise RuntimeError('Previous trial did not drain')
        # The public LLMEngine method drops the reset result in 0.11.0.
        if self.cache and self.scheduler.reset_prefix_cache() is not True:
            raise RuntimeError('In-process scheduler did not confirm a cold cache')
        self.groups = groups
        self.ledger = {}
        self.generated = 0

    def submit(self, request):
        group = self.groups[request.group]
        row = group['requests'][request.sample]
        key, length = row['key'], row['length']
        if key in self.ledger or key in self.pending:
            raise RuntimeError(f'Duplicate request {key}')
        params = self.params(n=1, temperature=0.0, min_tokens=length, max_tokens=length,
                             ignore_eos=True, detokenize=False, output_kind=self.kind)
        self.engine.add_request(key, {'prompt_token_ids': group['prompt_ids']}, params)
        self.pending[key] = (request, group['prompt_ids'], row)

    def step(self):
        completed = []
        for output in self.engine.step():
            key = output.request_id
            request, prompt_ids, expected = self.pending.pop(key)
            if not output.finished or len(output.outputs) != 1 or list(output.prompt_token_ids) != prompt_ids:
                raise RuntimeError(f'Unexpected final output contract: {key}')
            item = output.outputs[0]
            ids = tuple(item.token_ids)
            if len(ids) != expected['length'] or item.finish_reason != 'length':
                raise RuntimeError(f'Forced decode length or finish reason differs: {key}')
            cached = output.num_cached_tokens
            if (type(cached) is not int or not 0 <= cached < len(prompt_ids)
                    or cached % self.block_size or (not self.cache and cached)):
                raise RuntimeError(f'Invalid cache telemetry for {key}: {cached}')
            self.ledger[key] = {'prompt_sha256': digest(list(output.prompt_token_ids)), 'length': len(ids),
                                'reward': expected['reward'], 'output_sha256': digest(ids), 'cached': cached}
            self.generated += len(ids)
            completed.append((request, Result(ids, expected['reward'], cached=cached)))
        return completed

    def check_cache(self, groups):
        from policy import Request

        index = max(range(len(groups)), key=lambda i: len(groups[i]['prompt_ids']))
        request = Request(index, 0)
        key = groups[index]['requests'][0]['key']
        self.reset(groups)
        counts = []
        for _ in range(2):
            self.ledger.clear()
            self.submit(request)
            while self.pending:
                self.step()
            counts.append(self.ledger[key]['cached'])
        if counts[0] != 0 or (counts[1] > 0) != self.cache:
            raise RuntimeError(f'Cold→hot cache probe failed: {counts}')
        self.reset(groups)
        return counts


class NvmlBoardMemory(BoardMemory):
    """Use the same board memory counter without spawning nvidia-smi per poll."""
    def __init__(self):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(self.handle)
        self.name = name.decode() if isinstance(name, bytes) else name
        self.total = int(pynvml.nvmlDeviceGetMemoryInfo(self.handle).total)
        if 'A100' not in self.name or self.total < 75 * 2**30:
            raise RuntimeError(f'Required A100 80 GB, found {self.name}')

    def usage(self):
        return int(self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used)


def worker(args, trace):
    from tqdm import tqdm

    groups = workload_groups(trace, args.mode)
    mem = NvmlBoardMemory() if args.telemetry == 'nvml' else BoardMemory()
    started = monotonic()
    backend = NativeBackend(trace, args.cache)
    probe = backend.check_cache(groups)
    label = f'{args.seed}-cache{int(args.cache)}'
    write_json(args.out / f'engine-{label}.json', dict(cache=args.cache, seed=args.seed, probe=probe,
               block_size=backend.block_size, gpu_blocks=backend.num_gpu_blocks,
               startup_probe_seconds=monotonic() - started, gpu=mem.name, board_bytes=mem.total))
    prompt_tokens = sum(len(g['prompt_ids']) * len(g['requests']) for g in groups)
    for method in args.methods:
        backend.reset(groups)
        tokens = sum(r['length'] for g in groups for r in g['requests'])
        with tqdm(total=tokens, desc=f'{method}/{label}', mininterval=3, unit='tok') as bar, mem:
            def update(_):
                bar.update(backend.generated - bar.n)
            metrics = run_trace(groups, trace, method, backend, update)
        if backend.pending or backend.engine.has_unfinished_requests():
            raise RuntimeError('Trial did not drain native engine')
        cached = metrics.pop('cached_tokens')
        metrics.update(method=method, cache=args.cache, seed=args.seed, parity_pass=True,
                       cached_prompt_tokens=cached, submitted_prompt_tokens=prompt_tokens,
                       uncached_prompt_tokens=prompt_tokens - cached, peak_board_bytes=mem.peak)
        write_json(args.out / f'result-{label}-{method}.json', {'metrics': metrics, 'ledger': backend.ledger})
        print(json.dumps(metrics), flush=True)


async def capture(records, telemetry):
    import qualia

    name = 'v2-cache-trace-nvml-20261203' if telemetry == 'nvml' else 'v2-cache-trace-20261203'
    table = qualia.table(name, title='Frozen trace replay with and without prefix caching')
    rows = [{k: row[k] for k in ROWS} for row in records]
    ids = [f"{row['method']}/cache{int(row['cache'])}/{row['seed']}" for row in rows]
    print(await table.write(rows, row_ids=ids), flush=True)


def ratios(records, seed):
    arm = {(r['method'], r['cache']): r['process_seconds'] for r in records if r['seed'] == seed}
    off = arm['event', False] / arm['round', False]
    on = arm['event', True] / arm['round', True]
    return dict(seed=seed, event_over_round_off=off, event_over_round_on=on, ratio_of_ratios=on / off,
                round_on_over_off=arm['round', True] / arm['round', False],
                event_on_over_off=arm['event', True] / arm['event', False])


def orchestrate(args, trace, pins, started):
    args.out.mkdir(parents=True, exist_ok=False)
    order = ORDER if args.mode == 'full' else ORDER[:1]
    write_json(args.out / 'configuration.json', dict(mode=args.mode, seconds=args.seconds,
               trace_sha256=trace['manifest_sha256'], versions=pins, order=order,
               board_memory_telemetry=args.telemetry,
               telemetry_version=version('nvidia-ml-py') if args.telemetry == 'nvml' else None))
    records, paired, allocation = [], [], []
    previous_block_seconds = None
    status = 'complete'
    try:
        verify_model(MODEL, protocol()['models']['primary'])
        for seed, blocks in order:
            for cache, methods in blocks:
                tick = monotonic()
                remaining = args.seconds - (tick - started)
                if remaining < max(20, 1.3 * (previous_block_seconds or 0)):
                    status = 'insufficient_time'
                    break
                cmd = [sys.executable, '-B', __file__, args.mode, '--out', str(args.out), '--seed', str(seed),
                       '--cache' if cache else '--no-cache', '--methods', *methods, '--telemetry', args.telemetry]
                subprocess_run(cmd, timeout=remaining, check=True)
                previous_block_seconds = monotonic() - tick
                label = f'{seed}-cache{int(cache)}'
                allocation.append(load_json(args.out / f'engine-{label}.json'))
                records.extend(load_json(args.out / f'result-{label}-{m}.json')['metrics'] for m in methods)
            if status != 'complete':
                break
            paired.append(ratios(records, seed))
    except Exception:
        status = 'failed'
        raise
    finally:
        saved = [load_json(path)['metrics'] for path in sorted(args.out.glob('result-*.json'))]
        allocations_match = len({(a['block_size'], a['gpu_blocks']) for a in allocation}) == 1
        if status == 'complete' and not allocations_match:
            status = 'allocation_mismatch'
        write_json(args.out / 'summary.json', dict(status=status, allocations_match=allocations_match,
                   trace_sha256=trace['manifest_sha256'], records=saved, paired=paired,
                   engines=allocation, process_with_setup_seconds=monotonic() - started))
        if args.capture and saved:
            asyncio.run(capture(saved, args.telemetry))


def main():
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'full'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=1200)
    parser.add_argument('--capture', action='store_true')
    parser.add_argument('--telemetry', choices=('smi', 'nvml'), default='smi')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--cache', action=argparse.BooleanOptionalAction)
    parser.add_argument('--methods', choices=('round', 'event'), nargs=2)
    args = parser.parse_args()
    if not 0 < args.seconds <= 1500 or (args.capture and (args.mode == 'smoke' or args.seed is not None)):
        parser.error('Use 1–1500 seconds; capture is for full orchestrated runs only')
    trace = load_trace()
    expected = runtime_pins('vllm')
    actual = {package: version(package) for package in expected}
    if sys.version_info[:2] != (3, 11) or actual != expected:
        raise RuntimeError(f'Expected vLLM runtime pinned to Python 3.11 and {expected}; found {actual}')
    if args.seed is None:
        orchestrate(args, trace, actual, started)
    else:
        worker(args, trace)


if __name__ == '__main__':
    main()
