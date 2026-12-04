"""One engine per configuration, many timed workloads, durable raw delivery events."""

from time import monotonic, perf_counter, time

STARTED = monotonic()

import argparse
from contextlib import nullcontext
import gzip
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'phase3'))
from engines import HFEngine, VllmEngine
from infra_v1 import ENGINE_ENV, digest, package_inventory, read_json, verify_snapshot, write_json
from lab import PROMPT_CORPUS, SUITES, VERSION, kv_bytes_per_token, make_prompts, workload_metrics
from startup_timing import StartupLog

PINNED = {'torch': '2.8.0+cu128', 'triton': '3.4.0', 'transformers': '4.57.1', 'vllm': '0.11.0'}
DIAGNOSTIC_PROMPT = 'Complete the sentence: The sky is'
GIB = 2**30


def cache_inventory():
    result = {}
    for key in ('CUDA_CACHE_PATH', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'VLLM_CACHE_ROOT'):
        path = Path(os.environ[key])
        files = sorted((str(file.relative_to(path)), file.stat().st_size)
                       for file in path.rglob('*') if file.is_file())
        result[key] = dict(files=len(files), bytes=sum(size for _, size in files), listing_sha256=digest(files))
    return result


def write_record(out, name, row):
    with (out / name).open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def diagnostic(args, engine, torch, log):
    if args.profile:
        capture = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                      torch.profiler.ProfilerActivity.CUDA])
    else:
        capture = nullcontext()
    for index in range(2):
        start_cache = cache_inventory()
        with log.span('diagnostic.request', request=index) as timing:
            with capture if index == 0 else nullcontext():
                started = perf_counter()
                row = engine.diagnostic_request(DIAGNOSTIC_PROMPT)
                timing['request_api_seconds'] = perf_counter() - started
        write_record(args.out, 'diagnostic.jsonl',
                     dict(request=index, cpu_cuda_profile=args.profile and index == 0,
                          e2e_s=timing['request_api_seconds'], **row, cache_before=start_cache,
                          cache_after=cache_inventory(), allocated_peak_bytes=torch.cuda.max_memory_allocated()))
    if args.profile:
        with log.span('diagnostic.export_profile'):
            raw = args.out / 'kineto.json'
            capture.export_chrome_trace(str(raw))
            with raw.open('rb') as source, gzip.open(args.out / 'kineto.json.gz', 'wb') as output:
                shutil.copyfileobj(source, output)
            raw.unlink()
            top = capture.key_averages().table(sort_by='self_cpu_time_total', row_limit=30)
            (args.out / 'profile-top.txt').write_text(top, encoding='utf-8')


def measure(args, engine, torch, log, pool, cells):
    count = 0
    for cell in cells:
        for trial in range(-1, args.repeats):
            free, _ = torch.cuda.mem_get_info()
            if free < 1.25 * GIB:
                raise MemoryError(f'Admission stopped: {free / GIB:.2f} GiB free before {cell.name}')
            prompts, prime = make_prompts(pool, cell, trial)
            engine.reset()
            prime_seconds = None
            if cell.prime:
                _, prime_seconds, _ = engine.run([prime], 1, 1)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = time()
            with log.span('workload.execute', cell=cell.name, trial=trial):
                rows, wall, extra = engine.run(prompts, cell.width, cell.generated)
            end = time()
            free_after, _ = torch.cuda.mem_get_info()
            result = workload_metrics(cell, rows, wall, extra)
            result.update(trial=trial, warmup=trial < 0, wall_start_unix=begin, wall_end_unix=end,
                          prime_prompt_ids=prime if cell.prime else None, prime_seconds=prime_seconds,
                          pytorch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          pytorch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                          cuda_free_before_bytes=free, cuda_free_after_bytes=free_after)
            write_record(args.out, 'workloads.jsonl', result)
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--checkpoint', choices=('0.6b', '1.7b'), default='0.6b')
    parser.add_argument('--backend', choices=('hf', 'vllm'), required=True)
    parser.add_argument('--mode', choices=('eager', 'compiled'), default='eager')
    parser.add_argument('--suite', choices=SUITES, required=True)
    parser.add_argument('--dtype', choices=('float16', 'bfloat16', 'float32'), default='float16')
    parser.add_argument('--context', type=int, default=768)
    parser.add_argument('--max-width', type=int, default=16)
    parser.add_argument('--batched-tokens', type=int, default=2048)
    parser.add_argument('--memory-fraction', type=float, default=0.48)
    parser.add_argument('--cache', action='store_true')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--repeats', type=int, choices=(2, 3), default=3)
    args = parser.parse_args()
    if not 0 < args.context <= 768 or not 1 <= args.max_width <= 16 or not 32 <= args.batched_tokens <= 2048:
        parser.error('Settings exceed the local lab geometry')
    if not 0.35 <= args.memory_fraction <= 0.65:
        parser.error('Settings exceed the local admission limit')
    if args.checkpoint == '1.7b' and (args.suite != 'capacity' or args.backend != 'vllm'
                                    or args.mode != 'eager' or args.dtype != 'float16'
                                    or args.max_width > 8 or args.memory_fraction > 0.64):
        parser.error('The 1.7B lane requires eager FP16 vLLM, the capacity suite, at most eight slots and fraction <= 0.64')
    if args.backend == 'hf' and (args.mode != 'eager' or args.cache or args.suite == 'diagnostic'):
        parser.error('HF supports eager, no prefix cache and no vLLM diagnostic')
    if args.profile and args.suite != 'diagnostic':
        parser.error('Profiles are isolated from controlled timings')
    cells = SUITES[args.suite]
    for cell in cells:
        cell.check(args.context, args.max_width)
    args.out.mkdir(exist_ok=False)
    log = StartupLog('phase4a', args.out / 'startup', started=STARTED)
    log.event('runner.arguments', 'end')
    env = dict(ENGINE_ENV, VLLM_LOGGING_LEVEL='INFO',
               CUDA_MODULE_LOADING=os.environ.get('CUDA_MODULE_LOADING', 'LAZY'), VLLM_NO_USAGE_STATS='1')
    os.environ.update(env)
    spec = read_json(ROOT / 'phase2a' / 'protocol.json')['models']['control' if args.checkpoint == '0.6b' else 'primary']
    verify_snapshot(args.model, spec['files'], log=log)
    with log.span('packages.verify_pins'):
        installed = {package: version(package) for package in PINNED}
        if installed != PINNED:
            raise RuntimeError(f'Wrong isolated runtime: {installed}')
        inventory = package_inventory(log)
    with log.span('torch.import'):
        import torch
    with log.span('cuda.initialize'):
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError('The lab requires one visible SM120 device')
        torch.cuda.init()
        torch.ones(1, device='cuda').sum().item()
        free, total = torch.cuda.mem_get_info()
        if free < max(5.75 * GIB, total * args.memory_fraction + 1.25 * GIB):
            raise MemoryError('Insufficient free VRAM for the declared startup budget')
    with log.span('tokenizer.import_and_load'):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
        pool = sorted(set(tokenizer(PROMPT_CORPUS, add_special_tokens=False).input_ids) - set(tokenizer.all_special_ids))
    kv = kv_bytes_per_token(read_json(args.model / 'config.json'), 4 if args.dtype == 'float32' else 2)
    before = cache_inventory()
    with log.span('environment.publish_identity'):
        write_json(args.out / 'identity.json', dict(protocol=VERSION, arguments=vars(args) | {
            'out': str(args.out), 'model': str(args.model)}, python=platform.python_version(),
            system=platform.platform(), gpu=torch.cuda.get_device_name(), board_bytes=total,
            free_at_start_bytes=free, package_versions=installed, package_digest=digest(inventory),
            snapshot=spec, environment=env, token_pool=pool, kv_bytes_per_token=kv,
            cache_before_engine=before))
    with log.span('engine.initialize'):
        if args.backend == 'hf':
            engine = HFEngine(torch, args.model, args, log, tokenizer.eos_token_id)
        else:
            engine = VllmEngine(args.model, args, log, kv)
    write_json(args.out / 'engine.json', engine.description | {'elapsed_to_ready_s': monotonic() - STARTED,
                                                               'cache_after_engine': cache_inventory()})
    if args.suite == 'diagnostic':
        diagnostic(args, engine, torch, log)
        count = 2
    else:
        warmup = [make_prompts(pool, SUITES['matched'][0], -2)[0][0]]
        with log.span('first_request'):
            rows, wall, extra = engine.run(warmup, 1, 32)
        write_json(args.out / 'first-request.json', dict(rows=rows, wall_s=wall, **extra))
        count = measure(args, engine, torch, log, pool, cells)
    write_json(args.out / 'complete.json', dict(status='complete', rows=count, wall_s=monotonic() - STARTED))
    log.event('runner.complete', 'end')


if __name__ == '__main__':
    main()
