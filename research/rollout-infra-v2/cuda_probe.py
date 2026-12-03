#!/usr/bin/env python3
"""Run a Phase 1 entry point in one CUDA process and save allocator evidence even on failure."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

import torch


MIB = 1024 ** 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', required=True, type=Path, help='New JSON file for the outcome and CUDA peaks')
    parser.add_argument('--min-free-mib', type=int, default=0, help='Optional device-wide free-memory guard')
    parser.add_argument('--memory-fraction', type=float, help='Optional allocator ceiling as a fraction of device memory')
    parser.add_argument('--math-sdpa', action='store_true', help='Run both model paths with the math SDPA backend')
    parser.add_argument('--precise-bf16-reductions', action='store_true',
                        help='Disable reduced-precision reductions in CUDA BF16 matrix multiplication')
    parser.add_argument('mode', choices=('preflight', 'train'))
    parser.add_argument('entry_args', nargs=argparse.REMAINDER)
    options = parser.parse_args(argv)
    if options.min_free_mib < 0 or (options.memory_fraction is not None and not 0 < options.memory_fraction <= 1):
        parser.error('Expected a nonnegative memory guard and an allocator fraction in (0, 1]')
    if options.evidence.exists():
        parser.error('--evidence must name a new file')

    options.evidence.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    entry_args = options.entry_args + ['--device', 'cuda']
    report = {
        'started_utc': datetime.now(timezone.utc).isoformat(), 'mode': options.mode,
        'arguments': entry_args, 'python': sys.version.split()[0], 'torch': str(torch.__version__),
        'torch_cuda': torch.version.cuda, 'min_free_mib': options.min_free_mib,
        'memory_fraction': options.memory_fraction, 'math_sdpa': options.math_sdpa,
        'precise_bf16_reductions': options.precise_bf16_reductions, 'status': 'error',
    }
    cuda_initialized = False
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('PyTorch CUDA is unavailable')
        free, total = torch.cuda.mem_get_info()
        cuda_initialized = True
        report.update(gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                      native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
                      device_free_start_bytes=free, device_total_bytes=total)
        torch.cuda.reset_peak_memory_stats()
        if free < options.min_free_mib * MIB:
            raise RuntimeError(f'CUDA free-memory guard: {free // MIB} MiB free, need {options.min_free_mib} MiB')
        if options.memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(options.memory_fraction)
        if options.mode == 'preflight':
            from verify_sampling import main as run
        else:
            from train_arm import main as run
        if options.precise_bf16_reductions:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        attention = torch.nn.attention
        backend = attention.sdpa_kernel(attention.SDPBackend.MATH) if options.math_sdpa else nullcontext()
        with backend:
            run(entry_args)
        report['status'] = 'passed'
    except BaseException as error:
        report.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if cuda_initialized:
            report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
        report['elapsed_seconds'] = perf_counter() - started
        with options.evidence.open('x', encoding='utf-8') as output:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write('\n')


if __name__ == '__main__':
    main()
