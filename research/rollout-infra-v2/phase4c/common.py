"""Shared offline identity, CUDA budget and journal setup for Phase 4C."""

from importlib.metadata import version
import os
from pathlib import Path
import platform
import resource
import sys
from time import monotonic

STARTED = monotonic()
V2 = Path(__file__).resolve().parent.parent
for path in (V2, V2 / 'phase3', V2 / 'phase4b', V2.parent / 'experiments', V2.parent / 'sara-grpo-training'):
    sys.path.insert(0, str(path))

from infra_v1 import digest, file_sha, read_json, verify_snapshot, write_json
from startup_timing import StartupLog

GIB = 2**30
PINS = {'torch': '2.8.0+cu128', 'transformers': '4.57.1', 'triton': '3.4.0',
        'vllm': '0.11.0', 'safetensors': '0.8.0'}


def memory(torch):
    free, total = torch.cuda.mem_get_info()
    return dict(free=free, total=total, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def setup(torch, args, protocol):
    log = StartupLog(protocol, args.out / 'startup', started=STARTED)
    spec = read_json(V2 / 'phase2a/protocol.json')['models']['control']
    verify_snapshot(args.model, spec['files'], log=log)
    installed = {name: version(name) for name in PINS}
    if installed != PINS:
        raise RuntimeError(f'Unexpected local packages {installed}')
    with log.span('cuda.initialize'):
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError('Expected one local SM120 device')
        torch.cuda.set_per_process_memory_fraction(.65)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32 = False
        torch.ones(1, device='cuda').sum().item()
        if torch.cuda.mem_get_info()[0] < 5.75 * GIB:
            raise MemoryError('CUDA startup requires at least 5.75 GiB free')
    write_json(args.out / 'identity.json', dict(protocol=protocol, packages=installed, python=platform.python_version(),
               system=platform.platform(), gpu=torch.cuda.get_device_name(), model=spec, memory=memory(torch),
               source_sha256={p.name: file_sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
               tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32))
    return log, digest(spec)


def load_model(torch, path, dtype, log):
    with log.span('hf.load_weights', dtype=str(dtype)):
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=dtype, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, attn_implementation='sdpa').eval().to('cuda')
        model.requires_grad_(False)
        torch.cuda.synchronize()
    return model


def boundary(torch, started):
    if monotonic() - started >= 600:
        raise TimeoutError('600 second internal execution budget exhausted')
    if torch.cuda.mem_get_info()[0] < 1.25 * GIB:
        raise MemoryError('CUDA headroom fell below 1.25 GiB at a stage boundary')


def append(path, value):
    import json
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
