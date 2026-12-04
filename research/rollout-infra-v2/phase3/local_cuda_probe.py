"""Prove actual PyTorch and Triton device execution in the isolated Linux runtime."""

import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import sys

from infra_v1 import write_json
from startup_timing import StartupLog


def vector_add(left, right, out):
    indices = tl.arange(0, 128)
    tl.store(out + indices, tl.load(left + indices) + tl.load(right + indices))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if sys.platform != 'linux':
        parser.error('This kernel probe is for the isolated Linux runtime')
    args.out.mkdir(exist_ok=False)
    log = StartupLog('local-kernel', args.out / 'startup')
    with log.span('torch.import'):
        import torch
    with log.span('cuda.initialize_and_query'):
        if torch.cuda.device_count() != 1:
            raise RuntimeError('Expected exactly one CUDA-visible device')
        torch.cuda.init()
        card = torch.cuda.get_device_properties(0)
        free_before, total = torch.cuda.mem_get_info()
        torch.cuda.reset_peak_memory_stats()
    with log.span('torch.cuda_tensor_kernel'):
        left = torch.arange(1, 129, dtype=torch.float32, device='cuda')
        right = left.flip((0,))
        expected = torch.full((128,), 129, dtype=torch.float32, device='cpu')
        if not torch.equal((left + right).cpu(), expected):
            raise RuntimeError('PyTorch CUDA device result differs from the reference')
    with log.span('triton.import'):
        import triton
        global tl
        import triton.language as tl
    with log.span('triton.query_compile_target'):
        target = triton.runtime.driver.active.get_current_target()
        kernel = triton.jit(vector_add)
    with log.span('triton.first_launch_and_check'):
        output = torch.empty_like(left)
        kernel[(1,)](left, right, output)
        if not torch.equal(output.cpu(), expected):
            raise RuntimeError('Triton CUDA device result differs from the reference')
    try:
        release = version('vllm')
    except PackageNotFoundError:
        release = None
    with log.span('output.publish_result'):
        write_json(args.out / 'result.json',
                   dict(status='complete', protocol='phase3-local-cuda-kernel-v1', system=platform.platform(),
                        python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                        triton=triton.__version__, vllm=release, gpu=card.name,
                        capability=list(torch.cuda.get_device_capability()), torch_arches=torch.cuda.get_arch_list(),
                        triton_target=dict(backend=target.backend, arch=target.arch, warp_size=target.warp_size),
                        result_count=128, expected_each=129, tested=['torch', 'triton'],
                        cuda_free_before_bytes=free_before, cuda_total_bytes=total,
                        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main()
