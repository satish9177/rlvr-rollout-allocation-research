"""Record hardware fields needed to judge whether separate GPU jobs are comparable."""

import argparse
import csv
import os
import platform
import subprocess
from pathlib import Path

from common import HERE, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    keys = ['uuid', 'name', 'driver_version', 'memory.total', 'clocks.max.sm', 'power.limit']
    raw = subprocess.run(['nvidia-smi', '-i', args.gpu, '--query-gpu=' + ','.join(keys),
                          '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True, timeout=15)
    gpu, = list(csv.reader(raw.stdout.splitlines(), skipinitialspace=True))
    gpu = dict(zip(keys, gpu, strict=True))
    cpu_info = Path('/proc/cpuinfo').read_text(encoding='utf-8')
    cpu_type = next(line.split(':', 1)[1].strip() for line in cpu_info.splitlines() if line.startswith('model name'))
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=HERE, check=True, capture_output=True,
                              text=True, timeout=15).stdout.strip()
    clean = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--'], cwd=HERE, timeout=15).returncode == 0
    import torch

    write_json(args.out, {
        'gpu': gpu, 'cpu_model': cpu_type, 'git_commit': revision, 'source_tree_clean': clean,
        'cpu_affinity_count': len(os.sched_getaffinity(0)), 'machine_arch': platform.machine(),
        'kernel': platform.release(), 'python': platform.python_version(),
        'torch_version': str(torch.__version__), 'torch_cuda': torch.version.cuda,
    })
    if 'A100' not in gpu['name'] or int(gpu['memory.total']) < 78000:
        raise RuntimeError('Frozen GPU lanes require one A100 80 GB')
    if not clean or torch.version.cuda != '12.8' or torch.cuda.device_count() != 1:
        raise RuntimeError('GPU lanes require a clean checkout, PyTorch CUDA 12.8 and exactly one visible GPU')


if __name__ == '__main__':
    main()
