"""Shared local artifacts and execution checks for the Phase 3 versioned lanes."""

import hashlib
from importlib.metadata import distributions, version
import json
import math
import os
from pathlib import Path
import platform
import sys
from tempfile import NamedTemporaryFile
from time import monotonic

from startup_timing import StartupLog

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
NVML_VERSION = '13.580.82'
RUNTIME = {'vllm': '0.11.0', 'torch': '2.8.0', 'transformers': '4.57.1',
           'nvidia-ml-py': NVML_VERSION, 'tokenizers': '0.22.2',
           'huggingface-hub': '0.36.2', 'safetensors': '0.8.0', 'numpy': '2.2.6'}
ENGINE_ENV = {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
              'TOKENIZERS_PARALLELISM': 'false', 'VLLM_USE_V1': '1',
              'VLLM_ENABLE_V1_MULTIPROCESSING': '0', 'VLLM_LOGGING_LEVEL': 'ERROR', 'CUDA_MODULE_LOADING': 'LAZY'}


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def file_sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def source_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    """Atomically replace and sync the artifact and its directory on Linux."""
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix='.phase3-tmp-', delete=False,
                                mode='w', encoding='utf-8') as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        if sys.platform == 'linux':
            fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def verify_snapshot(path, expected, *, tokenizer_only=False, log=None):
    log = log or StartupLog('snapshot')
    ancillary = {'.cache', '.gitattributes', 'LICENSE', 'README.md'}
    with log.span('snapshot.list', directory=str(path)):
        extra = {item.name for item in path.iterdir()} - set(expected) - ancillary
    if extra:
        raise ValueError(f'Unexpected snapshot entries: {sorted(extra)}')
    for name, sha in expected.items():
        if tokenizer_only and name.endswith('.safetensors'):
            continue
        with log.span('snapshot.hash_file', file=name) as timing:
            timing['bytes'] = (path / name).stat().st_size
            if file_sha(path / name) != sha:
                raise ValueError(f'Pinned snapshot checksum differs for {name}')


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError('Use a finite positive value')
    return number


def cost(seconds, rate):
    return round(seconds * rate / 3600, 6)


class Board:
    """One CUDA-visible A100, addressed by UUID through the in-process NVML API."""

    def __init__(self, log):
        uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if not uuid.startswith('GPU-') or ',' in uuid:
            raise RuntimeError('Select exactly one physical GPU by UUID in CUDA_VISIBLE_DEVICES')
        with log.span('nvml.import'):
            import pynvml

        self.nvml = pynvml
        with log.span('nvml.initialize'):
            pynvml.nvmlInit()
        with log.span('nvml.query_device'):
            self.handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
            name = pynvml.nvmlDeviceGetName(self.handle)
            total = int(pynvml.nvmlDeviceGetMemoryInfo(self.handle).total)
            if 'A100' not in name or not 75 * 2**30 <= total <= 81 * 2**30:
                raise RuntimeError(f'Expected an A100 80 GB, found {name} ({total} bytes)')
            if pynvml.nvmlDeviceGetMigMode(self.handle)[0] != pynvml.NVML_DEVICE_MIG_DISABLE:
                raise RuntimeError('Select a full A100 with MIG disabled')
            self.identity = dict(gpu=name, uuid=pynvml.nvmlDeviceGetUUID(self.handle),
                                 board_bytes=total, driver=pynvml.nvmlSystemGetDriverVersion())
        if self.identity['uuid'] != uuid:
            raise RuntimeError('Use the full CUDA device UUID')

    def used(self):
        return int(self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used)


def gpu_environment(*, check_cuda=True, log=None):
    log = log or StartupLog('gpu_environment')
    if sys.platform != 'linux' or sys.version_info[:2] != (3, 11):
        raise RuntimeError('GPU runners require Linux and Python 3.11')
    with log.span('packages.read_required_versions'):
        pinned = {name: version(name) for name in RUNTIME}
        actual = {name: release.split('+')[0] for name, release in pinned.items()}
        if actual != RUNTIME:
            raise RuntimeError(f'Runtime pins differ: {actual}')
    os.environ.update(ENGINE_ENV)
    board = Board(log)
    packages = package_inventory(log)
    prefixes = ('VLLM_', 'CUDA_', 'CUBLAS_', 'CUDNN_', 'NCCL_', 'PYTORCH_', 'TRITON_', 'TORCH_',
                'OMP_', 'MKL_', 'HF_', 'TRANSFORMERS_', 'TOKENIZERS_', 'LD_')
    env = {k: v for k, v in os.environ.items() if k.startswith(prefixes)}
    if check_cuda:
        with log.span('torch.import'):
            import torch

        with log.span('cuda.enumerate'):
            if torch.version.cuda != '12.8' or torch.cuda.device_count() != 1:
                raise RuntimeError('Expected CUDA 12.8 PyTorch and exactly one CUDA device')
        with log.span('cuda.initialize_and_query_capability'):
            if torch.cuda.get_device_capability() != (8, 0):
                raise RuntimeError('Expected compute-capability 8.0')
    # Record recognized environment overrides by digest. Hugging Face credentials are unnecessary.
    with log.span('environment.assemble_identity'):
        identity = dict(**board.identity, python=platform.python_version(), system=platform.platform(),
                        machine=platform.node(), packages_sha256=digest(packages), pins=actual,
                        torch_distribution=pinned['torch'], required_cuda='12.8',
                        environment_sha256=digest({k: v for k, v in env.items() if k != 'HF_TOKEN'}))
    return board, identity, packages


def package_inventory(log):
    with log.span('packages.discover_distributions') as timing:
        installed = list(distributions())
        timing['count'] = len(installed)
    with log.span('packages.read_all_metadata'):
        rows = []
        for item in installed:
            metadata = item.metadata
            rows.append((metadata['Name'].lower(), metadata['Version']))
        return sorted(rows)


def require_time(deadline, required, clock=monotonic):
    return deadline - clock() >= required
