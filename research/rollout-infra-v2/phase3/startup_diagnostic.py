"""Measure startup or stage verified files without running either Phase 3 experiment."""

from time import monotonic

STARTED = monotonic()
if __name__ == '__main__':
    print('Phase 3 startup diagnostic entered Python', flush=True)

import argparse
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import sys
from tempfile import mkdtemp

from infra_v1 import ENGINE_ENV, V2, digest, package_inventory, read_json, verify_snapshot, write_json
from startup_timing import StartupLog, vllm_init_spans

VERSION = 'phase3-startup-diagnostic-v2'
PROMPT = 'Complete the sentence: The sky is'
PROTOCOL = V2 / 'phase2a' / 'protocol.json'
BUFFER_SIZE = 8 * 1024 * 1024


def sync_directory(path):
    if sys.platform == 'linux':
        fd = os.open(path, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def stage_verified_snapshot(source, destination, expected, log):
    """Stream each source file once, verify its trusted SHA-256, then promote the full copy."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(mkdtemp(prefix='.phase3-model-', dir=destination.parent))
    try:
        for name, expected_sha in expected.items():
            with log.span('stage.copy_hash_and_sync', file=name) as timing:
                sha = hashlib.sha256()
                n_bytes = 0
                with (source / name).open('rb') as original, (temp / name).open('xb') as copied:
                    for chunk in iter(lambda: original.read(BUFFER_SIZE), b''):
                        n_bytes += len(chunk)
                        sha.update(chunk)
                        copied.write(chunk)
                    timing['bytes'] = n_bytes
                    if sha.hexdigest() != expected_sha:
                        raise ValueError(f'Pinned snapshot checksum differs for {name}')
                    copied.flush()
                    os.fsync(copied.fileno())
        with log.span('stage.promote_verified_copy'):
            if destination.exists():
                raise FileExistsError(destination)
            sync_directory(temp)
            temp.rename(destination)
            sync_directory(destination.parent)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def plain_read(path, log):
    with log.span('snapshot.read_file_without_hash', file=path.name) as timing:
        with path.open('rb') as stream:
            timing['bytes'] = sum(len(chunk) for chunk in iter(lambda: stream.read(BUFFER_SIZE), b''))


def prepare_environment(args, log):
    packages = package_inventory(log)
    environment = dict(python=platform.python_version(), system=platform.platform(), platform=sys.platform,
                       package_count=len(packages), packages_sha256=digest(packages), device=args.device)
    with log.span('torch.import'):
        import torch

    environment.update(torch=str(torch.__version__), torch_cuda=torch.version.cuda)
    if args.device == 'cuda':
        with log.span('cuda.enumerate'):
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError('Select exactly one CUDA-visible GPU')
        with log.span('cuda.initialize'):
            torch.cuda.init()
        with log.span('cuda.device_properties'):
            properties = torch.cuda.get_device_properties(0)
            environment.update(gpu=properties.name, capability=list(torch.cuda.get_device_capability()),
                               total_vram_bytes=properties.total_memory, free_vram_bytes=torch.cuda.mem_get_info()[0],
                               torch_architectures=torch.cuda.get_arch_list())
        with log.span('cuda.first_kernel'):
            actual = torch.ones(2, device='cuda').sum().item()
            if actual != 2:
                raise RuntimeError('Unexpected CUDA smoke kernel output')
        torch.cuda.reset_peak_memory_stats()
    with log.span('environment.publish_identity'):
        write_json(args.out / 'environment.json', environment)
    return torch, environment


def hf_generate(args, torch, log):
    with log.span('transformers.import'):
        import transformers
    with log.span('transformers.resolve_model_and_tokenizer'):
        from transformers import AutoModelForCausalLM, AutoTokenizer
    with log.span('tokenizer.load'):
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    with log.span('tokenizer.encode'):
        encoded = tokenizer(PROMPT, return_tensors='pt')
        prompt_ids = encoded['input_ids'][0].tolist()
    with log.span('hf.load_weights'):
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=getattr(torch, args.dtype), local_files_only=True,
            trust_remote_code=False, use_safetensors=True).eval()
    with log.span('hf.move_to_device'):
        model = model.to(args.device)
        encoded = encoded.to(args.device)
    with log.span('hf.first_generation'), torch.inference_mode():
        result = model.generate(**encoded, do_sample=False, max_new_tokens=args.tokens,
                                pad_token_id=tokenizer.eos_token_id)
        ids = result[0, len(prompt_ids):].tolist()
    return dict(prompt_ids=prompt_ids, generated_ids=ids, decoded=tokenizer.decode(ids, skip_special_tokens=True),
                backend_version=transformers.__version__)


def vllm_generate(args, log):
    if version('vllm') != '0.11.0':
        raise RuntimeError('The startup hooks are pinned to vLLM 0.11.0')
    with log.span('vllm.import'):
        from vllm import LLM, SamplingParams
    eager = args.engine_mode == 'eager'
    with vllm_init_spans(log), log.span('vllm.construct_engine', eager=eager):
        llm = LLM(model=str(args.model), dtype=args.dtype, max_model_len=128, max_num_seqs=1,
                  max_num_batched_tokens=128, enable_chunked_prefill=True, enable_prefix_caching=False,
                  gpu_memory_utilization=0.55, enforce_eager=eager, generation_config='vllm',
                  trust_remote_code=False, load_format='safetensors')
    config = llm.llm_engine.vllm_config
    engine = dict(context=config.model_config.max_model_len, max_num_seqs=config.scheduler_config.max_num_seqs,
                  memory_fraction=config.cache_config.gpu_memory_utilization, kv_blocks=config.cache_config.num_gpu_blocks,
                  kv_block_size=config.cache_config.block_size, prefix_cache=config.cache_config.enable_prefix_caching,
                  cudagraph_mode=str(config.compilation_config.cudagraph_mode))
    samples = []
    for index in range(args.warm_requests + 1):
        stage = 'vllm.first_generation' if index == 0 else 'vllm.warm_generation'
        with log.span(stage, request_index=index):
            output, = llm.generate([PROMPT], SamplingParams(temperature=0, max_tokens=args.tokens), use_tqdm=False)
            completion, = output.outputs
            ids = list(completion.token_ids)
            if not output.finished or not 1 <= len(ids) <= args.tokens:
                raise RuntimeError('Incomplete vLLM smoke output')
            samples.append(dict(prompt_ids=list(output.prompt_token_ids), generated_ids=ids, decoded=completion.text,
                                finish_reason=completion.finish_reason))
    return dict(**samples[0], warm_requests=samples[1:], engine=engine, backend_version=version('vllm'))


def smoke(args, spec, log):
    os.environ.update(ENGINE_ENV)
    os.environ['VLLM_LOGGING_LEVEL'] = args.engine_log_level
    verify_snapshot(args.model, spec['files'], log=log)
    torch, environment = prepare_environment(args, log)
    sample = hf_generate(args, torch, log) if args.backend == 'hf' else vllm_generate(args, log)
    ids = sample['generated_ids']
    if not sample['prompt_ids'] or not 1 <= len(ids) <= args.tokens or any(type(i) is not int or i < 0 for i in ids):
        raise RuntimeError('Invalid smoke output')
    memory = dict(pytorch_peak_allocated_bytes=None, pytorch_peak_reserved_bytes=None)
    if args.device == 'cuda':
        memory.update(pytorch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      pytorch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    result = dict(status='complete', protocol=VERSION, backend=args.backend,
                  engine_mode=args.engine_mode if args.backend == 'vllm' else None, device=args.device,
                  dtype=args.dtype, model_id=spec['id'], revision=spec['revision'], snapshot_files=spec['files'],
                  environment_sha256=digest(environment), prompt=PROMPT, generated_count=len(ids), **sample, **memory)
    with log.span('output.publish_result'):
        write_json(args.out / 'result.json', result)
        if read_json(args.out / 'result.json') != result:
            raise OSError('Published result differs on readback')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('verify', 'stage', 'smoke'))
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--checkpoint', choices=('0.6b', '1.7b'), default='0.6b')
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--read-pass', action='store_true')
    parser.add_argument('--passes', type=int, choices=(1, 2), default=1)
    parser.add_argument('--backend', choices=('hf', 'vllm'), default='hf')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--dtype', choices=('float32', 'float16', 'bfloat16'), default='float32')
    parser.add_argument('--tokens', type=int, choices=range(1, 17), default=8)
    parser.add_argument('--engine-mode', choices=('eager', 'compiled'), default='eager')
    parser.add_argument('--engine-log-level', choices=('ERROR', 'INFO'), default='ERROR')
    parser.add_argument('--warm-requests', type=int, choices=range(3), default=0)
    args = parser.parse_args()
    if args.action == 'stage' and args.destination is None:
        parser.error('stage needs --destination')
    if args.action == 'smoke' and args.backend == 'vllm' and (
        sys.platform != 'linux' or args.device != 'cuda' or args.dtype == 'float32'
    ):
        parser.error('vLLM diagnostic requires Linux CUDA and float16 or bfloat16')
    if args.warm_requests and (args.action != 'smoke' or args.backend != 'vllm'):
        parser.error('Warm requests are only supported for a vLLM smoke')
    args.out.mkdir(parents=True, exist_ok=False)
    log = StartupLog('diagnostic', str(args.out / 'startup'), started=STARTED)
    log.event('runner.arguments', 'end', action=args.action)
    with log.span('input.read_checkpoint_spec'):
        spec = read_json(PROTOCOL)['models']['control' if args.checkpoint == '0.6b' else 'primary']
    if args.action == 'smoke':
        smoke(args, spec, log)
    else:
        if args.action == 'stage':
            stage_verified_snapshot(args.model, args.destination, spec['files'], log)
        else:
            for index in range(args.passes):
                with log.span('snapshot.verify_pass', number=index + 1):
                    verify_snapshot(args.model, spec['files'], log=log)
            if args.read_pass:
                for name in spec['files']:
                    plain_read(args.model / name, log)
        with log.span('output.publish_result'):
            write_json(args.out / 'result.json',
                       dict(status='complete', protocol=VERSION, action=args.action, revision=spec['revision'],
                            snapshot_files=spec['files']))
    log.event('runner.complete', 'end')


if __name__ == '__main__':
    main()
