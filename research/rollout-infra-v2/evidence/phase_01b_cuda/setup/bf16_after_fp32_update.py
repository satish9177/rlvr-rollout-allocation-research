"""Measure BF16 sampling agreement after one verified FP32 CUDA LoRA update."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from peft import PeftModel


sys.path.insert(0, str(Path.cwd() / 'research' / 'rollout-infra-v2'))
from collector import GROUP_SIZE, Group
from grpo_update import update
from runtime import attach_adapter, load_manifest, load_model, MANIFEST, prepare_prompts, write_json
from verify_sampling import require_generation_agreement, verify_generation_scores


def execute_fp32_update(args, rows, destination, result):
    model, tokenizer, config = load_model(argparse.Namespace(**vars(args), dtype='float32'))
    model = attach_adapter(model, 1234)
    prompts = prepare_prompts(tokenizer, rows)
    responses, checks = verify_generation_scores(model, tokenizer, prompts, 8, config['logprob_atol'],
                                                 seed=1234, policy_version=0)
    result['fp32_pre_update'] = checks
    require_generation_agreement(checks)
    rewards = (1, 0, 1, 0)
    groups = [Group(prompt, tuple(responses[i * GROUP_SIZE:(i + 1) * GROUP_SIZE]), rewards)
              for i, prompt in enumerate(prompts)]
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-5, weight_decay=0.0)
    stats = update(model, optimizer, groups, policy_version=0, logprob_atol=config['logprob_atol'], ppo_epochs=1)
    result['fp32_update'] = {**stats, 'synthetic_rewards': rewards}
    if stats['optimizer_steps'] != 1 or stats['trainable_parameter_delta_l2'] <= 0:
        raise RuntimeError('FP32 synthetic adapter update failed')
    model.save_pretrained(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.set_defaults(device='cuda', cache_dir=None, local_files_only=True, logprob_atol=None)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must name a new file')
    free, total = torch.cuda.mem_get_info()
    fraction = 0.78
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.set_per_process_memory_fraction(fraction)
    started = perf_counter()
    result = {'model': args.model, 'revision': args.revision, 'device_free_start_bytes': free,
              'device_total_bytes': total, 'memory_fraction': fraction, 'stage': 'setup',
              'torch_version': str(torch.__version__), 'all_passed': False}
    try:
        if free < 3584 * 1024 ** 2:
            raise RuntimeError('CUDA free-memory guard: need at least 3584 MiB')
        splits, manifest_sha = load_manifest(MANIFEST)
        result['manifest_sha256'] = manifest_sha
        rows = splits['train'][:2]
        with TemporaryDirectory() as folder:
            result['stage'] = 'fp32_update'
            execute_fp32_update(args, rows, folder, result)
            torch.cuda.empty_cache()
            result['stage'] = 'bf16_post_fp32_update'
            base, tokenizer, config = load_model(argparse.Namespace(**vars(args), dtype='bfloat16'))
            reloaded = PeftModel.from_pretrained(base, folder, is_trainable=True)
            prompts = prepare_prompts(tokenizer, rows)
            _, checks = verify_generation_scores(reloaded, tokenizer, prompts, 8, config['logprob_atol'],
                                                  seed=5678, policy_version=1)
            result['bf16_post_fp32_update'] = checks
            require_generation_agreement(checks)
        result['stage'] = 'complete'
        result['all_passed'] = True
    except Exception as error:
        result.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(), elapsed_seconds=perf_counter() - started)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, result)


if __name__ == '__main__':
    main()
