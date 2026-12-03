#!/usr/bin/env python3
"""Check real generate scores against train-forward scores and exercise a LoRA update."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from peft import PeftModel
import torch

from collector import GROUP_SIZE, Group
from grpo_update import compute_group_advantages, update
from rollout_policy import generate_batch, score_response
from runtime import add_model_args, attach_adapter, load_manifest, load_model, positive_int, prepare_prompts, write_json
from sampling_contract import BF16_MEAN_LOGPROB_ATOL, TRAIN_SAMPLING, chosen_logprobs, compare_chosen_logprobs


def verify_generation_scores(model, tokenizer, prompts, max_new_tokens, logprob_atol, *, seed, policy_version,
                             generation_batch_size=None, use_cache=True):
    prompt_rows = [prompt.token_ids for prompt in prompts for _ in range(GROUP_SIZE)]
    batch_size = generation_batch_size or len(prompt_rows)
    sampled = []
    rows = []
    for start in range(0, len(prompt_rows), batch_size):
        prompt_batch = prompt_rows[start:start + batch_size]
        batch, generated = generate_batch(model, tokenizer, prompt_batch, max_new_tokens, seed + start,
                                          policy_version=policy_version, capture_full_scores=True,
                                          use_cache=use_cache)
        sampled.extend(batch)
        model.train()
        width = max(map(len, prompt_batch))
        with torch.no_grad():
            for row, (prompt, response) in enumerate(zip(prompt_batch, batch, strict=True)):
                length = len(response.token_ids)
                scores = torch.stack([step[row] for step in generated.scores[:length]])
                targets = generated.sequences[row, width:width + length]
                observed = chosen_logprobs(scores, targets)
                captured = observed.new_tensor(response.old_logprobs)
                forward, _ = score_response(model, prompt, response.token_ids)
                capture_stats = compare_chosen_logprobs(captured, observed, max_tol=1e-5, mean_tol=1e-5)
                stats = compare_chosen_logprobs(observed, forward, max_tol=logprob_atol,
                                               mean_tol=min(logprob_atol, BF16_MEAN_LOGPROB_ATOL))
                logprob_columns = torch.stack((observed, captured, forward)).tolist()
                logprob_columns = [[value if math.isfinite(value) else None for value in column]
                                   for column in logprob_columns]
                index = start + row
                rows.append({
                    'prompt_id': prompts[index // GROUP_SIZE].id, 'rollout': index % GROUP_SIZE,
                    'prompt_tokens': len(prompt), 'response_tokens': length,
                    'token_ids': response.token_ids, 'generate_logprobs': logprob_columns[0],
                    'captured_logprobs': logprob_columns[1], 'forward_logprobs': logprob_columns[2],
                    'capture_max_abs_error': capture_stats['max_abs_diff'] if capture_stats['finite'] else None,
                    'forward_max_abs_error': stats['max_abs_diff'] if stats['finite'] else None,
                    'forward_mean_abs_error': stats['mean_abs_diff'] if stats['finite'] else None,
                    'mean_importance_ratio': (forward.double() - observed.double()).exp().mean().item()
                    if stats['finite'] else None,
                    'capture_passed': capture_stats['passed'], 'forward_passed': stats['passed'],
                })
                if rows[-1]['mean_importance_ratio'] is not None and not math.isfinite(rows[-1]['mean_importance_ratio']):
                    rows[-1]['mean_importance_ratio'] = None
    tokens = sum(row['response_tokens'] for row in rows)
    capture_valid = all(row['capture_max_abs_error'] is not None for row in rows)
    forward_valid = all(row['forward_max_abs_error'] is not None for row in rows)
    ratios_valid = all(row['mean_importance_ratio'] is not None for row in rows)
    return sampled, {
        'generation_seed': seed,
        'generation_capture_max_abs_logprob_error': max(row['capture_max_abs_error'] for row in rows)
        if capture_valid else None,
        'generation_train_forward_max_abs_logprob_error': max(row['forward_max_abs_error'] for row in rows)
        if forward_valid else None,
        'generation_train_forward_mean_abs_logprob_error': sum(
            row['forward_mean_abs_error'] * row['response_tokens'] for row in rows
        ) / tokens if forward_valid else None,
        'generation_train_forward_mean_importance_ratio': sum(
            row['mean_importance_ratio'] * (row['response_tokens'] / tokens) for row in rows
        ) if ratios_valid else None,
        'generation_verified_response_tokens': tokens,
        'generation_gate_passed': all(row['capture_passed'] and row['forward_passed'] for row in rows),
        'generation_rows': rows,
    }


def require_generation_agreement(checks):
    if not checks['generation_gate_passed']:
        raise RuntimeError(
            f"Generation/train log-probability mismatch, seed={checks['generation_seed']}: "
            f"max={checks['generation_train_forward_max_abs_logprob_error']}, "
            f"mean={checks['generation_train_forward_mean_abs_logprob_error']}, "
            f"capture_max={checks['generation_capture_max_abs_logprob_error']}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser, allow_float16=True)
    parser.add_argument('--max-new-tokens', type=positive_int, default=16)
    parser.add_argument('--generation-batch-size', type=positive_int)
    parser.add_argument('--no-gen-cache', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('--out must name a new file')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {'rollout_sampling': TRAIN_SAMPLING, 'max_new_tokens': args.max_new_tokens,
              'generation_batch_size': args.generation_batch_size, 'generation_cache': not args.no_gen_cache,
              'all_passed': False, 'stage': 'setup'}
    rollout_options = {'generation_batch_size': args.generation_batch_size, 'use_cache': not args.no_gen_cache}
    try:
        splits, manifest_sha = load_manifest(args.manifest)
        base, tokenizer, config = load_model(args)
        result.update(config, manifest_sha256=manifest_sha)
        prompts = prepare_prompts(tokenizer, splits['train'][:2])
        model = attach_adapter(base, 1234)
        result['frozen_parameter_dtypes'] = sorted({str(p.dtype) for p in model.parameters() if not p.requires_grad})
        result['trainable_parameter_dtypes'] = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})

        result['stage'] = 'pre_update_sampling'
        responses, checks = verify_generation_scores(model, tokenizer, prompts, args.max_new_tokens,
                                                     config['logprob_atol'], seed=1234, policy_version=0,
                                                     **rollout_options)
        result.update(checks)
        require_generation_agreement(checks)

        result['stage'] = 'synthetic_lora_update'
        # Deliberately mixed rewards exercise gradients even when a short smoke decode solves nothing.
        synthetic_rewards = (1, 0, 1, 0)
        result['synthetic_rewards'] = synthetic_rewards
        groups = [Group(prompt, tuple(responses[i * GROUP_SIZE:(i + 1) * GROUP_SIZE]), synthetic_rewards)
                  for i, prompt in enumerate(prompts)]
        advantages = compute_group_advantages(synthetic_rewards)
        torch.testing.assert_close(torch.tensor(advantages), torch.tensor([1., -1., 1., -1.]))
        if compute_group_advantages([1] * GROUP_SIZE) != [0.0] * GROUP_SIZE:
            raise RuntimeError('Homogeneous advantages must be zero')
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-5, weight_decay=0.0)
        stats = update(model, optimizer, groups, policy_version=0, logprob_atol=config['logprob_atol'], ppo_epochs=1)
        frozen_grads = sum(p.grad is not None for p in model.parameters() if not p.requires_grad)
        result.update(stats, frozen_parameters_with_grad=frozen_grads)
        if (stats['optimizer_steps'] != 1 or stats['mean_grad_norm'] <= 0
                or stats['trainable_parameter_delta_l2'] <= 0 or frozen_grads):
            raise RuntimeError('LoRA gradient or parameter-change verification failed')

        result['stage'] = 'post_update_sampling'
        _, post_update = verify_generation_scores(model, tokenizer, prompts, args.max_new_tokens,
                                                  config['logprob_atol'], seed=5678, policy_version=1,
                                                  **rollout_options)
        result['post_update_sampling'] = post_update
        require_generation_agreement(post_update)

        result['stage'] = 'adapter_reload'
        input_ids = torch.tensor([prompts[0].token_ids + responses[0].token_ids], device=next(model.parameters()).device)
        with TemporaryDirectory() as folder, torch.no_grad():
            model.eval()
            before = model(input_ids=input_ids, use_cache=False).logits.float()
            model.save_pretrained(folder)
            base = model.unload()
            # PEFT 0.17.1 leaves the adapter config on the unwrapped base.
            if hasattr(base, 'peft_config'):
                del base.peft_config
            reloaded = PeftModel.from_pretrained(base, folder).eval()
            after = reloaded(input_ids=input_ids, use_cache=False).logits.float()
            reload_error = (after - before).abs().max().item()
            result['adapter_reload_max_abs_logit_error'] = reload_error if math.isfinite(reload_error) else None
            torch.testing.assert_close(after, before, rtol=0, atol=1e-5)
        result.update(all_passed=True, stage='complete')
    except Exception as error:
        result.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_json(args.out, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
