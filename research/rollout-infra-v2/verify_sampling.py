#!/usr/bin/env python3
"""Check real generate scores against train-forward scores and exercise a LoRA update."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from peft import PeftModel
import torch

from collector import GROUP_SIZE, Group
from grpo_update import compute_group_advantages, update
from rollout_policy import generate_batch, score_response
from runtime import add_model_args, attach_adapter, load_manifest, load_model, positive_int, prepare_prompts, write_json
from sampling_contract import BF16_MEAN_LOGPROB_ATOL, TRAIN_SAMPLING, chosen_logprobs, compare_chosen_logprobs


def verify_generation_scores(model, tokenizer, prompts, max_new_tokens, logprob_atol, *, seed, policy_version):
    prompt_rows = [prompt.token_ids for prompt in prompts for _ in range(GROUP_SIZE)]
    sampled, generated = generate_batch(model, tokenizer, prompt_rows, max_new_tokens, seed,
                                        policy_version=policy_version, capture_full_scores=True)
    model.train()
    capture_error = forward_error = summed_forward_error = 0.0
    width = max(map(len, prompt_rows))
    with torch.no_grad():
        for row, (prompt, response) in enumerate(zip(prompt_rows, sampled, strict=True)):
            length = len(response.token_ids)
            # These are the scores returned by the real autoregressive generate call.
            scores = torch.stack([step[row] for step in generated.scores[:length]])
            targets = generated.sequences[row, width:width + length]
            observed = chosen_logprobs(scores, targets)
            captured = observed.new_tensor(response.old_logprobs)
            forward, _ = score_response(model, prompt, response.token_ids)
            torch.testing.assert_close(captured, observed, rtol=0, atol=1e-5)
            stats = compare_chosen_logprobs(observed, forward, max_tol=logprob_atol,
                                           mean_tol=min(logprob_atol, BF16_MEAN_LOGPROB_ATOL))
            if not stats['passed']:
                raise RuntimeError(f'Generation/train log-probability mismatch, seed={seed}, row={row}: {stats}')
            capture_error = max(capture_error, (captured - observed).abs().max().item())
            forward_error = max(forward_error, stats['max_abs_diff'])
            summed_forward_error += stats['mean_abs_diff'] * length
    tokens = sum(len(response.token_ids) for response in sampled)
    return sampled, {
        'generation_seed': seed,
        'generation_capture_max_abs_logprob_error': capture_error,
        'generation_train_forward_max_abs_logprob_error': forward_error,
        'generation_train_forward_mean_abs_logprob_error': summed_forward_error / tokens,
        'generation_verified_response_tokens': tokens,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument('--max-new-tokens', type=positive_int, default=16)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('--out must name a new file')
    splits, manifest_sha = load_manifest(args.manifest)
    base, tokenizer, config = load_model(args)
    prompts = prepare_prompts(tokenizer, splits['train'][:2])
    model = attach_adapter(base, 1234)

    responses, checks = verify_generation_scores(model, tokenizer, prompts, args.max_new_tokens,
                                                 config['logprob_atol'], seed=1234, policy_version=0)
    # Deliberately mixed rewards exercise gradients even when a short smoke decode solves nothing.
    synthetic_rewards = (1, 0, 1, 0)
    groups = [Group(prompt, tuple(responses[i * GROUP_SIZE:(i + 1) * GROUP_SIZE]), synthetic_rewards)
              for i, prompt in enumerate(prompts)]
    advantages = compute_group_advantages(synthetic_rewards)
    torch.testing.assert_close(torch.tensor(advantages), torch.tensor([1., -1., 1., -1.]))
    if compute_group_advantages([1] * GROUP_SIZE) != [0.0] * GROUP_SIZE:
        raise RuntimeError('Homogeneous advantages must be zero')
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-5, weight_decay=0.0)
    stats = update(model, optimizer, groups, policy_version=0, logprob_atol=config['logprob_atol'], ppo_epochs=1)
    frozen_grads = sum(p.grad is not None for p in model.parameters() if not p.requires_grad)
    if (stats['optimizer_steps'] != 1 or stats['mean_grad_norm'] <= 0
            or stats['trainable_parameter_delta_l2'] <= 0 or frozen_grads):
        raise RuntimeError('LoRA gradient or parameter-change verification failed')
    _, post_update = verify_generation_scores(model, tokenizer, prompts, args.max_new_tokens,
                                              config['logprob_atol'], seed=5678, policy_version=1)

    input_ids = torch.tensor([prompts[0].token_ids + responses[0].token_ids], device=next(model.parameters()).device)
    with TemporaryDirectory() as folder, torch.no_grad():
        model.eval()
        before = model(input_ids=input_ids, use_cache=False).logits.float()
        model.save_pretrained(folder)
        base = model.unload()
        # PEFT 0.17.1 removes the adapter layers but leaves their config on the unwrapped base.
        if hasattr(base, 'peft_config'):
            del base.peft_config
        reloaded = PeftModel.from_pretrained(base, folder).eval()
        after = reloaded(input_ids=input_ids, use_cache=False).logits.float()
        torch.testing.assert_close(after, before, rtol=0, atol=1e-5)

    result = {**config, 'manifest_sha256': manifest_sha, 'rollout_sampling': TRAIN_SAMPLING,
              **checks, **stats, 'post_update_sampling': post_update,
              'synthetic_rewards': list(synthetic_rewards), 'frozen_parameters_with_grad': frozen_grads,
              'adapter_reload_max_abs_logit_error': (after - before).abs().max().item(), 'all_passed': True}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
