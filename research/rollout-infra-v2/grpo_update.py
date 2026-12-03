"""Token-mean GRPO updates with sampled behavior probabilities and a pre-step guard."""

import math
from pathlib import Path
import sys
from time import perf_counter

import torch

from collector import GROUP_SIZE
from rollout_policy import score_response
from sampling_contract import BF16_MEAN_LOGPROB_ATOL


sys.path.append(str(Path(__file__).resolve().parents[1] / 'sara-grpo-training'))
from grpo_core import compute_group_advantages


def clipped_objective(log_ratio, advantage, clip_eps):
    ratio = log_ratio.exp()
    return torch.minimum(ratio * advantage, ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage)


def parameter_delta_norm(parameters, before):
    """L2 norm of elementwise trainable-parameter changes across the update."""
    return math.sqrt(sum(
        (p.detach().double() - previous.double()).square().sum().item()
        for p, previous in zip(parameters, before, strict=True)
    ))


def assert_deterministic_forward(model):
    dropout_modules = (torch.nn.Dropout, torch.nn.Dropout1d, torch.nn.Dropout2d,
                       torch.nn.Dropout3d, torch.nn.AlphaDropout, torch.nn.FeatureAlphaDropout)
    if any(isinstance(module, dropout_modules) and module.p for module in model.modules()):
        raise ValueError('GRPO train-forward scoring requires disabled dropout')
    if getattr(model.config, 'attention_dropout', 0.0):
        raise ValueError('GRPO train-forward scoring requires disabled attention dropout')


def update(model, optimizer, groups, *, policy_version, logprob_atol, ppo_epochs=2,
           clip_eps=0.2, grad_clip=1.0):
    if ppo_epochs < 1 or not 0 < clip_eps < 1 or grad_clip <= 0:
        raise ValueError('Invalid PPO epochs, clipping threshold, or gradient norm limit')
    if not math.isfinite(logprob_atol) or logprob_atol <= 0:
        raise ValueError('Log-probability tolerance must be finite and positive')
    started = perf_counter()
    samples = []
    for group in groups:
        if len(group.responses) != GROUP_SIZE or len(group.rewards) != GROUP_SIZE:
            raise ValueError('GRPO requires complete groups of four responses')
        for response, advantage in zip(group.responses, compute_group_advantages(group.rewards), strict=True):
            if response.policy_version != policy_version:
                raise RuntimeError('Stale or untagged behavior-policy rollout')
            if (not response.token_ids or len(response.old_logprobs) != len(response.token_ids)
                    or not all(math.isfinite(value) and value <= 0 for value in response.old_logprobs)):
                raise RuntimeError('Invalid sampled behavior log probabilities')
            samples.append((group.prompt, response, advantage))

    assert_deterministic_forward(model)
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    tokens = sum(len(response.token_ids) for _, response, _ in samples)
    active = sum(len(response.token_ids) for _, response, advantage in samples if advantage)
    steps = 0
    before = None
    entropy_sum = clip_sum = kl_sum = grad_sum = max_log_error = ratio_sum = total_log_error = 0.0
    mean_atol = min(logprob_atol, BF16_MEAN_LOGPROB_ATOL)
    for epoch in range(ppo_epochs if active else 1):
        optimizer.zero_grad(set_to_none=True)
        try:
            for prompt, response, advantage in samples:
                if epoch and not advantage:
                    continue
                with torch.set_grad_enabled(bool(advantage)):
                    current, entropy = score_response(model, prompt.token_ids, response.token_ids, entropy=epoch == 0)
                    old = current.new_tensor(response.old_logprobs)
                    log_ratio = (current - old).double()
                    with torch.no_grad():
                        if epoch == 0:
                            errors = log_ratio.abs()
                            max_error = errors.max().item()
                            summed_error = errors.sum().item()
                            mean_error = summed_error / errors.numel()
                            if not math.isfinite(max_error) or max_error > logprob_atol or mean_error > mean_atol:
                                raise RuntimeError(
                                    f'Generation/train log-probability mismatch for {prompt.id}: '
                                    f'max {max_error:.6g} (limit {logprob_atol:.6g}), '
                                    f'mean {mean_error:.6g} (limit {mean_atol:.6g})'
                                )
                            max_log_error = max(max_log_error, max_error)
                            total_log_error += summed_error
                            ratio_sum += log_ratio.exp().sum().item()
                            entropy_sum += entropy
                        if advantage:
                            clip_sum += ((log_ratio < math.log1p(-clip_eps))
                                         | (log_ratio > math.log1p(clip_eps))).sum().item()
                            kl_sum += (log_ratio.expm1() - log_ratio).sum().item()
                    if advantage:
                        (-clipped_objective(log_ratio, advantage, clip_eps).sum() / tokens).backward()
            if active:
                if before is None:
                    before = [parameter.detach().clone() for parameter in trainable]
                grad_sum += torch.nn.utils.clip_grad_norm_(trainable, grad_clip, error_if_nonfinite=True).item()
                optimizer.step()
                steps += 1
        except Exception:
            optimizer.zero_grad(set_to_none=True)
            raise

    # Homogeneous responses remain in the token weight. Their policy statistics after epoch 0
    # are omitted because they do not enter the optimized surrogate.
    return {
        'optimizer_steps': steps,
        'response_tokens': tokens,
        'active_response_tokens': active,
        'mean_entropy': entropy_sum / tokens if tokens else None,
        'generation_train_max_abs_logprob_error': max_log_error if tokens else None,
        'generation_train_mean_abs_logprob_error': total_log_error / tokens if tokens else None,
        'generation_train_mean_ratio': ratio_sum / tokens if tokens else None,
        'clip_fraction_active': clip_sum / (active * steps) if steps else None,
        'approx_kl_active': kl_sum / (active * steps) if steps else None,
        'mean_grad_norm': grad_sum / steps if steps else 0.0,
        'trainable_parameter_delta_l2': parameter_delta_norm(trainable, before) if before is not None else 0.0,
        'update_seconds': perf_counter() - started,
    }
