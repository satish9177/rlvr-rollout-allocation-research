#!/usr/bin/env python3
"""Shared GRPO advantage, response masking, log-prob, entropy, and LoRA update utilities."""
import math
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F


def compute_group_advantages(rewards: List[float], eps: float = 1e-8) -> List[float]:
    """Standard GRPO group-normalized advantages; exact 0.0 for homogeneous groups."""
    n = len(rewards)
    if n == 0:
        return []
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    if var_r <= 0.0:
        return [0.0 for _ in rewards]
    std_r = math.sqrt(var_r)
    return [(r - mean_r) / (std_r + eps) for r in rewards]


def beta_mixed_prob(rewards: List[int], group_size: int = 4, alpha0: float = 1.0, beta0: float = 1.0) -> float:
    """Closed-form SARA Beta-Binomial posterior-predictive mixed-group probability."""
    if len(set(rewards)) > 1:
        return 1.0
    rem = group_size - len(rewards)
    if rem <= 0:
        return 0.0
    s = sum(rewards)
    n = len(rewards)
    a = alpha0 + s
    b = beta0 + (n - s)
    x = a if s == n else b
    prob_same = math.prod((x + i) / (a + b + i) for i in range(rem))
    return 1.0 - prob_same


def build_response_batch(
    prompt_ids_list: List[List[int]],
    response_ids_list: List[List[int]],
    pad_token_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct right-padded input_ids, attention_mask, and exact response-token mask.

    For next-token prediction logits[:, :-1] predicting input_ids[:, 1:]:
    response_mask[b, t] == 1.0 iff position t+1 in input_ids is a generated response token
    (including EOS, strictly excluding prompt tokens and right-padding tokens).
    """
    seqs = [p + r for p, r in zip(prompt_ids_list, response_ids_list)]
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    response_mask = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=device)
    for i, (p, r) in enumerate(zip(prompt_ids_list, response_ids_list)):
        full = p + r
        L = len(full)
        input_ids[i, :L] = torch.tensor(full, dtype=torch.long, device=device)
        attention_mask[i, :L] = 1
        # Target token at index j (j in [len(p), L-1]) is predicted by logit at index j-1
        start_logit = len(p) - 1
        end_logit = L - 1
        if end_logit > start_logit:
            response_mask[i, start_logit:end_logit] = 1.0
    return input_ids, attention_mask, response_mask


def compute_token_logprobs_and_entropy(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return per-position log_probs (B, T-1) and per-position entropy (B, T-1) in float32."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    log_probs_all = F.log_softmax(logits, dim=-1)
    token_logp = log_probs_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    probs = log_probs_all.exp()
    entropy = -(probs * log_probs_all).sum(dim=-1)
    # Zero out non-response positions for clean accounting
    token_logp = token_logp * response_mask
    entropy = entropy * response_mask
    return token_logp, entropy


def grpo_clipped_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Token-level clipped GRPO surrogate loss (KL=0, strictly masked to response tokens)."""
    log_ratio = (new_logp - old_logp) * response_mask
    ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))
    adv = advantages.unsqueeze(-1)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    per_tok_obj = torch.minimum(unclipped, clipped) * response_mask
    denom = response_mask.sum().clamp(min=1.0)
    loss = -per_tok_obj.sum() / denom
    with torch.no_grad():
        clip_frac = (((ratio - 1.0).abs() > clip_eps).float() * response_mask).sum() / denom
        approx_kl = ((ratio - 1.0 - log_ratio) * response_mask).sum() / denom
        max_abs_logdiff = ((new_logp - old_logp).abs() * response_mask).max()
    return loss, {
        'clip_frac': float(clip_frac.item()),
        'approx_kl': float(approx_kl.item()),
        'max_abs_logdiff': float(max_abs_logdiff.item()),
        'active_tokens': float(denom.item()),
    }


def lora_param_vector_norm(model: torch.nn.Module) -> float:
    sq = 0.0
    for name, p in model.named_parameters():
        if p.requires_grad:
            sq += float(p.detach().float().pow(2).sum().item())
    return math.sqrt(sq)
