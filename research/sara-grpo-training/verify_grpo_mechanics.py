#!/usr/bin/env python3
"""Pre-training mechanical verification of GRPO sampling/scoring, masking, gradients, and reload."""
import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path

import qualia
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path('research/sara-grpo-training').resolve()))
from grpo_core import (
    build_response_batch,
    compute_group_advantages,
    compute_token_logprobs_and_entropy,
    grpo_clipped_loss,
    lora_param_vector_norm,
)

MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
CACHE = 'research/models/huggingface'
LOCAL_CACHE = '/home/user/hf_cache'
PROMPT = 'Solve the following problem. End with a separate line in the exact format #### followed by the numerical answer.\n\n'
LORA_TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def ensure_local_cache():
    if not Path(LOCAL_CACHE).exists() and Path(CACHE).exists():
        shutil.copytree(CACHE, LOCAL_CACHE)
    return LOCAL_CACHE if Path(LOCAL_CACHE).exists() else CACHE


def main():
    cache_dir = ensure_local_cache()
    device = torch.device('cuda')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=cache_dir, local_files_only=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, cache_dir=cache_dir, dtype=torch.bfloat16,
        attn_implementation='sdpa', local_files_only=True,
    ).to(device)
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGETS, bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(base, lora_cfg)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # 1. Sample 4 short responses on 1 real train prompt with return_dict_in_generate + output_scores
    manifest = json.loads(Path('research/sara-grpo-training/manifest.json').read_text())
    q_text = manifest['splits']['train'][0]['question']
    prompt_str = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': PROMPT + q_text}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    enc = tokenizer([prompt_str] * 4, return_tensors='pt', padding=True).to(device)
    model.eval()
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    with torch.inference_mode():
        gen_out = model.generate(
            **enc, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
            max_new_tokens=32, pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True, output_scores=True,
        )
    in_len = enc['input_ids'].shape[1]
    resp_ids_list = [gen_out.sequences[i, in_len:].tolist() for i in range(4)]

    # Recompute log-probs via training forward path (eval vs train mode with dropout=0.0)
    input_ids, attn_mask, resp_mask = build_response_batch([prompt_ids] * 4, resp_ids_list, tokenizer.pad_token_id, device)
    with torch.no_grad():
        old_logp, old_ent = compute_token_logprobs_and_entropy(model, input_ids, attn_mask, resp_mask)
    model.train()
    new_logp_step0, _ = compute_token_logprobs_and_entropy(model, input_ids, attn_mask, resp_mask)
    max_eval_train_logdiff = float(((new_logp_step0.detach() - old_logp).abs() * resp_mask).max().item())

    # 2. Advantage invariants
    adv_mixed = compute_group_advantages([1.0, 0.0, 1.0, 0.0])
    adv_homo = compute_group_advantages([1.0, 1.0, 1.0, 1.0])
    adv_mixed_sum_abs = abs(sum(adv_mixed))
    adv_homo_max_abs = max(abs(x) for x in adv_homo)

    # 3. Masking invariant: prompt tokens must have 0 mask weight
    prompt_mask_sum = float(resp_mask[:, :len(prompt_ids) - 1].sum().item())
    resp_mask_sum = float(resp_mask.sum().item())

    # 4. Gradient flow & 1-step weight delta
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5)
    before_norm = lora_param_vector_norm(model)
    adv_t = torch.tensor(adv_mixed, dtype=torch.float32, device=device)
    loss, stats = grpo_clipped_loss(new_logp_step0, old_logp.detach(), resp_mask, adv_t, clip_eps=0.2)
    optimizer.zero_grad()
    loss.backward()
    lora_grad_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in model.parameters() if p.requires_grad and p.grad is not None)
    frozen_grad_count = sum(1 for p in model.parameters() if (not p.requires_grad) and p.grad is not None)
    lora_grad_norm = lora_grad_sq ** 0.5
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    optimizer.step()
    after_norm = lora_param_vector_norm(model)
    param_delta = abs(after_norm - before_norm)

    # 5. Save & reload adapter equivalence
    model.eval()
    with torch.no_grad():
        logits_before_save = model(input_ids=input_ids[:1, :len(prompt_ids) + 8], attention_mask=attn_mask[:1, :len(prompt_ids) + 8]).logits.float()
    with tempfile.TemporaryDirectory() as tmpd:
        model.save_pretrained(tmpd)
        base2 = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, cache_dir=cache_dir, dtype=torch.bfloat16,
            attn_implementation='sdpa', local_files_only=True,
        ).to(device)
        reloaded = PeftModel.from_pretrained(base2, tmpd).to(device).eval()
        with torch.no_grad():
            logits_after_reload = reloaded(input_ids=input_ids[:1, :len(prompt_ids) + 8], attention_mask=attn_mask[:1, :len(prompt_ids) + 8]).logits.float()
        reload_max_diff = float((logits_before_save - logits_after_reload).abs().max().item())

    checks = {
        'model': MODEL,
        'max_eval_train_logdiff': max_eval_train_logdiff,
        'adv_mixed_sum_abs': adv_mixed_sum_abs,
        'adv_homo_max_abs': adv_homo_max_abs,
        'prompt_mask_sum': prompt_mask_sum,
        'resp_mask_sum': resp_mask_sum,
        'lora_grad_norm': lora_grad_norm,
        'frozen_grad_count': int(frozen_grad_count),
        'lora_weight_norm_delta': param_delta,
        'adapter_reload_max_logit_diff': reload_max_diff,
        'mean_token_entropy': float((old_ent.sum() / resp_mask.sum().clamp(min=1.0)).item()),
        'all_passed': bool(
            max_eval_train_logdiff < 5e-2
            and adv_mixed_sum_abs < 1e-6
            and adv_homo_max_abs == 0.0
            and prompt_mask_sum == 0.0
            and resp_mask_sum == float(sum(len(r) for r in resp_ids_list))
            and lora_grad_norm > 0.0
            and frozen_grad_count == 0
            and param_delta > 0.0
            and reload_max_diff < 1e-3
        ),
    }
    receipt = asyncio.run(
        qualia.table('rlvr-sara-grpo-checks-2026', title='Pre-training GRPO mechanical verification').write([checks], row_ids=['a100-preflight'])
    )
    out_path = Path('research/sara-grpo-training/preflight-checks.json')
    out_path.write_text(json.dumps({**checks, 'table_id': receipt['claim_id']}, indent=2) + '\n')
    print('CHECKS', json.dumps(checks, indent=2), flush=True)
    print('TABLE_RECEIPT', receipt['claim_id'], flush=True)
    if not checks['all_passed']:
        raise RuntimeError('Pre-training GRPO mechanical checks failed!')


if __name__ == '__main__':
    main()
