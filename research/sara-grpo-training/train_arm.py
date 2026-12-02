#!/usr/bin/env python3
"""Controlled GRPO LoRA trainer for fixed_grpo, dapo_ds_grpo, and sara_n23_grpo."""
import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import random
import shutil
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import qualia
import torch
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path('research/experiments').resolve()))
from verifier import response_number, verify
sys.path.insert(0, str(Path('research/sara-grpo-training').resolve()))
from grpo_core import (
    beta_mixed_prob,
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
MANIFEST = Path('research/sara-grpo-training/manifest.json')
PROMPT = 'Solve the following problem. End with a separate line in the exact format #### followed by the numerical answer.\n\n'
LORA_TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
GPU_OFFER_USD_PER_HR = 2.87


def ensure_local_cache():
    if not Path(LOCAL_CACHE).exists() and Path(CACHE).exists():
        shutil.copytree(CACHE, LOCAL_CACHE)
    return LOCAL_CACHE if Path(LOCAL_CACHE).exists() else CACHE


def seeded_int(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:4], 'big')


def format_prompt(tokenizer, question: str) -> str:
    return tokenizer.apply_chat_template(
        [{'role': 'user', 'content': PROMPT + question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate_batch_responses(model, tokenizer, eos_ids, prompt_strs, max_new_tokens, do_sample, batch_size, seed_base):
    """Batched left-padded generation returning (records, pure_gen_seconds)."""
    model.eval()
    results = []
    gen_s = 0.0
    device = next(model.parameters()).device
    for start in range(0, len(prompt_strs), batch_size):
        chunk = prompt_strs[start:start + batch_size]
        enc = tokenizer(chunk, return_tensors='pt', padding=True).to(device)
        in_len = enc['input_ids'].shape[1]
        s = seeded_int(f'{seed_base}:{start}')
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            if do_sample:
                out = model.generate(
                    **enc, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                    max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                )
            else:
                out = model.generate(
                    **enc, do_sample=False, max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                )
        torch.cuda.synchronize()
        gen_s += time.perf_counter() - t0
        for bi in range(len(chunk)):
            raw = out[bi, in_len:].tolist()
            trimmed = []
            hit_eos = False
            for tid in raw:
                trimmed.append(tid)
                if tid in eos_ids:
                    hit_eos = True
                    break
            if not trimmed:
                trimmed = [tokenizer.eos_token_id]
            text = tokenizer.decode(trimmed, skip_special_tokens=True)
            results.append({
                'token_ids': trimmed,
                'text': text,
                'generated_tokens': len(trimmed),
                'truncated': (not hit_eos) and (len(trimmed) == max_new_tokens),
                'parsed': response_number(text) is not None,
            })
    return results, gen_s


def evaluate_heldout(model, tokenizer, eos_ids, eval_rows, max_new_tokens=2048, batch_size=50, tag='eval'):
    """Evaluate untouched 100-prompt held-out set: greedy + 2 independent samples (avg@2, pass@2)."""
    t0 = time.perf_counter()
    prompt_strs = [format_prompt(tokenizer, r['question']) for r in eval_rows]
    greedy_res, g_sec = generate_batch_responses(
        model, tokenizer, eos_ids, prompt_strs, max_new_tokens, do_sample=False, batch_size=batch_size, seed_base=f'{tag}:greedy'
    )
    greedy_corr = [int(verify(res['text'], row['answer'])) for res, row in zip(greedy_res, eval_rows)]

    # 2 independent sampled passes across the 100 eval prompts
    s0_res, s0_sec = generate_batch_responses(
        model, tokenizer, eos_ids, prompt_strs, max_new_tokens, do_sample=True, batch_size=batch_size, seed_base=f'{tag}:samp0'
    )
    s1_res, s1_sec = generate_batch_responses(
        model, tokenizer, eos_ids, prompt_strs, max_new_tokens, do_sample=True, batch_size=batch_size, seed_base=f'{tag}:samp1'
    )
    s0_corr = [int(verify(res['text'], row['answer'])) for res, row in zip(s0_res, eval_rows)]
    s1_corr = [int(verify(res['text'], row['answer'])) for res, row in zip(s1_res, eval_rows)]

    n = len(eval_rows)
    avg2 = (sum(s0_corr) + sum(s1_corr)) / (2.0 * n)
    pass2 = sum((a or b) for a, b in zip(s0_corr, s1_corr)) / float(n)
    l5_idx = [i for i, r in enumerate(eval_rows) if r['level'] == 'Level 5']
    l5_greedy = sum(greedy_corr[i] for i in l5_idx) / max(1, len(l5_idx))
    l5_avg2 = sum(s0_corr[i] + s1_corr[i] for i in l5_idx) / max(1, 2 * len(l5_idx))
    all_samp = s0_res + s1_res
    return {
        'eval_prompts': n,
        'greedy_acc': sum(greedy_corr) / float(n),
        'avg2_acc': avg2,
        'pass2_acc': pass2,
        'level5_greedy_acc': l5_greedy,
        'level5_avg2_acc': l5_avg2,
        'greedy_parsed_rate': sum(r['parsed'] for r in greedy_res) / float(n),
        'greedy_truncated_rate': sum(r['truncated'] for r in greedy_res) / float(n),
        'samp_parsed_rate': sum(r['parsed'] for r in all_samp) / float(len(all_samp)),
        'samp_truncated_rate': sum(r['truncated'] for r in all_samp) / float(len(all_samp)),
        'samp_mean_tokens': float(statistics.mean(r['generated_tokens'] for r in all_samp)),
        'eval_wall_seconds': time.perf_counter() - t0,
        'eval_gen_seconds': g_sec + s0_sec + s1_sec,
    }


class PromptStream:
    def __init__(self, rows, seed):
        self.base_rows = list(rows)
        self.rng = random.Random(seed)
        self.buf = []
        self.epoch = 0

    def next_batch(self, k):
        out = []
        while len(out) < k:
            if not self.buf:
                self.buf = list(self.base_rows)
                self.rng.shuffle(self.buf)
                self.epoch += 1
            out.append(self.buf.pop())
        return out


def collect_step_fixed(model, tokenizer, eos_ids, stream, step_idx, seed, max_new_tokens, gen_bs=32, prompts_per_step=8):
    t_sched0 = time.perf_counter()
    prompts = stream.next_batch(prompts_per_step)
    p_strs = [format_prompt(tokenizer, p['question']) for p in prompts]
    flat_strs = [s for s in p_strs for _ in range(4)]
    sched_s = time.perf_counter() - t_sched0

    res, gen_s = generate_batch_responses(
        model, tokenizer, eos_ids, flat_strs, max_new_tokens, do_sample=True,
        batch_size=gen_bs, seed_base=f'fixed:s{seed}:st{step_idx}'
    )

    t_v0 = time.perf_counter()
    groups = []
    total_tokens = 0
    total_rollouts = 0
    for pi, p in enumerate(prompts):
        p_ids = tokenizer.encode(p_strs[pi], add_special_tokens=False)
        items = res[pi * 4:(pi + 1) * 4]
        rewards = [float(verify(it['text'], p['answer'])) for it in items]
        total_tokens += sum(it['generated_tokens'] for it in items)
        total_rollouts += 4
        groups.append({
            'prompt': p,
            'prompt_ids': p_ids,
            'responses': items,
            'rewards': rewards,
            'mixed': len(set(rewards)) > 1,
        })
    sched_s += time.perf_counter() - t_v0
    return groups, {
        'step_tokens': total_tokens,
        'step_rollouts': total_rollouts,
        'gen_s': gen_s,
        'sched_verify_s': sched_s,
        'useful_groups': sum(g['mixed'] for g in groups),
        'zero_adv_groups': sum(not g['mixed'] for g in groups),
        'abandoned_prompts': 0,
        'discarded_groups': 0,
        'gen_calls': math.ceil(len(flat_strs) / gen_bs),
    }


def collect_step_dapo_ds(model, tokenizer, eos_ids, stream, step_idx, seed, max_new_tokens, gen_bs=32, target_effective=4, cand_prompts=8, remaining_budget=10**9):
    effective = []
    total_tokens = 0
    total_rollouts = 0
    gen_s = 0.0
    sched_s = 0.0
    discarded = 0
    gen_calls = 0
    rnd = 0
    while len(effective) < target_effective and total_tokens < remaining_budget:
        t0 = time.perf_counter()
        prompts = stream.next_batch(cand_prompts)
        p_strs = [format_prompt(tokenizer, p['question']) for p in prompts]
        flat_strs = [s for s in p_strs for _ in range(4)]
        sched_s += time.perf_counter() - t0

        res, gs = generate_batch_responses(
            model, tokenizer, eos_ids, flat_strs, max_new_tokens, do_sample=True,
            batch_size=gen_bs, seed_base=f'dapo:s{seed}:st{step_idx}:r{rnd}'
        )
        gen_s += gs
        gen_calls += math.ceil(len(flat_strs) / gen_bs)
        rnd += 1

        t1 = time.perf_counter()
        for pi, p in enumerate(prompts):
            items = res[pi * 4:(pi + 1) * 4]
            rewards = [float(verify(it['text'], p['answer'])) for it in items]
            total_tokens += sum(it['generated_tokens'] for it in items)
            total_rollouts += 4
            if len(set(rewards)) > 1:
                p_ids = tokenizer.encode(p_strs[pi], add_special_tokens=False)
                effective.append({
                    'prompt': p,
                    'prompt_ids': p_ids,
                    'responses': items,
                    'rewards': rewards,
                    'mixed': True,
                })
            else:
                discarded += 1
        sched_s += time.perf_counter() - t1

    # Keep all collected effective groups (if a round slightly overshot target_effective, use up to target_effective
    # or all collected mixed groups from this round so we never waste an already-paid mixed group!)
    used = effective[:target_effective] if len(effective) > target_effective else effective
    return used, {
        'step_tokens': total_tokens,
        'step_rollouts': total_rollouts,
        'gen_s': gen_s,
        'sched_verify_s': sched_s,
        'useful_groups': len(used),
        'zero_adv_groups': 0,
        'abandoned_prompts': 0,
        'discarded_groups': discarded,
        'gen_calls': gen_calls,
    }


def collect_step_sara_n23(model, tokenizer, eos_ids, stream, step_idx, seed, max_new_tokens, gen_bs=32, target_effective=4, wave_prompts=16, remaining_budget=10**9):
    """Round-synchronous SARA n=2->3 sequential probing with fixed G=4 commit size."""
    effective = []
    total_tokens = 0
    total_rollouts = 0
    gen_s = 0.0
    sched_s = 0.0
    abandoned = 0
    gen_calls = 0
    wave = 0
    tau_low = 0.35

    while len(effective) < target_effective and total_tokens < remaining_budget:
        # Round 1: probe wave_prompts fresh prompts with n0=2 rollouts each (single batched call)
        t0 = time.perf_counter()
        prompts = stream.next_batch(wave_prompts)
        p_strs = [format_prompt(tokenizer, p['question']) for p in prompts]
        r1_strs = [s for s in p_strs for _ in range(2)]
        sched_s += time.perf_counter() - t0

        r1_res, gs1 = generate_batch_responses(
            model, tokenizer, eos_ids, r1_strs, max_new_tokens, do_sample=True,
            batch_size=gen_bs, seed_base=f'sara:s{seed}:st{step_idx}:w{wave}:r1'
        )
        gen_s += gs1
        gen_calls += math.ceil(len(r1_strs) / gen_bs)

        t1 = time.perf_counter()
        states = []
        r2_tasks = []  # (state_idx, prompt_str)
        for pi, p in enumerate(prompts):
            items = r1_res[pi * 2:(pi + 1) * 2]
            rewards = [float(verify(it['text'], p['answer'])) for it in items]
            total_tokens += sum(it['generated_tokens'] for it in items)
            total_rollouts += 2
            st = {'prompt': p, 'p_str': p_strs[pi], 'responses': list(items), 'rewards': list(rewards)}
            states.append(st)
            if len(set(rewards)) > 1:
                # Already mixed at n=2 -> commit 2 more rollouts to reach G=4
                r2_tasks.append((pi, p_strs[pi]))
                r2_tasks.append((pi, p_strs[pi]))
            else:
                # p_eff(2,0) = p_eff(2,2) = 0.40 >= 0.35 -> continue with 1 probe (n=3)
                p_eff = beta_mixed_prob([int(x) for x in rewards], group_size=4)
                if p_eff >= tau_low:
                    r2_tasks.append((pi, p_strs[pi]))
                else:
                    abandoned += 1
        sched_s += time.perf_counter() - t1

        if total_tokens >= remaining_budget or not r2_tasks:
            wave += 1
            continue

        # Round 2: combined batched call for n=2 commits (2 rollouts) + n=2->3 probes (1 rollout)
        r2_strs = [x[1] for x in r2_tasks]
        r2_res, gs2 = generate_batch_responses(
            model, tokenizer, eos_ids, r2_strs, max_new_tokens, do_sample=True,
            batch_size=gen_bs, seed_base=f'sara:s{seed}:st{step_idx}:w{wave}:r2'
        )
        gen_s += gs2
        gen_calls += math.ceil(len(r2_strs) / gen_bs)

        t2 = time.perf_counter()
        for (si, _), it in zip(r2_tasks, r2_res):
            st = states[si]
            rew = float(verify(it['text'], st['prompt']['answer']))
            st['responses'].append(it)
            st['rewards'].append(rew)
            total_tokens += it['generated_tokens']
            total_rollouts += 1

        r3_tasks = []  # (state_idx, prompt_str)
        for si, st in enumerate(states):
            n_obs = len(st['rewards'])
            if n_obs == 4:
                if len(set(st['rewards'])) > 1:
                    effective.append({
                        'prompt': st['prompt'],
                        'prompt_ids': tokenizer.encode(st['p_str'], add_special_tokens=False),
                        'responses': st['responses'],
                        'rewards': st['rewards'],
                        'mixed': True,
                    })
            elif n_obs == 3:
                if len(set(st['rewards'])) > 1:
                    # Flipped to mixed on probe 3 -> commit 4th rollout to reach G=4
                    r3_tasks.append((si, st['p_str']))
                else:
                    # p_eff(3,0) = p_eff(3,3) = 0.20 < 0.35 -> abandon!
                    abandoned += 1
        sched_s += time.perf_counter() - t2

        # Round 3: commit 4th rollout for prompts that became mixed on probe 3
        if r3_tasks and len(effective) < target_effective and total_tokens < remaining_budget:
            # Only commit as many as needed if we already have plenty? No, commit all newly mixed in this wave
            r3_strs = [x[1] for x in r3_tasks]
            r3_res, gs3 = generate_batch_responses(
                model, tokenizer, eos_ids, r3_strs, max_new_tokens, do_sample=True,
                batch_size=gen_bs, seed_base=f'sara:s{seed}:st{step_idx}:w{wave}:r3'
            )
            gen_s += gs3
            gen_calls += math.ceil(len(r3_strs) / gen_bs)

            t3 = time.perf_counter()
            for (si, _), it in zip(r3_tasks, r3_res):
                st = states[si]
                rew = float(verify(it['text'], st['prompt']['answer']))
                st['responses'].append(it)
                st['rewards'].append(rew)
                total_tokens += it['generated_tokens']
                total_rollouts += 1
                effective.append({
                    'prompt': st['prompt'],
                    'prompt_ids': tokenizer.encode(st['p_str'], add_special_tokens=False),
                    'responses': st['responses'],
                    'rewards': st['rewards'],
                    'mixed': True,
                })
            sched_s += time.perf_counter() - t3
        wave += 1

    used = effective[:target_effective] if len(effective) > target_effective else effective
    return used, {
        'step_tokens': total_tokens,
        'step_rollouts': total_rollouts,
        'gen_s': gen_s,
        'sched_verify_s': sched_s,
        'useful_groups': len(used),
        'zero_adv_groups': 0,
        'abandoned_prompts': abandoned,
        'discarded_groups': 0,
        'gen_calls': gen_calls,
    }


def grpo_update_step(model, optimizer, pad_token_id, groups, clip_eps=0.2, ppo_epochs=2, grad_clip=1.0):
    """Exact token-level clipped GRPO update using micro_batch=1 gradient accumulation."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    device = next(model.parameters()).device

    flat_prompts, flat_resps, flat_advs = [], [], []
    for g in groups:
        advs = compute_group_advantages(g['rewards'])
        for resp, adv in zip(g['responses'], advs):
            flat_prompts.append(g['prompt_ids'])
            flat_resps.append(resp['token_ids'])
            flat_advs.append(adv)

    if not flat_prompts:
        return {'train_s': 0.0, 'mean_entropy': 0.0, 'grad_norm': 0.0, 'clip_frac': 0.0, 'approx_kl': 0.0, 'max_step0_logdiff': 0.0, 'lora_delta_norm': 0.0}

    # Precompute old_logp and entropy in eval mode (exact per-sequence forward, zero padding waste!)
    model.eval()
    cached = []
    total_resp_tokens = 0.0
    total_ent_sum = 0.0
    with torch.no_grad():
        for p_ids, r_ids, adv in zip(flat_prompts, flat_resps, flat_advs):
            inp, am, rm = build_response_batch([p_ids], [r_ids], pad_token_id, device)
            olp, ent = compute_token_logprobs_and_entropy(model, inp, am, rm)
            n_tok = float(rm.sum().item())
            total_resp_tokens += n_tok
            total_ent_sum += float(ent.sum().item())
            cached.append((inp.cpu(), am.cpu(), rm.cpu(), olp.cpu(), adv))

    before_norm = lora_param_vector_norm(model)
    total_resp_tokens = max(1.0, total_resp_tokens)
    grad_norms = []
    clip_fracs = []
    kls = []
    max_step0_logdiff = 0.0

    for ep in range(ppo_epochs):
        model.train()
        optimizer.zero_grad()
        ep_clip_sum = 0.0
        ep_kl_sum = 0.0
        any_backward = False
        for inp_c, am_c, rm_c, olp_c, adv in cached:
            if adv == 0.0:
                continue  # Exact mathematical 0 gradient; its tokens still remain in total_resp_tokens denominator!
            inp, am, rm, olp = inp_c.to(device), am_c.to(device), rm_c.to(device), olp_c.to(device)
            nlp, _ = compute_token_logprobs_and_entropy(model, inp, am, rm)
            adv_t = torch.tensor([adv], dtype=torch.float32, device=device)
            seq_loss, st = grpo_clipped_loss(nlp, olp, rm, adv_t, clip_eps=clip_eps)
            # Scale seq_loss (divided by seq_tokens) by seq_tokens / total_resp_tokens for exact global token-mean!
            scaled_loss = seq_loss * (st['active_tokens'] / total_resp_tokens)
            scaled_loss.backward()
            any_backward = True
            ep_clip_sum += st['clip_frac'] * st['active_tokens']
            ep_kl_sum += st['approx_kl'] * st['active_tokens']
            if ep == 0:
                max_step0_logdiff = max(max_step0_logdiff, st['max_abs_logdiff'])
        if any_backward:
            gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip).item())
            optimizer.step()
        else:
            gn = 0.0
        grad_norms.append(gn)
        clip_fracs.append(ep_clip_sum / total_resp_tokens)
        kls.append(ep_kl_sum / total_resp_tokens)

    after_norm = lora_param_vector_norm(model)
    torch.cuda.synchronize()
    return {
        'train_s': time.perf_counter() - t0,
        'mean_entropy': total_ent_sum / total_resp_tokens,
        'grad_norm': float(statistics.mean(grad_norms)),
        'clip_frac': float(statistics.mean(clip_fracs)),
        'approx_kl': float(statistics.mean(kls)),
        'max_step0_logdiff': float(max_step0_logdiff),
        'lora_delta_norm': abs(after_norm - before_norm),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['fixed_grpo', 'dapo_ds_grpo', 'sara_n23_grpo'], default='fixed_grpo')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--token-budget', type=int, default=360000)
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--gen-batch-size', type=int, default=32)
    parser.add_argument('--eval-batch-size', type=int, default=50)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--baseline-eval-only', action='store_true')
    parser.add_argument('--baseline-json', default='research/sara-grpo-training/baseline_eval.json')
    parser.add_argument('--out-root', default='research/sara-grpo-training/runs')
    args = parser.parse_args()

    cache_dir = ensure_local_cache()
    device = torch.device('cuda')
    manifest = json.loads(MANIFEST.read_text())
    train_rows = manifest['splits']['train']
    eval_rows = manifest['splits']['eval']

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=cache_dir, local_files_only=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, cache_dir=cache_dir, dtype=torch.bfloat16,
        attn_implementation='sdpa', local_files_only=True,
    ).to(device)
    eos_setting = base.generation_config.eos_token_id
    eos_ids = set(eos_setting if isinstance(eos_setting, list) else [eos_setting])

    if args.baseline_eval_only:
        b_eval = evaluate_heldout(base, tokenizer, eos_ids, eval_rows, args.max_new_tokens, args.eval_batch_size, tag='step0_baseline')
        b_path = Path(args.baseline_json)
        b_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = b_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(b_eval, indent=2) + '\n')
        tmp.replace(b_path)
        receipt = asyncio.run(
            qualia.table('rlvr-sara-baseline-2026', title='Shared step-0 held-out baseline on 100 fresh MATH prompts')
            .write([b_eval], row_ids=['qwen3-1.7b-step0'])
        )
        print('BASELINE_EVAL', json.dumps(b_eval, indent=2), flush=True)
        print('BASELINE_RECEIPT', receipt['claim_id'], flush=True)
        return

    t_ids = json.loads(Path('research/sara-grpo-training/table_ids.json').read_text())
    steps_table_id = t_ids['steps_table_id']
    runs_table_id = t_ids['runs_table_id']

    run_dir = Path(args.out_root) / f'{args.arm}_seed{args.seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    b_path = Path(args.baseline_json)

    # Attach LoRA (identical initialization seed across all 3 arms for the same training seed!)
    torch.manual_seed(10000 + args.seed)
    torch.cuda.manual_seed_all(10000 + args.seed)
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGETS, bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(base, lora_cfg)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)

    stream = PromptStream(train_rows, seed=202600 + args.seed)
    steps_log = run_dir / 'steps.jsonl'

    cum_tokens = 0
    cum_rollouts = 0
    cum_gen_s = 0.0
    cum_sched_s = 0.0
    cum_train_s = 0.0
    cum_useful = 0
    cum_zero_adv = 0
    cum_abandoned = 0
    cum_discarded = 0
    cum_gen_calls = 0
    reward_mix_counts = Counter()
    level_counts = Counter()
    mid_evaluated = False
    step_idx = 0
    t_run_start = time.perf_counter()

    # Log step-0 point if shared baseline already exists
    if b_path.exists():
        b0 = json.loads(b_path.read_text())
        step0_row = {
            'arm': args.arm, 'seed': int(args.seed), 'step': 0,
            'cum_tokens': 0, 'cum_rollouts': 0, 'cum_wall_s': 0.0,
            'gen_s': 0.0, 'sched_verify_s': 0.0, 'train_s': 0.0,
            'useful_groups': 0, 'zero_adv_groups': 0, 'abandoned_prompts': 0, 'level5_groups': 0,
            'mean_entropy': None, 'grad_norm': None, 'lora_delta_norm': None,
            'eval_greedy_acc': float(b0['greedy_acc']),
            'eval_avg2_acc': float(b0['avg2_acc']),
            'eval_pass2_acc': float(b0['pass2_acc']),
        }
        asyncio.run(qualia.table(table_id=steps_table_id).write([step0_row], row_ids=[f'{args.arm}-s{args.seed}-step0']))

    pbar = tqdm(total=args.token_budget, desc=f'{args.arm} s{args.seed} tokens', unit='tok')
    while cum_tokens < args.token_budget:
        step_idx += 1
        rem_budget = args.token_budget - cum_tokens
        if args.arm == 'fixed_grpo':
            groups, cstats = collect_step_fixed(model, tokenizer, eos_ids, stream, step_idx, args.seed, args.max_new_tokens, args.gen_batch_size)
        elif args.arm == 'dapo_ds_grpo':
            groups, cstats = collect_step_dapo_ds(model, tokenizer, eos_ids, stream, step_idx, args.seed, args.max_new_tokens, args.gen_batch_size, remaining_budget=rem_budget)
        else:
            groups, cstats = collect_step_sara_n23(model, tokenizer, eos_ids, stream, step_idx, args.seed, args.max_new_tokens, args.gen_batch_size, remaining_budget=rem_budget)

        # Selection-bias diagnostics on groups entering optimizer
        step_l5 = 0
        for g in groups:
            if g['mixed']:
                rc = int(sum(g['rewards']))
                reward_mix_counts[f'{rc}/4'] += 1
                level_counts[g['prompt']['level']] += 1
                if g['prompt']['level'] == 'Level 5':
                    step_l5 += 1

        ustats = grpo_update_step(model, optimizer, tokenizer.pad_token_id, groups, clip_eps=0.2, ppo_epochs=2, grad_clip=1.0)

        cum_tokens += cstats['step_tokens']
        cum_rollouts += cstats['step_rollouts']
        cum_gen_s += cstats['gen_s']
        cum_sched_s += cstats['sched_verify_s']
        cum_train_s += ustats['train_s']
        cum_useful += cstats['useful_groups']
        cum_zero_adv += cstats['zero_adv_groups']
        cum_abandoned += cstats['abandoned_prompts']
        cum_discarded += cstats['discarded_groups']
        cum_gen_calls += cstats['gen_calls']
        pbar.update(cstats['step_tokens'])

        # Midpoint checkpoint & eval around 50% token budget
        ev_g, ev_a2, ev_p2 = None, None, None
        if (not mid_evaluated) and cum_tokens >= args.token_budget * 0.5 and cum_tokens < args.token_budget:
            mid_evaluated = True
            model.save_pretrained(run_dir / 'ckpt_mid')
            m_eval = evaluate_heldout(model, tokenizer, eos_ids, eval_rows, args.max_new_tokens, args.eval_batch_size, tag=f'{args.arm}_s{args.seed}_mid')
            (run_dir / 'eval_mid.json').write_text(json.dumps(m_eval, indent=2) + '\n')
            ev_g, ev_a2, ev_p2 = float(m_eval['greedy_acc']), float(m_eval['avg2_acc']), float(m_eval['pass2_acc'])

        rec = {
            'arm': args.arm, 'seed': int(args.seed), 'step': int(step_idx),
            'cum_tokens': int(cum_tokens), 'cum_rollouts': int(cum_rollouts),
            'cum_wall_s': float(cum_gen_s + cum_sched_s + cum_train_s),
            'gen_s': float(cstats['gen_s']), 'sched_verify_s': float(cstats['sched_verify_s']),
            'train_s': float(ustats['train_s']),
            'useful_groups': int(cstats['useful_groups']),
            'zero_adv_groups': int(cstats['zero_adv_groups']),
            'abandoned_prompts': int(cstats['abandoned_prompts']),
            'level5_groups': int(step_l5),
            'mean_entropy': float(ustats['mean_entropy']),
            'grad_norm': float(ustats['grad_norm']),
            'lora_delta_norm': float(ustats['lora_delta_norm']),
            'eval_greedy_acc': ev_g, 'eval_avg2_acc': ev_a2, 'eval_pass2_acc': ev_p2,
        }
        with steps_log.open('a') as f:
            f.write(json.dumps({**rec, 'clip_frac': ustats['clip_frac'], 'approx_kl': ustats['approx_kl'], 'max_step0_logdiff': ustats['max_step0_logdiff'], 'gen_calls': cstats['gen_calls']}) + '\n')
            f.flush()
            os.fsync(f.fileno())
        asyncio.run(qualia.table(table_id=steps_table_id).write([rec], row_ids=[f'{args.arm}-s{args.seed}-step{step_idx}']))
        print(f'STEP {step_idx} tok={cum_tokens} useful={cum_useful} gen_s={cstats["gen_s"]:.1f} sched_s={cstats["sched_verify_s"]:.2f} train_s={ustats["train_s"]:.1f} ent={ustats["mean_entropy"]:.3f} gn={ustats["grad_norm"]:.4f}', flush=True)

    pbar.close()
    total_train_wall_s = cum_gen_s + cum_sched_s + cum_train_s
    model.save_pretrained(run_dir / 'ckpt_final')
    f_eval = evaluate_heldout(model, tokenizer, eos_ids, eval_rows, args.max_new_tokens, args.eval_batch_size, tag=f'{args.arm}_s{args.seed}_final')
    (run_dir / 'eval_final.json').write_text(json.dumps(f_eval, indent=2) + '\n')

    # Wait briefly if shared step-0 baseline is still being written by Agent 1, else evaluate locally on base
    wait_start = time.perf_counter()
    while not b_path.exists() and (time.perf_counter() - wait_start) < 600:
        time.sleep(5)
    if b_path.exists():
        b_eval = json.loads(b_path.read_text())
    else:
        with model.disable_adapter():
            b_eval = evaluate_heldout(model, tokenizer, eos_ids, eval_rows, args.max_new_tokens, args.eval_batch_size, tag=f'step0_{args.arm}_fallback')
        (run_dir / 'baseline_eval_local.json').write_text(json.dumps(b_eval, indent=2) + '\n')

    # Write final eval point onto steps table
    final_step_row = {
        'arm': args.arm, 'seed': int(args.seed), 'step': int(step_idx + 1),
        'cum_tokens': int(cum_tokens), 'cum_rollouts': int(cum_rollouts),
        'cum_wall_s': float(total_train_wall_s),
        'gen_s': 0.0, 'sched_verify_s': 0.0, 'train_s': 0.0,
        'useful_groups': 0, 'zero_adv_groups': 0, 'abandoned_prompts': 0, 'level5_groups': 0,
        'mean_entropy': None, 'grad_norm': None, 'lora_delta_norm': None,
        'eval_greedy_acc': float(f_eval['greedy_acc']),
        'eval_avg2_acc': float(f_eval['avg2_acc']),
        'eval_pass2_acc': float(f_eval['pass2_acc']),
    }
    asyncio.run(qualia.table(table_id=steps_table_id).write([final_step_row], row_ids=[f'{args.arm}-s{args.seed}-final']))

    gpu_hours = total_train_wall_s / 3600.0
    delta_greedy = float(f_eval['greedy_acc'] - b_eval['greedy_acc'])
    delta_avg2 = float(f_eval['avg2_acc'] - b_eval['avg2_acc'])
    delta_pass2 = float(f_eval['pass2_acc'] - b_eval['pass2_acc'])
    total_mixed_tracked = max(1, sum(level_counts.values()))
    run_summary = {
        'arm': args.arm,
        'seed': int(args.seed),
        'total_tokens': int(cum_tokens),
        'total_rollouts': int(cum_rollouts),
        'optimizer_steps': int(step_idx),
        'useful_groups': int(cum_useful),
        'zero_adv_groups': int(cum_zero_adv),
        'abandoned_prompts': int(cum_abandoned),
        'discarded_groups': int(cum_discarded),
        'gen_calls': int(cum_gen_calls),
        'level5_group_share': float(level_counts['Level 5'] / total_mixed_tracked),
        'mix_1of4_count': int(reward_mix_counts['1/4']),
        'mix_2of4_count': int(reward_mix_counts['2/4']),
        'mix_3of4_count': int(reward_mix_counts['3/4']),
        'gen_wall_s': float(cum_gen_s),
        'sched_verify_wall_s': float(cum_sched_s),
        'train_wall_s': float(cum_train_s),
        'total_train_wall_s': float(total_train_wall_s),
        'total_process_wall_s': float(time.perf_counter() - t_run_start),
        'gpu_hours_est': float(gpu_hours),
        'cost_est_usd': float(gpu_hours * GPU_OFFER_USD_PER_HR),
        'baseline_greedy': float(b_eval['greedy_acc']),
        'final_greedy': float(f_eval['greedy_acc']),
        'delta_greedy': delta_greedy,
        'baseline_avg2': float(b_eval['avg2_acc']),
        'final_avg2': float(f_eval['avg2_acc']),
        'delta_avg2': delta_avg2,
        'baseline_pass2': float(b_eval['pass2_acc']),
        'final_pass2': float(f_eval['pass2_acc']),
        'delta_pass2': delta_pass2,
        'final_level5_avg2': float(f_eval['level5_avg2_acc']),
        'delta_avg2_per_100k_tok': float(delta_avg2 / (cum_tokens / 100000.0)),
        'delta_avg2_per_gpu_hr': float(delta_avg2 / max(1e-6, gpu_hours)),
    }
    receipt = asyncio.run(qualia.table(table_id=runs_table_id).write([run_summary], row_ids=[f'{args.arm}-seed{args.seed}']))
    (run_dir / 'run_summary.json').write_text(json.dumps({**run_summary, 'table_id': receipt['claim_id'], 'level_counts': dict(level_counts), 'reward_mix_counts': dict(reward_mix_counts)}, indent=2) + '\n')
    print('RUN_SUMMARY', json.dumps(run_summary, indent=2), flush=True)
    print('RUN_TABLE_RECEIPT', receipt['claim_id'], flush=True)


if __name__ == '__main__':
    main()
