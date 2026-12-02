#!/usr/bin/env python3
"""Stage B & C: Independent calibration screen, fresh replay bank, and extended replay."""
import argparse
import asyncio
import hashlib
import json
import os
import platform
import statistics
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import qualia
import torch
import transformers
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path('research/validation').resolve()))
from collect_serial import CACHE, MODEL, PROMPT, REVISION, atomic_json, monitor_gpu, sha256
sys.path.insert(0, str(Path('research/experiments').resolve()))
from verifier import response_number, verify
sys.path.insert(0, str(Path('research/hard-math-followup').resolve()))
from replay_extended import ALL_METHODS, run_suite

LOCAL_CACHE = '/home/user/hf_cache'
ACTIVE_CACHE = LOCAL_CACHE if Path(LOCAL_CACHE).exists() else CACHE
os.environ.setdefault('OMP_NUM_THREADS', '4')
MANIFEST = Path('research/hard-math/manifest.json')


def seeded_int(pid, sidx, salt):
    return int.from_bytes(hashlib.sha256(f'{pid}:{sidx}:{salt}'.encode()).digest()[:4], 'big')


def generate_batched(prompts, samples_per_prompt, max_new_tokens, salt, out_jsonl, batch_size=16):
    """Left-padded batched generation with clean EOS trimming and incremental fsync."""
    completed = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if line:
                rec = json.loads(line)
                completed[(rec['prompt_id'], rec['sample_index'])] = rec

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=ACTIVE_CACHE, local_files_only=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, cache_dir=CACHE, dtype=torch.bfloat16, local_files_only=True
    ).to('cuda').eval()
    eos_setting = model.generation_config.eos_token_id
    eos_ids = set(eos_setting if isinstance(eos_setting, list) else [eos_setting])

    tasks = []
    for sidx in range(samples_per_prompt):
        for row in prompts:
            if (row['id'], sidx) not in completed:
                tasks.append((row, sidx))

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with out_jsonl.open('a') as out:
        for start in tqdm(range(0, len(tasks), batch_size), desc=f'Batched {salt}'):
            chunk = tasks[start:start + batch_size]
            texts = [
                tokenizer.apply_chat_template(
                    [{'role': 'user', 'content': PROMPT + row['question']}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for row, _ in chunk
            ]
            encoded = tokenizer(texts, return_tensors='pt', padding=True).to('cuda')
            input_len = encoded['input_ids'].shape[1]
            batch_seed = seeded_int(chunk[0][0]['id'], chunk[0][1], salt)
            torch.manual_seed(batch_seed)
            torch.cuda.manual_seed_all(batch_seed)
            torch.cuda.synchronize()
            with torch.inference_mode():
                outputs = model.generate(
                    **encoded,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.8,
                    top_k=20,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                )
            torch.cuda.synchronize()
            for bi, (row, sidx) in enumerate(chunk):
                raw_ids = outputs[bi, input_len:].tolist()
                # Trim right after first EOS token so padding never inflates token count
                trimmed = []
                hit_eos = False
                for tid in raw_ids:
                    trimmed.append(tid)
                    if tid in eos_ids:
                        hit_eos = True
                        break
                if not trimmed:
                    raise ValueError('empty generation')
                text = tokenizer.decode(trimmed, skip_special_tokens=True)
                rec = {
                    'prompt_id': row['id'],
                    'sample_index': sidx,
                    'seed': batch_seed,
                    'batch_index': bi,
                    'batch_size': len(chunk),
                    'text': text,
                    'token_ids': trimmed,
                    'generated_tokens': len(trimmed),
                    'truncated': (not hit_eos) and (len(trimmed) == max_new_tokens),
                    'parsed': response_number(text) is not None,
                    'correct': bool(verify(text, row['answer'])),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + '\n')
                completed[(row['id'], sidx)] = rec
            out.flush()
            os.fsync(out.fileno())
    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / 2**30
    ordered = []
    for row in prompts:
        for sidx in range(samples_per_prompt):
            ordered.append(completed[(row['id'], sidx)])
    return ordered, elapsed, peak_vram


def select_calibrated_prompts(candidates, cal_records, target_count=40):
    by_pid = defaultdict(list)
    for r in cal_records:
        by_pid[r['prompt_id']].append(r)

    mixed_cal = []
    non_trunc_zero = []
    non_trunc_all = []
    rest = []
    for row in candidates:
        rs = by_pid[row['id']]
        corr = sum(int(x['correct']) for x in rs)
        trunc = sum(int(x['truncated']) for x in rs)
        if corr == 1:
            mixed_cal.append(row)
        elif corr == 0 and trunc == 0:
            non_trunc_zero.append(row)
        elif trunc == 0:
            non_trunc_all.append(row)
        else:
            rest.append(row)

    selected = (mixed_cal + non_trunc_zero + non_trunc_all + rest)[:target_count]
    summary = {
        'candidate_count': len(candidates),
        'cal_mixed_count': len(mixed_cal),
        'cal_non_trunc_zero_count': len(non_trunc_zero),
        'cal_non_trunc_all_correct_count': len(non_trunc_all),
        'cal_truncated_remaining_count': len(rest),
        'selected_count': len(selected),
        'selected_from_mixed': min(len(mixed_cal), target_count),
    }
    return selected, summary


def summarize_replay(rows, pool_name, budget_view, seeds):
    by_method = defaultdict(list)
    for r in rows:
        by_method[r['method']].append(r)
    summary = []
    for method in ALL_METHODS:
        grp = by_method[method]
        summary.append({
            'pool': pool_name,
            'budget_view': budget_view,
            'method': method,
            'seed_count': len(grp),
            'mean_groups_per_1000_tokens': float(statistics.mean(x['groups_per_1000_tokens'] for x in grp)),
            'mean_informative_groups': float(statistics.mean(x['informative_groups'] for x in grp)),
            'mean_generated_tokens': float(statistics.mean(x['generated_tokens'] for x in grp)),
            'mean_complete_groups': float(statistics.mean(x['complete_groups'] for x in grp)),
            'mean_zero_advantage_groups': float(statistics.mean(x['zero_advantage_groups'] for x in grp)),
            'mean_incomplete_groups': float(statistics.mean(x['incomplete_groups'] for x in grp)),
            'mean_prompts_covered': float(statistics.mean(x['prompts_covered'] for x in grp)),
            'mean_hard_le1_complete': float(statistics.mean(x['hard_le1_complete'] for x in grp)),
            'mean_hard_le2_complete': float(statistics.mean(x['hard_le2_complete'] for x in grp)),
            'mean_truncated_rollouts': float(statistics.mean(x['truncated_rollouts'] for x in grp)),
            'mean_overshoot_tokens': float(statistics.mean(x['token_overshoot'] for x in grp)),
            'exhausted_seed_count': sum(x['exhausted_before_budget'] for x in grp),
        })

    lookup = {(r['method'], r['seed']): r for r in rows}
    cost_eff = [lookup['cost_commit_frozen', s]['groups_per_1000_tokens'] for s in seeds]
    post_eff = [lookup['posterior_commit', s]['groups_per_1000_tokens'] for s in seeds]
    sara_eff = [lookup['sara_tau45', s]['groups_per_1000_tokens'] for s in seeds]
    pc_eff = [lookup['pilot_commit_faithful', s]['groups_per_1000_tokens'] for s in seeds]
    cost_mean = statistics.mean(cost_eff)
    post_mean = statistics.mean(post_eff)
    sara_mean = statistics.mean(sara_eff)
    pc_mean = statistics.mean(pc_eff)
    rel_vs_post = (cost_mean - post_mean) / post_mean if post_mean > 0 else 0.0
    rel_vs_strongest = (cost_mean - max(sara_mean, pc_mean)) / max(sara_mean, pc_mean) if max(sara_mean, pc_mean) > 0 else 0.0
    cost_hard2 = statistics.mean(lookup['cost_commit_frozen', s]['hard_le2_complete'] for s in seeds)
    post_hard2 = statistics.mean(lookup['posterior_commit', s]['hard_le2_complete'] for s in seeds)
    hard2_ratio = cost_hard2 / post_hard2 if post_hard2 > 0 else 1.0

    paired = {
        'pool': pool_name,
        'budget_view': budget_view,
        'cost_mean_eff': float(cost_mean),
        'posterior_mean_eff': float(post_mean),
        'sara_tau45_mean_eff': float(sara_mean),
        'pilot_faithful_mean_eff': float(pc_mean),
        'rel_gain_vs_posterior': float(rel_vs_post),
        'rel_gain_vs_strongest_baseline': float(rel_vs_strongest),
        'cost_beats_posterior_seeds': sum(c > p for c, p in zip(cost_eff, post_eff)),
        'cost_beats_sara_seeds': sum(c > s for c, s in zip(cost_eff, sara_eff)),
        'cost_hard_le2_mean': float(cost_hard2),
        'posterior_hard_le2_mean': float(post_hard2),
        'hard_le2_coverage_ratio': float(hard2_ratio),
    }
    return summary, paired


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-new-tokens', type=int, required=True)
    parser.add_argument('--candidate-count', type=int, default=80)
    parser.add_argument('--calibrated-target', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output', default='research/hard-math-followup/calibrated-study')
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    candidates = manifest['splits']['validation'][:args.candidate_count]
    refs = {r['id']: r['answer'] for r in candidates}
    assert len(candidates) == args.candidate_count

    stop = threading.Event()
    mon = threading.Thread(target=monitor_gpu, args=(stop, out_dir / 'gpu_utilization.jsonl'), daemon=True)
    mon.start()
    t_all = time.perf_counter()
    try:
        # Phase 1: Independent 2-sample calibration screen
        cal_records, cal_sec, cal_vram = generate_batched(
            candidates, 2, args.max_new_tokens, 'cal2026', out_dir / 'calibration_bank.jsonl', args.batch_size
        )
        cal_tokens = [r['generated_tokens'] for r in cal_records]
        cal_mean_len = statistics.mean(cal_tokens)
        cal_stats = {
            'phase': 'calibration',
            'max_new_tokens': args.max_new_tokens,
            'prompt_count': len(candidates),
            'sample_count': len(cal_records),
            'parsed_rate': sum(r['parsed'] for r in cal_records) / len(cal_records),
            'truncated_rate': sum(r['truncated'] for r in cal_records) / len(cal_records),
            'correct_rate': sum(r['correct'] for r in cal_records) / len(cal_records),
            'mean_tokens': float(cal_mean_len),
            'total_tokens': sum(cal_tokens),
            'elapsed_seconds': cal_sec,
            'peak_vram_gib': cal_vram,
        }
        calibrated_prompts, cal_sel = select_calibrated_prompts(candidates, cal_records, args.calibrated_target)
        unfiltered_prompts = candidates[:args.calibrated_target]
        union_ids = []
        seen = set()
        for r in calibrated_prompts + unfiltered_prompts:
            if r['id'] not in seen:
                seen.add(r['id'])
                union_ids.append(r)

        # Phase 2: Fresh independent 4-sample replay bank on the union
        eval_records, eval_sec, eval_vram = generate_batched(
            union_ids, 4, args.max_new_tokens, 'eval2026', out_dir / 'fresh_eval_bank.jsonl', args.batch_size
        )
    finally:
        stop.set()
        mon.join()

    total_wall = time.perf_counter() - t_all
    bank_by_pid = defaultdict(dict)
    for r in eval_records:
        bank_by_pid[r['prompt_id']][r['sample_index']] = r

    def bank_quality(prompt_list, label):
        recs = [bank_by_pid[p['id']][s] for p in prompt_list for s in range(4)]
        by_p = [sum(int(bank_by_pid[p['id']][s]['correct']) for s in range(4)) for p in prompt_list]
        toks = [r['generated_tokens'] for r in recs]
        return {
            'pool': label,
            'max_new_tokens': args.max_new_tokens,
            'prompt_count': len(prompt_list),
            'sample_count': len(recs),
            'parsed_count': sum(r['parsed'] for r in recs),
            'parsed_rate': sum(r['parsed'] for r in recs) / len(recs),
            'truncated_count': sum(r['truncated'] for r in recs),
            'truncated_rate': sum(r['truncated'] for r in recs) / len(recs),
            'correct_count': sum(r['correct'] for r in recs),
            'correct_rate': sum(r['correct'] for r in recs) / len(recs),
            'zero_correct_groups': sum(c == 0 for c in by_p),
            'mixed_groups': sum(0 < c < 4 for c in by_p),
            'all_correct_groups': sum(c == 4 for c in by_p),
            'mixed_prompt_rate': sum(0 < c < 4 for c in by_p) / len(prompt_list),
            'mean_tokens': float(statistics.mean(toks)),
            'median_tokens': float(statistics.median(toks)),
            'total_tokens': sum(toks),
        }

    q_cal = bank_quality(calibrated_prompts, 'calibrated_40')
    q_unf = bank_quality(unfiltered_prompts, 'unfiltered_40')

    # Stage C: Run extended replay across both pools under matched token & rollout budgets
    seeds = list(range(10))
    pilot_p = len(calibrated_prompts) // 2  # 20
    rollout_b = 3 * pilot_p  # 60
    token_b_primary = int(round(rollout_b * cal_mean_len))
    token_b_tight = int(round(0.75 * token_b_primary))

    all_summaries = []
    all_paired = []
    for label, plist in [('calibrated_40', calibrated_prompts), ('unfiltered_40', unfiltered_prompts)]:
        sub_bank = {p['id']: bank_by_pid[p['id']] for p in plist}
        sub_refs = {p['id']: refs[p['id']] for p in plist}
        for view_name, rb, tb in [
            ('token_primary', None, token_b_primary),
            ('token_tight', None, token_b_tight),
            ('rollout_matched', rollout_b, None),
        ]:
            rows = run_suite(sub_bank, sub_refs, seeds, 4, pilot_p, args.max_new_tokens, rollout_budget=rb, token_budget=tb)
            (out_dir / f'replay_{label}_{view_name}.json').write_text(json.dumps(rows, indent=2) + '\n')
            summ, paired = summarize_replay(rows, label, view_name, seeds)
            all_summaries.extend(summ)
            all_paired.append(paired)

    # Evaluate predeclared Stage D training gate on calibrated_40
    p_tok = next(x for x in all_paired if x['pool'] == 'calibrated_40' and x['budget_view'] == 'token_primary')
    p_rol = next(x for x in all_paired if x['pool'] == 'calibrated_40' and x['budget_view'] == 'rollout_matched')
    gate = {
        'bank_quality_ok': (q_cal['truncated_rate'] < 0.25) and (q_cal['parsed_rate'] >= 0.75) and (q_cal['mixed_prompt_rate'] >= 0.25),
        'token_rel_gain_ge_10pct': p_tok['rel_gain_vs_posterior'] >= 0.10,
        'token_seed_consistency_ge_8of10': p_tok['cost_beats_posterior_seeds'] >= 8,
        'rollout_direction_agrees': p_rol['rel_gain_vs_posterior'] > 0.0,
        'non_inferior_to_strongest_baseline': p_tok['rel_gain_vs_strongest_baseline'] >= 0.0,
        'hard_coverage_ge_85pct': p_tok['hard_le2_coverage_ratio'] >= 0.85,
    }
    gate['all_passed'] = all(gate.values())

    # Publish runtime tables cleanly
    r_qual = asyncio.run(
        qualia.table('rlvr-followup-bank-quality-2026', title='Calibrated & unfiltered hard-math bank quality')
        .write([q_cal, q_unf], row_ids=['calibrated_40', 'unfiltered_40'])
    )
    r_summ = asyncio.run(
        qualia.table('rlvr-followup-replay-summary-2026', title='Extended-baseline replay summary on hard math')
        .write(all_summaries, row_ids=[f'{x["pool"]}:{x["budget_view"]}:{x["method"]}' for x in all_summaries])
    )
    r_pair = asyncio.run(
        qualia.table('rlvr-followup-paired-gate-2026', title='Paired cost-aware vs baseline gate diagnostics')
        .write(all_paired, row_ids=[f'{x["pool"]}:{x["budget_view"]}' for x in all_paired])
    )

    meta = {
        'model': MODEL,
        'revision': REVISION,
        'max_new_tokens': args.max_new_tokens,
        'batch_size': args.batch_size,
        'cal_stats': cal_stats,
        'cal_selection': cal_sel,
        'union_prompt_count': len(union_ids),
        'calibrated_prompt_ids': [p['id'] for p in calibrated_prompts],
        'unfiltered_prompt_ids': [p['id'] for p in unfiltered_prompts],
        'bank_quality': {'calibrated_40': q_cal, 'unfiltered_40': q_unf},
        'budgets': {
            'pilot_prompts': pilot_p,
            'rollout_budget': rollout_b,
            'token_budget_primary': token_b_primary,
            'token_budget_tight': token_b_tight,
            'cal_mean_tokens_used_for_budget': cal_mean_len,
        },
        'gate': gate,
        'eval_elapsed_seconds': eval_sec,
        'total_wall_seconds': total_wall,
        'process_elapsed_cost_estimate_usd': total_wall * 2.87 / 3600.0,
        'eval_peak_vram_gib': eval_vram,
        'cal_bank_sha256': sha256(out_dir / 'calibration_bank.jsonl'),
        'eval_bank_sha256': sha256(out_dir / 'fresh_eval_bank.jsonl'),
        'table_receipts': {'quality': r_qual, 'summary': r_summ, 'paired': r_pair},
    }
    atomic_json(out_dir / 'study_metadata.json', meta)
    print('QUALITY_CAL', json.dumps(q_cal, indent=2), flush=True)
    print('QUALITY_UNF', json.dumps(q_unf, indent=2), flush=True)
    print('PAIRED', json.dumps(all_paired, indent=2), flush=True)
    print('GATE', json.dumps(gate, indent=2), flush=True)
    print('RECEIPTS', {'quality': r_qual['claim_id'], 'summary': r_summ['claim_id'], 'paired': r_pair['claim_id']}, flush=True)


if __name__ == '__main__':
    main()
