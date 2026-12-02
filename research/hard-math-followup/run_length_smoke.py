#!/usr/bin/env python3
"""Matched-seed 512/1024/2048 length-cap smoke on the 8 hard-math smoke prompts.

Generates exact serial batch=1 trajectories at max_new_tokens=2048 using the exact
model revision, chat template, sampling parameters, and per-sample seeds from
research/hard-math/smoke/. Verifies bit-for-bit token-ID prefix match against the
saved 512-token bank and a direct max_new_tokens=1024 spot-check.
"""
import argparse
import asyncio
import hashlib
import json
import os
import platform
import statistics
import subprocess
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
from collect_serial import CACHE, MODEL, PROMPT, REVISION, atomic_json, monitor_gpu, sample_seed, sha256
sys.path.insert(0, str(Path('research/experiments').resolve()))
from verifier import response_number, verify

LOCAL_CACHE = '/home/user/hf_cache'
ACTIVE_CACHE = LOCAL_CACHE if Path(LOCAL_CACHE).exists() else CACHE
os.environ.setdefault('OMP_NUM_THREADS', '2')
MANIFEST = Path('research/hard-math/manifest.json')
OLD_SMOKE = Path('research/hard-math/smoke/bank.jsonl')


def load_smoke_prompts():
    manifest = json.loads(MANIFEST.read_text())
    return manifest['splits']['smoke']


def run_worker(worker_id, total_workers, output_dir, max_new_tokens, limit_prompts=None, limit_samples=4):
    rows = load_smoke_prompts()
    if limit_prompts is not None:
        rows = rows[:limit_prompts]
    assigned = [row for idx, row in enumerate(rows) if idx % total_workers == worker_id]
    shard_path = Path(output_dir) / f'shard_{worker_id}.jsonl'
    completed = {}
    if shard_path.exists():
        for line in shard_path.read_text().splitlines():
            if line:
                rec = json.loads(line)
                completed[(rec['prompt_id'], rec['sample_index'])] = rec

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=ACTIVE_CACHE, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, cache_dir=CACHE, dtype=torch.bfloat16, local_files_only=True
    ).to('cuda').eval()
    eos_setting = model.generation_config.eos_token_id
    eos_ids = set(eos_setting if isinstance(eos_setting, list) else [eos_setting])

    torch.cuda.reset_peak_memory_stats()
    gen_seconds = 0.0
    t0 = time.perf_counter()
    with shard_path.open('a') as out:
        for row in tqdm(assigned, desc=f'W{worker_id} prompts', position=worker_id):
            prompt = tokenizer.apply_chat_template(
                [{'role': 'user', 'content': PROMPT + row['question']}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            encoded = tokenizer(prompt, return_tensors='pt').to('cuda')
            for sidx in range(limit_samples):
                key = (row['id'], sidx)
                if key in completed:
                    continue
                seed = sample_seed(row['id'], sidx)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                torch.cuda.synchronize()
                b = time.perf_counter()
                with torch.inference_mode():
                    result = model.generate(
                        **encoded,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.8,
                        top_k=20,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                torch.cuda.synchronize()
                gen_seconds += time.perf_counter() - b
                generated = result[0, encoded['input_ids'].shape[1]:].tolist()
                text = tokenizer.decode(generated, skip_special_tokens=True)
                rec = {
                    'prompt_id': row['id'],
                    'sample_index': sidx,
                    'seed': seed,
                    'text': text,
                    'token_ids': generated,
                    'generated_tokens': len(generated),
                    'truncated': len(generated) == max_new_tokens and generated[-1] not in eos_ids,
                    'parsed': response_number(text) is not None,
                    'correct': bool(verify(text, row['answer'])),
                    'worker_id': worker_id,
                }
                out.write(json.dumps(rec, ensure_ascii=False) + '\n')
                out.flush()
                os.fsync(out.fileno())
                completed[key] = rec

    stats = {
        'worker_id': worker_id,
        'samples': len(completed),
        'total_tokens': sum(r['generated_tokens'] for r in completed.values()),
        'generation_seconds': gen_seconds,
        'wall_seconds': time.perf_counter() - t0,
        'peak_allocated_vram_gib': torch.cuda.max_memory_allocated() / 2**30,
    }
    atomic_json(Path(output_dir) / f'worker_{worker_id}_stats.json', stats)
    print(f'WORKER_{worker_id}_DONE', json.dumps(stats), flush=True)


def evaluate_budgets(records, refs, tokenizer, eos_ids, caps=(512, 1024, 2048)):
    summaries = []
    per_prompt_rows = []
    prompt_meta = {r['id']: r for r in load_smoke_prompts()}
    for cap in caps:
        cap_rows = []
        by_prompt = defaultdict(list)
        for rec in records:
            ids = rec['token_ids'][:cap]
            text = tokenizer.decode(ids, skip_special_tokens=True)
            trunc = len(ids) == cap and ids[-1] not in eos_ids
            parsed = response_number(text) is not None
            correct = bool(verify(text, refs[rec['prompt_id']]))
            item = {
                'prompt_id': rec['prompt_id'],
                'sample_index': rec['sample_index'],
                'generated_tokens': len(ids),
                'truncated': trunc,
                'parsed': parsed,
                'correct': correct,
            }
            cap_rows.append(item)
            by_prompt[rec['prompt_id']].append(item)

        tokens = [x['generated_tokens'] for x in cap_rows]
        sorted_toks = sorted(tokens)
        n = len(cap_rows)
        zero_g = sum(sum(x['correct'] for x in g) == 0 for g in by_prompt.values())
        four_g = sum(sum(x['correct'] for x in g) == 4 for g in by_prompt.values())
        mixed_g = sum(0 < sum(x['correct'] for x in g) < 4 for g in by_prompt.values())
        total_toks = sum(tokens)
        n_correct = sum(x['correct'] for x in cap_rows)
        summaries.append({
            'max_new_tokens': cap,
            'prompt_count': len(by_prompt),
            'sample_count': n,
            'parsed_count': sum(x['parsed'] for x in cap_rows),
            'parsed_rate': sum(x['parsed'] for x in cap_rows) / n,
            'truncated_count': sum(x['truncated'] for x in cap_rows),
            'truncated_rate': sum(x['truncated'] for x in cap_rows) / n,
            'unparsed_truncated_count': sum((not x['parsed']) and x['truncated'] for x in cap_rows),
            'correct_count': n_correct,
            'correct_rate': n_correct / n,
            'zero_correct_groups': zero_g,
            'mixed_groups': mixed_g,
            'all_correct_groups': four_g,
            'total_generated_tokens': total_toks,
            'mean_tokens': float(statistics.mean(tokens)),
            'median_tokens': float(statistics.median(tokens)),
            'p90_tokens': float(sorted_toks[min(n - 1, int(0.9 * n))]),
            'correct_per_1000_tokens': 1000.0 * n_correct / total_toks,
            'mixed_groups_per_1000_tokens': 1000.0 * mixed_g / total_toks,
        })
        for pid, g in sorted(by_prompt.items()):
            pm = prompt_meta[pid]
            per_prompt_rows.append({
                'max_new_tokens': cap,
                'prompt_id_prefix': pid[:12],
                'level': pm['level'],
                'subject': pm['type'],
                'parsed_count': sum(x['parsed'] for x in g),
                'truncated_count': sum(x['truncated'] for x in g),
                'correct_count': sum(x['correct'] for x in g),
                'mean_tokens': float(statistics.mean(x['generated_tokens'] for x in g)),
                'max_tokens': max(x['generated_tokens'] for x in g),
            })
    return summaries, per_prompt_rows


def verify_prefix_equivalence(records_2048, output_dir, tokenizer, eos_ids):
    old_rows = {(r['prompt_id'], r['sample_index']): r for r in (json.loads(l) for l in OLD_SMOKE.read_text().splitlines() if l)}
    exact_512_matches = 0
    for rec in records_2048:
        key = (rec['prompt_id'], rec['sample_index'])
        old = old_rows[key]
        if rec['token_ids'][:512] == old['token_ids']:
            exact_512_matches += 1

    # Direct 1024-token spot-check on first 4 previously truncated samples
    spot_targets = [r for r in records_2048 if len(r['token_ids']) > 512][:4]
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, cache_dir=CACHE, dtype=torch.bfloat16, local_files_only=True
    ).to('cuda').eval()
    prompt_by_id = {r['id']: r for r in load_smoke_prompts()}
    exact_1024_matches = 0
    for rec in spot_targets:
        row = prompt_by_id[rec['prompt_id']]
        prompt = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': PROMPT + row['question']}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = tokenizer(prompt, return_tensors='pt').to('cuda')
        torch.manual_seed(rec['seed'])
        torch.cuda.manual_seed_all(rec['seed'])
        with torch.inference_mode():
            res = model.generate(
                **encoded,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                max_new_tokens=1024,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = res[0, encoded['input_ids'].shape[1]:].tolist()
        if gen == rec['token_ids'][:1024]:
            exact_1024_matches += 1
    return {
        'exact_512_token_id_matches': exact_512_matches,
        'total_512_checked': len(records_2048),
        'exact_1024_spot_matches': exact_1024_matches,
        'total_1024_spot_checked': len(spot_targets),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='research/hard-math-followup/length-smoke')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--worker-id', type=int, default=None)
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--limit-prompts', type=int, default=None)
    parser.add_argument('--limit-samples', type=int, default=4)
    parser.add_argument('--no-publish', action='store_true')
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.worker_id is not None:
        run_worker(args.worker_id, args.workers, out_dir, args.max_new_tokens, args.limit_prompts, args.limit_samples)
        return

    t0 = time.perf_counter()
    start_utc = datetime.now(timezone.utc).isoformat()
    stop = threading.Event()
    mon = threading.Thread(target=monitor_gpu, args=(stop, out_dir / 'gpu_utilization.jsonl'), daemon=True)
    mon.start()
    try:
        if args.workers == 1:
            run_worker(0, 1, out_dir, args.max_new_tokens, args.limit_prompts, args.limit_samples)
        else:
            procs = []
            for wid in range(args.workers):
                cmd = [
                    sys.executable, __file__,
                    '--output', str(out_dir),
                    '--workers', str(args.workers),
                    '--worker-id', str(wid),
                    '--max-new-tokens', str(args.max_new_tokens),
                    '--limit-samples', str(args.limit_samples),
                ]
                if args.limit_prompts is not None:
                    cmd += ['--limit-prompts', str(args.limit_prompts)]
                procs.append(subprocess.Popen(cmd))
            codes = [p.wait() for p in procs]
            if any(c != 0 for c in codes):
                raise RuntimeError(f'worker failures: {codes}')
    finally:
        stop.set()
        mon.join()

    # Merge shards deterministically
    prompts = load_smoke_prompts()
    if args.limit_prompts is not None:
        prompts = prompts[:args.limit_prompts]
    order = {r['id']: idx for idx, r in enumerate(prompts)}
    refs = {r['id']: r['answer'] for r in prompts}
    merged = {}
    for wid in range(args.workers):
        sp = out_dir / f'shard_{wid}.jsonl'
        if sp.exists():
            for line in sp.read_text().splitlines():
                if line:
                    rec = json.loads(line)
                    merged[(rec['prompt_id'], rec['sample_index'])] = rec
    records = sorted(merged.values(), key=lambda r: (order[r['prompt_id']], r['sample_index']))
    bank_path = out_dir / 'bank_2048.jsonl'
    bank_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))

    elapsed = time.perf_counter() - t0
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=ACTIVE_CACHE, local_files_only=True)
    from transformers import GenerationConfig
    gcfg = GenerationConfig.from_pretrained(MODEL, revision=REVISION, cache_dir=ACTIVE_CACHE, local_files_only=True)
    eos_ids = set(gcfg.eos_token_id if isinstance(gcfg.eos_token_id, list) else [gcfg.eos_token_id])

    summaries, per_prompt = evaluate_budgets(records, refs, tokenizer, eos_ids)
    equiv = None
    if args.limit_prompts is None and args.limit_samples == 4 and args.max_new_tokens == 2048:
        equiv = verify_prefix_equivalence(records, out_dir, tokenizer, eos_ids)

    util = [json.loads(l) for l in (out_dir / 'gpu_utilization.jsonl').read_text().splitlines() if l]
    meta = {
        'model': MODEL,
        'revision': REVISION,
        'workers': args.workers,
        'max_new_tokens': args.max_new_tokens,
        'sample_count': len(records),
        'total_generated_tokens_2048': sum(r['generated_tokens'] for r in records),
        'wall_seconds': elapsed,
        'aggregate_tokens_per_second': sum(r['generated_tokens'] for r in records) / elapsed if elapsed > 0 else 0.0,
        'process_elapsed_cost_estimate_usd': elapsed * 2.87 / 3600.0,
        'gpu_utilization_mean_percent': float(statistics.mean(x['gpu_utilization_percent'] for x in util)) if util else None,
        'gpu_peak_memory_mib': max(x['memory_used_mib'] for x in util) if util else None,
        'bank_sha256': sha256(bank_path),
        'prefix_equivalence': equiv,
        'start_utc': start_utc,
        'finish_utc': datetime.now(timezone.utc).isoformat(),
        'torch': torch.__version__,
        'transformers': transformers.__version__,
        'python': platform.python_version(),
    }
    atomic_json(out_dir / 'metadata.json', meta)
    atomic_json(out_dir / 'budget_comparison.json', {'summaries': summaries, 'per_prompt': per_prompt, 'prefix_equivalence': equiv})

    if not args.no_publish and args.limit_prompts is None:
        receipt = asyncio.run(
            qualia.table(
                'rlvr-length-smoke-2026',
                title='Matched-seed 512/1024/2048 hard-math smoke comparison',
            ).write(summaries, row_ids=[f'smoke-cap-{s["max_new_tokens"]}' for s in summaries])
        )
        print('SMOKE_TABLE_RECEIPT', receipt, flush=True)
        receipt2 = asyncio.run(
            qualia.table(
                'rlvr-length-smoke-prompts-2026',
                title='Per-prompt outcomes across 512/1024/2048 caps',
            ).write(per_prompt, row_ids=[f'cap-{r["max_new_tokens"]}:{r["prompt_id_prefix"]}' for r in per_prompt])
        )
        print('PROMPT_TABLE_RECEIPT', receipt2, flush=True)

    print('META', json.dumps(meta, indent=2), flush=True)
    print('SUMMARIES', json.dumps(summaries, indent=2), flush=True)


if __name__ == '__main__':
    main()
