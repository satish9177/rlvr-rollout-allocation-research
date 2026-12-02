#!/usr/bin/env python3
"""Serial, resumable hard-math response collection; no model training."""
import argparse
import hashlib
import json
import os
import platform
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path('research/validation').resolve()))
from collect_serial import MODEL, REVISION, CACHE, PROMPT, atomic_json, monitor_gpu, sample_seed, sha256
sys.path.insert(0, str(Path('research/experiments').resolve()))
from verifier import response_number, verify

MANIFEST = Path('research/hard-math/manifest.json')
POLICY = Path('research/hard-math/selection-policy.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['smoke', 'validation'], required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--wall-cap-seconds', type=int, default=5400)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--pilot-questions', type=int, default=1)
    parser.add_argument('--pilot-samples', type=int, default=2)
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--stop-after', type=int, default=0)
    args = parser.parse_args()
    if not args.pilot and (args.max_new_tokens != 512 or args.stop_after):
        parser.error('non-pilot generation must retain frozen 512-token cap')
    if args.wall_cap_seconds < 1 or args.wall_cap_seconds > 5400:
        parser.error('wall cap must be 1..5400 seconds')
    start = time.perf_counter()
    start_utc = datetime.now(timezone.utc).isoformat()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    bank_path, metadata_path = output / 'bank.jsonl', output / 'metadata.json'
    if args.resume and not metadata_path.exists():
        raise FileNotFoundError('resume requires metadata')
    if not args.resume and (bank_path.exists() or metadata_path.exists()):
        raise FileExistsError('output exists; use --resume or a new directory')
    manifest = json.loads(MANIFEST.read_text())
    rows = manifest['splits'][args.split]
    samples = 4
    if args.pilot:
        rows, samples = rows[:args.pilot_questions], args.pilot_samples
    ids = [r['id'] for r in rows]
    assert ids and len(set(ids)) == len(ids)
    assert all(hashlib.sha256(r['question'].strip().encode()).hexdigest() == r['id'] for r in rows)
    assert not (set(r['id'] for r in manifest['splits']['smoke']) & set(r['id'] for r in manifest['splits']['validation']))
    fixed = {'model': MODEL, 'revision': REVISION, 'tokenizer_revision': REVISION, 'dtype': 'bfloat16', 'split': args.split,
             'prompt_ids': ids, 'manifest_sha256': sha256(MANIFEST), 'selection_policy_sha256': sha256(POLICY),
             'verifier_sha256': sha256(Path('research/experiments/verifier.py')), 'prompt_prefix': PROMPT,
             'enable_thinking': False, 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'do_sample': True,
             'max_new_tokens': args.max_new_tokens, 'samples_per_prompt': samples,
             'seed_rule': 'first 4 bytes big-endian SHA256 of prompt_id:sample_index:2026'}
    previous = json.loads(metadata_path.read_text()) if args.resume else None
    if previous and previous['fixed'] != fixed:
        raise ValueError('resume refused: manifest, verifier or settings changed')
    if previous and previous['collection_completed']:
        raise ValueError('already complete')
    completed, records = set(), []
    if bank_path.exists():
        with bank_path.open() as stream:
            for line in stream:
                if not line.endswith('\n'):
                    raise ValueError('incomplete final JSONL line; inspect before resume')
                r = json.loads(line)
                key = (r['prompt_id'], r['sample_index'])
                if key in completed or key[0] not in ids or not 0 <= key[1] < samples:
                    raise ValueError('duplicate or unexpected record')
                if r['seed'] != sample_seed(*key) or len(r['token_ids']) != r['generated_tokens']:
                    raise ValueError('record fails seed or token count check')
                completed.add(key)
                records.append(r)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE, dtype=torch.bfloat16, local_files_only=True).to('cuda').eval()
    eos_setting = model.generation_config.eos_token_id
    eos_ids = set(eos_setting if isinstance(eos_setting, list) else [eos_setting])
    assert eos_ids and None not in eos_ids
    torch.cuda.reset_peak_memory_stats()
    meta = previous or {'fixed': fixed, 'collection_completed': False, 'process_elapsed_seconds': 0.0, 'generation_seconds': 0.0, 'attempts': []}
    prior_wall, prior_generation = meta['process_elapsed_seconds'], meta['generation_seconds']
    generation_seconds = 0.0
    attempt = {'start_utc': start_utc, 'finish_utc': None, 'starting_samples': len(completed), 'ending_samples': None}
    meta['attempts'].append(attempt)
    meta.update({'torch': torch.__version__, 'transformers': transformers.__version__, 'python': platform.python_version(),
                 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(), 'eos_token_ids': sorted(eos_ids),
                 'status': 'running', 'completed_samples': len(completed), 'gpu_offer_usd_per_hour': 2.87,
                 'billing_note': 'Process elapsed estimate only; provider usage and actual billed charges unavailable.'})
    atomic_json(metadata_path, meta)
    stop, reason, newly_completed = threading.Event(), None, 0
    monitor = threading.Thread(target=monitor_gpu, args=(stop, output / 'gpu_utilization.jsonl'), daemon=True)
    monitor.start()
    try:
        with bank_path.open('a') as out:
            for row in tqdm(rows, desc=f'{args.split} questions'):
                prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': PROMPT + row['question']}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                encoded = tokenizer(prompt, return_tensors='pt').to('cuda')
                for index in tqdm(range(samples), desc='Responses', leave=False):
                    if (row['id'], index) in completed:
                        continue
                    if prior_wall + time.perf_counter() - start >= args.wall_cap_seconds:
                        reason = 'wall_cap'; break
                    seed = sample_seed(row['id'], index)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    torch.cuda.synchronize()
                    before = time.perf_counter()
                    with torch.inference_mode():
                        result = model.generate(**encoded, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                                max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.eos_token_id)
                    torch.cuda.synchronize()
                    generation_seconds += time.perf_counter() - before
                    generated = result[0, encoded['input_ids'].shape[1]:].tolist()
                    if not generated:
                        raise ValueError('empty output')
                    text = tokenizer.decode(generated, skip_special_tokens=True)
                    record = {'prompt_id': row['id'], 'sample_index': index, 'seed': seed, 'text': text, 'token_ids': generated,
                              'generated_tokens': len(generated), 'truncated': len(generated) == args.max_new_tokens and generated[-1] not in eos_ids,
                              'parsed': response_number(text) is not None, 'correct': bool(verify(text, row['answer']))}
                    out.write(json.dumps(record, ensure_ascii=False) + '\n')
                    out.flush(); os.fsync(out.fileno())
                    completed.add((row['id'], index)); records.append(record); newly_completed += 1
                    meta.update({'completed_samples': len(completed), 'generation_seconds': prior_generation + generation_seconds,
                                 'process_elapsed_seconds': prior_wall + time.perf_counter() - start,
                                 'peak_allocated_vram_gib': torch.cuda.max_memory_allocated() / 2**30,
                                 'peak_reserved_vram_gib': torch.cuda.max_memory_reserved() / 2**30})
                    meta['process_elapsed_cost_estimate_usd'] = meta['process_elapsed_seconds'] * 2.87 / 3600
                    atomic_json(metadata_path, meta)
                    if args.stop_after and newly_completed >= args.stop_after:
                        reason = 'pilot_stop'; break
                if reason:
                    break
    finally:
        stop.set(); monitor.join()
        meta['process_elapsed_seconds'] = prior_wall + time.perf_counter() - start
        meta['process_elapsed_cost_estimate_usd'] = meta['process_elapsed_seconds'] * 2.87 / 3600
        meta['generation_seconds'] = prior_generation + generation_seconds
        meta['collection_completed'] = len(completed) == len(rows) * samples
        quality_fail = args.split == 'smoke' and not args.pilot and meta['collection_completed'] and (sum(r['truncated'] for r in records) > len(records) / 2 or sum(not r['parsed'] for r in records) > len(records) / 2)
        meta['status'] = 'quality_fail' if quality_fail else ('complete' if meta['collection_completed'] else (reason or 'interrupted_or_error'))
        meta['bank_sha256'] = sha256(bank_path) if bank_path.exists() else None
        meta['num_truncated'] = sum(r['truncated'] for r in records)
        meta['num_parsed'] = sum(r['parsed'] for r in records)
        meta['num_correct'] = sum(r['correct'] for r in records)
        attempt['finish_utc'] = datetime.now(timezone.utc).isoformat()
        attempt['ending_samples'] = len(completed)
        atomic_json(metadata_path, meta)
        print('COLLECTION_STATUS', json.dumps({'status': meta['status'], 'completed_samples': len(completed), 'num_truncated': meta['num_truncated'], 'num_parsed': meta['num_parsed'], 'num_correct': meta['num_correct'], 'process_elapsed_seconds': meta['process_elapsed_seconds'], 'bank_sha256': meta['bank_sha256']}), flush=True)


if __name__ == '__main__':
    main()
