#!/usr/bin/env python3
"""Collect a reproducible serial Qwen validation bank, with safe resume.

Uses only questions after excluding all L4 smoke prompt IDs. No test split.
Each completed sample is fsynced before a checkpoint; an interrupted final line
is refused on resume rather than silently repaired. This is frozen inference,
not RL training. Quality stops are predeclared and never consult the test set.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path('research/experiments').resolve()))
from verifier import response_number, verify

MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
MANIFEST = Path('research/data/gsm8k/manifests.json')
EXCLUSIONS = Path('research/gpu_smoke/validation_samples.jsonl')
CACHE = 'research/models/huggingface'
PROMPT = 'Solve the following problem. End with a separate line in the exact format #### followed by the numerical answer.\n\n'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample_seed(pid, index):
    return int.from_bytes(hashlib.sha256(f'{pid}:{index}:2026'.encode()).digest()[:4], 'big')


def atomic_json(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as out:
        json.dump(data, out, indent=2)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def quality_stop(records):
    if len(records) < 40:
        return None
    first = records[:40]
    n_bad = sum(not r['parsed'] for r in first)
    n_truncated = sum(r['truncated'] for r in first)
    if n_bad > 20 or n_truncated > 20:
        return f'quality_stop: unparsed={n_bad}/40, truncated={n_truncated}/40'
    return None


def monitor_gpu(stop, path):
    with path.open('a') as out:
        while not stop.is_set():
            proc = subprocess.run(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True)
            if proc.returncode == 0:
                timestamp, utilization, memory = proc.stdout.strip().split(', ')
                out.write(json.dumps({'timestamp': timestamp, 'gpu_utilization_percent': int(utilization), 'memory_used_mib': int(memory)}) + '\n')
                out.flush()
            stop.wait(5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='research/validation/main')
    parser.add_argument('--questions', type=int, default=100)
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--wall-cap-seconds', type=int, default=10200)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--stop-after', type=int, default=0, help='pilot-only intentional interruption')
    args = parser.parse_args()
    if not args.pilot and (args.questions != 100 or args.samples != 4 or args.max_new_tokens != 512 or args.stop_after):
        parser.error('main collection uses exactly 100 questions x 4 with 512 token cap')
    if args.questions < 1 or args.samples < 1 or args.wall_cap_seconds <= 0:
        parser.error('invalid positive limits')
    start = time.perf_counter()
    start_utc = datetime.now(timezone.utc).isoformat()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    bank_path, metadata_path = output / 'bank.jsonl', output / 'metadata.json'
    if args.resume and not metadata_path.exists():
        raise FileNotFoundError('resume requires metadata')
    if not args.resume and (bank_path.exists() or metadata_path.exists()):
        raise FileExistsError('output exists; use --resume or a new directory')
    exclusion_ids = sorted({json.loads(line)['prompt_id'] for line in EXCLUSIONS.read_text().splitlines() if line})
    dataset = json.loads(MANIFEST.read_text())['splits']['validation']
    selected = [r for r in sorted(dataset, key=lambda r: r['id']) if r['id'] not in set(exclusion_ids)][:args.questions]
    assert len(exclusion_ids) == 8 and len(selected) == args.questions
    assert all(hashlib.sha256(r['question'].strip().encode()).hexdigest() == r['id'] for r in selected)
    ids = [r['id'] for r in selected]
    assert len(set(ids)) == len(ids) and not (set(ids) & set(exclusion_ids))
    fixed = {'model': MODEL, 'revision': REVISION, 'tokenizer_revision': REVISION, 'dtype': 'bfloat16', 'split': 'validation',
             'selection': 'ascending question SHA256 after excluding all L4 smoke prompts', 'prompt_ids': ids,
             'excluded_prompt_ids': exclusion_ids, 'exclusion_bank_sha256': sha256(EXCLUSIONS), 'manifest_sha256': sha256(MANIFEST),
             'verifier_sha256': sha256(Path('research/experiments/verifier.py')), 'prompt_prefix': PROMPT,
             'enable_thinking': False, 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'do_sample': True,
             'max_new_tokens': args.max_new_tokens, 'samples_per_prompt': args.samples,
             'seed_rule': 'first 4 bytes big-endian SHA256 of prompt_id:sample_index:2026',
             'quality_stop': 'after 40 completed samples, halt if more than half are truncated or unparseable',
             'quality_stop_enabled': not args.pilot}
    previous = json.loads(metadata_path.read_text()) if args.resume else None
    if previous and previous['fixed'] != fixed:
        raise ValueError('resume refused: model, prompt, manifest, selection, verifier, or settings changed')
    if previous and previous['collection_completed']:
        raise ValueError('already complete')
    completed, old_records = set(), []
    if bank_path.exists():
        with bank_path.open() as stream:
            for line in stream:
                if not line.endswith('\n'):
                    raise ValueError('incomplete final JSONL line; inspect before resume')
                r = json.loads(line)
                key = (r['prompt_id'], r['sample_index'])
                if key in completed or key[0] not in ids or not 0 <= key[1] < args.samples:
                    raise ValueError('duplicate or unexpected existing record')
                if r['seed'] != sample_seed(*key) or len(r['token_ids']) != r['generated_tokens']:
                    raise ValueError('existing record fails seed or token-count check')
                completed.add(key)
                old_records.append(r)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE, dtype=torch.bfloat16, local_files_only=True).to('cuda').eval()
    eos_setting = model.generation_config.eos_token_id
    eos_ids = set(eos_setting if isinstance(eos_setting, list) else [eos_setting])
    assert eos_ids and None not in eos_ids
    torch.cuda.reset_peak_memory_stats()
    meta = previous or {'fixed': fixed, 'collection_completed': False, 'process_elapsed_seconds': 0.0, 'generation_seconds': 0.0, 'attempts': []}
    prior_wall = meta['process_elapsed_seconds']
    prior_generation = meta['generation_seconds']
    generation_seconds = 0.0
    attempt = {'start_utc': start_utc, 'finish_utc': None, 'starting_samples': len(completed), 'ending_samples': None}
    meta['attempts'].append(attempt)
    meta.update({'torch': torch.__version__, 'transformers': transformers.__version__, 'python': platform.python_version(),
                 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(), 'eos_token_ids': sorted(eos_ids),
                 'status': 'running', 'completed_samples': len(completed), 'gpu_offer_usd_per_hour': 2.87,
                 'billing_note': 'Process elapsed estimate only; provider usage and actual billed charges unavailable.'})
    atomic_json(metadata_path, meta)
    stop, reason = threading.Event(), None
    monitor = threading.Thread(target=monitor_gpu, args=(stop, output / 'gpu_utilization.jsonl'), daemon=True)
    monitor.start()
    generated_records = list(old_records)
    if not args.pilot:
        reason = quality_stop(generated_records)
    newly_completed = 0
    try:
        with bank_path.open('a') as out:
            for row in tqdm(selected, desc='Validation questions'):
                if reason:
                    break
                prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': PROMPT + row['question'].strip()}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                encoded = tokenizer(prompt, return_tensors='pt').to('cuda')
                for index in tqdm(range(args.samples), desc='Samples', leave=False):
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
                    out.flush()
                    os.fsync(out.fileno())
                    completed.add((row['id'], index))
                    generated_records.append(record)
                    newly_completed += 1
                    meta.update({'completed_samples': len(completed), 'generation_seconds': prior_generation + generation_seconds,
                                 'process_elapsed_seconds': prior_wall + time.perf_counter() - start,
                                 'peak_allocated_vram_gib': torch.cuda.max_memory_allocated() / 2**30,
                                 'peak_reserved_vram_gib': torch.cuda.max_memory_reserved() / 2**30})
                    meta['process_elapsed_cost_estimate_usd'] = meta['process_elapsed_seconds'] * 2.87 / 3600
                    atomic_json(metadata_path, meta)
                    if not args.pilot and len(generated_records) == 40:
                        reason = quality_stop(generated_records)
                        if reason:
                            break
                    if args.stop_after and newly_completed >= args.stop_after:
                        reason = 'pilot_stop'; break
                if reason:
                    break
    finally:
        stop.set()
        monitor.join()
        meta['process_elapsed_seconds'] = prior_wall + time.perf_counter() - start
        meta['process_elapsed_cost_estimate_usd'] = meta['process_elapsed_seconds'] * 2.87 / 3600
        meta['generation_seconds'] = prior_generation + generation_seconds
        meta['collection_completed'] = len(completed) == len(selected) * args.samples
        meta['status'] = 'complete' if meta['collection_completed'] else (reason or 'interrupted_or_error')
        meta['bank_sha256'] = sha256(bank_path) if bank_path.exists() else None
        attempt['finish_utc'] = datetime.now(timezone.utc).isoformat()
        attempt['ending_samples'] = len(completed)
        atomic_json(metadata_path, meta)
        print('COLLECTION_STATUS', json.dumps({'status': meta['status'], 'completed_samples': len(completed), 'process_elapsed_seconds': meta['process_elapsed_seconds'], 'bank_sha256': meta['bank_sha256']}), flush=True)


if __name__ == '__main__':
    main()
