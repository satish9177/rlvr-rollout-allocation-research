"""Bounded Qwen3 GSM8K validation inference smoke; not a benchmark."""
import argparse
import asyncio
import hashlib
import json
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import qualia
import torch
import transformers
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path('research/experiments').resolve()))
from verifier import response_number, verify

MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
CACHE = 'research/models/huggingface'
MANIFEST = Path('research/data/gsm8k/manifests.json')
ROOT = Path('research/gpu_smoke')
PROMPT = 'Solve the following problem. End with a separate line in the exact format #### followed by the numerical answer.\n\n'


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sample_utilization(stop, observations):
    while not stop.is_set():
        result = subprocess.run(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
        timestamp, utilization, memory = result.stdout.strip().split(', ')
        observations.append({'timestamp_nvidia_smi': timestamp, 'gpu_utilization_percent': int(utilization), 'memory_used_mib': int(memory)})
        stop.wait(2.0)


def run(args):
    ROOT.mkdir(parents=True, exist_ok=True)
    start_utc = utc_now()
    start = time.perf_counter()
    dataset = json.loads(MANIFEST.read_text())['splits']['validation']
    questions = sorted(dataset, key=lambda item: item['id'])[:args.questions]
    assert all(hashlib.sha256(x['question'].strip().encode()).hexdigest() == x['id'] for x in questions)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE, dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.reset_peak_memory_stats()
    records, total_seconds, total_tokens = [], 0.0, 0
    utilization = []
    stop = threading.Event()
    monitor = threading.Thread(target=sample_utilization, args=(stop, utilization), daemon=True)
    generation_start_utc = utc_now()
    monitor.start()
    output_path = ROOT / f'{args.name}.jsonl'
    with output_path.open('w', encoding='utf-8') as output:
        for item in tqdm(questions, desc='Validation questions'):
            prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': PROMPT + item['question'].strip()}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            encoded = tokenizer(prompt, return_tensors='pt').to('cuda')
            for sample_index in tqdm(range(args.samples), desc='Samples', leave=False):
                seed = int.from_bytes(hashlib.sha256(f"{item['id']}:{sample_index}:2026".encode()).digest()[:4], 'big')
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                torch.cuda.synchronize()
                before = time.perf_counter()
                with torch.inference_mode():
                    result = model.generate(**encoded, do_sample=True, temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=512, pad_token_id=tokenizer.eos_token_id)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - before
                generated = result[0, encoded['input_ids'].shape[1]:]
                token_count = int(generated.numel())
                ended = token_count > 0 and int(generated[-1]) in model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list) else token_count > 0 and int(generated[-1]) == model.generation_config.eos_token_id
                text = tokenizer.decode(generated, skip_special_tokens=True)
                record = {'prompt_id': item['id'], 'sample_index': sample_index, 'text': text, 'generated_tokens': token_count, 'seed': seed, 'truncated': bool(token_count == 512 and not ended)}
                output.write(json.dumps(record, ensure_ascii=False) + '\n')
                output.flush()
                records.append({'correct': verify(text, item['answer']), 'parsed': response_number(text) is not None, 'truncated': record['truncated']})
                total_seconds += seconds
                total_tokens += token_count
    generation_finish_utc = utc_now()
    stop.set()
    monitor.join()
    (ROOT / f'{args.name}_gpu_utilization.json').write_text(json.dumps(utilization, indent=2) + '\n')
    metadata = {'run_start_utc': start_utc, 'generation_start_utc': generation_start_utc, 'generation_finish_utc': generation_finish_utc, 'gpu_provider_start_utc': None, 'gpu_provider_finish_utc': None, 'provider_billing_data': None, 'gpu_reserved_offer_usd_per_hour': 0.94, 'billing_note': 'Provider start/finish and billed usage were unavailable; process elapsed cost excludes setup, idle, and any billing minimum.', 'model': MODEL, 'revision': REVISION, 'tokenizer_revision': REVISION, 'license': 'Apache-2.0', 'transformers': transformers.__version__, 'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': platform.python_version(), 'gpu': torch.cuda.get_device_name(), 'dtype': 'bfloat16', 'split': 'validation', 'selection': 'first question IDs in ascending hexadecimal order', 'prompt_prefix': PROMPT, 'enable_thinking': False, 'do_sample': True, 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'max_new_tokens': 512, 'seed_rule': 'first 4 bytes big-endian SHA256 of prompt_id:sample_index:2026', 'num_questions': len(questions), 'samples_per_question': args.samples, 'num_samples': len(records), 'num_correct': sum(r['correct'] for r in records), 'num_parsed': sum(r['parsed'] for r in records), 'num_truncated': sum(r['truncated'] for r in records), 'generated_tokens': total_tokens, 'generation_seconds': total_seconds, 'generated_tokens_per_second': total_tokens / total_seconds, 'wall_seconds': time.perf_counter() - start, 'peak_allocated_vram_gib': torch.cuda.max_memory_allocated() / 2**30, 'peak_reserved_vram_gib': torch.cuda.max_memory_reserved() / 2**30, 'bank': str(output_path), 'manifest_sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest()}
    metadata['process_elapsed_cost_estimate_usd'] = metadata['wall_seconds'] * metadata['gpu_reserved_offer_usd_per_hour'] / 3600
    metadata['gpu_utilization_samples'] = len(utilization)
    metadata['gpu_utilization_mean_percent'] = sum(x['gpu_utilization_percent'] for x in utilization) / len(utilization) if utilization else None
    metadata['gpu_utilization_max_percent'] = max((x['gpu_utilization_percent'] for x in utilization), default=None)
    (ROOT / f'{args.name}_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2), flush=True)
    if not args.pilot:
        row = {k: metadata[k] for k in ('model', 'revision', 'split', 'num_questions', 'samples_per_question', 'num_samples', 'num_correct', 'num_parsed', 'num_truncated', 'generated_tokens', 'generation_seconds', 'generated_tokens_per_second', 'wall_seconds', 'peak_allocated_vram_gib', 'peak_reserved_vram_gib', 'process_elapsed_cost_estimate_usd', 'gpu_utilization_mean_percent', 'gpu_utilization_max_percent', 'gpu_utilization_samples')}
        row['sample_accuracy'] = metadata['num_correct'] / metadata['num_samples']
        receipt = asyncio.run(qualia.table('rlvr-gpu-smoke-2026', title='GPU model smoke results').write([row], row_ids=['T-5244bb2e8fee']))
        print('TABLE_RECEIPT', receipt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--questions', type=int, default=3)
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--name', default='validation_samples')
    parser.add_argument('--pilot', action='store_true')
    run(parser.parse_args())
