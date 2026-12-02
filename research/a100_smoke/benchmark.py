"""Compare reference serial sampling with per-item-seeded batched sampling.

Run from workspace root: python research/a100_smoke/benchmark.py --questions 2
This is a smoke benchmark, not the collection bank. Raw JSONL is written per
completed generation group, and repeats deliberately use the same item seeds.
"""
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
from transformers import AutoModelForCausalLM, AutoTokenizer, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

sys.path.insert(0, str(Path('research/experiments').resolve()))
from verifier import response_number, verify

MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
CACHE = 'research/models/huggingface'
MANIFEST = Path('research/data/gsm8k/manifests.json')
ROOT = Path('research/a100_smoke')
PROMPT = 'Solve the following problem. End with a separate line in the exact format #### followed by the numerical answer.\n\n'
MAX_NEW_TOKENS = 512


def seed_for(item, index):
    return int.from_bytes(hashlib.sha256(f"{item['id']}:{index}:2026".encode()).digest()[:4], 'big')


def monitor_gpu(stop, observations):
    while not stop.is_set():
        proc = subprocess.run(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True)
        if proc.returncode == 0:
            timestamp, utilization, memory = proc.stdout.strip().split(', ')
            observations.append({'timestamp': timestamp, 'gpu_utilization_percent': int(utilization), 'memory_used_mib': int(memory)})
        stop.wait(1)


def benchmark_verifier():
    assert verify('reason 99\n#### 1,200\n', 'answer\n#### 1200') == 1
    assert verify('reason 1200', 'answer\n#### 1200') == 0
    assert response_number('#### 5\nAnswer: 6') == 6
    assert verify('#### 1/2', '#### 0.5') == 1
    assert response_number('#### nonsense') is None


def finish_record(item, index, tokens, tokenizer, eos_ids):
    # Count only generated tokens through first EOS, including EOS and no padding.
    ids = tokens.tolist()
    end = next((i + 1 for i, value in enumerate(ids) if value in eos_ids), len(ids))
    ids = ids[:end]
    text = tokenizer.decode(ids, skip_special_tokens=True)
    return {'prompt_id': item['id'], 'sample_index': index, 'text': text,
            'generated_tokens': len(ids), 'seed': seed_for(item, index),
            'truncated': len(ids) == MAX_NEW_TOKENS and ids[-1] not in eos_ids,
            'correct': bool(verify(text, item['answer'])), 'parsed': response_number(text) is not None}


def serial_generate(model, tokenizer, encoded, item, index, eos_ids):
    seed = seed_for(item, index)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        output = model.generate(**encoded, do_sample=True, temperature=0.7, top_p=0.8,
                                top_k=20, max_new_tokens=MAX_NEW_TOKENS,
                                pad_token_id=tokenizer.eos_token_id)
    return [finish_record(item, index, output[0, encoded['input_ids'].shape[1]:].cpu(), tokenizer, eos_ids)]


def batched_generate(model, tokenizer, encoded, item, indexes, eos_ids):
    # Distinct CUDA generators are necessary: generate() uses one global RNG.
    generators = [torch.Generator(device='cuda').manual_seed(seed_for(item, i)) for i in indexes]
    batch_size = len(indexes)
    ids = encoded['input_ids'].repeat(batch_size, 1)
    attention = encoded['attention_mask'].repeat(batch_size, 1)
    done = torch.zeros(batch_size, dtype=torch.bool, device='cuda')
    outputs = []
    cache = None
    cache_position = torch.arange(ids.shape[1], device='cuda')
    warpers = [TemperatureLogitsWarper(0.7), TopKLogitsWarper(20), TopPLogitsWarper(0.8)]
    with torch.inference_mode():
        for _ in range(MAX_NEW_TOKENS):
            model_inputs = model.prepare_inputs_for_generation(ids, past_key_values=cache, attention_mask=attention, cache_position=cache_position, use_cache=True)
            result = model(**model_inputs, return_dict=True)
            cache = result.past_key_values
            cache_position = cache_position[-1:] + 1
            logits = result.logits[:, -1, :].float()
            for warper in warpers:
                logits = warper(ids, logits)
            probs = torch.softmax(logits, dim=-1)
            sampled = torch.cat([torch.multinomial(probs[i], 1, generator=generators[i]) for i in range(batch_size)])
            sampled = torch.where(done, torch.full_like(sampled, tokenizer.eos_token_id), sampled)
            outputs.append(sampled)
            done = done | torch.isin(sampled, torch.tensor(sorted(eos_ids), device='cuda'))
            ids = torch.cat((ids, sampled[:, None]), dim=1)
            attention = torch.cat((attention, torch.ones((batch_size, 1), dtype=attention.dtype, device='cuda')), dim=1)
            if bool(done.all()):
                break
    generated = torch.stack(outputs, dim=1).cpu()
    return [finish_record(item, index, generated[i], tokenizer, eos_ids) for i, index in enumerate(indexes)]


def run(args):
    ROOT.mkdir(parents=True, exist_ok=True)
    benchmark_verifier()
    start = time.perf_counter()
    start_utc = datetime.now(timezone.utc).isoformat()
    items = sorted(json.loads(MANIFEST.read_text())['splits']['validation'], key=lambda x: x['id'])[:args.questions]
    assert all(hashlib.sha256(x['question'].strip().encode()).hexdigest() == x['id'] for x in items)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE, dtype=torch.bfloat16).to('cuda').eval()
    eos_setting = model.generation_config.eos_token_id
    eos_ids = set(eos_setting if isinstance(eos_setting, list) else [eos_setting])
    assert eos_ids and None not in eos_ids
    torch.cuda.reset_peak_memory_stats()
    utilization = []
    stop = threading.Event()
    monitor = threading.Thread(target=monitor_gpu, args=(stop, utilization), daemon=True)
    monitor.start()
    results, metadata_rows = {}, []
    raw_path = ROOT / f'{args.name}.jsonl'
    table = qualia.table('rlvr-a100-smoke-2026', title='A100 inference throughput smoke')
    try:
        with raw_path.open('w', encoding='utf-8') as stream:
            for mode in ['serial', 'batch4', 'batch4_repeat']:
                generated_tokens, generation_seconds, run_records = 0, 0.0, []
                for item in tqdm(items, desc=mode):
                    if time.perf_counter() - start > args.max_seconds:
                        raise TimeoutError('Benchmark process wall cap reached between generation groups')
                    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': PROMPT + item['question'].strip()}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    encoded = tokenizer(prompt, return_tensors='pt').to('cuda')
                    groups = [[i] for i in range(4)] if mode == 'serial' else [list(range(4))]
                    for indexes in groups:
                        torch.cuda.synchronize()
                        before = time.perf_counter()
                        if mode == 'serial':
                            records = serial_generate(model, tokenizer, encoded, item, indexes[0], eos_ids)
                        else:
                            records = batched_generate(model, tokenizer, encoded, item, indexes, eos_ids)
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - before
                        generation_seconds += elapsed
                        generated_tokens += sum(record['generated_tokens'] for record in records)
                        for record in records:
                            record['mode'] = mode
                            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                            stream.flush()
                            run_records.append(record)
                results[mode] = run_records
                serial = {(r['prompt_id'], r['sample_index']): r for r in results['serial']}
                matching = sum(r['text'] == serial[(r['prompt_id'], r['sample_index'])]['text'] and r['generated_tokens'] == serial[(r['prompt_id'], r['sample_index'])]['generated_tokens'] for r in run_records)
                row = {'mode': mode, 'model': MODEL, 'revision': REVISION, 'gpu': torch.cuda.get_device_name(), 'dtype': 'bfloat16', 'split': 'validation', 'num_questions': len(items), 'num_samples': len(run_records), 'batch_size': 1 if mode == 'serial' else 4, 'generated_tokens': generated_tokens, 'generation_seconds': generation_seconds, 'tokens_per_second': generated_tokens / generation_seconds, 'samples_per_second': len(run_records) / generation_seconds, 'num_correct': sum(r['correct'] for r in run_records), 'num_parsed': sum(r['parsed'] for r in run_records), 'num_truncated': sum(r['truncated'] for r in run_records), 'num_exact_serial_matches': matching, 'peak_allocated_vram_gib': torch.cuda.max_memory_allocated() / 2**30, 'peak_reserved_vram_gib': torch.cuda.max_memory_reserved() / 2**30}
                metadata_rows.append(row)
                if not args.pilot:
                    receipt = asyncio.run(table.write([row], row_ids=[f'T-b505ea7b50e5:{args.name}:{mode}']))
                    print('TABLE_RECEIPT', receipt, flush=True)
                print('MODE_RESULT', json.dumps(row), flush=True)
    finally:
        stop.set()
        monitor.join()
        elapsed = time.perf_counter() - start
        metadata = {'start_utc': start_utc, 'finish_utc': datetime.now(timezone.utc).isoformat(), 'wall_seconds': elapsed, 'gpu_offer_usd_per_hour': 2.87, 'process_elapsed_cost_estimate_usd': elapsed * 2.87 / 3600, 'billing_note': 'Estimated process time only; provider usage and actual billed charges unavailable.', 'model': MODEL, 'revision': REVISION, 'tokenizer_revision': REVISION, 'manifest_sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), 'raw_bank_sha256': hashlib.sha256(raw_path.read_bytes()).hexdigest() if raw_path.exists() else None, 'python': platform.python_version(), 'torch': torch.__version__, 'transformers': transformers.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(), 'generation': {'do_sample': True, 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'max_new_tokens': MAX_NEW_TOKENS, 'enable_thinking': False, 'seed_rule': 'first 4 bytes big-endian SHA256 of prompt_id:sample_index:2026'}, 'verifier_unit_checks_passed': True, 'peak_allocated_vram_gib': torch.cuda.max_memory_allocated() / 2**30, 'gpu_utilization_samples': len(utilization), 'gpu_utilization_mean_percent': sum(x['gpu_utilization_percent'] for x in utilization) / len(utilization) if utilization else None, 'gpu_utilization_max_percent': max((x['gpu_utilization_percent'] for x in utilization), default=None), 'rows': metadata_rows}
        (ROOT / f'{args.name}_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        (ROOT / f'{args.name}_utilization.json').write_text(json.dumps(utilization, indent=2) + '\n')
        print('METADATA', json.dumps(metadata), flush=True)
    if 'batch4_repeat' in results:
        first = {(r['prompt_id'], r['sample_index']): (r['text'], r['generated_tokens']) for r in results['batch4']}
        repeated = sum((r['text'], r['generated_tokens']) == first[(r['prompt_id'], r['sample_index'])] for r in results['batch4_repeat'])
        print(f'BATCH_REPEAT_EXACT {repeated}/{len(first)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--questions', type=int, default=2)
    parser.add_argument('--name', default='smoke')
    parser.add_argument('--max-seconds', type=int, default=1100)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--max-new-tokens', type=int, default=512)
    args = parser.parse_args()
    if args.max_new_tokens != 512 and not args.pilot:
        parser.error('non-protocol token caps require --pilot')
    MAX_NEW_TOKENS = args.max_new_tokens
    run(args)
