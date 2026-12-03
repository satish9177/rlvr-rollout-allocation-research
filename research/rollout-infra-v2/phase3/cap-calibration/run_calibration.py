#!/usr/bin/env python3
"""Collect one fresh 2048-token bank and derive paired capped-prefix outcomes."""
import argparse
import asyncio
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import qualia

ROOT = Path('phase2a-repo/research/rollout-infra-v2/phase3/cap-calibration')


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()
PROMPT_PREFIX = 'Solve the following problem. End with a separate line in the exact format #### followed by the numerical answer.\n\n'
CAPS = [256, 512, 1024, 2048]


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--manifest', default=str(ROOT / 'manifest.json'))
    parser.add_argument('--wall-cap-seconds', type=int, default=900)
    args = parser.parse_args()
    import torch
    import transformers
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not 1 <= args.wall_cap_seconds <= 900:
        parser.error('wall cap must be between 1 and 900 seconds')
    manifest_path, output, model_dir = Path(args.manifest), Path(args.output), Path(args.model_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('output must be fresh; automatic retry/resume is disabled')
    output.mkdir(parents=True, exist_ok=True)
    bank_path, metadata_path = output / 'bank.jsonl', output / 'metadata.json'
    started = time.monotonic()
    metadata = {'status': 'preflight', 'started_utc': datetime.now(timezone.utc).isoformat(), 'responses_written': 0,
                'process_elapsed_cost_estimate_usd': 0.0,
                'billing_note': 'Process-time estimate at $2.87/hour only; excludes provider startup and idle time.'}
    atomic_json(metadata_path, metadata)
    try:
        manifest = json.loads(manifest_path.read_text())
        sample_count = int(manifest['policy']['samples_per_prompt'])
        expected_samples = len(manifest['calibration']) * sample_count
        expected_cap_rows = expected_samples * len(CAPS)
        if manifest['policy']['caps'] != CAPS or manifest['policy']['model_revision'] != '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e':
            raise ValueError('Unexpected frozen model or cap plan')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        for name, expected in manifest['model_file_sha256'].items():
            if sha_file(model_dir / name) != expected:
                raise ValueError(f'Local model file differs from frozen plan: {name}')
        sys.path.insert(0, str(Path('research/experiments').resolve()))
        from verifier import response_number, verify
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16, local_files_only=True).to('cuda').eval()
        eos_value = model.generation_config.eos_token_id
        eos_ids = set(eos_value if isinstance(eos_value, list) else [eos_value])
        if not eos_ids or None in eos_ids:
            raise ValueError('Missing EOS configuration')
        model_limit = getattr(model.config, 'max_position_embeddings', None)
        if model_limit is None:
            raise ValueError('Model context limit is unavailable')
        fixed = {'manifest_sha256': sha_file(manifest_path), 'model_revision': manifest['policy']['model_revision'],
                 'model_file_sha256': manifest['model_file_sha256'], 'prompt_prefix': PROMPT_PREFIX,
                 'dtype': 'bfloat16', 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20,
                 'caps': CAPS, 'max_new_tokens': 2048, 'samples_per_prompt': sample_count,
                 'seed_rule': manifest['policy']['seed_rule'], 'method': 'serial max-cap sample, exact saved-token prefixes'}
        metadata.update({'fixed': fixed, 'status': 'running', 'torch': torch.__version__,
                         'transformers': transformers.__version__, 'python': platform.python_version(),
                         'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name()})
        atomic_json(metadata_path, metadata)
        smoke = manifest['smoke']
        smoke_prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': PROMPT_PREFIX + smoke['question']}],
                                                      tokenize=False, add_generation_prompt=True, enable_thinking=False)
        smoke_inputs = tokenizer(smoke_prompt, return_tensors='pt').to('cuda')
        smoke_seed = int.from_bytes(hashlib.sha256(f'{smoke["id"]}:smoke:{manifest["policy"]["version"]}'.encode()).digest()[:4], 'big')
        torch.manual_seed(smoke_seed); torch.cuda.manual_seed_all(smoke_seed)
        with torch.inference_mode():
            smoke_output = model.generate(**smoke_inputs, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                          max_new_tokens=8, pad_token_id=tokenizer.eos_token_id)
        smoke_ids = smoke_output[0, smoke_inputs['input_ids'].shape[1]:].tolist()
        if not 1 <= len(smoke_ids) <= 8:
            raise ValueError('Smoke returned an invalid bounded response')
        atomic_json(output / 'smoke.json', {'prompt_id': smoke['id'], 'seed': smoke_seed,
                                           'generated_tokens': len(smoke_ids), 'token_ids': smoke_ids})
        all_rows, reason = [], None
        try:
            with bank_path.open('a', encoding='utf-8') as out:
                for row in tqdm(manifest['calibration'], desc='Calibration prompts'):
                    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': PROMPT_PREFIX + row['question']}],
                                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    encoded = tokenizer(prompt, return_tensors='pt').to('cuda')
                    if encoded['input_ids'].shape[1] + 2048 > model_limit:
                        raise ValueError(f'Prompt exceeds context margin: {row["id"]}')
                    for sample_index, seed in tqdm(list(enumerate(row['sample_seeds'])), desc='Responses', leave=False):
                        if time.monotonic() - started >= args.wall_cap_seconds:
                            reason = 'wall_cap'
                            break
                        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                        with torch.inference_mode():
                            result = model.generate(**encoded, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                                    max_new_tokens=2048, pad_token_id=tokenizer.eos_token_id)
                        token_ids = result[0, encoded['input_ids'].shape[1]:].tolist()
                        if not token_ids:
                            raise ValueError('Empty model response')
                        record = {'prompt_id': row['id'], 'level': row['level'], 'sample_index': sample_index,
                                  'seed': seed, 'token_ids': token_ids, 'generated_tokens': len(token_ids),
                                  'text': tokenizer.decode(token_ids, skip_special_tokens=True)}
                        out.write(json.dumps(record, ensure_ascii=False) + '\n'); out.flush(); os.fsync(out.fileno())
                        all_rows.append(record)
                        metadata.update({'responses_written': len(all_rows), 'process_elapsed_seconds': time.monotonic() - started,
                                         'process_elapsed_cost_estimate_usd': (time.monotonic() - started) * 2.87 / 3600})
                        atomic_json(metadata_path, metadata)
                    if reason:
                        break
        except Exception as exc:
            reason = 'error'
            metadata['error'] = repr(exc)
            raise
        finally:
            metadata.update({'finished_utc': datetime.now(timezone.utc).isoformat(),
                             'process_elapsed_seconds': time.monotonic() - started,
                             'process_elapsed_cost_estimate_usd': (time.monotonic() - started) * 2.87 / 3600,
                             'peak_allocated_vram_gib': torch.cuda.max_memory_allocated() / 2**30,
                             'bank_sha256': sha_file(bank_path) if bank_path.exists() else None,
                             'status': reason or ('complete' if len(all_rows) == expected_samples else 'incomplete')})
            atomic_json(metadata_path, metadata)
        if metadata['status'] != 'complete':
            print(json.dumps(metadata, indent=2))
            return
        assert len(all_rows) == expected_samples and len({(r['prompt_id'], r['sample_index']) for r in all_rows}) == expected_samples
        records = []
        for prompt in manifest['calibration']:
            group_rows = [r for r in all_rows if r['prompt_id'] == prompt['id']]
            if len(group_rows) != sample_count or sorted(r['sample_index'] for r in group_rows) != list(range(sample_count)):
                raise ValueError(f'Incomplete prompt group: {prompt["id"]}')
            for cap in CAPS:
                flags = []
                for row in sorted(group_rows, key=lambda r: r['sample_index']):
                    prefix = row['token_ids'][:cap]
                    text = tokenizer.decode(prefix, skip_special_tokens=True)
                    truncated = len(row['token_ids']) > cap or (len(row['token_ids']) == cap and row['token_ids'][-1] not in eos_ids)
                    parsed, correct = response_number(text) is not None, bool(verify(text, prompt['answer']))
                    flags.append(correct)
                    records.append({'prompt_id': prompt['id'], 'level': prompt['level'], 'sample_index': row['sample_index'],
                                    'seed': row['seed'], 'cap': cap, 'generated_tokens': len(prefix),
                                    'truncated': bool(truncated), 'parsed': bool(parsed), 'correct': correct,
                                    'prefix_sha256': hashlib.sha256(json.dumps(prefix, separators=(',', ':')).encode()).hexdigest(),
                                    'group_mixed': False, 'group_correct_count': 0})
                mixed, correct_count = 0 < sum(flags) < sample_count, sum(flags)
                for item in records[-sample_count:]:
                    item['group_mixed'], item['group_correct_count'] = mixed, correct_count
        if len(records) != expected_cap_rows or any(r['generated_tokens'] > r['cap'] for r in records):
            raise ValueError('Cap record integrity failure')
        cap_rows_path = output / 'cap-rows.jsonl'
        with cap_rows_path.open('w', encoding='utf-8') as out:
            for record in records:
                out.write(json.dumps(record, ensure_ascii=False) + '\n')
        table = qualia.table('phase3-cap-calibration-2026')
        row_ids = [f'{r["prompt_id"]}:{r["sample_index"]}:{r["cap"]}' for r in records]
        receipt = asyncio.run(table.write(records, row_ids=row_ids))
        summary = {'caps': CAPS, 'records': len(records),
                   'by_cap': {str(cap): {'responses': sum(r['cap'] == cap for r in records),
                                         'truncated': sum(r['truncated'] for r in records if r['cap'] == cap),
                                         'parsed': sum(r['parsed'] for r in records if r['cap'] == cap),
                                         'correct': sum(r['correct'] for r in records if r['cap'] == cap),
                                         'mixed_groups': sum(r['group_mixed'] for r in records if r['cap'] == cap) // sample_count} for cap in CAPS}}
        atomic_json(output / 'cap-summary.json', summary)
        metadata.update({'status': 'complete', 'cap_rows': len(records), 'table_receipt': receipt,
                         'cap_rows_sha256': sha_file(cap_rows_path), 'finished_utc': datetime.now(timezone.utc).isoformat()})
        atomic_json(metadata_path, metadata)
        print('TABLE_RECEIPT', receipt)
        print(json.dumps(summary, indent=2))
    except Exception as exc:
        metadata.update({'status': 'error', 'error': repr(exc), 'finished_utc': datetime.now(timezone.utc).isoformat(),
                         'process_elapsed_seconds': time.monotonic() - started,
                         'process_elapsed_cost_estimate_usd': (time.monotonic() - started) * 2.87 / 3600})
        atomic_json(metadata_path, metadata)
        raise


if __name__ == '__main__':
    main()
