#!/usr/bin/env python3
"""Collect a frozen-model rollout bank, one reproducibly seeded sample at a time."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
import transformers
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def sample_seed(prompt_id, index, seed):
    return int.from_bytes(hashlib.sha256(f'{prompt_id}:{index}:{seed}'.encode()).digest()[:8], 'big') % (2**31)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='research/data/gsm8k/manifests.json')
    parser.add_argument('--split', default='validation', choices=['train', 'calibration', 'validation', 'test'])
    parser.add_argument('--model', default='HuggingFaceTB/SmolLM2-135M-Instruct')
    parser.add_argument('--revision', default='main')
    parser.add_argument('--prompts', type=int, default=2)
    parser.add_argument('--samples', type=int, default=2)
    parser.add_argument('--max-new-tokens', type=int, default=16)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--top-p', type=float, default=0.8)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    bank_path = output / 'bank.jsonl'
    metadata_path = output / 'metadata.json'
    if not args.resume and (bank_path.exists() or metadata_path.exists()):
        raise FileExistsError('use a new output directory, or --resume for an incomplete collection')
    if args.resume and not metadata_path.exists():
        raise FileNotFoundError('cannot resume without metadata.json')
    if args.device == 'cpu':
        torch.set_num_threads(4)
    manifest_bytes = Path(args.manifest).read_bytes()
    rows = json.loads(manifest_bytes)['splits'][args.split][:args.prompts]
    if len(rows) < args.prompts or args.prompts < 1 or args.samples < 1:
        raise ValueError('insufficient prompts or invalid sample counts')
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype='auto').to(args.device).eval()
    effective_args = {k: v for k, v in vars(args).items() if k != 'resume'}
    metadata = {'args': effective_args, 'model_commit': getattr(model.config, '_commit_hash', None),
                'tokenizer_commit': tokenizer.init_kwargs.get('_commit_hash'),
                'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
                'torch': torch.__version__, 'transformers': transformers.__version__,
                'python': platform.python_version(), 'prompt_ids': [r['id'] for r in rows],
                'collection_completed': False, 'collection_seconds': 0.0}
    completed = set()
    if args.resume:
        previous = json.loads(metadata_path.read_text())
        if previous['collection_completed']:
            raise ValueError('collection is already complete')
        for key in ('args', 'model_commit', 'manifest_sha256', 'torch', 'transformers', 'prompt_ids'):
            if previous[key] != metadata[key]:
                raise ValueError(f'cannot resume: {key} changed')
        if bank_path.exists():
            for line in bank_path.read_text().splitlines():
                item = json.loads(line)
                key = (item['prompt_id'], item['sample_index'])
                if key in completed or item['prompt_id'] not in metadata['prompt_ids'] or not 0 <= item['sample_index'] < args.samples:
                    raise ValueError('invalid or duplicate existing bank record')
                completed.add(key)
        metadata = previous
    def save_metadata():
        temporary = metadata_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(metadata, indent=2) + '\n')
        temporary.replace(metadata_path)
    save_metadata()
    previous_seconds = metadata['collection_seconds']
    start = time.perf_counter()
    with bank_path.open('a' if args.resume else 'w') as out:
        for row in tqdm(rows, desc='Prompts'):
            prompt = ('Solve this math problem. End with a final line formatted exactly "#### <number>".\n\n'
                      + row['question'])
            rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                                      add_generation_prompt=True, enable_thinking=False)
            input_ids = tokenizer(rendered, return_tensors='pt').input_ids.to(args.device)
            for index in tqdm(range(args.samples), desc='Rollouts', leave=False):
                if (row['id'], index) in completed:
                    continue
                seed = sample_seed(row['id'], index, args.seed)
                torch.manual_seed(seed)
                if args.device == 'cuda':
                    torch.cuda.manual_seed_all(seed)
                with torch.inference_mode():
                    ids = model.generate(input_ids, do_sample=True, temperature=args.temperature, top_p=args.top_p,
                                         max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.eos_token_id)[0, input_ids.shape[1]:]
                generated = ids.tolist()
                truncated = len(generated) == args.max_new_tokens and (not generated or generated[-1] != tokenizer.eos_token_id)
                record = {'prompt_id': row['id'], 'sample_index': index, 'seed': seed,
                          'text': tokenizer.decode(generated, skip_special_tokens=True),
                          'token_ids': generated, 'generated_tokens': len(generated), 'truncated': truncated}
                out.write(json.dumps(record, ensure_ascii=False) + '\n')
                out.flush()
                metadata['collection_seconds'] = previous_seconds + time.perf_counter() - start
                save_metadata()
    metadata['collection_seconds'] = previous_seconds + time.perf_counter() - start
    metadata['collection_completed'] = True
    metadata['bank_sha256'] = hashlib.sha256(bank_path.read_bytes()).hexdigest()
    save_metadata()
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
