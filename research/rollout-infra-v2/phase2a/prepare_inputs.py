"""Verify pinned model files and build the shared offline Phase 2A prompt packet."""

import argparse
from pathlib import Path
import sys

from common import MANIFEST, V2, digest, load_json, protocol, verify_model, write_json


def make_packet(plan, manifest, model_key, tokenizer, eos_ids):
    sys.path.insert(0, str(V2))
    from rollout_policy import prompt_tokens

    wanted = plan['warmup_questions'] + plan['benchmark_questions']
    candidates = sorted(manifest['splits']['train'], key=lambda row: digest([plan['version'], row['id']]))
    selected = []
    for row in candidates:
        tokens = list(prompt_tokens(tokenizer, row['question']))
        if 0 < len(tokens) <= plan['max_prompt_tokens']:
            selected.append({'id': row['id'], 'token_ids': tokens, 'answer': row['answer'], 'level': row['level']})
            if len(selected) == wanted:
                break
    if len(selected) != wanted:
        raise ValueError('Frozen manifest has too few eligible questions')
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None or not eos_ids:
        raise ValueError('Pinned tokenizer must define padding and termination tokens')
    split = plan['warmup_questions']
    packet = {
        'model_key': model_key, 'protocol_sha256': digest(plan), 'manifest_sha256': digest(manifest),
        'pad_token_id': pad, 'eos_token_ids': sorted(eos_ids),
        'warmup': selected[:split], 'questions': selected[split:],
    }
    return {**packet, 'workload_sha256': digest(packet)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-key', choices=('primary', 'control'), default='primary')
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--download', action='store_true', help='Fetch missing pinned files from Hugging Face')
    parser.add_argument('--out', required=True, type=Path, help='New workload JSON path')
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('--out must name a new file')
    plan = protocol()
    model = plan['models'][args.model_key]
    manifest = load_json(MANIFEST)
    if digest(manifest) != plan['manifest_sha256_canonical_json']:
        raise ValueError('The Version 1 development manifest differs from the frozen Phase 2A input')
    if args.download:
        from huggingface_hub import snapshot_download

        snapshot_download(model['id'], revision=model['revision'], local_dir=args.model_dir,
                          allow_patterns=list(model['files']))
    verify_model(args.model_dir, model)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    eos = load_json(args.model_dir / 'generation_config.json')['eos_token_id']
    packet = make_packet(plan, manifest, args.model_key, tokenizer, eos if isinstance(eos, list) else [eos])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, packet)
    print(f'{args.out} {packet["workload_sha256"]}', flush=True)


if __name__ == '__main__':
    main()
