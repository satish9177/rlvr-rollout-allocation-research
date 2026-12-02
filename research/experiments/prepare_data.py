#!/usr/bin/env python3
"""Create deterministic, disjoint GSM8K train/validation/test manifests."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='research/data/gsm8k')
    parser.add_argument('--output', default='research/data/gsm8k/manifests.json')
    args = parser.parse_args()
    root = Path(args.data_dir)
    manifests = {'source_sha256': {}, 'splits': {'train': [], 'calibration': [], 'validation': [], 'test': []}}
    seen = {}
    for origin in ('train', 'test'):
        path = root / f'{origin}.jsonl'
        raw = path.read_bytes()
        manifests['source_sha256'][origin] = digest(raw)
        for line in raw.decode('utf-8').splitlines():
            record = json.loads(line)
            question, answer = record['question'].strip(), record['answer']
            identifier = digest(question.encode('utf-8'))
            if identifier in seen:
                raise ValueError(f'duplicate question {identifier}: {seen[identifier]} and {origin}')
            seen[identifier] = origin
            if '####' not in answer:
                raise ValueError(f'missing GSM8K answer marker for {identifier}')
            bucket = int(identifier[:8], 16) % 10
            split = 'test' if origin == 'test' else ('validation' if bucket == 0 else 'calibration' if bucket == 1 else 'train')
            manifests['splits'][split].append({'id': identifier, 'question': question, 'answer': answer})
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(manifests, ensure_ascii=False, indent=2) + '\n')
    print('sources:', manifests['source_sha256'])
    print('split sizes:', {name: len(rows) for name, rows in manifests['splits'].items()})
    print('manifest sha256:', digest(Path(args.output).read_bytes()))


if __name__ == '__main__':
    main()
