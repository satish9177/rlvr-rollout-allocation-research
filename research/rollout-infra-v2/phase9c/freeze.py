"""Freeze the Phase 9C validation-only boundary requests (the Phase 9A/9B traces are reused unchanged).

Prompts with exact token lengths at the chunked candidates' boundaries, built from a fixed notes passage padded
with a filler word that tokenizes to exactly one token:
  63, 64, 65     C3 allowance (budget 64) with nothing decoding: full prefill, full prefill, chunked
  127, 128, 129  C2 allowance (budget 128): full, full, chunked (and multi-chunk under C3)
  143, 144, 145  the 9-block boundary (9 x 16 = 144) inside a chunked prompt
  255, 256, 257  multi-chunk prompts ending at and across a 16-block boundary
Cap 24, seeds SHA-256 derived from the namespace. No arithmetic data.

Usage: python freeze.py --model MODEL_DIR --out phase9c/validation.json
"""

import argparse
import hashlib
import json
from pathlib import Path

NAMESPACE = 'phase9c-validation'
TARGETS = (63, 64, 65, 127, 128, 129, 143, 144, 145, 255, 256, 257)
CAP = 24
BASE = ('Here are the coordinator notes. The ferry left late on Monday. The garden committee met on Tuesday. '
        'Summarize the notes in one short paragraph.')
FILLER = ' ok'


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256(':'.join(map(str, (NAMESPACE,) + parts)).encode()).digest()[:8], 'big') >> 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)

    def encode(text):
        return tok.apply_chat_template([dict(role='user', content=text)], add_generation_prompt=True, tokenize=True,
                                       enable_thinking=False)
    base = len(encode(BASE))
    requests = []
    for i, target in enumerate(TARGETS):
        text = BASE + FILLER * (target - base)
        ids = encode(text)
        if len(ids) != target:
            raise SystemExit(f'Filler is not one token per repetition: {len(ids)} != {target}')
        requests.append(dict(rid=f'b{target}', text=text, prompt_ids=ids, max_tokens=CAP, seed=seed_of('boundary', i)))
    out = dict(namespace=NAMESPACE, base_tokens=base, targets=list(TARGETS), cap=CAP, requests=requests)
    args.out.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(base_tokens=base, lengths=[len(r['prompt_ids']) for r in requests])))


if __name__ == '__main__':
    main()
