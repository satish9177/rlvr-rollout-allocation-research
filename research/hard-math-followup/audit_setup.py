#!/usr/bin/env python3
"""Step 2 audit: Qwen3-1.7B chat template, thinking mode, EOS handling, and verifier."""
import asyncio
import json
import sys
from pathlib import Path

import qualia
from transformers import AutoTokenizer, GenerationConfig

sys.path.insert(0, str(Path('research/experiments').resolve()))
from verifier import response_number, verify

MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
CACHE = 'research/models/huggingface'
PROMPT = 'Solve the following problem. End with a separate line in the exact format #### followed by the numerical answer.\n\n'


def main():
    out_dir = Path('research/hard-math-followup')
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE, local_files_only=True)
    gcfg = GenerationConfig.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE, local_files_only=True)
    eos_ids = sorted(gcfg.eos_token_id if isinstance(gcfg.eos_token_id, list) else [gcfg.eos_token_id])
    think_open = int(tok.convert_tokens_to_ids('<think>'))
    think_close = int(tok.convert_tokens_to_ids('</think>'))

    rendered_no_think = tok.apply_chat_template(
        [{'role': 'user', 'content': PROMPT + 'What is 2 + 2?'}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    rendered_think = tok.apply_chat_template(
        [{'role': 'user', 'content': PROMPT + 'What is 2 + 2?'}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    precloses_think = rendered_no_think.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n')

    smoke_rows = [json.loads(line) for line in Path('research/hard-math/smoke/bank.jsonl').read_text().splitlines() if line]
    manifest = json.loads(Path('research/hard-math/manifest.json').read_text())
    refs = {r['id']: r['answer'] for r in manifest['splits']['smoke']}

    smoke_think_hits = sum((think_open in r['token_ids'] or think_close in r['token_ids']) for r in smoke_rows)
    smoke_parsed = [r for r in smoke_rows if r['parsed']]
    smoke_trunc = [r for r in smoke_rows if r['truncated']]
    smoke_parsed_eos_ok = sum(r['token_ids'][-1] in eos_ids for r in smoke_parsed)
    smoke_trunc_eos_hits = sum(r['token_ids'][-1] in eos_ids for r in smoke_trunc)
    smoke_trunc_with_marker = sum(
        ('####' in r['text'] or '\\boxed' in r['text'] or 'Final Answer' in r['text'])
        for r in smoke_trunc
    )
    smoke_verifier_exact_match = sum(
        (r['parsed'] == (response_number(r['text']) is not None))
        and (int(r['correct']) == verify(r['text'], refs[r['prompt_id']]))
        for r in smoke_rows
    )

    gsm_rows = [json.loads(line) for line in Path('research/validation/main/bank.jsonl').read_text().splitlines() if line]
    gsm_unparsed = [r for r in gsm_rows if not r['parsed']]
    gsm_unparsed_non_trunc = [r for r in gsm_unparsed if not r['truncated']]
    gsm_bold_answer_unparsed = sum(
        ('**Answer:**' in r['text'] or '#### Final Answer:' in r['text'])
        for r in gsm_unparsed_non_trunc
    )

    record = {
        'model': MODEL,
        'revision': REVISION,
        'precloses_think_block': bool(precloses_think),
        'eos_token_ids': eos_ids,
        'smoke_sample_count': len(smoke_rows),
        'smoke_think_token_hits': int(smoke_think_hits),
        'smoke_parsed_count': len(smoke_parsed),
        'smoke_parsed_eos_terminated': int(smoke_parsed_eos_ok),
        'smoke_truncated_count': len(smoke_trunc),
        'smoke_truncated_eos_hits': int(smoke_trunc_eos_hits),
        'smoke_truncated_with_answer_marker': int(smoke_trunc_with_marker),
        'smoke_verifier_recheck_matches': int(smoke_verifier_exact_match),
        'gsm8k_sample_count': len(gsm_rows),
        'gsm8k_unparsed_count': len(gsm_unparsed),
        'gsm8k_unparsed_non_truncated_count': len(gsm_unparsed_non_trunc),
        'gsm8k_bold_or_nested_marker_unparsed': int(gsm_bold_answer_unparsed),
    }

    receipt = asyncio.run(
        qualia.table(
            'rlvr-qwen-audit-2026',
            title='Qwen3 template, EOS, and verifier audit',
        ).write([record], row_ids=['T-7b3b4e3c3f96:setup-audit'])
    )

    full = {
        'record': record,
        'rendered_enable_thinking_false': rendered_no_think,
        'rendered_enable_thinking_true': rendered_think,
        'generation_config_defaults': {
            'do_sample': gcfg.do_sample,
            'temperature': gcfg.temperature,
            'top_p': gcfg.top_p,
            'top_k': gcfg.top_k,
        },
        'table_receipt': receipt,
    }
    (out_dir / 'setup-audit.json').write_text(json.dumps(full, indent=2) + '\n')
    print('AUDIT', json.dumps(record, indent=2), flush=True)
    print('TABLE_RECEIPT', receipt, flush=True)


if __name__ == '__main__':
    main()
