"""GPU gate: compare actual HF generation scores with raw teacher-forced logits.
Run from repository root; writes a receipt only after the real pinned model is tested.
"""
import argparse
import json
from pathlib import Path
import torch
from sampling_contract import TRAIN_SAMPLING, chosen_logprobs, compare_chosen_logprobs

MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
ROOT = Path('research/rollout-infra-v2')


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-dir', default='research/models/huggingface')
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    receipt = ROOT / 'sampling_preflight.json'
    receipt.unlink(missing_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required for the real-model gate')
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=args.cache_dir, local_files_only=args.local_files_only)
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, cache_dir=args.cache_dir, local_files_only=args.local_files_only, torch_dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
    questions = ['What is 7 times 13?', 'Find the smallest positive integer divisible by both 18 and 24. Explain briefly.', 'Compute 3^4 minus 7.', 'Solve for x: 5x + 11 = 36.']
    prefix = 'Solve the following problem. End with a separate line in the exact format #### followed by the numerical answer.\n\n'
    prompts = [tok.apply_chat_template([{'role':'user','content':prefix+q}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for q in questions]
    enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
    width = enc.input_ids.shape[1]
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    rows = []
    with torch.inference_mode():
        for seed in (1234, 5678):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            out = model.generate(**enc, **TRAIN_SAMPLING, max_new_tokens=64, pad_token_id=tok.pad_token_id, return_dict_in_generate=True, output_scores=True)
            for i in range(len(prompts)):
                ids = out.sequences[i, width:]
                length = len(ids)
                for j, token in enumerate(ids.tolist()):
                    if token in eos_ids:
                        length = j + 1
                        break
                ids = ids[:length]
                p = enc.input_ids[i][enc.attention_mask[i].bool()]
                assert p.tolist() == tok.encode(prompts[i], add_special_tokens=False)
                seq = torch.cat([p, ids])[None, :]
                raw = model(input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False).logits[0, len(p)-1:len(p)+length-1]
                gen = torch.stack([s[i] for s in out.scores[:length]])
                stats = compare_chosen_logprobs(chosen_logprobs(gen, ids), chosen_logprobs(raw, ids))
                rows.append({'seed': seed, 'prompt_index':i, **stats})
    result = {'model':MODEL, 'revision':REVISION, 'sampling':TRAIN_SAMPLING,
              'gpu':torch.cuda.get_device_name(), 'dtype':'bfloat16', 'rows':rows,
              'all_passed':all(r['passed'] for r in rows)}
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result, indent=2))
    if not result['all_passed']:
        raise SystemExit('STOP: generation/scoring mismatch. Do not train.')

if __name__ == '__main__':
    main()
