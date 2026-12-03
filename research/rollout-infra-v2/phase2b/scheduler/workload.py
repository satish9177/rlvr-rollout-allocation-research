"""Prepare and validate the new development-only tokenized workload."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parents[1]
sys.path[:0] = [str(V2 / 'phase2a'), str(V2), str(V2.parent / 'experiments')]
from common import MANIFEST, digest, load_json, load_packet, protocol, verify_model, write_json


def load_inputs(packet_path, prior_path):
    plan = load_json(HERE / 'plan.json')
    phase2a = protocol()
    prior = load_packet(prior_path, phase2a)
    packet = load_json(packet_path)
    selection = {k: v for k, v in packet.items() if k != 'workload_sha256'}
    if (digest(selection) != packet['workload_sha256'] or digest(plan) != packet['plan_sha256']
            or prior['workload_sha256'] != packet['phase2a_workload_sha256']):
        raise ValueError('Workload provenance mismatch')
    if (len(packet['questions']) != plan['questions'] or len(packet['warmup']) != plan['warmup_questions']):
        raise ValueError('Workload count mismatch')
    manifest, excluded = source(phase2a, prior)
    eligible = {r['id']: r for r in manifest['splits']['train'] if r['id'] not in excluded}
    rows = packet['questions'] + packet['warmup']
    if len({r['id'] for r in rows}) != len(rows) or any(
        r['id'] not in eligible or not 0 < len(r['token_ids']) <= plan['context'] - plan['cap']
        or any(r[k] != eligible[r['id']][k] for k in ('answer', 'level')) for r in rows
    ):
        raise ValueError('Duplicate, ineligible or invalid workload row')
    return plan, packet


def source(phase2a, prior):
    manifest = load_json(MANIFEST)
    if digest(manifest) != phase2a['manifest_sha256_canonical_json'] or prior['model_key'] != 'primary':
        raise ValueError('Wrong manifest or Phase 2A input')
    excluded = {r['id'] for r in prior['questions'] + prior['warmup']}
    excluded.update(r['id'] for split, rows in manifest['splits'].items() if split != 'train' for r in rows)
    return manifest, excluded


def prompt_tokens(tokenizer, question):
    prompt = ('Solve the following problem. End with a separate line in the exact format '
              '#### followed by the numerical answer.\n\n')
    return tokenizer.apply_chat_template([{'role': 'user', 'content': prompt + question}],
                                         tokenize=True, return_dict=False, add_generation_prompt=True,
                                         enable_thinking=False)


def prepare(model_dir, prior_path, out):
    from transformers import AutoTokenizer
    from verifier import reference_number

    if out.exists():
        raise FileExistsError(out)
    plan = load_json(HERE / 'plan.json')
    phase2a = protocol()
    prior = load_packet(prior_path, phase2a)
    manifest, excluded = source(phase2a, prior)
    verify_model(model_dir, phase2a['models']['primary'])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    questions_by_id = {r['id']: r['question'] for r in manifest['splits']['train']}
    if any(prompt_tokens(tokenizer, questions_by_id[r['id']]) != r['token_ids']
           for r in prior['questions'] + prior['warmup']):
        raise ValueError('Tokenizer or formatter diverges from exact Phase 2A token IDs')
    rows = sorted((r for r in manifest['splits']['train'] if r['id'] not in excluded),
                  key=lambda r: digest([plan['version'], r['id']]))
    selected = []
    total = plan['warmup_questions'] + plan['questions']
    for row in rows:
        ids = prompt_tokens(tokenizer, row['question'])
        if 0 < len(ids) <= plan['context'] - plan['cap']:
            reference_number(row['answer'])
            selected.append(dict(id=row['id'], token_ids=list(ids), answer=row['answer'], level=row['level']))
        if len(selected) == total:
            break
    if len(selected) != total:
        raise ValueError('Insufficient eligible workload')
    n = plan['warmup_questions']
    packet = dict(warmup=selected[:n], questions=selected[n:], plan_sha256=digest(plan),
                  phase2a_workload_sha256=prior['workload_sha256'], eos=prior['eos_token_ids'])
    write_json(out, dict(**packet, workload_sha256=digest(packet)))
    load_inputs(out, prior_path)
    print(f'{out}: {digest(packet)}; {len(selected) - n} development rows plus {n} disjoint warm-ups')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.model, args.prior, args.out)
