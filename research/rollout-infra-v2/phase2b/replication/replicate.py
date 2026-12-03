"""Independent frozen FP16 vLLM selected-token replication, with wave receipts."""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'numerics'))
from fp16_audit_core import CAP, MAX_ERROR, MEAN_ERROR, checked_artifact
from common import MANIFEST, digest, load_json, load_packet, protocol, seed, verify_model, write_json
from engines import open_engine
from run_fp16_audit import pinned_versions, score_row, validate_rows, verify_a100, wave_rows

VERSION = 'fp16-replication-v1'
SEEDS = (41047, 92111)
PLAN_SHA256 = '4a9178c10a35ae2aee6a3ba3ecbc08bdfb7fbe72bcc5a01905807e1534fec19d'


def prepare(args, plan, packet):
    from rollout_policy import prompt_tokens
    from transformers import AutoTokenizer

    pinned_versions('vllm')
    verify_model(args.model, plan['models'][packet['model_key']])
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    prior = load_json(args.audit_plan)['payload']['prompts']
    schedule = load_json(args.schedule_packet)
    blocked = packet['warmup'] + packet['questions'] + prior + schedule['warmup'] + schedule['questions']
    ids = {r['id'] for r in blocked}
    tokens = {tuple(r['token_ids']) for r in blocked}
    manifest = load_json(MANIFEST)
    assert digest(manifest) == plan['manifest_sha256_canonical_json']
    selected = []
    for row in sorted(manifest['splits']['train'], key=lambda r: digest([VERSION, r['id']])):
        if row['id'] in ids:
            continue
        rendered = tuple(prompt_tokens(tokenizer, row['question']))
        if rendered in tokens or not 0 < len(rendered) <= plan['max_prompt_tokens']:
            continue
        ids.add(row['id'])
        tokens.add(rendered)
        selected.append({'id': row['id'], 'tokens': rendered})
        if len(selected) == 18:
            break
    if len(selected) != 18:
        raise ValueError('Too few eligible disjoint prompts')

    def wave(rows, trial_seed, cap):
        return {'cap': cap, 'requests': [
            {'question_id': r['id'], 'draw': 0, 'prompt_token_ids': list(r['tokens']),
             'requested_seed': seed(VERSION, trial_seed, r['id'])} for r in rows]}

    waves = {'smoke': wave(selected[:2], 0, 8)}
    for run_seed in SEEDS:
        for i in range(2):
            waves[f'{run_seed}-{i}'] = wave(selected[2 + 8*i:10 + 8*i], run_seed, CAP)
    config = {'version': VERSION, 'protocol_sha256': digest(plan), 'workload_sha256': packet['workload_sha256'],
              'max_error': MAX_ERROR, 'mean_error': MEAN_ERROR, 'waves': waves}
    assert not (args.out / 'plan.json').exists()
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / 'plan.json', {'config': config, 'sha256': digest(config)})
    print('Replication plan:', digest(config), flush=True)


def artifact_id(config, key):
    return {'experiment': VERSION, 'config_sha256': digest(config), 'wave': key}


def generate(args, plan, packet, config):
    from tqdm import tqdm

    hardware = verify_a100()
    pins = pinned_versions('vllm')
    verify_model(args.model, plan['models'][packet['model_key']])
    engine = open_engine('vllm', args.model, 'float16', 'cuda', packet, plan)
    try:
        for key, wave in tqdm(config['waves'].items(), desc='Replication generation waves'):
            if args.smoke != (key == 'smoke'):
                continue
            path = args.out / f'raw-{key}.json'
            identity = artifact_id(config, key)
            prior = checked_artifact(path, identity)
            if prior is None:
                raw = {'hardware': hardware, 'pins': pins, 'rows': wave_rows(engine, wave, packet)}
                checked_artifact(path, identity, raw)
            else:
                validate_rows(prior['rows'], wave, packet)
                assert prior['hardware'] == hardware and prior['pins'] == pins
    finally:
        engine.close()


def score(args, plan, packet, config):
    import torch
    from grpo_update import assert_deterministic_forward
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM

    hardware, pins = verify_a100(), pinned_versions('hf')
    verify_model(args.model, plan['models'][packet['model_key']])
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, attn_implementation='sdpa',
                                               use_safetensors=True, local_files_only=True).to('cuda').train()
    assert_deterministic_forward(model)
    with torch.no_grad():
        for key, wave in tqdm(config['waves'].items(), desc='Replication forward waves'):
            if args.smoke != (key == 'smoke'):
                continue
            identity = artifact_id(config, key)
            raw = checked_artifact(args.out / f'raw-{key}.json', identity)
            if raw is None:
                raise ValueError(f'Missing generation wave: {key}')
            validate_rows(raw['rows'], wave, packet)
            checked_artifact(args.out / f'score-{key}.json', identity,
                             {'hardware': hardware, 'pins': pins, 'input_sha256': digest(raw['rows']),
                              'rows': [score_row(model, row) for row in raw['rows']]})


async def publish(args, config):
    import qualia

    rows = []
    for key in config['waves']:
        if key == 'smoke':
            continue
        scored = checked_artifact(args.out / f'score-{key}.json', artifact_id(config, key))
        for row in scored['rows']:
            rows.append({'engine': 'vllm', 'seed': int(key.split('-')[0]), 'prompt_id': row['question_id'],
                         'n_tokens': len(row['token_ids']), 'max_error': row['max_abs_diff'],
                         'mean_error': row['mean_abs_diff'], 'passed': row['passed']})
    assert len(rows) == 32 and len({(r['seed'], r['prompt_id']) for r in rows}) == 32
    summary = {'plan_sha256': digest(config), 'trajectories': len(rows), 'passed': sum(r['passed'] for r in rows),
               'worst_max_error': max(r['max_error'] for r in rows), 'worst_mean_error': max(r['mean_error'] for r in rows),
               'per_seed_passed': {str(s): sum(r['passed'] for r in rows if r['seed'] == s) for s in SEEDS}}
    write_json(args.out / 'summary.json', summary)
    print(summary, flush=True)
    receipt = await qualia.table('v2-fp16-replication-20261203', title='Independent FP16 vLLM score replication').write(
        rows, row_ids=[f"{r['seed']}:{r['prompt_id']}" for r in rows])
    print(receipt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'generate', 'score', 'publish'))
    for label in ('model', 'packet', 'out', 'audit-plan', 'schedule-packet'):
        parser.add_argument(f'--{label}', type=Path, required=label in ('model', 'packet', 'out'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    plan = protocol()
    packet = load_packet(args.packet, plan)
    if args.stage == 'prepare':
        return prepare(args, plan, packet)
    data = load_json(args.out / 'plan.json')
    config = data['config']
    assert data['sha256'] == digest(config) == PLAN_SHA256 and config['version'] == VERSION
    assert config['protocol_sha256'] == digest(plan) and config['workload_sha256'] == packet['workload_sha256']
    assert (config['max_error'], config['mean_error']) == (MAX_ERROR, MEAN_ERROR)
    if args.stage == 'publish':
        return asyncio.run(publish(args, config))
    {'generate': generate, 'score': score}[args.stage](args, plan, packet, config)


if __name__ == '__main__':
    main()
