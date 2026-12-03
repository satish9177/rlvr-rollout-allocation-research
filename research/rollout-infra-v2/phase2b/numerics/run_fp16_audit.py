"""Freeze inputs, generate, score identical tokens, or publish the completed fresh audit."""

import argparse
import asyncio
from importlib import metadata
from pathlib import Path

from fp16_audit_core import (
    CAP, MAX_ERROR, MEAN_ERROR, ROOT, TABLE, VERSION, arithmetic_diagnostic,
    checked_artifact, fresh_prompts, fresh_waves, original_wave, smoke_wave, token_match,
)
from common import MANIFEST, digest, load_json, load_packet, protocol, runtime_pins, verify_model, write_json
from engines import Completion, checked_completion, open_engine
from score_backend_audits import check_audit

ENGINES = ('hf', 'vllm')
HISTORY = ROOT / 'phase2a' / 'qualia_results'
PLAN_DIGEST = '2df364f0936b1a528af38d8889c46f35057dbed2622a697b6dde35dca86da311'


def plan_inputs(args, plan, packet):
    verify_model(args.model_dir, plan['models'][packet['model_key']])
    from transformers import AutoTokenizer
    from rollout_policy import prompt_tokens

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    manifest = load_json(MANIFEST)
    if digest(manifest) != plan['manifest_sha256_canonical_json']:
        raise ValueError('Development manifest hash changed')
    if metadata.version('transformers') != runtime_pins('hf')['transformers']:
        raise ValueError('Prompt preparation requires the pinned tokenizer runtime')
    prompts = fresh_prompts(manifest, packet, lambda question: prompt_tokens(tokenizer, question), plan['max_prompt_tokens'])
    fresh = fresh_waves(prompts)
    config = {'version': VERSION, 'phase2a_workload_sha256': packet['workload_sha256'],
              'max_error': MAX_ERROR, 'mean_error': MEAN_ERROR, 'prompts': prompts,
              'waves': {'smoke': smoke_wave(next(iter(fresh.values()))),
                        'original-regenerated': original_wave(packet, plan), **fresh}}
    if digest(config) != PLAN_DIGEST:
        raise ValueError('Prepared inputs differ from predeclared audit plan')
    path = args.out / 'audit-plan.json'
    checked_artifact(path, {'version': VERSION, 'config_sha256': PLAN_DIGEST}, config)
    print(f'Frozen audit plan: {PLAN_DIGEST}', flush=True)


def read_config(directory):
    path = directory / 'audit-plan.json'
    config = checked_artifact(path, {'version': VERSION, 'config_sha256': PLAN_DIGEST})
    if config is None or digest(config) != PLAN_DIGEST:
        raise ValueError('Missing or changed predeclared audit plan')
    return config


def pinned_versions(engine):
    versions = {name: metadata.version(name) for name in runtime_pins(engine)}
    if versions != runtime_pins(engine):
        raise ValueError(f'Package pins changed: {versions}')
    return versions


def verify_a100():
    import torch

    if torch.cuda.device_count() != 1 or 'A100' not in torch.cuda.get_device_name(0):
        raise ValueError('Use exactly one visible A100')
    p = torch.cuda.get_device_properties(0)
    if p.total_memory < 75 * 1024**3:
        raise ValueError('Use an 80 GB A100')
    return {'gpu': p.name, 'total_memory': p.total_memory, 'torch': str(torch.__version__),
            'cuda': torch.version.cuda}


def identity(config, engine, wave):
    return {'version': VERSION, 'config_sha256': digest(config), 'engine': engine,
            'wave': wave, 'dtype': 'float16'}


def wave_rows(engine, wave, packet):
    requests = wave['requests']
    results = engine.generate([req['prompt_token_ids'] for req in requests],
                              [req['requested_seed'] for req in requests], wave['cap'], fixed=False, audit=True)
    rows = []
    for request, result in zip(requests, results, strict=True):
        checked_completion(result, wave['cap'], fixed=False, eos_ids=packet['eos_token_ids'], audit=True)
        rows.append({**request, 'token_ids': list(result.token_ids), 'finish': result.finish,
                     'selected_logprobs': list(result.logprobs)})
    return rows


def validate_rows(rows, wave, packet):
    for row, request in zip(rows, wave['requests'], strict=True):
        if any(row[key] != value for key, value in request.items()):
            raise ValueError('Trajectory request alignment changed')
        checked_completion(Completion(tuple(row['token_ids']), row['finish'], tuple(row['selected_logprobs'])),
                           wave['cap'], fixed=False, eos_ids=packet['eos_token_ids'], audit=True)


def committed_waves(config, engine, packet, out):
    waves = {}
    for key, wave in config['waves'].items():
        raw = checked_artifact(out / f'raw-{engine}-{key}.json', identity(config, engine, key))
        if raw is not None:
            validate_rows(raw['rows'], wave, packet)
            waves[key] = raw
    return waves


def generate(args, plan, packet, config):
    from tqdm import tqdm

    engine_name = args.engine
    hardware = verify_a100()
    pins = pinned_versions(engine_name)
    committed = committed_waves(config, engine_name, packet, args.out)
    for row in committed.values():
        if (row['hardware'], row['pins']) != (hardware, pins):
            raise ValueError('Cannot mix runtime builds or device classes in a resumed generation lane')
    todo = [key for key in config['waves'] if key not in committed and (not args.smoke_only or key == 'smoke')]
    if not todo:
        return
    verify_model(args.model_dir, plan['models'][packet['model_key']])
    engine = open_engine(engine_name, args.model_dir, 'float16', 'cuda', packet, plan)
    try:
        for key in tqdm(todo, desc=f'{engine_name} generation waves'):
            wave = config['waves'][key]
            rows = wave_rows(engine, wave, packet)
            raw = {'hardware': hardware, 'pins': pins, 'hf_wave_seed': wave['requests'][0]['requested_seed'],
                   'rows': rows}
            checked_artifact(args.out / f'raw-{engine_name}-{key}.json', identity(config, engine_name, key), raw)
    finally:
        engine.close()


def saved_original(engine, packet, plan, wave):
    original = load_json(HISTORY / f'{engine}-fp16' / 'full' / 'selected_logprobs.json')
    check_audit(original, packet, plan)
    if (original['engine'], original['dtype'], original['device']) != (engine, 'float16', 'cuda'):
        raise ValueError('Unexpected historical engine run')
    historical = load_json(HISTORY / 'backend-audit-fp16-2engine' / 'backend_scores.json')
    if historical['workload_sha256'] != packet['workload_sha256'] or historical['dtype'] != 'float16':
        raise ValueError('Unexpected historical score report')
    rows = original['rows']
    validate_rows(rows, wave, packet)
    for generation, score in zip(rows, historical['engines'][engine]['rows'], strict=True):
        if any(generation[key] != score[key] for key in generation):
            raise ValueError('Historical generation and score report disagree on the original trajectory')
    return rows, historical['engines'][engine]['rows']


def score_row(model, row):
    from rollout_policy import score_response
    from sampling_contract import compare_chosen_logprobs

    prompt, tokens = row['prompt_token_ids'], row['token_ids']
    forward, _ = score_response(model, prompt, tokens)
    old = forward.new_tensor(row['selected_logprobs'])
    stats = compare_chosen_logprobs(old, forward, max_tol=MAX_ERROR, mean_tol=MEAN_ERROR)
    previous, current = old.tolist(), forward.tolist()
    arithmetic = arithmetic_diagnostic(previous, current)
    worst = arithmetic['worst_token_index']
    # grpo_update computes the subtraction in FP32 and casts log-ratios to FP64.
    update_delta = (forward - old).double()
    actual_ratio = update_delta.exp()
    independent_ratio = update_delta.new_tensor(current).sub(update_delta.new_tensor(previous)).exp()
    result = {**row, **stats, **arithmetic, 'forward_logprobs': current,
              'training_arithmetic_max_ratio_delta': (actual_ratio - independent_ratio).abs().max().item(),
              'worst_token_id': tokens[worst], 'worst_old_logprob': previous[worst],
              'worst_forward_logprob': current[worst]}
    if not stats['passed']:
        again, _ = score_response(model, prompt, tokens)
        result['teacher_repeat'] = arithmetic_diagnostic(current, again.tolist())
        result['teacher_repeat_logprobs'] = again.tolist()
    return result


def score(args, plan, packet, config):
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM
    from grpo_update import assert_deterministic_forward

    hardware = verify_a100()
    pins = pinned_versions('hf')
    raw = {engine: committed_waves(config, engine, packet, args.out) for engine in ENGINES}
    keys = ['smoke'] if args.smoke_only else list(config['waves']) + ['original-stored']
    work = []
    for key in keys:
        for engine in ENGINES:
            archived, comparison = None, None
            if key in ('original-stored', 'original-regenerated'):
                archived, comparison = saved_original(engine, packet, plan, config['waves']['original-regenerated'])
            if key == 'original-stored':
                rows = archived
            elif key in raw[engine]:
                rows = raw[engine][key]['rows']
            elif not args.smoke_only and args.allow_partial and key.startswith('fresh-'):
                continue
            else:
                raise ValueError(f'Missing raw wave: {engine}/{key}')
            stamp = {**identity(config, engine, key), 'input_sha256': digest(rows),
                     'teacher_hardware': hardware, 'teacher_pins': pins}
            path = args.out / f'score-{engine}-{key}.json'
            if checked_artifact(path, stamp) is None:
                work.append((key, rows, archived, comparison, path, stamp))
    if not work:
        return
    verify_model(args.model_dir, plan['models'][packet['model_key']])
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.float16, attn_implementation='sdpa', local_files_only=True,
        trust_remote_code=False, use_safetensors=True,
    ).to('cuda').train()
    assert_deterministic_forward(model)
    with torch.no_grad():
        for key, rows, archived, comparison, path, stamp in tqdm(work, desc='HF training-forward waves'):
            results = [score_row(model, row) for row in rows]
            if key == 'original-stored':
                for result, previous in zip(results, comparison, strict=True):
                    result['archived_teacher_vs_replay'] = arithmetic_diagnostic(previous['forward_logprobs'], result['forward_logprobs'])
                    result['prior_gate_passed'] = previous['passed']
                    result['prior_max_abs_diff'] = previous['max_abs_diff']
            elif key == 'original-regenerated':
                for result, previous in zip(results, archived, strict=True):
                    result['original_token_match'] = token_match(previous['token_ids'], result['token_ids'])
                    if result['original_token_match']['same_tokens']:
                        result['archived_backend_vs_regenerated'] = arithmetic_diagnostic(previous['selected_logprobs'], result['selected_logprobs'])
            checked_artifact(path, stamp, results)


def summarize(out, config):
    records, ids, summary = [], [], {}
    for engine in ENGINES:
        fresh_expected = fresh_scored = 0
        sections = {'fresh': [], 'original-stored': [], 'original-regenerated': [], 'smoke': []}
        for key, wave in {**config['waves'], 'original-stored': config['waves']['original-regenerated']}.items():
            section = 'fresh' if key.startswith('fresh-') else key
            path = out / f'score-{engine}-{key}.json'
            if section == 'fresh':
                fresh_expected += len(wave['requests'])
            if not path.exists():
                continue
            stamp = load_json(path)['identity']
            if any(stamp[k] != v for k, v in identity(config, engine, key).items()):
                raise ValueError(f'Score file identity mismatch: {path}')
            rows = checked_artifact(path, stamp)
            for row, request in zip(rows, wave['requests'], strict=True):
                if any(row[k] != v for k, v in request.items()):
                    raise ValueError(f'Score file request mismatch: {path}')
                if section == 'fresh':
                    fresh_scored += 1
                    records.append({'engine': engine, 'seed': wave['seed'], 'prompt_id': row['question_id'],
                                    'draw': row['draw'], 'n_tokens': row['tokens'], 'max_error': row['max_abs_diff'],
                                    'mean_error': row['mean_abs_diff'], 'passed': row['passed']})
                    ids.append(f'{VERSION}:{engine}:{wave["seed"]}:{row["question_id"]}:{row["draw"]}')
                sections[section].append({k: row[k] for k in ('question_id', 'draw', 'tokens', 'max_abs_diff', 'mean_abs_diff', 'passed', 'worst_token_index')})
        summary[engine] = {'fresh_expected': fresh_expected, 'fresh_scored': fresh_scored,
                           'fresh_gate': ('incomplete' if fresh_expected != fresh_scored else
                                          'pass' if all(r['passed'] for r in sections['fresh']) else 'fail'),
                           'sections': sections}
    return summary, records, ids


async def publish(records, ids):
    import qualia

    print(await qualia.table(TABLE, title='FP16 fresh-prompt selected-token score audit').write(records, row_ids=ids), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'generate', 'score', 'summarize', 'publish'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--workload', type=Path)
    parser.add_argument('--engine', choices=ENGINES)
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    if args.stage in ('summarize', 'publish'):
        summary, records, ids = summarize(args.out, read_config(args.out))
        write_json(args.out / 'summary.json', summary)
        print({e: (val['fresh_gate'], val['fresh_scored'], val['fresh_expected']) for e, val in summary.items()}, flush=True)
        if args.stage == 'publish':
            if any(v['fresh_gate'] == 'incomplete' for v in summary.values()) and not args.allow_partial:
                parser.error('Refusing to publish an incomplete fresh population; use --allow-partial explicitly')
            if not records:
                parser.error('No fresh rows to publish')
            asyncio.run(publish(records, ids))
        return
    if args.model_dir is None or args.workload is None or (args.stage == 'generate' and args.engine is None):
        parser.error('Provide --model-dir, --workload, and --engine for generation')
    args.model_dir = args.model_dir.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = protocol()
    packet = load_packet(args.workload, plan)
    if packet['model_key'] != 'primary':
        parser.error('This audit is frozen to the Phase 2A primary checkpoint')
    if args.stage == 'prepare':
        plan_inputs(args, plan, packet)
        return
    config = read_config(args.out)
    if config['phase2a_workload_sha256'] != packet['workload_sha256']:
        raise ValueError('Workload changed since predeclaration')
    {'generate': generate, 'score': score}[args.stage](args, plan, packet, config)


if __name__ == '__main__':
    main()
