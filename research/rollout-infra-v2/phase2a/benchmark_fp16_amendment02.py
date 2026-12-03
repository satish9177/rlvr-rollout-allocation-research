"""Run a pre-tokenized offline benchmark with fixed request waves and a separate score audit."""

import argparse
from collections import Counter
from importlib.metadata import version
import math
from pathlib import Path
import random
from statistics import median, mean
import sys
from time import perf_counter

from common import V2, digest, encoded, load_packet, protocol, runtime_pins, seed, verify_model, write_json
from engines import checked_completion, open_engine


sys.path.insert(0, str(V2.parent / 'experiments'))
from verifier import response_number, verify


def requests_for(profile, packet, plan, trial):
    questions = packet['questions'][:profile['questions']]
    random.Random(seed(plan['seed'], profile['id'], trial)).shuffle(questions)
    draws = 1 if profile['mode'] == 'fixed' else plan['group_size']
    return [(question, draw) for question in questions for draw in range(draws)]


def nearest_rank(values, proportion):
    return sorted(values)[math.ceil(len(values) * proportion) - 1]


def json_line(handle, record):
    handle.write(encoded(record) + '\n')
    handle.flush()


def run_wave(engine, packet, plan, profile, trial, batch, specs, *, stage, audit=False):
    seeds = [seed(plan['seed'], profile['id'], trial, stage, batch, question['id'], draw) for question, draw in specs]
    prompts = [question['token_ids'] for question, _ in specs]
    fixed = profile['mode'] == 'fixed'
    start = perf_counter()
    results = engine.generate(prompts, seeds, profile['cap'], fixed=fixed, audit=audit)
    seconds = perf_counter() - start
    if len(results) != len(specs):
        raise ValueError('Engine returned a different number of completions from the request wave')
    items = []
    for (question, draw), result, initial_seed in zip(specs, results, seeds, strict=True):
        result = checked_completion(result, profile['cap'], fixed=fixed, eos_ids=packet['eos_token_ids'], audit=audit)
        items.append({
            'question_id': question['id'], 'draw': draw, 'requested_seed': initial_seed,
            'prompt_tokens': len(question['token_ids']), 'token_ids': result.token_ids,
            'completion_tokens': len(result.token_ids), 'finish': result.finish,
            **({'selected_logprobs': result.logprobs} if audit else {}),
        })
    metrics = {'seconds': seconds, 'requests': len(items), 'prompt_tokens': sum(map(len, prompts)),
               'completion_tokens': sum(item['completion_tokens'] for item in items), 'hf_wave_seed': seeds[0]}
    return items, metrics


def run_suite(engine, tokenizer, packet, plan, suite, out):
    trials = []
    with (out / 'batches.jsonl').open('x', encoding='utf-8') as batches, \
            (out / 'requests.jsonl').open('x', encoding='utf-8') as requests:
        for profile in plan['suites'][suite]['profiles']:
            width = profile['batch']
            warm = packet['warmup']
            warm_specs = [(warm[i % len(warm)], i) for i in range(width)]
            _, warmup = run_wave(engine, packet, plan, profile, -1, 0, warm_specs, stage='warmup')
            json_line(batches, {'profile': profile['id'], 'stage': 'warmup', 'trial': -1, 'batch': 0, **warmup})
            for trial in range(plan['suites'][suite]['repeats']):
                specs = requests_for(profile, packet, plan, trial)
                wave_stats, rewards, parsed = [], {}, []
                for start in range(0, len(specs), width):
                    window = specs[start:start + width]
                    batch = start // width
                    fields = {'profile': profile['id'], 'stage': 'measure', 'trial': trial, 'batch': batch}
                    try:
                        items, metrics = run_wave(engine, packet, plan, profile, trial, batch, window, stage='measure')
                    except Exception as error:
                        json_line(batches, {**fields, 'status': 'failed', 'error': str(error),
                                            'requests': [{'question_id': q['id'], 'draw': draw} for q, draw in window]})
                        raise
                    wave_stats.append(metrics)
                    json_line(batches, {**fields, **metrics})
                    for item, (question, _) in zip(items, window, strict=True):
                        if profile['mode'] == 'sample':
                            text = tokenizer.decode(list(item['token_ids']), skip_special_tokens=True)
                            reward, parses = int(verify(text, question['answer'])), response_number(text) is not None
                            item.update(reward=reward, parsed=parses)
                            rewards.setdefault(question['id'], []).append(reward)
                            parsed.append(parses)
                        json_line(requests, {**fields, **item})
                seconds = sum(wave['seconds'] for wave in wave_stats)
                generated = sum(wave['completion_tokens'] for wave in wave_stats)
                if any(len(group) != plan['group_size'] for group in rewards.values()):
                    raise ValueError('A reward group was incompletely collected')
                mixed = sum(0 < sum(group) < len(group) for group in rewards.values()) if rewards else None
                latencies = [wave['seconds'] for wave in wave_stats]
                trials.append({
                    'profile': profile['id'], 'trial': trial, 'seconds': seconds,
                    'request_order_sha256': digest([(q['id'], draw) for q, draw in specs]),
                    'batches': len(wave_stats), 'requests': len(specs),
                    'prompt_tokens': sum(wave['prompt_tokens'] for wave in wave_stats),
                    'completion_tokens': generated, 'completion_tokens_per_second': generated / seconds,
                    'batch_p50_seconds': median(latencies), 'batch_p95_seconds': nearest_rank(latencies, 0.95),
                    'groups': len(rewards) if rewards else None, 'mixed_groups': mixed,
                    'mixed_groups_per_hour': 3600 * mixed / seconds if mixed is not None else None,
                    'group_success_counts': dict(Counter(sum(group) for group in rewards.values())) if rewards else None,
                    'parsed_rate': mean(parsed) if parsed else None,
                })
    return trials


def run_audit(engine, packet, plan):
    config = {'id': 'backend-audit', 'mode': 'sample', 'cap': plan['audit']['cap']}
    specs = [(question, draw) for question in packet['questions'][:plan['audit']['questions']]
             for draw in range(plan['group_size'])]
    outputs, _ = run_wave(engine, packet, plan, config, 0, 0, specs, stage='audit', audit=True)
    for result, (question, _) in zip(outputs, specs, strict=True):
        result['prompt_token_ids'] = question['token_ids']
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', choices=('hf', 'vllm', 'sglang'), required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--workload', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--suite', choices=('full', 'smoke'), required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--dtype', choices=('bfloat16', 'float16', 'float32'), default='bfloat16')
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    status = {'status': 'running', 'stage': 'setup'}
    write_json(args.out / 'status.json', status)
    engine = None
    try:
        plan = protocol()
        packet = load_packet(args.workload, plan)
        if args.suite == 'full' and (packet['model_key'] != 'primary' or args.dtype not in (plan['benchmark_dtype'], 'float16')
                                    or args.device != 'cuda'):
            raise ValueError('The full suite requires the primary checkpoint and CUDA BF16 (or FP16 under amendment 02)')
        model = plan['models'][packet['model_key']]
        verify_model(args.model_dir, model)
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.model_dir / 'tokenizer.json'))
        engine_package = {'hf': 'transformers'}.get(args.engine, args.engine)
        pins = runtime_pins(args.engine)
        runtime = {name: version(name) for name in {engine_package, 'torch', 'tokenizers', 'transformers'}}
        for name, actual in runtime.items():
            if actual.split('+', 1)[0] != pins[name]:
                raise ValueError(f'{name} version {actual} differs from frozen pin {pins[name]}')
        meta = {
            'engine': args.engine, 'engine_version': runtime[engine_package], 'torch_version': runtime['torch'],
            'tokenizers_version': runtime['tokenizers'], 'transformers_version': runtime['transformers'],
            'device': args.device, 'dtype': args.dtype, 'suite': args.suite, 'model': model['id'],
            'revision': model['revision'], 'workload_sha256': packet['workload_sha256'], 'protocol_sha256': digest(plan),
            'prefix_cache': False, 'tensor_parallel': 1, 'context_limit': plan['context_limit'],
            'memory_fraction': plan['engine_memory_fraction'],
        }
        status['stage'] = 'engine_load'
        write_json(args.out / 'status.json', status)
        start = perf_counter()
        engine = open_engine(args.engine, args.model_dir, args.dtype, args.device, packet, plan)
        meta['engine_load_seconds'] = perf_counter() - start
        write_json(args.out / 'config.json', meta)
        status['stage'] = 'timed_benchmark'
        write_json(args.out / 'status.json', status)
        trials = run_suite(engine, tokenizer, packet, plan, args.suite, args.out)
        write_json(args.out / 'summary.json', {**meta, 'trials': trials})
        status['stage'] = 'untimed_score_audit'
        write_json(args.out / 'status.json', status)
        rows = run_audit(engine, packet, plan)
        write_json(args.out / 'selected_logprobs.json', {**meta, 'rows': rows})
        status['stage'] = 'shutdown'
        closing = engine
        engine = None
        closing.close()
        status.update(status='passed', stage='complete')
    except Exception as error:
        status.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if engine:
            try:
                engine.close()
            except Exception as error:
                status['cleanup_error'] = str(error)
        write_json(args.out / 'status.json', status)


if __name__ == '__main__':
    main()
