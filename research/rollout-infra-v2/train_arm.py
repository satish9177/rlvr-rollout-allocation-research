#!/usr/bin/env python3
"""Run one portable Version 2 GRPO rollout-allocation arm."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import torch

from collector import ARMS, GROUP_SIZE, PromptStream, collect
from evaluation import DEFAULT_EVAL_SEED, evaluate
from grpo_update import update
from rollout_policy import generate_batch, stable_seed
from runtime import (
    HERE, add_model_args, attach_adapter, load_manifest, load_model, positive_float, positive_int,
    prepare_prompts, response_number, verify, write_json,
)
from sampling_contract import TRAIN_SAMPLING


def log_step(log, record):
    line = json.dumps(record, allow_nan=False)
    log.write(line + '\n')
    log.flush()
    print(line, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument('--arm', choices=tuple(ARMS), default='fixed_grpo')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--eval-seed', type=int, default=DEFAULT_EVAL_SEED)
    parser.add_argument('--token-budget', type=positive_int, default=360_000)
    parser.add_argument('--max-new-tokens', type=positive_int, default=2048)
    parser.add_argument('--eval-max-new-tokens', type=positive_int, default=2048)
    parser.add_argument('--gen-batch-size', type=positive_int, default=32)
    parser.add_argument('--wave-size', type=positive_int, help='Override candidate prompts per wave for smoke tests')
    parser.add_argument('--eval-limit', type=positive_int, help='Evaluate only the first N held-out prompts')
    parser.add_argument('--lr', type=positive_float, default=2e-5)
    parser.add_argument('--out-dir', type=Path, help='New directory for run artifacts')
    args = parser.parse_args(argv)

    started = perf_counter()
    split, manifest_sha = load_manifest(args.manifest)
    out_dir = args.out_dir or HERE / 'runs' / f'{args.arm}_seed{args.seed}'
    out_dir.mkdir(parents=True, exist_ok=False)
    base, tokenizer, model_config = load_model(args)
    eval_prompts = prepare_prompts(tokenizer, split['eval'][:args.eval_limit])
    training_prompts = prepare_prompts(tokenizer, split['train'])
    stream = PromptStream(training_prompts, seed=202600 + args.seed)
    write_json(out_dir / 'config.json', {
        **model_config, 'manifest_sha256': manifest_sha, 'arm': args.arm, 'train_seed': args.seed,
        'eval_seed': args.eval_seed, 'eval_question_ids': [prompt.id for prompt in eval_prompts],
        'group_size': GROUP_SIZE, 'adaptive_target': 4, 'candidate_wave_size': args.wave_size or ARMS[args.arm],
        'training_token_budget': args.token_budget, 'gen_batch_size': args.gen_batch_size,
        'rollout_sampling': TRAIN_SAMPLING,
        'rollout_max_new_tokens': args.max_new_tokens, 'eval_max_new_tokens': args.eval_max_new_tokens,
        'learning_rate': args.lr, 'ppo_epochs': 2, 'clip_epsilon': 0.2, 'grad_clip': 1.0,
    })

    def save_eval(model, checkpoint, charged_tokens):
        tick = perf_counter()

        def generate_one(prompt, seed, greedy):
            return generate_batch(model, tokenizer, [prompt], args.eval_max_new_tokens, seed, greedy=greedy)[0]

        result = evaluate(eval_prompts, generate_one, response_number, verify,
                          eval_seed=args.eval_seed, max_new_tokens=args.eval_max_new_tokens)
        result.update(checkpoint=checkpoint, charged_training_tokens=charged_tokens,
                      evaluation_seconds=perf_counter() - tick)
        write_json(out_dir / f'eval_{checkpoint}.json', result)
        return result

    baseline = save_eval(base, 'baseline', 0)
    model = attach_adapter(base, stable_seed(f'rlvr-v2-adapter:{args.seed}'))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=0.0)

    charged_tokens = policy_version = collections = 0
    min_reservation = GROUP_SIZE * args.max_new_tokens
    cumulative = Counter()
    reward_mix, levels = Counter(), Counter()
    midpoint = None
    with (out_dir / 'steps.jsonl').open('x', encoding='utf-8') as log:
        while args.token_budget - charged_tokens >= min_reservation:
            collections += 1

            def generate(prompts, call_index):
                seed = stable_seed(f'rlvr-v2-rollout:{args.arm}:{args.seed}:{collections}:{call_index}')
                return generate_batch(model, tokenizer, prompts, args.max_new_tokens, seed,
                                      policy_version=policy_version)

            tick = perf_counter()
            groups, stats = collect(
                args.arm, stream, generate, verify, budget=args.token_budget - charged_tokens,
                max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size,
                policy_version=policy_version, wave_size=args.wave_size,
            )
            collection_seconds = perf_counter() - tick
            charged_tokens += stats.generated_tokens
            mixed = [group for group in groups if group.mixed]
            for group in mixed:
                reward_mix[f'{sum(group.rewards)}/{GROUP_SIZE}'] += 1
                levels[group.prompt.level] += 1
            record = {
                'collection': collections, 'behavior_policy_version': policy_version,
                'charged_training_tokens': charged_tokens, 'collection_seconds': collection_seconds,
                'used_groups': len(groups), 'mixed_groups': len(mixed),
                'zero_advantage_groups': len(groups) - len(mixed),
                **asdict(stats),
            }
            try:
                training = update(model, optimizer, groups, policy_version=policy_version,
                                  logprob_atol=model_config['logprob_atol'])
            except Exception as error:
                log_step(log, {**record, 'update_status': 'failed', 'error_type': type(error).__name__,
                               'error': str(error)})
                raise
            record.update(training)
            policy_version += bool(training['optimizer_steps'])
            record['updated_policy_version'] = policy_version
            cumulative.update({
                'mixed_groups': len(mixed), 'zero_advantage_groups': len(groups) - len(mixed),
                'collection_seconds': collection_seconds, 'update_seconds': training['update_seconds'],
                'optimizer_steps': training['optimizer_steps'], **asdict(stats),
            })
            log_step(log, record)
            if (midpoint is None and charged_tokens * 2 >= args.token_budget
                    and args.token_budget - charged_tokens >= min_reservation):
                model.save_pretrained(out_dir / 'ckpt_mid')
                midpoint = save_eval(model, 'mid', charged_tokens)

    model.save_pretrained(out_dir / 'ckpt_final')
    final = save_eval(model, 'final', charged_tokens)
    summary = {
        'arm': args.arm, 'train_seed': args.seed, 'eval_seed': args.eval_seed,
        'collection_steps': collections, 'final_policy_version': policy_version,
        'charged_training_tokens': charged_tokens, 'unused_training_tokens': args.token_budget - charged_tokens,
        'stop_reason': 'insufficient_budget_for_full_group',
        'level_counts': dict(levels), 'reward_mix_counts': dict(reward_mix),
        'baseline_eval_tokens': baseline['generated_tokens'],
        'mid_eval_tokens': midpoint['generated_tokens'] if midpoint else None,
        'final_eval_tokens': final['generated_tokens'],
        'process_seconds': perf_counter() - started,
        **{key: cumulative[key] for key in (
            'mixed_groups', 'zero_advantage_groups', 'optimizer_steps', 'discarded_groups',
            'abandoned_prompts', 'generated_rollouts', 'generation_calls', 'generation_seconds',
            'collection_seconds', 'update_seconds',
        )},
        **{f'delta_{key}': final[key] - baseline[key] for key in ('greedy_acc', 'avg2_acc', 'pass2_acc')},
    }
    write_json(out_dir / 'run_summary.json', summary)


if __name__ == '__main__':
    main()
