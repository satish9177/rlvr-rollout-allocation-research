"""Frozen population and pure checks for the FP16 follow-up audit."""

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'phase2a'), str(ROOT)]

from common import digest, load_json, seed, write_json

VERSION = 'fp16-fresh-audit-v1'
TABLE = 'v2-fp16-fresh-audit-20261203'
SEEDS = (1729, 8675309)
N_PROMPTS = 32
WAVE_SIZE = 8
CAP = 128
MAX_ERROR = 0.05
MEAN_ERROR = 0.02


def fresh_prompts(manifest, packet, tokenize, max_prompt_tokens):
    frozen = packet['warmup'] + packet['questions']
    excluded_ids = {row['id'] for row in frozen}
    # Track rendered token streams too, in case two IDs encode the same prompt.
    excluded_tokens = {tuple(row['token_ids']) for row in frozen}
    candidates = sorted(manifest['splits']['train'], key=lambda row: (digest([VERSION, row['id']]), row['id']))
    selected = []
    for row in candidates:
        if row['id'] in excluded_ids:
            continue
        tokens = tuple(tokenize(row['question']))
        if not 0 < len(tokens) <= max_prompt_tokens or tokens in excluded_tokens:
            continue
        selected.append({'id': row['id'], 'token_ids': list(tokens), 'level': row['level'], 'type': row['type']})
        excluded_ids.add(row['id'])
        excluded_tokens.add(tokens)
        if len(selected) == N_PROMPTS:
            return selected
    raise ValueError('Fresh prompt population is incomplete')


def fresh_waves(population):
    if len(population) != N_PROMPTS:
        raise ValueError('Frozen population size mismatch')
    return {
        f'fresh-{trial_seed}-{offset // WAVE_SIZE}': {
            'kind': 'fresh', 'seed': trial_seed, 'cap': CAP,
            'requests': [{'question_id': p['id'], 'draw': 0, 'prompt_token_ids': p['token_ids'],
                          'requested_seed': seed(VERSION, trial_seed, p['id'])}
                         for p in population[offset:offset + WAVE_SIZE]],
        }
        for trial_seed in SEEDS for offset in range(0, N_PROMPTS, WAVE_SIZE)
    }


def original_wave(packet, plan):
    requests = []
    for prompt in packet['questions'][:plan['audit']['questions']]:
        for draw in range(plan['group_size']):
            requests.append({'question_id': prompt['id'], 'draw': draw, 'prompt_token_ids': prompt['token_ids'],
                             'requested_seed': seed(plan['seed'], 'backend-audit', 0, 'audit', 0, prompt['id'], draw)})
    return {'kind': 'original-regenerated', 'seed': plan['seed'], 'cap': plan['audit']['cap'], 'requests': requests}


def smoke_wave(wave):
    return {**wave, 'kind': 'smoke', 'cap': 8}


def arithmetic_diagnostic(old, forward):
    """Independent double-precision recompute from exact stored FP32 log probabilities."""
    if not old or len(old) != len(forward) or not all(map(math.isfinite, (*old, *forward))):
        raise ValueError('Expected aligned finite selected-token scores')
    delta = [new - previous for previous, new in zip(old, forward, strict=True)]
    errors = list(map(abs, delta))
    worst = max(range(len(delta)), key=errors.__getitem__)
    return {'fp64_max_abs_diff': errors[worst], 'fp64_mean_abs_diff': math.fsum(errors) / len(errors),
            'worst_token_index': worst, 'worst_signed_delta': delta[worst],
            'worst_importance_ratio': math.exp(delta[worst]),
            'mean_importance_ratio': math.fsum(math.exp(x) for x in delta) / len(delta),
            'max_abs_ratio_from_one': max(abs(math.expm1(x)) for x in delta),
            'tokens_outside_ratio_clip_0p2': sum(not 0.8 <= math.exp(x) <= 1.2 for x in delta)}


def token_match(reference, actual):
    for index, pair in enumerate(zip(reference, actual)):
        if pair[0] != pair[1]:
            return {'same_tokens': False, 'common_prefix_tokens': index}
    return {'same_tokens': reference == actual, 'common_prefix_tokens': min(len(reference), len(actual))}


def checked_artifact(path, identity, payload=None):
    """Only resume exact inputs; a whole wave is written atomically."""
    if path.exists():
        saved = load_json(path)
        if saved.get('identity') != identity or saved.get('payload_sha256') != digest(saved.get('payload')):
            raise ValueError(f'Artifact identity or payload changed: {path}')
        return saved['payload']
    if payload is not None:
        write_json(path, {'identity': identity, 'payload_sha256': digest(payload), 'payload': payload})
        return payload
    return None
