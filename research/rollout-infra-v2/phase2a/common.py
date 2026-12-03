"""Shared frozen inputs and JSON utilities for Phase 2A."""

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
V2 = HERE.parent
MANIFEST = V2.parent / 'sara-grpo-training' / 'manifest.json'


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(encoded(value).encode('utf-8')).hexdigest()


def seed(*parts):
    return int(digest(list(parts))[:8], 16) & 0x7fffffff


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def protocol():
    return load_json(HERE / 'protocol.json')


def runtime_pins(engine):
    pins = {}
    for name in ('common', engine):
        for line in (HERE / 'requirements' / f'{name}.txt').read_text(encoding='utf-8').splitlines():
            if '==' in line:
                package, release = line.split('==', 1)
                pins[package] = release
    return pins


def verify_model(path, model):
    path = Path(path)
    extra = {p.name for p in path.iterdir() if p.suffix in ('.safetensors', '.bin')} - model['files'].keys()
    if extra:
        raise ValueError(f'Unexpected model weight files: {sorted(extra)}')
    for name, expected in model['files'].items():
        with (path / name).open('rb') as handle:
            actual = hashlib.file_digest(handle, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'{model["id"]} checkpoint hash mismatch for {name}')


def load_packet(path, plan):
    packet = load_json(path)
    payload = {key: value for key, value in packet.items() if key != 'workload_sha256'}
    if packet.get('workload_sha256') != digest(payload) or packet.get('protocol_sha256') != digest(plan):
        raise ValueError('Workload checksum or protocol does not match')
    if packet['model_key'] not in plan['models'] or packet['manifest_sha256'] != plan['manifest_sha256_canonical_json']:
        raise ValueError('Workload model or manifest is outside the frozen protocol')
    warmups, prompts = packet['warmup'], packet['questions']
    if len(warmups) != plan['warmup_questions'] or len(prompts) != plan['benchmark_questions']:
        raise ValueError('Workload prompt count differs from the frozen protocol')
    if len({row['id'] for row in warmups + prompts}) != len(warmups) + len(prompts):
        raise ValueError('Workload prompt IDs must be unique and disjoint')
    if not all(0 < len(row['token_ids']) <= plan['max_prompt_tokens'] for row in warmups + prompts):
        raise ValueError('Workload prompt exceeds the frozen token cap')
    return packet
