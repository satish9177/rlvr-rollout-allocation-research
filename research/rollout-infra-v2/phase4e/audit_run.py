"""CPU readback of the terminal gate, observed tokens, telemetry, and adapter."""

import argparse
import csv
import gzip
from hashlib import sha256
import json
from math import fsum, isclose, sqrt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase4d'))
from summarize import adapter_tensors

STAGES = ('pre-generate', 'pre-score', 'reward-generate', 'update', 'post-generate', 'post-score')


def text(path):
    if path.is_file():
        return path.read_text(encoding='utf-8')
    if path.with_suffix(path.suffix+'.gz').is_file():
        with gzip.open(str(path)+'.gz', 'rt', encoding='utf-8') as stream:
            return stream.read()
    return ''


def read(path):
    value = text(path)
    return json.loads(value) if value else None


def lines(path):
    return [json.loads(line) for line in text(path).splitlines() if line]


def receipt(path):
    return dict(field.split('=', 1) for field in text(path).split())


def elapsed(data):
    return float(data['end_unix']) - float(data['start_unix'])


def audit(run):
    stages, charge = {}, 0
    for name in STAGES:
        root = run / name
        launch = receipt(run / f'{name}.launch.txt')
        if not launch:
            break
        summary = dict(exit=int(launch['exit']), seconds=elapsed(launch),
                       free_after_mib=int(launch['free_after_mib']), result=read(root / 'result.json'))
        waves = lines(root / 'waves.jsonl')
        if waves:
            summary['generated_tokens'] = sum(len(row['generated_ids']) for w in waves for row in w['rows'])
            summary['rollout_seconds'] = sum(w['generation_s'] for w in waves)
            summary['max_capture_error'] = max(w['capture']['max_output_error'] for w in waves)
            charge += summary['generated_tokens']
        staged_scores = {}
        for width in (1, 4):
            scored = read(root / f'width-{width}.json')
            if scored:
                staged_scores[str(width)] = {key: scored[key] for key in ('passed', 'seconds', 'max_error', 'worst_response_mean')}
        if staged_scores:
            summary['scoring'] = staged_scores
        if summary['result']:
            summary['result'] = {key: value for key,value in summary['result'].items() if key != 'rows'}
        stages[name] = summary
    if charge > 2048:
        raise ValueError('Token evidence exceeds the protocol allowance')
    optimizer = read(run / 'update/optimizer.json')
    weight_audit = None
    if (run / 'policies/v001/policy.json').exists():
        before, after = run / 'policies/v000', run / 'policies/v001'
        old, new = (read(p / 'policy.json') for p in (before, after))
        for folder, identity in ((before, old), (after, new)):
            for name, expected in identity['sha256'].items():
                if sha256((folder / name).read_bytes()).hexdigest() != expected:
                    raise ValueError('Adapter hash differs')
        a, b = (adapter_tensors(folder / 'adapter_model.safetensors') for folder in (before, after))
        delta = sqrt(fsum((x-y)**2 for k in a for x,y in zip(a[k],b[k],strict=True)))
        if not isclose(delta, optimizer['parameter_delta_l2'], rel_tol=1e-9):
            raise ValueError('Optimizer delta differs from artifact readback')
        weight_audit = dict(delta=delta, policy=new['policy'])
    board = list(csv.reader(text(run / 'board.csv').splitlines()))
    host = list(csv.DictReader(text(run / 'host.csv').splitlines()))
    pipeline = receipt(run / 'pipeline.txt')
    passed = bool((stages.get('post-score', {}).get('result') or {}).get('passed')) and pipeline['exit'] == '0'
    return dict(go=passed, charged=charge, optimizer_steps=optimizer['optimizer_steps'] if optimizer else 0,
                stages=stages, verified_adapter=weight_audit, wall=elapsed(pipeline),
                peak_board_mib=max(int(x[1]) for x in board), floor_board_free_mib=min(int(x[2]) for x in board),
                guest_min_available_kib=min(int(row['available_kib']) for row in host))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    print(json.dumps(audit(parser.parse_args().run), indent=2, allow_nan=False))
