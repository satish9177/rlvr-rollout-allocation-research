"""Run isolated Phase 1 preflights across the frozen Phase 2A precision matrix."""

import argparse
from pathlib import Path
import subprocess
import sys

from common import V2, digest, load_json, protocol, verify_model, write_json


def matrix(settings, suite):
    if suite == 'smoke':
        return [('control', dtype, profile) for dtype, profile in settings['smoke_cases']]
    return [(key, dtype, profile) for key in ('control', 'primary') for dtype in settings['dtypes']
            for profile in settings[f'{key}_profiles']]


def case_status(exit_code, receipt):
    if exit_code == 0 and receipt.get('all_passed') is True:
        return 'passed'
    if receipt.get('error_type') == 'OutOfMemoryError':
        return 'infrastructure_failed'
    if exit_code != 0 and receipt.get('stage') in (
        'pre_update_sampling', 'synthetic_lora_update', 'post_update_sampling', 'adapter_reload',
    ):
        return 'no_go'
    return 'infrastructure_failed'


def command_for(case, model_dir, model, cap, profile, dtype):
    probe_flags = ['--math-sdpa'] if profile == 'math' else []
    entry_flags = {'singleton': ['--generation-batch-size', '1'], 'no-cache': ['--no-gen-cache']}.get(profile, [])
    return [sys.executable, str(V2 / 'cuda_probe.py'), '--evidence', str(case / 'cuda.json'),
            '--min-free-mib', '6144' if model['id'].endswith('1.7B') else '3584', '--memory-fraction', '0.78',
            *probe_flags, 'preflight', '--model', str(model_dir), '--revision', model['revision'], '--local-files-only',
            '--dtype', dtype, '--max-new-tokens', str(cap), '--out', str(case / 'preflight.json'), *entry_flags]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-root', type=Path, required=True, help='Directory containing control/ and primary/')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--suite', choices=('smoke', 'full'), required=True)
    args = parser.parse_args(argv)
    plan = protocol()
    settings = plan['numerics']
    cases = matrix(settings, args.suite)
    args.out.mkdir(parents=True, exist_ok=False)
    result = {'suite': args.suite, 'protocol_sha256': digest(plan), 'expected_cases': len(cases),
              'status': 'running', 'cases': []}
    write_json(args.out / 'summary.json', result)
    try:
        for model_key in dict.fromkeys(key for key, _, _ in cases):
            verify_model(args.model_root / model_key, plan['models'][model_key])
        for key, dtype, profile in cases:
            name = f'{key}-{dtype}-{profile}'
            case = args.out / name
            case.mkdir()
            command = command_for(case, args.model_root / key, plan['models'][key], settings['cap'], profile, dtype)
            write_json(case / 'command.json', command)
            with (case / 'console.log').open('x', encoding='utf-8') as log:
                try:
                    process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                             timeout=settings['per_case_seconds'], check=False)
                    code = process.returncode
                except subprocess.TimeoutExpired:
                    code = None
            receipt_path = case / 'preflight.json'
            receipt = load_json(receipt_path) if receipt_path.exists() else {}
            status = 'timeout' if code is None else case_status(code, receipt)
            entry = {'case': name, 'status': status, 'exit_code': code, 'stage': receipt.get('stage'),
                     'error': receipt.get('error')}
            result['cases'].append(entry)
            write_json(case / 'outcome.json', entry)
            print(f'{name} {status}', flush=True)
            write_json(args.out / 'summary.json', result)
            if status in ('timeout', 'infrastructure_failed'):
                raise RuntimeError(f'{name} {status}; inspect case artifacts before requesting another run')
        result['status'] = 'complete'
    except Exception as error:
        result.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_json(args.out / 'summary.json', result)


if __name__ == '__main__':
    main()
