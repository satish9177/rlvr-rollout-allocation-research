"""Validate comparability and score completed Phase 2A performance lanes."""

import argparse
import csv
from pathlib import Path
from statistics import median

from common import digest, load_json, protocol, runtime_pins, write_json


def read_peak(path):
    with path.open(encoding='utf-8', newline='') as handle:
        rows = [row for row in csv.reader(handle, skipinitialspace=True) if row]
    if len(rows) < 2 or any(len(row) != 5 for row in rows):
        raise ValueError(f'Missing valid GPU telemetry in {path}')
    values = [int(row[1]) for row in rows]
    if min(values) < 0:
        raise ValueError(f'Missing valid GPU telemetry in {path}')
    return max(values)


def hardware_match_key(hardware):
    gpu = hardware['gpu']
    return ([gpu[key] for key in ('name', 'driver_version', 'memory.total', 'clocks.max.sm', 'power.limit')],
            hardware['cpu_model'], hardware['cpu_affinity_count'], hardware['machine_arch'],
            hardware['kernel'], hardware['torch_cuda'], hardware['git_commit'])


def read_job(path, key, plan):
    full = path / 'full'
    if load_json(path / 'job_exit.json')['exit_code'] != 0 or any(
        load_json(path / suite / 'status.json')['status'] != 'passed' for suite in ('smoke', 'full')
    ):
        raise ValueError(f'{key} benchmark lane did not complete both suites')
    summary = load_json(full / 'summary.json')
    primary = plan['models']['primary']
    expected = ('full', key, 'cuda', plan['benchmark_dtype'], primary['id'], primary['revision'], digest(plan),
                False, 1, plan['context_limit'], plan['engine_memory_fraction'], '0.22.2')
    actual = tuple(summary[field] for field in (
        'suite', 'engine', 'device', 'dtype', 'model', 'revision', 'protocol_sha256', 'prefix_cache',
        'tensor_parallel', 'context_limit', 'memory_fraction', 'tokenizers_version',
    ))
    if actual != expected:
        raise ValueError(f'{key} run configuration differs from the frozen protocol')
    pins = runtime_pins(key)
    package = {'hf': 'transformers'}.get(key, key)
    if any(summary[field].split('+', 1)[0] != pins[name] for field, name in (
        ('engine_version', package), ('transformers_version', 'transformers'), ('torch_version', 'torch'),
    )):
        raise ValueError(f'{key} runtime versions differ from the frozen pins')
    hardware = load_json(path / 'hardware.json')
    total = int(hardware['gpu']['memory.total'])
    if ('A100' not in hardware['gpu']['name'] or total < 78000 or not hardware['source_tree_clean']
            or hardware['torch_cuda'] != '12.8'):
        raise ValueError(f'{key} does not have the frozen GPU, CUDA runtime or clean source checkout')
    peak = read_peak(path / 'full.telemetry.csv')
    if peak > total:
        raise ValueError(f'{key} GPU telemetry exceeds detected board capacity')
    rows = {}
    for trial in summary['trials']:
        index = (trial['profile'], trial['trial'])
        if index in rows or trial['seconds'] <= 0:
            raise ValueError(f'{key} recorded an invalid or duplicate trial {index}')
        rows[index] = trial
    planned = {(profile['id'], i) for profile in plan['suites']['full']['profiles']
               for i in range(plan['suites']['full']['repeats'])}
    if set(rows) != planned:
        raise ValueError(f'{key} trial coverage differs from the frozen protocol')
    for profile in plan['suites']['full']['profiles']:
        for repeat in range(plan['suites']['full']['repeats']):
            trial = rows[profile['id'], repeat]
            count = profile['questions'] * (1 if profile['mode'] == 'fixed' else plan['group_size'])
            upper = count * profile['cap']
            lower = upper if profile['mode'] == 'fixed' else count
            if trial['requests'] != count or not lower <= trial['completion_tokens'] <= upper:
                raise ValueError(f'{key} request or token accounting differs for {profile["id"]}')
    return summary, hardware, peak, rows


def compare(job_paths, plan):
    jobs = {name: read_job(path, name, plan) for name, path in job_paths.items()}
    baseline, host, _, reference = jobs['hf']
    for name, (summary, hardware, _, rows) in jobs.items():
        if hardware_match_key(hardware) != hardware_match_key(host):
            raise ValueError(f'{name} hardware does not match the Hugging Face lane')
        if summary['workload_sha256'] != baseline['workload_sha256'] or any(
            row['request_order_sha256'] != reference[index]['request_order_sha256'] for index, row in rows.items()
        ):
            raise ValueError(f'{name} prompt packet or request order differs from Hugging Face')

    results = {}
    gate = plan['performance_gate']
    for name, (_, hardware, peak, rows) in jobs.items():
        profiles = {}
        for profile in plan['suites']['full']['profiles']:
            label = profile['id']
            keys = [(label, i) for i in range(plan['suites']['full']['repeats'])]
            rates = [rows[index]['completion_tokens'] / rows[index]['seconds'] for index in keys]
            ratios = [rate / (reference[index]['completion_tokens'] / reference[index]['seconds'])
                      for index, rate in zip(keys, rates, strict=True)]
            useful = [rows[index]['mixed_groups_per_hour'] for index in keys if rows[index]['mixed_groups_per_hour'] is not None]
            profiles[label] = {'trial_completion_tokens_per_second': rates,
                               'median_completion_tokens_per_second': median(rates),
                               'trial_speedup_over_hf': ratios, 'median_speedup_over_hf': median(ratios),
                               'winning_trials': sum(ratio > 1.0 for ratio in ratios),
                               'median_mixed_groups_per_hour': median(useful) if useful else None}
        fraction = peak / int(hardware['gpu']['memory.total'])
        candidate = name != 'hf' and fraction <= gate['max_board_memory_fraction'] and all(
            profiles[label]['median_speedup_over_hf'] >= gate['median_speedup']
            and profiles[label]['winning_trials'] >= gate['min_winning_trials'] for label in gate['profiles']
        )
        results[name] = {'peak_board_mib': peak, 'peak_board_fraction': fraction, 'performance_candidate': candidate,
                         'profiles': profiles}
    return {'status': 'compared', 'protocol_sha256': digest(plan), 'workload_sha256': baseline['workload_sha256'],
            'scope': 'frozen inference performance', 'engines': results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for engine in ('hf', 'vllm', 'sglang'):
        parser.add_argument('--' + engine, required=True, type=Path, help='Completed job directory')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('--out must name a new file')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = compare({engine: getattr(args, engine) for engine in ('hf', 'vllm', 'sglang')}, protocol())
    except (KeyError, ValueError, OSError) as error:
        write_json(args.out, {'status': 'rejected', 'error': str(error)})
        raise
    write_json(args.out, result)


if __name__ == '__main__':
    main()
