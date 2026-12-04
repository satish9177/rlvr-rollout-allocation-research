"""Summarize Phase 4A journals and synchronized board samples without GPU dependencies."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import median


def records(directory, name):
    path = directory / name
    if path.is_file():
        with path.open(encoding='utf-8') as stream:
            return [json.loads(line) for line in stream if line.strip()]
    packed = path.with_suffix(path.suffix + '.gz')
    if packed.is_file():
        with gzip.open(packed, 'rt', encoding='utf-8') as stream:
            return [json.loads(line) for line in stream if line.strip()]
    return []


def json_if_exists(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def stats(values):
    nums = [value for value in values if value is not None]
    return dict(n=len(nums), median=median(nums), minimum=min(nums), maximum=max(nums)) if nums else None


def board_samples(directory):
    path = directory / 'board.csv'
    if not path.is_file():
        return []
    samples = []
    for row in csv.reader(path.read_text(encoding='utf-8').splitlines()):
        if len(row) < 5:
            continue
        stamp = datetime.strptime(row[0].strip(), '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
        nums = [int(value.strip()) if value.strip().isdigit() else None for value in row[1:5]]
        samples.append((stamp, *nums))
    return samples


def summarize_cells(workloads, samples):
    groups = defaultdict(list)
    for row in workloads:
        if not row['warmup']:
            groups[row['workload']['name']].append(row)
    cells = []
    for name, rows in groups.items():
        requests = [request for row in rows for request in row['requests']]
        board = [item for item in samples
                 if any(row['wall_start_unix'] <= item[0] <= row['wall_end_unix'] for row in rows)]
        cached = [x['cached_prompt_tokens'] for x in requests if x['cached_prompt_tokens'] is not None]
        prompt_hash = sha256(json.dumps([[r['prompt_ids'] for r in row['requests']] for row in rows],
                                        separators=(',', ':')).encode()).hexdigest()
        cells.append(dict(name=name, geometry=rows[0]['workload'], repetitions=len(rows), prompt_sha256=prompt_hash,
                          warmup_wall_s=[r['wall_s'] for r in workloads if r['workload']['name'] == name and r['warmup']],
                          total_measured_wall_s=sum(row['wall_s'] for row in rows), wall_s=stats(r['wall_s'] for r in rows),
                          prompt_tok_s=stats(r['prompt_tokens_per_wall_s'] for r in rows),
                          output_tok_s=stats(r['generated_tokens_per_wall_s'] for r in rows),
                          ttft_s=stats(r['ttft_s'] for r in requests), e2e_s=stats(r['e2e_s'] for r in requests),
                          itl_s=stats(gap for r in requests for gap in r['inter_token_s']),
                          cached_prompt_tokens=sum(cached) if cached else None, board_samples=len(board),
                          board_used_mib=stats(r[1] for r in board), board_util_pct=stats(r[4] for r in board),
                          pytorch_allocated_bytes=stats(r['pytorch_peak_allocated_bytes'] for r in rows),
                          kv_active_fraction=stats(r.get('kv_peak_active_fraction') for r in rows),
                          hf_final_dynamic_kv_bytes=stats(r.get('hf_final_dynamic_kv_bytes_peak') for r in rows)))
    return cells


def summarize(run):
    raw = run / 'raw'
    complete = json_if_exists(raw / 'complete.json')
    identity = json_if_exists(raw / 'identity.json')
    samples = board_samples(run)
    journal_names = {path.name.removesuffix('.gz') for pattern in ('startup.*.jsonl', 'startup.*.jsonl.gz')
                     for path in raw.glob(pattern)}
    journals = [row for name in sorted(journal_names) for row in records(raw, name)]
    phases = defaultdict(list)
    for row in journals:
        if row['state'] == 'end' and 'seconds' in row and row['stage'] != 'workload.execute':
            phases[row['stage']].append(row['seconds'])
    return dict(run=run.name, complete=complete, identity=identity, engine=json_if_exists(raw / 'engine.json'),
                first_request=json_if_exists(raw / 'first-request.json'), last_event=journals[-1] if journals else None,
                phases=dict(phases), diagnostic=records(raw, 'diagnostic.jsonl'),
                board_samples=len(samples), board_peak_mib=stats(sample[1] for sample in samples),
                board_free_mib=stats(sample[2] for sample in samples), board_util_pct=stats(sample[4] for sample in samples),
                cells=summarize_cells(records(raw, 'workloads.jsonl'), samples))


def audit_matching(summaries):
    runs = {row['run']: row for row in summaries}
    hf, eager, compiled, prefix, hf_admission = (runs[key] for key in (
        'matched-hf', 'matched-vllm-eager', 'matched-vllm-compiled',
        'prefix-vllm-compiled', 'matched-hf-admission'))
    needed = (hf, eager, compiled, prefix, hf_admission)
    for row, count in zip(needed, (48, 48, 48, 8, 8), strict=True):
        if row['complete'] is None or row['complete']['rows'] != count:
            raise ValueError(f"Incomplete benchmark process: {row['run']}")
    indexes = [{cell['name']: cell for cell in row['cells']} for row in needed]

    def match(name, *selected):
        if any(row[name]['repetitions'] != 3 for row in selected):
            raise ValueError(f'Incomplete measurements: {name}')
        hashes = {row[name]['prompt_sha256'] for row in selected}
        if len(hashes) != 1:
            raise ValueError(f'Different prompt banks: {name}')
        return hashes.pop()

    control, ve, vc, on, admission = indexes
    paired = {name: match(name, control, ve, vc) for name in control if name not in ('sequential', 'concurrent')}
    for name in ('sequential', 'concurrent'):
        paired[name] = match(name, admission, ve, vc)
    if paired['sequential'] != paired['concurrent']:
        raise ValueError('Admission widths used different tokens')
    for name in on:
        match(name, vc, on)
    prefix_counts = {key: {name: arm[name]['cached_prompt_tokens'] for name in on}
                     for key, arm in [('off', vc), ('on', on)]}
    if (any(prefix_counts['off'].values()) or prefix_counts['on']['unique-prime'] != 0
            or prefix_counts['on']['shared-prime'] <= 0):
        raise ValueError('Prefix arm did not meet its reuse control')
    result = dict(status='accepted', matched_prompt_sha256=paired, measured_repeats=3, prefix_counts=prefix_counts)
    if {'shape-hf', 'shape-vllm-compiled'} <= runs.keys():
        shapes = [runs[name] for name in ('shape-hf', 'shape-vllm-compiled')]
        if any(row['complete'] is None or row['complete']['rows'] != 20 for row in shapes):
            raise ValueError('Incomplete one-factor shape panel')
        a, b = [{cell['name']: cell for cell in row['cells']} for row in shapes]
        result['shape_prompt_sha256'] = {name: match(name, a, b) for name in a}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    summaries = [summarize(path) for path in args.runs]
    for row in [audit_matching(summaries)] if args.audit else summaries:
        print(json.dumps(row, allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
