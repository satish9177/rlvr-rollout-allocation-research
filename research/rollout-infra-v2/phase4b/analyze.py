"""CPU-only summaries. Recompute ratios with the sampled behavior denominator."""

import argparse
import csv
import json
from math import exp, fsum
from pathlib import Path

from contract import CAPTURE_ERROR, score_delta


def distribution(values):
    points = sorted(values)
    if not points:
        return None
    return {str(p): points[round((len(points) - 1) * p / 100)] for p in (0, 50, 95, 99, 100)}


def analyze(root):
    def read(name):
        return json.loads((root / name).read_text(encoding='utf-8'))

    receipt = read('score-smoke/numerics.json')
    all_differences, all_ratios, all_trajectories, outliers, filtered_support, excluded = [], [], [], [], [], []
    cases = []
    for lane, results in receipt['original_lanes'].items():
        rollouts = read(f'generate-smoke/{lane}.json')
        rows = {r['request_id']: r for r in rollouts['rows']}
        for width, scoring in results['scoring'].items():
            errors, averages, fails = [], [], []
            for scored in scoring['records']:
                row = rows[scored['request_id']]
                numerical = score_delta(row['raw_logp'], scored['forward_logp'])
                if numerical['passed'] != scored['passed']:
                    raise ValueError('Recomputed numerical gate differs from receipt')
                differences = [abs(x) for x in numerical['signed']]
                actual_log_ratio = [p - q for p, q in zip(scored['forward_logp'], row['behavior_logp'], strict=True)]
                errors.extend(differences)
                averages.append(numerical['mean_error'])
                all_ratios.extend(map(exp, actual_log_ratio))
                all_trajectories.append(exp(fsum(actual_log_ratio)))
                if not numerical['passed']:
                    fails.append(row['request_id'])
                    index = differences.index(max(differences))
                    outliers.append(dict(request_id=row['request_id'], seed=row['seed'], width=int(width),
                                         absolute_error=differences[index], mean_error=numerical['mean_error'],
                                         index=index, token=row['generated_ids'][index],
                                         raw_logp=row['raw_logp'][index], behavior_logp=row['behavior_logp'][index],
                                         forward_logp=scored['forward_logp'][index]))
            all_differences.extend(errors)
            cases.append(dict(lane=lane, scoring_width=int(width), measured_rows=len(rows), fails=fails,
                              error=distribution(errors), worst_response_mean=max(averages), seconds=scoring['seconds']))
    filtered = read('generate-smoke/filtered.json')
    for row in filtered['rows']:
        filtered_support.extend(row['support'])
        excluded.extend(row['excluded_raw_mass'])
        if max(abs(q - r) for q, r in zip(row['behavior_logp'], row['engine_logp'], strict=True)) > CAPTURE_ERROR:
            raise ValueError('Filtered behavior scores differ from sampler')
    with (root / 'board.csv').open(encoding='utf-8') as stream:
        board = [row for row in csv.reader(stream) if len(row) >= 4]
    with (root / 'host.csv').open(encoding='utf-8') as stream:
        available = [int(row['available_kib']) for row in csv.DictReader(stream) if row['available_kib']]
    return dict(numerics_passed=not outliers, cases=cases, token_error=distribution(all_differences),
                token_ratio_actual_behavior=distribution(all_ratios), trajectory_ratio_actual_behavior=distribution(all_trajectories),
                outliers=outliers, filtered_support=distribution(filtered_support), excluded_raw_mass=distribution(excluded),
                board_peak_used_mib=max(int(row[1]) for row in board), board_min_free_mib=min(int(row[2]) for row in board),
                guest_min_available_kib=min(available), measured_numerical_tokens=len(all_differences))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    print(json.dumps(analyze(parser.parse_args().run), indent=2, allow_nan=False))
