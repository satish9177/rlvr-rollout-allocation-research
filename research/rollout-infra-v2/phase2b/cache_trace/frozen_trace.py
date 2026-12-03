"""Validate the original round archive and freeze one whole-group trace."""
import argparse
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[4]
SCHEDULER = HERE.parent / 'scheduler'
sys.path.insert(0, str(SCHEDULER))
from workload import load_inputs
from common import digest, load_json, write_json
from policy import Group, Result, Schedule, run

ARCHIVE = WORKSPACE / 'qualia-phase2a/results/phase2b-original/round-20261203.json'
PRIOR = WORKSPACE / 'qualia-phase2a/inputs/primary-workload.json'
WORKLOAD = SCHEDULER / 'development-workload.json'
MANIFEST = HERE / 'frozen-cache-trace.json'
VERSION = 'cache-trace-1'
SEED = 20261203


class ArchivedBackend:
    """Serve actual saved responses; an entire pending wave returns at once."""

    def __init__(self, group_ids, responses):
        self.group_ids, self.responses = group_ids, responses
        self.pending = {}
        self.submitted = set()

    def submit(self, request):
        key = f'{self.group_ids[request.group]}:{request.sample}'
        if key in self.submitted:
            raise ValueError(f'Duplicate archive request: {key}')
        self.pending[request] = self.responses[key]
        self.submitted.add(key)

    def step(self):
        completed = list(reversed(list(self.pending.items())))
        self.pending.clear()
        return completed


def replay_archive(plan, ordered, archived, archived_metrics):
    backend = ArchivedBackend(ordered, archived)
    state = Schedule('round', len(ordered), plan['budget'], plan['cap'], width=plan['width'])
    metrics = run(state, backend)
    matching = ('requests', 'generated_tokens', 'mixed_groups', 'abandoned', 'unused_tokens',
                'truncated', 'parsed', 'correct', 'cached_tokens', 'cache_hit_requests')
    if backend.submitted != archived.keys() or any(metrics[k] != archived_metrics[k] for k in matching):
        raise ValueError('Round archive differs from the original policy and budget replay')


def reconstruct(archive=ARCHIVE):
    plan, packet = load_inputs(WORKLOAD, PRIOR)
    saved = load_json(archive)
    metrics = saved['metrics']
    if (metrics['method'], metrics['cache'], metrics['seed']) != ('round', False, SEED):
        raise ValueError('Expected the first original cache-off round archive')
    rows = {r['id']: r for r in packet['questions']}
    ordered = sorted(rows, key=lambda group_id: digest([SEED, group_id]))
    archived, by_group = {}, defaultdict(dict)
    for key, row in saved['responses'].items():
        group_id, sample_text = key.rsplit(':', 1)
        sample = int(sample_text)
        if group_id not in rows or key != f'{group_id}:{sample}' or not 0 <= sample < 4:
            raise ValueError(f'Invalid archived request: {key}')
        if type(row['reward']) is not int or row['reward'] not in (0, 1):
            raise ValueError(f'Invalid archived reward: {key}')
        if not 0 < len(row['ids']) <= plan['cap'] or any(type(t) is not int or t < 0 for t in row['ids']):
            raise ValueError(f'Invalid archived output IDs: {key}')
        result = Result(tuple(row['ids']), row['reward'], row['truncated'], row['parsed'], row['cached'])
        archived[key] = by_group[group_id][sample] = result
    replay_archive(plan, ordered, archived, metrics)

    groups, excluded = [], []
    for group_id in ordered:
        draws = by_group.get(group_id)
        if not draws:
            continue
        state = Group(issued=len(draws), results=draws)
        if set(draws) != set(range(len(draws))) or len(draws) > state.target(True):
            raise ValueError(f'Unsupported draw sequence for {group_id}')
        requests = [{'key': f'{group_id}:{i}', 'length': len(r.ids), 'reward': r.reward}
                    for i, r in sorted(draws.items())]
        if state.terminal(True):
            groups.append({'group_id': group_id, 'prompt_ids': rows[group_id]['token_ids'],
                           'decision': 'complete_mixed' if state.mixed else 'abandon_at_n3',
                           'requests': requests})
        else:
            excluded.append({'group_id': group_id, 'requests': requests})
    if not groups or not excluded:
        raise ValueError('Expected both terminal groups and a partial budget tail')
    if sum(g['decision'] == 'complete_mixed' for g in groups) != metrics['mixed_groups']:
        raise ValueError('Complete mixed-group count differs from the archive')
    with archive.open('rb') as handle:
        archive_sha = file_digest(handle, 'sha256').hexdigest()
    payload = {'version': VERSION, 'original_seed': SEED, 'archive_sha256': archive_sha,
               'workload_sha256': packet['workload_sha256'], 'plan_sha256': packet['plan_sha256'],
               'width': plan['width'], 'cap': plan['cap'], 'context': plan['context'],
               'dtype': plan['dtype'], 'memory_fraction': plan['memory_fraction'],
               'groups': groups, 'excluded_budget_tail': excluded}
    return dict(payload, manifest_sha256=digest(payload))


def load_trace():
    trace = load_json(MANIFEST)
    expected = reconstruct()
    if trace != expected:
        raise ValueError('Trace manifest differs from checked-in sources or hash')
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    if args.freeze:
        if MANIFEST.exists():
            raise FileExistsError(MANIFEST)
        trace = reconstruct()
        write_json(MANIFEST, trace)
    else:
        trace = load_trace()
    groups = trace['groups']
    included = [r for g in groups for r in g['requests']]
    tail = [r for g in trace['excluded_budget_tail'] for r in g['requests']]
    print(f"{trace['manifest_sha256']} | {len(groups)} terminal groups, {len(included)} requests, "
          f"{sum(r['length'] for r in included)} tokens; excluded {len(tail)} tail requests, "
          f"{sum(r['length'] for r in tail)} tokens")


if __name__ == '__main__':
    main()
