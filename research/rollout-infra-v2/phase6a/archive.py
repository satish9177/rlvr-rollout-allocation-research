"""Load the archived Phase 5D training stream exactly as it was generated."""

from glob import glob
import gzip
import json
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
RUN = V2 / 'phase5d/evidence/phase5d-local-001'
SEEDS = (84121, 84143, 84163)


def jsonl(pattern):
    path, = glob(str(pattern) + '*')
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def stream(seed, run=RUN):
    """Groups in schedule order, each with its four draws in their original sampling order."""
    home = Path(run) / f'train-{seed}'
    groups = jsonl(home / 'groups.jsonl')
    if [g['group'] for g in groups] != list(range(len(groups))):
        raise ValueError('Archived group order is not the consecutive schedule order')
    updates = {u['group']: u for u in jsonl(home / 'updates.jsonl')}
    iterations = {i['group']: i for i in jsonl(home / 'iterations.jsonl')}
    out = []
    for g in groups:
        draws = [dict(index=int(r['request_id'].rsplit('/', 1)[1]), reward=int(r['reward']),
                      tokens=len(r['generated_ids']), truncated=bool(r['truncated']),
                      status=r['grading']['status'], seed=r['seed']) for r in g['rows']]
        if [d['index'] for d in draws] != [0, 1, 2, 3]:
            raise ValueError('Draws are not in sampling order')
        update = updates.get(g['group'])
        timing = dict(generation_s=g['generation_s'], reward_s=g['reward_s'], forward_s=g['forward_s'],
                      iteration_s=iterations[g['group']]['iteration_s'])
        if update:
            post = iterations[g['group']]['update']
            timing.update(autograd_forward_s=update['autograd_forward_s'], backward_s=update['backward_s'],
                          optimizer_s=update['optimizer_s'], publication_s=update['publication_and_reload_s'],
                          qualification_s=post['post_qualification_s'])
        out.append(dict(seed=seed, group=g['group'], id=g['task']['id'], family=g['task']['family'],
                        level=g['task']['level'], version=g['policy']['version'], mixed=bool(g['mixed']),
                        draws=draws, update=update is not None, timing=timing,
                        gradient_l2=update['gradient_l2_preclip'] if update else None))
    return out


def qualification_tokens(seed, run=RUN):
    home = Path(run) / f'train-{seed}'
    totals = {}
    for path in sorted(home.glob('qualified-v*.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        totals[record['policy']['version']] = sum(len(r['generated_ids']) for r in record['rows'])
    return totals


def held_out(run=RUN):
    """Greedy and sampled held-out outcomes for the frozen control and each seed's v24 endpoint."""
    root = Path(run) / 'evaluate-d/evaluate'
    return {name: jsonl(root / f'{name}.jsonl') for name in ('control', *(f'{s}-v024' for s in SEEDS))}
