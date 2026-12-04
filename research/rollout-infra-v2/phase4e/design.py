"""Frozen cap-32 schedule and pure verification helpers."""

from statistics import mean

VERSION = 'phase4e-integrate-v1'
CAP = 32
LIMIT = 2048
GROUPS = 8
PROBE = tuple(range(15, 23))


def validate_manifest(m):
    config = dict(version=VERSION, cap=CAP, groups_limit=GROUPS, token_limit=LIMIT, optimizer_steps=1,
                  precision='float16', reduced_precision_reduction=False, temperature=1,
                  prefix_cache=False, reward='phase4d-exact-arithmetic-answer-v1')
    if any(m[key] != value for key, value in config.items()):
        raise ValueError('Frozen execution configuration differs')
    if m['gates'] != dict(per_response_max=.05, per_response_mean=.02, actual_capture=1e-5,
                         free_gib=1.25, worker_seconds=240):
        raise ValueError('Frozen gates differ')
    cases = {v['id'] for v in m['qualification']}
    if len(cases) != len(m['qualification']) or len(cases) != 8 or len(m['training']) != GROUPS:
        raise ValueError('Wrong qualification or training bank size')
    seeds = []
    for lane in ('preflight', 'postflight'):
        rows = m[lane]
        if len(rows) != 16 or len({r['request_id'] for r in rows}) != 16 or any(
                [r['prompt_name'] for r in rows if r['width'] == width] !=
                [v['id'] for v in m['qualification']] for width in (1, 4)):
            raise ValueError('Wrong qualification coverage')
        seeds.extend(r['seed'] for r in rows)
    for group in m['training']:
        if len(group['seeds']) != 4:
            raise ValueError('Each training group must have four draws')
        seeds.extend(group['seeds'])
    if len(seeds) != len(set(seeds)) or len(seeds)*CAP != LIMIT:
        raise ValueError('Seed duplication or wrong worst-case budget')
    if (m['probe']['before'] != m['preflight'][0]['request_id'] or
            m['probe']['after'] != m['postflight'][0]['request_id'] or tuple(m['probe']['ids']) != PROBE):
        raise ValueError('Synchronization probe differs')


def plan(m, lane, tokens):
    if lane in ('preflight', 'postflight'):
        rows = m[lane]
        for i in range(len(rows)):
            r = rows[i]
            name = r['prompt_name']
            yield r['request_id'], r['width'], dict(prompt_name=name, seed=r['seed'], group=lane,
                                                  prompt_ids=tokens[name], sampler='raw')
    else:
        for task in m['training']:
            name = task['id']
            for i, seed in enumerate(task['seeds']):
                yield f'{name}-{i}', 4, dict(prompt_name=name, seed=seed, group=name, prompt_ids=tokens[name], sampler='raw')


def waves(entries):
    start = 0
    while start < len(entries):
        width = entries[start][1]
        group = entries[start:start+width]
        if len(group) != width or any(row[1] != width for row in group):
            raise ValueError('Incomplete frozen admission wave')
        yield width, {key: request for key, _, request in group}
        start += width


def reserve(charged, requests):
    if charged < 0 or requests < 1 or charged + CAP*requests > LIMIT:
        raise RuntimeError('Wave exceeds the frozen generated-token budget')


def rms_delta(before, after):
    delta = [(a-b)**2 for a, b in zip(before, after, strict=True)]
    return mean(delta)**.5
