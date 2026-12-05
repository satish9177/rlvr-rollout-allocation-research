"""Stage 2: where the archived Phase 6B wall time went, from receipts only (no GPU, no new generation).

Usage: python archive_timing.py PHASE6B_EVIDENCE_DIR --out archive_timing.json
"""

import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import mean, median

ARMS = ('fixed4', 'until_mixed', 'cellskip3')
SEEDS = (84121, 84143, 84163)


def lines(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def fit(points):
    """Least squares seconds = per_request * requests + per_token * tokens (no intercept)."""
    srr = sum(r * r for r, t, s in points)
    stt = sum(t * t for r, t, s in points)
    srt = sum(r * t for r, t, s in points)
    srs = sum(r * s for r, t, s in points)
    sts = sum(t * s for r, t, s in points)
    det = srr * stt - srt * srt
    a, b = (srs * stt - sts * srt) / det, (sts * srr - srs * srt) / det
    residual = [s - a * r - b * t for r, t, s in points]
    return dict(per_request_s=a, per_token_s=b, points=len(points),
                rms_residual_s=(sum(x * x for x in residual) / len(residual)) ** .5)


def board(path, windows):
    """Mean board utilization and memory per campaign window from the 2 s nvidia-smi log."""
    samples = []
    for line in path.read_text().splitlines():
        parts = [p.strip() for p in line.split(',')]
        try:
            when = datetime.strptime(parts[0], '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc)
            samples.append((when, int(parts[1]), int(parts[4])))
        except (ValueError, IndexError):
            continue
    out = {}
    for name, (start, stop) in windows.items():
        inside = [s for s in samples if start <= s[0] <= stop]
        if inside:
            out[name] = dict(samples=len(inside), mean_utilization=mean(s[2] for s in inside),
                             median_utilization=median(s[2] for s in inside),
                             max_used_mib=max(s[1] for s in inside))
    return out


def windows(path):
    starts, out = {}, {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] == 'start':
            starts[parts[0]] = datetime.fromisoformat(parts[2].replace('Z', '+00:00'))
        elif len(parts) == 3 and parts[1].startswith('exit='):
            out[parts[0]] = (starts[parts[0]], datetime.fromisoformat(parts[2].replace('Z', '+00:00')))
    return out


def training(root):
    runs, points, qualification_points = {}, [], []
    for arm in ARMS:
        for seed in SEEDS:
            home = root / arm / f'train-{seed}'
            groups = lines(home / 'groups.jsonl.gz')
            iterations = lines(home / 'iterations.jsonl.gz')
            result = json.loads((home / 'result.json').read_text())
            generation = sum(g['generation_s'] for g in groups)
            forward = sum(g['forward_s'] for g in groups)
            tokens = sum(g['generated'] for g in groups)
            updates = [i['update'] for i in iterations if i.get('update')]
            components = dict(
                generation_s=generation, teacher_forward_s=forward,
                update_s=sum(u['autograd_forward_s'] + u['backward_s'] + u['optimizer_s'] for u in updates),
                publication_s=sum(u['publication_and_reload_s'] for u in updates),
                post_qualification_s=sum(u['post_qualification_s'] for u in updates),
                reward_s=sum(g['reward_s'] for g in groups))
            loop = sum(i['iteration_s'] for i in iterations)
            qualified = [json.loads((home / f'qualified-v{v:03}.json').read_text()) for v in range(1, 25)]
            q_tokens = [sum(len(r['generated_ids']) for r in q['rows']) for q in qualified]
            for q, u, t in zip(qualified, updates, q_tokens, strict=True):
                qualification_points.append((len(q['rows']), t, u['post_qualification_s']))
            for g in groups:
                points.append((len(g['rows']), g['generated'], g['generation_s']))
            runs[f'{arm}-{seed}'] = dict(
                groups=len(groups), responses=sum(len(g['rows']) for g in groups), tokens=tokens,
                loop_s=loop, elapsed_s=result['state']['elapsed_s'], startup_s=result['state']['elapsed_s'] - loop,
                components=components, shares={k: v / loop for k, v in components.items()},
                generation_tokens_per_s=tokens / generation, teacher_tokens_per_s=tokens / forward,
                qualification_tokens=sum(q_tokens), peak_allocated=max(i['memory']['peak_allocated'] for i in iterations),
                peak_reserved=max(i['memory']['peak_reserved'] for i in iterations))
    total = {k: sum(r['components'][k] for r in runs.values()) for k in next(iter(runs.values()))['components']}
    loop = sum(r['loop_s'] for r in runs.values())
    return dict(runs=runs, total_components_s=total, total_loop_s=loop,
                total_shares={k: v / loop for k, v in total.items()},
                generation_fit=fit(points), qualification_fit=fit(qualification_points),
                mean_tokens_per_response=sum(p[1] for p in points) / sum(p[0] for p in points))


def evaluation(root):
    evaluate = root / 'evaluate'
    result = json.loads((evaluate / 'result.json').read_text())
    targets, points, modes = {}, [], {'greedy': [0, 0], 'sampled': [0, 0]}
    for name in result['targets']:
        receipt = json.loads((evaluate / f'{name}.json').read_text())
        rows = lines(evaluate / f'{name}.jsonl.gz')
        tokens = sum(r['tokens'] for r in rows)
        for r in rows:
            modes[r['mode']][0] += 1
            modes[r['mode']][1] += r['tokens']
        points.append((len(rows), tokens, receipt['seconds']))
        targets[name] = dict(requests=len(rows), tokens=tokens, seconds=receipt['seconds'],
                             tokens_per_s=tokens / receipt['seconds'])
    seconds = sum(t['seconds'] for t in targets.values())
    return dict(targets=targets, elapsed_s=result['elapsed_s'], target_seconds=seconds,
                requests=sum(t['requests'] for t in targets.values()), tokens=result['held_out_tokens'],
                tokens_per_s=result['held_out_tokens'] / seconds, fit=fit(points),
                modes={k: dict(requests=v[0], tokens=v[1], mean_tokens=v[1] / v[0]) for k, v in modes.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    spans = windows(args.root / 'campaign.txt')
    campaign = dict(start=min(s for s, _ in spans.values()), stop=max(e for _, e in spans.values()))
    train_spans = {k: v for k, v in spans.items() if any(k.startswith(a) for a in ARMS)}
    report = dict(
        source=str(args.root.as_posix()), training=training(args.root), evaluation=evaluation(args.root),
        campaign_s=(campaign['stop'] - campaign['start']).total_seconds(),
        stage_s={k: (e - s).total_seconds() for k, (s, e) in spans.items()},
        board=board(args.root / 'board.csv', dict(
            training=(min(s for s, _ in train_spans.values()), max(e for _, e in train_spans.values())),
            evaluate=spans['evaluate'])))
    args.out.write_text(json.dumps(report, indent=1, default=str) + '\n', encoding='utf-8')
    t, e = report['training'], report['evaluation']
    print('campaign_s', round(report['campaign_s'], 1), 'evaluate_s', round(report['stage_s']['evaluate'], 1))
    print('training loop_s', round(t['total_loop_s'], 1), {k: round(v, 3) for k, v in t['total_shares'].items()})
    print('generation fit', {k: round(v, 4) for k, v in t['generation_fit'].items()})
    print('qualification fit', {k: round(v, 4) for k, v in t['qualification_fit'].items()})
    print('evaluation', e['requests'], 'requests', e['tokens'], 'tokens', round(e['tokens_per_s'], 1), 'tok/s',
          {k: round(v, 4) for k, v in e['fit'].items()}, e['modes'])
    print('board', report['board'])


if __name__ == '__main__':
    main()
