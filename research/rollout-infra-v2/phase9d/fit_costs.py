"""Phase 9D FIT9C cost model (CPU): least-squares fit to the Phase 9C formal measurements (phase9c-local-001).

Reported separately from the checkpoint-1 calibration (CP1), which stays the basis of the controls' reproduction.
Only synchronized or device-timed quantities are used:
  decode     host decode_s of every decode step in the C0 and C1 primary and secondary runs. Both arms synchronize
             before a decode step: C0's prefills and C1's full prefills end by sampling a token. C2/C3 decode steps
             are excluded, because a non-final chunk's GPU work spills into the next decode's host time.
             Model: a + b*w + c*w*T  ->  step_base = a, step_per_row = b - sample, step_per_row_token = c.
  full       host prompt_s of the full-prefill items in the C1 primary and secondary runs (synchronized).
             Model: a + b*P  ->  prefill_base = a - sample, prefill_per_token = b.
  chunk      CUDA-event times of every chunk item in the instrumented C2 and C3 runs.
             Model: base + t*c + w*(s + c) + q*c*(s + c), with negative coefficients dropped and the rest refit.
  sample     sample_per_row is kept from CP1 (not separable from these data).
  sigma      standard deviation of log(observed / fitted) over the decode steps: the jitter sensitivity scale.

Usage: python fit_costs.py --out costs_fit9c.json
"""

import argparse
import glob
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path.insert(0, str(HERE))
import costs  # noqa: E402

RUNS = V2 / 'phase9c/evidence/phase9c-local-001/qualify/perf'


def lstsq(rows, ys):
    """Ordinary least squares by the normal equations (Gaussian elimination with partial pivoting)."""
    n = len(rows[0])
    a = [[sum(r[i] * r[j] for r in rows) for j in range(n)] + [sum(r[i] * y for r, y in zip(rows, ys))]
         for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda k: abs(a[k][col]))
        a[col], a[piv] = a[piv], a[col]
        for k in range(n):
            if k != col:
                f = a[k][col] / a[col][col]
                a[k] = [x - f * y for x, y in zip(a[k], a[col])]
    return [a[i][n] / a[i][i] for i in range(n)]


def nonneg(features, rows, ys):
    """Least squares, dropping negative coefficients (except the intercept) one at a time and refitting."""
    keep = list(range(len(features)))
    while True:
        coef = lstsq([[r[i] for i in keep] for r in rows], ys)
        neg = [(c, k) for c, k in zip(coef, keep) if c < 0 and k != 0]
        if not neg:
            out = {f: 0. for f in features}
            out.update({features[k]: c for c, k in zip(coef, keep)})
            return out
        keep.remove(min(neg)[1])


def residuals(pred, ys):
    errs = [y - p for p, y in zip(pred, ys)]
    logs = [math.log(y / p) for p, y in zip(pred, ys) if p > 0 and y > 0]
    mean = sum(logs) / len(logs)
    return dict(n=len(ys), rmse_ms=1e3 * math.sqrt(sum(e * e for e in errs) / len(errs)),
                median_abs_ms=1e3 * sorted(abs(e) for e in errs)[len(errs) // 2],
                log_sigma=math.sqrt(sum((x - mean) ** 2 for x in logs) / len(logs)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cp1 = costs.cp1()
    runs = [json.loads(Path(f).read_text(encoding='utf-8')) for f in sorted(glob.glob(str(RUNS / '*.json')))]
    primary = [r for r in runs if r['kind'] in ('primary', 'secondary')]

    dec_x, dec_y = [], []
    for r in primary:
        if r['arm'] not in ('C0', 'C1'):
            continue
        for it in r['iterations']:
            if it.get('width') and it.get('decode_s'):
                dec_x.append([1., it['width'], it['width'] * it['window']])
                dec_y.append(it['decode_s'])
    d = nonneg(['a', 'b', 'c'], dec_x, dec_y)

    full_x, full_y = [], []
    for r in primary:
        if r['arm'] != 'C1':
            continue
        for it in r['iterations']:
            w = it.get('work')
            if w and w[1] == 'full':
                full_x.append([1., w[3]])
                full_y.append(it['prompt_s'])
    f = nonneg(['a', 'b'], full_x, full_y)

    ch_x, ch_y = [], []
    for r in runs:
        if r['kind'] != 'instrumented' or r['arm'] not in ('C2', 'C3'):
            continue
        events = iter(r['profile']['chunk'])
        for it in r['iterations']:
            w = it.get('work')
            if w and w[1] == 'chunk':
                c, s = w[3], w[2]
                ch_x.append([1., c, s + c, c * (s + c)])
                ch_y.append(next(events))
    ch = nonneg(['base', 'token', 'window', 'pair'], ch_x, ch_y)

    sample = cp1.sample_per_row
    cost = dict(prefill_base=f['a'] - sample, prefill_per_token=f['b'], step_base=d['a'],
                step_per_row=d['b'] - sample, step_per_row_token=d['c'], sample_per_row=sample, copy_per_row=0.,
                gather_per_row_token=0., chunk_base=ch['base'], chunk_per_token=ch['token'],
                chunk_per_window=ch['window'], chunk_per_pair=ch['pair'])
    fit = dict(decode=residuals([d['a'] + d['b'] * x[1] + d['c'] * x[2] for x in dec_x], dec_y),
               full=residuals([f['a'] + f['b'] * x[1] for x in full_x], full_y),
               chunk=residuals([sum(ch[k] * v for k, v in zip(('base', 'token', 'window', 'pair'), x))
                                for x in ch_x], ch_y))
    out = dict(source='phase9c/evidence/phase9c-local-001 (formal, 60e25c5)', note=__doc__.split('\n\n')[1],
               cost=cost, cp1=vars(cp1), fit=fit, jitter_sigma=fit['decode']['log_sigma'],
               ratio_to_cp1={k: (cost[k] / v if v else None) for k, v in vars(cp1).items()})
    args.out.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(cost={k: round(v * 1e3, 5) for k, v in cost.items()}, fit=fit,
                          ratio={k: (round(v, 2) if v else v) for k, v in out['ratio_to_cp1'].items()}), indent=1))


if __name__ == '__main__':
    main()
