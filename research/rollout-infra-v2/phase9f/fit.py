"""Phase 9F decode-step cost models (PLAN.md section C): fitting, prediction and step-error metrics (pure Python).

Linear models: d = a + b*w + c*x (x = W padded positions for A1; S live tokens or N pages for K1), ordinary least
squares. Floor models: d = max(h, a + b*w + c*x); h on a 0.25 ms grid from 10 to 40 ms, and for each h an
active-set Gauss-Newton on (a, b, c) started from OLS (points under the floor carry no gradient); the minimum squared
error wins. Coefficients of correlated features are descriptive, not causal.
"""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'phase9d'))
from fit_costs import lstsq  # noqa: E402  (normal equations, Gaussian elimination with partial pivoting)

MODELS = {
    'A1-pad': dict(arm='A1', x='W', floor=False, rank=0),
    'A1-floor': dict(arm='A1', x='W', floor=True, rank=2),
    'K1-sum': dict(arm='K1', x='S', floor=False, rank=0),
    'K1-pages': dict(arm='K1', x='N', floor=False, rank=1),
    'K1-floor': dict(arm='K1', x='S', floor=True, rank=2),
}
H_GRID = [10e-3 + 0.25e-3 * k for k in range(121)]


def design(steps, x):
    return [[1., s['w'], s[x]] for s in steps], [s['d'] for s in steps]


def linear(beta, row):
    return sum(b * v for b, v in zip(beta, row))


def fit_floor(X, y):
    beta0 = lstsq(X, y)
    best = None
    for h in H_GRID:
        beta = beta0
        active = None
        for _ in range(25):
            now = [linear(beta, r) > h for r in X]
            if now == active:
                break
            active = now
            rows = [(r, v) for r, v, a in zip(X, y, active) if a]
            if len(rows) < 4:
                break
            try:
                beta = lstsq([r for r, _ in rows], [v for _, v in rows])
            except ZeroDivisionError:      # rank-deficient active set (e.g. one width only): keep the last estimate
                break
        sse = sum((max(h, linear(beta, r)) - v) ** 2 for r, v in zip(X, y))
        if best is None or sse < best[0]:
            best = (sse, h, beta)
    return dict(h=best[1], coef=best[2])


def fit(name, steps):
    m = MODELS[name]
    X, y = design(steps, m['x'])
    if len(X) < 4:
        raise ValueError(f'{name}: too few points')
    if m['floor']:
        out = fit_floor(X, y)
    else:
        out = dict(h=None, coef=lstsq(X, y))
    return dict(model=name, x=m['x'], n=len(X), **out)


def predict(params, feats):
    v = linear(params['coef'], [1., feats['w'], feats[params['x']]])
    return max(params['h'], v) if params['h'] is not None else v


def errors(params, steps):
    if not steps:
        return None
    err = [predict(params, s) - s['d'] for s in steps]
    ae = sorted(abs(e) for e in err)
    return dict(n=len(err), mae_ms=1e3 * sum(ae) / len(ae), mape=100 * sum(abs(e) / s['d'] for e, s in zip(err, steps))
                / len(err), bias_ms=1e3 * sum(err) / len(err), p90_abs_ms=1e3 * ae[int(.9 * (len(ae) - 1))])


def describe(params):
    a, b, c = params['coef']
    out = dict(model=params['model'], n=params['n'], a_ms=1e3 * a, per_row_ms=1e3 * b, per_x_us=1e6 * c, x=params['x'])
    if params['h'] is not None:
        out['floor_ms'] = 1e3 * params['h']
    return out
