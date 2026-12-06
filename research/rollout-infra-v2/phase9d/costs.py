"""Phase 9D cost models and execution scenarios (PLAN.md sections C and D). Predictions only.

Base cost models are phase9c.chunked_sim.ChunkCost instances (the class used for the Phase 9C predictions):
  CP1    the checkpoint-1 calibration, unchanged.
  FIT9C  fitted by fit_costs.py to the Phase 9C formal measurements (costs_fit9c.json).

Execution scenarios price one iteration given its decode rows and prompt items:
  separate  the Phase 9C engine: one decode forward, then one forward per prompt item.
  V-sep     separate forwards with varlen decode attention (sum of row windows instead of rows x max window).
  M-*       hypothetical mixed forward (decode rows and prompt items in one forward), see PLAN.md table C.
  kappa     mixed_kappa = decode step + kappa * sum(separate prompt item costs), the required-performance sweep.

Grounding:
  Phase 8A    eager forward host dispatch ~21 ms flat in B; decode GPU kernel time 11.8-12.6 ms at B = 4, GPU busy
              27-50% of a decode step; FP32 GEMM 8.87 TFLOPS; 0.44 B non-embedding parameters -> 0.88 GFLOP per
              token -> 0.099 ms/token linear floor.
  Phase 9B    padded decode window: 32 x 448 step 137 ms vs 32 x 64 48 ms (CP1 decode grid); gather <= 5.3% at
              width 8.
  Phase 9C    CUDA events: chunk items 33-45 ms, decode steps 52-59 ms (instrumented steady_4).
"""

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase9a'), str(V2 / 'phase9b'), str(V2 / 'phase9c')]
import chunked_sim  # noqa: E402
import paged_sim  # noqa: E402

CP1_SOURCE = V2 / 'phase9c/evidence/cp1-refs-calib-f2e35e9/qualify/qualify.json'
FIT_SOURCE = HERE / 'costs_fit9c.json'
FIXED = ('step_base', 'prefill_base', 'chunk_base')
VARIABLE = ('step_per_row', 'step_per_row_token', 'prefill_per_token', 'chunk_per_token', 'chunk_per_window',
            'chunk_per_pair', 'sample_per_row')
LINEAR_FLOOR_S = 0.88e9 / 8.87e12          # Phase 8A: FP32 GEMM floor per prompt token (0.0992 ms)
CP1_CHUNK_PER_TOKEN = 1.0650568119853876e-4
OPT_TAU_SCALE = LINEAR_FLOOR_S / CP1_CHUNK_PER_TOKEN   # the floor relative to the CP1 chunk slope (0.93)
# M-pad dense masked attention over all gathered keys: the CP1 chunk pair and window coefficients (the only
# calibrated dense-attention costs), scaled by the base model's chunk slope relative to CP1 (machine state).
CP1_PAIR, CP1_WINDOW = 8.720598055085132e-08, 3.504561541329371e-07


def cp1():
    cost = json.loads(CP1_SOURCE.read_text(encoding='utf-8'))['sections']['calibrate']['result']['cost']
    return chunked_sim.ChunkCost(**cost)


def fit9c():
    return chunked_sim.ChunkCost(**json.loads(FIT_SOURCE.read_text(encoding='utf-8'))['cost'])


def scaled(cost, fixed=1., variable=1.):
    """Sensitivity: scale fixed per-forward costs and per-row/per-token/attention costs separately."""
    return replace(cost, **{k: getattr(cost, k) * fixed for k in FIXED},
                   **{k: getattr(cost, k) * variable for k in VARIABLE})


def paged(cost):
    """The same costs as a PagedCost (for the unchanged Phase 9B C0 simulator)."""
    return paged_sim.PagedCost(**{k: v for k, v in vars(cost).items() if not k.startswith('chunk_')})


class Jitter:
    """Multiplicative lognormal noise on every forward of a cost model (method-for-method wrapper usable by the
    Phase 9B/9C simulators and by this phase's executions). Deterministic per seed."""

    def __init__(self, cost, sigma, seed):
        self.base, self.sigma, self.rng = cost, sigma, random.Random(seed)

    def noise(self):
        return math.exp(self.rng.gauss(-self.sigma ** 2 / 2, self.sigma))

    def __getattr__(self, name):
        return getattr(self.base, name)

    def prefill(self, prompt):
        return self.base.prefill(prompt) * self.noise()

    def chunk(self, size, start):
        return self.base.chunk(size, start) * self.noise()

    def paged_decode(self, width, window):
        return self.base.paged_decode(width, window) * self.noise()

    def decode(self, width, window):
        return self.base.decode(width, window) * self.noise()


# -------------------------------------------------------------------------------------------- execution

@dataclass(frozen=True)
class Scenario:
    name: str
    mixed: bool
    phi: float = 1.
    tau_from: str = 'chunk'        # per-prompt-token slope of the base model: 'chunk' or 'prefill' (full)
    tau_scale: float = 1.
    decode_attention: str = 'padded'   # padded | varlen | mask
    alpha_d: float = 1.
    alpha_p: float = 1.
    mu0: float = 0.
    mu1: float = 0.
    overlap: float = 0.            # fraction of the decode fixed cost under which prompt GPU work may hide
    kappa: float = None            # required-performance sweep


SCENARIOS = {
    'separate': Scenario('separate', mixed=False),
    'V-sep': Scenario('V-sep', mixed=False, decode_attention='varlen', alpha_d=.95),
    'M-cons': Scenario('M-cons', mixed=True, phi=1.25, tau_from='prefill', decode_attention='padded',
                       alpha_p=1.5, mu0=3e-3, mu1=5e-4),
    'M-int': Scenario('M-int', mixed=True, phi=1.10, tau_from='chunk', decode_attention='varlen',
                      mu0=1e-3, mu1=2.5e-4),
    'M-opt': Scenario('M-opt', mixed=True, phi=1.0, tau_from='chunk', tau_scale=OPT_TAU_SCALE,
                      decode_attention='varlen', alpha_d=.95, mu0=3e-4, overlap=.45),
    'M-pad': Scenario('M-pad', mixed=True, phi=1.10, tau_from='chunk', decode_attention='mask',
                      mu0=1e-3, mu1=2.5e-4),
}


def kappa(k):
    return Scenario(f'kappa={k:.2f}', mixed=True, kappa=k)


class Execution:
    """Prices iterations. rows: decode write positions (window_i = p + 1); items: phase9c.chunked.Work list.
    Returns (seconds, parts) where parts splits fixed (per-forward), attention and other seconds and counts
    forwards; the simulator decides emission times."""

    def __init__(self, cost, scenario):
        self.cost, self.s = cost, scenario

    # separate pieces (the Phase 9C chunked_sim pricing)
    def decode(self, rows):
        c, s = self.cost, self.s
        w, windows = len(rows), [p + 1 for p in rows]
        if s.decode_attention == 'varlen':
            base = c.paged_decode(w, max(windows))
            padded = c.step_per_row_token * w * max(windows)
            return base - padded + s.alpha_d * c.step_per_row_token * sum(windows)
        return c.paged_decode(w, max(windows))

    def item(self, work):
        c = self.cost
        if work.kind == 'full':
            return c.prefill(work.size)
        return c.chunk(work.size, work.start) + (c.sample_per_row if work.final else 0.)

    def attention_parts(self, rows, items):
        """Predicted attention seconds and padded-window waste of the decode rows (for reporting)."""
        c = self.cost
        windows = [p + 1 for p in rows]
        dec_padded = c.step_per_row_token * len(rows) * max(windows) if rows else 0.
        dec_varlen = c.step_per_row_token * sum(windows)
        prompt = sum(c.chunk_per_window * (w.start + w.size) + c.chunk_per_pair * w.size * (w.start + w.size)
                     for w in items)
        return dec_padded, dec_varlen, prompt

    def mixed(self, rows, items):
        """One mixed forward (jittered like any other forward when the cost model is a Jitter)."""
        seconds = self._mixed(rows, items)
        return seconds * self.cost.noise() if isinstance(self.cost, Jitter) and self.s.kappa is None else seconds

    def _mixed(self, rows, items):
        c, s = self.cost, self.s
        if s.kappa is not None:
            if not rows:
                return sum(self.item(w) for w in items)
            return self.decode(rows) + s.kappa * sum(self.item(w) for w in items)
        w = len(rows)
        windows = [p + 1 for p in rows]
        tokens = sum(x.size for x in items)
        finals = sum(x.final for x in items)
        tau = (c.prefill_per_token if s.tau_from == 'prefill' else c.chunk_per_token) * s.tau_scale
        if s.decode_attention == 'mask':
            n_tok = w + tokens
            keys = sum(windows) + sum(x.start + x.size for x in items)
            machine = c.chunk_per_token / CP1_CHUNK_PER_TOKEN
            attention = machine * (CP1_PAIR * n_tok * keys + CP1_WINDOW * keys)
        else:
            dec = (c.step_per_row_token * w * max(windows) if s.decode_attention == 'padded'
                   else s.alpha_d * c.step_per_row_token * sum(windows)) if rows else 0.
            prompt = s.alpha_p * sum(c.chunk_per_window * (x.start + x.size)
                                     + c.chunk_per_pair * x.size * (x.start + x.size) for x in items)
            attention = dec + prompt
        prompt_work = tau * tokens + c.sample_per_row * finals + s.mu1 * len(items)
        fixed = c.step_base * s.phi + s.mu0
        total = fixed + (c.step_per_row + c.sample_per_row) * w + attention + prompt_work
        if s.overlap and rows:
            hidden = min(tau * tokens + (attention - (s.alpha_d * c.step_per_row_token * sum(windows))),
                         s.overlap * c.step_base)
            total -= max(0., hidden)
        return total
