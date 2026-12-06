"""Phase 9D Stage 1 (CPU): consolidate the *measured* latency components from the Phase 9B/9C formal evidence.

Every number here is computed from committed raw evidence (GPU measurements), except the Phase 8A host-dispatch
figures and the Phase 9A/9B headline ratios, which are quoted from their reports (marked 'reported').

  queue / span       arrival -> first prompt work, first prompt work -> first token (host times at sync points),
                     Phase 9C, all four arms (medians over the four primary repetitions)
  interleaved decode and additional chunk execution, per multi-chunk request (Phase 9C steady_4):
                     CUDA-event attribution (phase9c/posthoc.py), plus a host-time bound: interleaved host
                     decode time includes the spilled GPU work of the preceding unsynchronized chunk, so it is an
                     upper bound on serialization and (own host chunk time - C1 full prefill) a lower bound on
                     additional chunk execution. The truth lies between; neither split is a causal estimate.
  padded attention   per C0 decode step, (rows x max window - sum of row windows) x the FIT9C per-row-token
                     coefficient, as a share of measured host decode time (a model-based estimate on measured
                     schedules)
  KV gather          Phase 9C C0 instrumented run: CUDA-event gather time / decode time
  allocator memory   Phase 9C per arm: workspace (peak allocated - baseline - pool) and cache (peak reserved -
                     peak allocated)

Usage: python consolidate.py --out consolidated.json
"""

import argparse
import glob
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
E9C = V2 / 'phase9c/evidence/phase9c-local-001'


def load_runs():
    return [json.loads(Path(f).read_text(encoding='utf-8')) for f in sorted(glob.glob(str(E9C / 'qualify/perf/*.json')))]


def host_split(runs):
    """Host-time bounds per multi-chunk request: (interleaved host decode, own host chunk time - C1 full)."""
    full = {}
    for r in runs:
        if r['kind'] == 'primary' and r['arm'] == 'C1' and r['trace'] == 'sampled_steady_4':
            for it in r['iterations']:
                w = it.get('work')
                if w and w[1] == 'full':
                    full.setdefault(w[0], []).append(it['prompt_s'])
    full = {k: median(v) for k, v in full.items()}
    out = {}
    for arm in ('C2', 'C3'):
        inter, extra, spans = [], [], []
        for r in runs:
            if r['kind'] != 'primary' or r['arm'] != arm or r['trace'] != 'sampled_steady_4':
                continue
            its = r['iterations']
            first = {}
            for n, it in enumerate(its):
                w = it.get('work')
                if w and w[1] == 'chunk':
                    first.setdefault(w[0], n)
                    if w[4] and first[w[0]] != n:
                        own = sum(its[j]['prompt_s'] for j in range(first[w[0]], n + 1)
                                  if its[j].get('work') and its[j]['work'][0] == w[0])
                        dec = sum(its[j].get('decode_s') or 0. for j in range(first[w[0]] + 1, n + 1))
                        inter.append(dec)
                        extra.append(own - full[w[0]])
                        q = r['per_request'][w[0]]
                        spans.append(q['first'] - q['prefill_started'])
        out[arm] = dict(requests=len(inter), interleaved_host_ms=1e3 * median(inter),
                        extra_host_ms=1e3 * median(extra), span_ms=1e3 * median(spans),
                        serialization_share_upper=sum(inter) / (sum(inter) + sum(extra)))
    return out


def padded_attention(runs, coef):
    out = {}
    for trace in ('sampled_bursty', 'sampled_steady_4', 'sampled_steady_1', 'pressure_sampled'):
        waste, decode, steps = 0., 0., 0
        for r in runs:
            if r['arm'] != 'C0' or r['trace'] != trace or r['kind'] == 'instrumented':
                continue
            for it in r['iterations']:
                if it.get('width') and it.get('decode_s'):
                    waste += coef * (it['width'] * it['window'] - (it['kv_tokens'] + it['width']))
                    decode += it['decode_s']
                    steps += 1
        out[trace] = dict(steps=steps, padded_waste_s=waste, decode_s=decode, share=waste / decode)
    return out


def memory(runs):
    out = {}
    for r in runs:
        if r['kind'] == 'instrumented':
            continue
        m = r['memory']
        out.setdefault(f"{r['trace']}/{r['arm']}", []).append(
            ((m['peak_allocated'] - m['baseline_allocated'] - m['pool_bytes']) / 2 ** 20,
             (m['peak_reserved'] - m['peak_allocated']) / 2 ** 20, m['peak_reserved'] / 2 ** 30))
    return {k: dict(workspace_mib=median(x[0] for x in v), cache_mib=median(x[1] for x in v),
                    peak_reserved_gib=median(x[2] for x in v)) for k, v in sorted(out.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    runs = load_runs()
    post = json.loads((E9C / 'posthoc.json').read_text(encoding='utf-8'))
    fit = json.loads((HERE / 'costs_fit9c.json').read_text(encoding='utf-8'))
    c0i = next(r for r in runs if r['kind'] == 'instrumented' and r['arm'] == 'C0')
    gather = sum(c0i['profile']['gather'])
    out = dict(
        note='measured components (Phase 9B/9C formal evidence); reported values are quoted, not recomputed',
        queue_and_span_9c={k: dict(queue_ms=1e3 * v['queue_mean'], span_ms=1e3 * v['span_mean'],
                                   multi_chunk_span_ms=1e3 * v['multi_chunk_span_mean'])
                           for k, v in post['ttft'].items()},
        serialization_vs_chunk_execution=dict(
            cuda_event_attribution={a: dict(serialization_ms=v['per_request_ms']['serialization'],
                                            extra_chunk_execution_ms=v['per_request_ms']['dispatch_overhead'],
                                            serialization_share=v['serialization_share'])
                                    for a, v in post['serialization_vs_dispatch'].items()},
            host_time_bounds=host_split(runs),
            caveat=('CUDA-event chunk times are compared with synchronized C1 host times; attribution, not a '
                    'causal estimate. Extra chunk execution includes per-forward host dispatch, extra '
                    'projection/MLP launches, prefix gather and attention over the prefix, and the final '
                    'sampling, not only kernel-launch overhead.')),
        padded_attention_c0=padded_attention(runs, fit['cost']['step_per_row_token']),
        kv_gather_c0_steady_4=dict(gather_s=gather, decode_s=c0i['timing']['decode_s'],
                                   share=gather / c0i['timing']['decode_s'],
                                   phase9b_reported='2.7% / 4.0% / 5.3% of the width-8 paged step at windows 64/256/448'),
        host_dispatch_reported=dict(
            source='PHASE_08A_GPU_PROFILING_REPORT.md',
            eager_forward_host_ms='20.6-21.1 (flat in B)', decode_forward_gpu_kernel_ms='11.8-12.6 at B = 4',
            kernels_per_decode_step=1764, gpu_busy_share='27-50% of a decode step',
            cuda_graph_forward_ceiling='2.35x (B = 1), 2.04x (B = 4), 1.59x (B = 8)',
            long_context='B = 8 x 490 tokens: 44 ms GPU vs 21 ms host (GPU-bound)'),
        calibration_padded_window_cp1=json.loads(
            (V2 / 'phase9c/evidence/cp1-refs-calib-f2e35e9/qualify/qualify.json').read_text(encoding='utf-8')
        )['sections']['calibrate']['result']['decode'],
        allocator_memory_9c=memory(runs),
        reported_headlines=dict(
            phase9a='continuous batching numerically GO; P3 p99 ITL 2.19x (bursty) / 2.29x (steady_4) from prefill '
                    'interleaving',
            phase9b='paged KV capacity GO; reserved memory 1.10-1.13x from gather workspace and allocator cache; '
                    '32 x 448 decode step 137 ms vs 47 ms at 32 x 64 (padded window)',
            phase9c='C2 p99 ITL 0.43/0.66, p95 TTFT +1.04/+0.55 s (NO-GO)'))
    args.out.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: out[k] for k in ('serialization_vs_chunk_execution', 'padded_attention_c0',
                                          'kv_gather_c0_steady_4')}, indent=1))


if __name__ == '__main__':
    main()
