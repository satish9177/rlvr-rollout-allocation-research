"""Which part of the padded geometry moves FP32 log probabilities: the masked prefill or the masked decode?

Identical token histories (serial greedy and serial sampled rows on the 32 development prompts, diagnostic seed
namespace) are replayed in forced mode in several geometries and compared step by step with the serial B = 1
replay. Development data only; no gate is evaluated here.
Usage: python diagnose_geometry.py --model DIR --out NEW_DIR
"""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
from time import monotonic

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hf_batched as hb  # noqa: E402
import batched  # noqa: E402
from common import write_json  # noqa: E402
from freeze_hf_bank import derived_seed  # noqa: E402

import torch  # noqa: E402

GEOMETRIES = {'shared4': None, 'joint8': 'joint', 'separate8': 'separate', 'joint4': 'joint', 'separate4': 'separate'}


def compare(batch_logits, serial_logits, tokens):
    a = torch.stack(batch_logits).double().log_softmax(-1)
    b = torch.stack(serial_logits).double().log_softmax(-1)
    index = torch.tensor(tokens).unsqueeze(1)
    chosen = (a.gather(1, index) - b.gather(1, index)).abs().squeeze(1)
    full = (a - b).abs().max(-1).values
    pa, pb = torch.stack(batch_logits).softmax(-1).double(), torch.stack(serial_logits).softmax(-1).double()
    tv = .5 * (pa - pb).abs().sum(-1)
    return chosen, full, tv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.workload = hb.WORKLOAD
    args.out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    ctx = hb.Context(args, 'phase7a-diagnose')
    ids = sorted(ctx.data['development'])
    report = {}
    for label in ('zero', 'synthetic', 'trained'):
        policy, admission = ctx.use(label)
        histories = []
        for i in ids:
            histories.append(('greedy', i, hb.serial_greedy(ctx, ctx.prompts[i], hb.EVAL_CAP)['generated_ids']))
            seed = derived_seed('phase7a-diagnose', label, i)
            row = hb.serial_row(ctx, policy, admission, ctx.prompts[i], seed, hb.EVAL_CAP, 'diagnose')
            histories.append(('sampled', i, row['generated_ids']))
        serial = [hb.replay_serial(ctx, ctx.prompts[i], tokens) for _, i, tokens in histories]
        stats = defaultdict(lambda: dict(rows=0, first_chosen=0., first_full=0., later_chosen=0., later_full=0.,
                                         max_tv=0., rows_over_chosen=0, rows_over_full=0))
        for geometry, prefill in GEOMETRIES.items():
            size = int(geometry[-1])
            if prefill is None:
                # Shared prompt, no padding: the same history repeated across the batch.
                batches = [[k] * size for k in range(len(histories))]
            else:
                # Mixed prompts: greedy and sampled rows of different prompts interleaved.
                order = sorted(range(len(histories)), key=lambda k: (histories[k][0], k))
                batches = hb.chunks(order, size)
            for batch in batches:
                recorder = hb.Recorder(len(batch))
                batched.decode(ctx.model, [ctx.prompts[histories[k][1]] for k in batch], hb.EVAL_CAP, ctx.eos,
                               ctx.pad, mode='forced', forced=[histories[k][2] for k in batch], observe=recorder,
                               prefill=prefill or 'joint')
                for j, k in enumerate(batch[:1] if prefill is None else batch):
                    kind, _, tokens = histories[k]
                    chosen, full, tv = compare(recorder.logits[j], serial[k], tokens)
                    s = stats[f'{geometry}/{kind}']
                    s['rows'] += 1
                    s['first_chosen'] = max(s['first_chosen'], chosen[0].item())
                    s['first_full'] = max(s['first_full'], full[0].item())
                    if len(tokens) > 1:
                        s['later_chosen'] = max(s['later_chosen'], chosen[1:].max().item())
                        s['later_full'] = max(s['later_full'], full[1:].max().item())
                    s['max_tv'] = max(s['max_tv'], tv.max().item())
                    s['rows_over_chosen'] += bool(chosen.max() > 1e-4)
                    s['rows_over_full'] += bool(full.max() > 1e-4)
        report[label] = dict(stats)
        for key, value in sorted(stats.items()):
            print(label, key, {k: (f'{v:.2e}' if isinstance(v, float) else v) for k, v in value.items()}, flush=True)
    write_json(args.out / 'diagnose_geometry.json', dict(version=hb.VERSION, report=report,
                                                         elapsed_s=monotonic() - started))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
