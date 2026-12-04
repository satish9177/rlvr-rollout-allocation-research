"""One targeted follow-up on the first divergent FP16 replay sublayer."""

import argparse
from pathlib import Path
from time import monotonic

from common import load_model, memory, setup, write_json
from adapter import attach
from numerics import RESPONSE_INDEX, replay_rows, score_case

import torch


def tensor_error(a, b):
    delta = a.float() - b.float()
    return dict(max_abs=delta.abs().max().item(), rms=delta.square().mean().sqrt().item(),
                changed=int(delta.count_nonzero().item()), elements=delta.numel())


def mlp_input(model, row):
    x = []
    mlp = model.model.layers[0].mlp

    def save_input(_module, args):
        x.append(args[0].detach().clone())

    handle = mlp.register_forward_pre_hook(save_input)
    try:
        ids = torch.tensor([row['prompt_ids'] + row['generated_ids']], device='cuda')
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    finally:
        handle.remove()
    result, = x
    return result


def layer_probe(layer, inputs, position):
    slots = {}
    def hook(name):
        def save(_module, _inputs, output):
            slots[name] = output[0, position].detach().clone()
        return save
    handles = [getattr(layer, name).register_forward_hook(hook(name))
               for name in ('gate_proj', 'up_proj', 'down_proj')]
    try:
        layer(inputs)
    finally:
        for handle in handles:
            handle.remove()
    return slots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    start = monotonic()
    rows, suspect, _ = replay_rows(args.prior)
    log, base = setup(torch, args, 'phase4c-gemm-probe-v1')
    model = load_model(torch, args.model, torch.float16, log)
    policy, _ = attach(torch, model, args.prior / 'adapters/v000', base)
    if rows[suspect]['policy'] != policy.receipt():
        raise ValueError('Replay adapter identity differs')
    with torch.inference_mode():
        initial = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        results = []
        try:
            for reduced in (initial, False) if initial else (False,):
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = reduced
                original = mlp_input(model, rows[suspect])
                replicated = original.repeat(4, 1, 1)
                position = len(rows[suspect]['prompt_ids']) + RESPONSE_INDEX - 1
                layer = model.model.layers[0].mlp
                a, b = layer_probe(layer, original, position), layer_probe(layer, replicated, position)
                single, _ = score_case(model, rows, suspect, 1, 'default', False)
                batch, _ = score_case(model, rows, suspect, 4, 'default', False)
                xs, ys = [record['scores'][suspect]['logp'][RESPONSE_INDEX] for record in (single, batch)]
                results.append(dict(reduced_precision_reduction=reduced,
                                    identical_mlp_input=torch.equal(original[0], replicated[0]),
                                    leaves={name: tensor_error(a[name], b[name]) for name in a},
                                    single_logp=xs, batch_logp=ys, width_delta=ys-xs))
        finally:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = initial
    write_json(args.out / 'result.json', dict(cases=results, wall_s=monotonic()-start, memory=memory(torch)))


if __name__ == '__main__':
    main()
