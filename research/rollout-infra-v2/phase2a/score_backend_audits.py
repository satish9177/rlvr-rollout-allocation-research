"""Score emitted backend tokens with the same-dtype Hugging Face training forward."""

import argparse
import math
from pathlib import Path
import sys

from common import V2, load_json, load_packet, protocol, verify_model, write_json
from engines import Completion, checked_completion


def check_audit(audit, packet, plan):
    if audit['workload_sha256'] != packet['workload_sha256'] or audit['protocol_sha256'] != packet['protocol_sha256']:
        raise ValueError('Audit does not use the frozen prompt packet')
    model = plan['models'][packet['model_key']]
    if (audit['model'], audit['revision']) != (model['id'], model['revision']):
        raise ValueError('Audit checkpoint differs from the frozen prompt packet')
    expected = [(question, draw) for question in packet['questions'][:plan['audit']['questions']]
                for draw in range(plan['group_size'])]
    for row, (question, draw) in zip(audit['rows'], expected, strict=True):
        if (row['question_id'], row['draw'], row['prompt_token_ids']) != (question['id'], draw, question['token_ids']):
            raise ValueError('Audit prompt tokens or ordering differ from the protocol')
        checked_completion(Completion(tuple(row['token_ids']), row['finish'], tuple(row['selected_logprobs'])),
                           plan['audit']['cap'], fixed=False, eos_ids=packet['eos_token_ids'], audit=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--workload', type=Path, required=True)
    parser.add_argument('--input', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True, help='New score comparison JSON file')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('--out must name a new file')
    plan = protocol()
    packet = load_packet(args.workload, plan)
    audits = [load_json(path) for path in args.input]
    for audit in audits:
        check_audit(audit, packet, plan)
    if len({audit['engine'] for audit in audits}) != len(audits) or any(
        (audit['dtype'], audit['device'], audit['suite']) != (audits[0]['dtype'], args.device, audits[0]['suite'])
        for audit in audits
    ):
        raise ValueError('Audits must use distinct engines and the same suite, dtype and device')
    verify_model(args.model_dir, plan['models'][packet['model_key']])

    sys.path.insert(0, str(V2))
    import torch
    from transformers import AutoModelForCausalLM
    from grpo_update import assert_deterministic_forward
    from rollout_policy import score_response
    from sampling_contract import BF16_MEAN_LOGPROB_ATOL, compare_chosen_logprobs, default_logprob_atol

    dtype = audits[0]['dtype']
    maximum = default_logprob_atol(dtype)
    mean_cap = min(maximum, BF16_MEAN_LOGPROB_ATOL)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=getattr(torch, dtype), attn_implementation='sdpa',
        local_files_only=True, trust_remote_code=False, use_safetensors=True,
    ).to(args.device).train()
    assert_deterministic_forward(model)
    receipt = {'workload_sha256': packet['workload_sha256'], 'protocol_sha256': packet['protocol_sha256'],
               'reference': 'HF training-mode dropout-free base-model forward', 'torch_version': str(torch.__version__),
               'dtype': dtype, 'device': args.device, 'max_tolerance': maximum, 'mean_tolerance': mean_cap,
               'engines': {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for audit in audits:
            evidence = []
            for row in audit['rows']:
                forward, _ = score_response(model, row['prompt_token_ids'], row['token_ids'])
                old = forward.new_tensor(row['selected_logprobs'])
                stats = compare_chosen_logprobs(old, forward, max_tol=maximum, mean_tol=mean_cap)
                stats = {key: None if isinstance(val, float) and not math.isfinite(val) else val
                         for key, val in stats.items()}
                ratio = (forward.double() - old.double()).exp().mean().item()
                evidence.append({**row, **stats, 'mean_importance_ratio': ratio if math.isfinite(ratio) else None,
                                 'forward_logprobs': [n if math.isfinite(n) else None for n in forward.tolist()]})
            receipt['engines'][audit['engine']] = {'passed': all(row['passed'] for row in evidence),
                                                   'engine_version': audit['engine_version'], 'rows': evidence}
            write_json(args.out, receipt)
    print({key: item['passed'] for key, item in receipt['engines'].items()}, flush=True)


if __name__ == '__main__':
    main()
