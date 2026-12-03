"""Independently recompute the worst archived vLLM FP16 score discrepancy on CPU."""

import argparse
import asyncio
from pathlib import Path

from fp16_audit_core import arithmetic_diagnostic, original_wave
from common import load_packet, protocol
from run_fp16_audit import saved_original


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workload', type=Path)
    parser.add_argument('--record', action='store_true', help='Record the computed maximum in Qualia')
    args = parser.parse_args()
    plan = protocol()
    packet = load_packet(args.workload, plan)
    source, scored = saved_original('vllm', packet, plan, original_wave(packet, plan))
    results = [(row, arithmetic_diagnostic(row['selected_logprobs'], score['forward_logprobs']))
               for row, score in zip(source, scored, strict=True)]
    original, diagnostic = max(results, key=lambda pair: pair[1]['fp64_max_abs_diff'])
    archived_fp64_max_logprob_error = diagnostic['fp64_max_abs_diff']
    print({'question_id': original['question_id'], 'draw': original['draw'],
           'worst_token_id': original['token_ids'][diagnostic['worst_token_index']], **diagnostic}, flush=True)
    if args.record:
        import qualia

        receipt = await qualia.add_evidence('archived_fp64_max_logprob_error', description='Maximum absolute log-probability difference recomputed in FP64 from saved Phase 2A FP16 vLLM and HF training-forward selected scores over eight vLLM trajectories; no new GPU inference')
        print(receipt, flush=True)
        if receipt.get('rejected_reason') or not receipt.get('claim_id'):
            raise RuntimeError('The archival arithmetic check was not recorded')


if __name__ == '__main__':
    asyncio.run(main())
