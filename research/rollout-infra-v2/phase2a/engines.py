"""Offline token-in/token-out adapters for the pinned inference engines."""

from dataclasses import dataclass
import math
import sys

from common import V2


@dataclass(frozen=True)
class Completion:
    token_ids: tuple[int, ...]
    finish: str | None
    logprobs: tuple[float, ...] | None = None


def checked_completion(result, cap, *, fixed, eos_ids, audit=False):
    ids = result.token_ids
    if result.finish not in (None, 'length', 'stop'):
        raise ValueError(f'Unexpected engine finish reason {result.finish}')
    if not 0 < len(ids) <= cap or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError('Engine returned empty, over-cap, or invalid token IDs')
    if fixed and len(ids) != cap:
        raise ValueError('EOS-ignoring fixed workload must generate exactly the token cap')
    if not fixed:
        if any(token in eos_ids for token in ids[:-1]):
            raise ValueError('Engine returned tokens after the first EOS')
        if len(ids) < cap and ids[-1] not in eos_ids:
            raise ValueError('Short sampled completion did not include its EOS token')
        if result.finish == 'stop' and ids[-1] not in eos_ids:
            raise ValueError('Sampled stop must name one of the frozen EOS tokens')
    if audit and (result.logprobs is None or len(result.logprobs) != len(ids)
                  or not all(math.isfinite(value) and value <= 1e-6 for value in result.logprobs)):
        raise ValueError('Audit requires one finite selected log probability per generated token')
    return result


class HuggingFace:
    def __init__(self, model, dtype, device, packet):
        import torch
        from transformers import AutoModelForCausalLM

        sys.path.insert(0, str(V2))
        from rollout_policy import generation_seed

        self.torch = torch
        self.generation_seed = generation_seed
        self.pad = packet['pad_token_id']
        self.eos = packet['eos_token_ids']
        self.model = AutoModelForCausalLM.from_pretrained(
            model, dtype=getattr(torch, dtype), attn_implementation='sdpa',
            local_files_only=True, trust_remote_code=False, use_safetensors=True,
        ).to(device).eval()
        self.device = next(self.model.parameters()).device

    def generate(self, prompts, seeds, cap, *, fixed, audit=False):
        from transformers import GenerationConfig

        torch = self.torch
        width = max(map(len, prompts))
        ids = torch.tensor([[self.pad] * (width - len(p)) + p for p in prompts], device=self.device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        config = GenerationConfig(
            do_sample=not fixed, temperature=1.0, top_p=1.0, top_k=None if fixed else 0,
            max_new_tokens=cap, pad_token_id=self.pad, eos_token_id=[] if fixed else self.eos,
            use_cache=True, return_dict_in_generate=audit, output_scores=audit,
        )
        with self.generation_seed(seeds[0], self.device), torch.inference_mode():
            out = self.model.generate(input_ids=ids, attention_mask=mask, generation_config=config,
                                      use_model_defaults=False)
            sequence = out.sequences if audit else out
            tails = sequence[:, width:]
            if audit:
                selected = torch.stack([
                    scores.float().log_softmax(-1).gather(1, tails[:, t:t + 1]).squeeze(1)
                    for t, scores in enumerate(out.scores)
                ], dim=1).tolist()
            tokens = tails.tolist()
        results = []
        for i, row in enumerate(tokens):
            stop = None if fixed else next((j for j, token in enumerate(row) if token in self.eos), None)
            length = len(row) if stop is None else stop + 1
            results.append(Completion(tuple(row[:length]), 'length' if stop is None else 'stop',
                                      tuple(selected[i][:length]) if audit else None))
        return results

    def close(self):
        pass


class Vllm:
    def __init__(self, model, dtype, packet, plan):
        from vllm import LLM, SamplingParams

        self.params = SamplingParams
        self.eos = packet['eos_token_ids']
        self.engine = LLM(
            model=str(model), dtype=dtype, tensor_parallel_size=1, trust_remote_code=False, load_format='safetensors',
            skip_tokenizer_init=True, generation_config='vllm', seed=plan['seed'],
            enable_prefix_caching=False, enable_chunked_prefill=False,
            max_model_len=plan['context_limit'], max_num_seqs=32, max_num_batched_tokens=32768,
            gpu_memory_utilization=plan['engine_memory_fraction'],
        )

    def generate(self, prompts, seeds, cap, *, fixed, audit=False):
        params = [self.params(
            n=1, temperature=0.0 if fixed else 1.0, top_k=-1, top_p=1.0, min_p=0.0,
            max_tokens=cap, seed=seed, ignore_eos=fixed, stop_token_ids=[] if fixed else self.eos,
            detokenize=False, logprobs=0 if audit else None,
        ) for seed in seeds]
        outputs = self.engine.generate([{'prompt_token_ids': ids} for ids in prompts], params, use_tqdm=False)
        results = []
        for request, prompt in zip(outputs, prompts, strict=True):
            if list(request.prompt_token_ids) != prompt or len(request.outputs) != 1:
                raise ValueError('vLLM prompt alignment or completion count changed')
            row = request.outputs[0]
            ids = tuple(row.token_ids)
            selected = tuple(step[token].logprob for step, token in zip(row.logprobs, ids, strict=True)) if audit else None
            results.append(Completion(ids, row.finish_reason, selected))
        return results

    def close(self):
        pass


class Sglang:
    def __init__(self, model, dtype, packet, plan):
        from sglang import Engine

        self.eos = packet['eos_token_ids']
        self.engine = Engine(
            model_path=str(model), dtype=dtype, tp_size=1, trust_remote_code=False, load_format='safetensors',
            skip_tokenizer_init=True, disable_radix_cache=True, chunked_prefill_size=-1,
            context_length=plan['context_limit'], max_running_requests=32, max_prefill_tokens=32768,
            mem_fraction_static=plan['engine_memory_fraction'], random_seed=plan['seed'],
            cuda_graph_max_bs=32,
        )

    def generate(self, prompts, seeds, cap, *, fixed, audit=False):
        params = [{
            'n': 1, 'temperature': 0.0 if fixed else 1.0, 'top_k': -1, 'top_p': 1.0, 'min_p': 0.0,
            'max_new_tokens': cap, 'sampling_seed': seed, 'ignore_eos': fixed,
            'stop_token_ids': [] if fixed else self.eos, 'no_stop_trim': True,
        } for seed in seeds]
        outputs = self.engine.generate(input_ids=prompts, sampling_params=params, return_logprob=audit,
                                       top_logprobs_num=0 if audit else None)
        if isinstance(outputs, dict) and len(prompts) == 1:
            outputs = [outputs]
        results = []
        for row in outputs:
            ids = tuple(row['output_ids'])
            meta = row['meta_info']
            selected = None
            if audit:
                entries = meta['output_token_logprobs']
                if tuple(entry[1] for entry in entries) != ids:
                    raise ValueError('SGLang selected log probabilities do not align with generated IDs')
                selected = tuple(entry[0] for entry in entries)
            reason = meta['finish_reason']
            results.append(Completion(ids, reason['type'] if reason else None, selected))
        return results

    def close(self):
        self.engine.shutdown()


def open_engine(name, model, dtype, device, packet, plan):
    if name == 'hf':
        return HuggingFace(model, dtype, device, packet)
    if device != 'cuda':
        raise ValueError('vLLM and SGLang benchmark lanes require a Linux CUDA device')
    return {'vllm': Vllm, 'sglang': Sglang}[name](model, dtype, packet, plan)
