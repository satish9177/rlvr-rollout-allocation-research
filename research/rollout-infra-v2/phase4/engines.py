"""Persistent HF and pinned vLLM engines for the local benchmark only."""

from time import perf_counter

from lab import HFStreamer, Stream
from startup_timing import vllm_init_spans


class HFEngine:
    def __init__(self, torch, model, args, log, pad_id):
        self.torch, self.pad_id = torch, pad_id
        with log.span('hf.import_model_api'):
            from transformers import AutoModelForCausalLM, GenerationConfig
        self.config = GenerationConfig
        with log.span('hf.weights_load'):
            self.model = AutoModelForCausalLM.from_pretrained(
                model, dtype=getattr(torch, args.dtype), local_files_only=True, trust_remote_code=False,
                use_safetensors=True, attn_implementation='sdpa').eval()
        with log.span('hf.weights_to_cuda'):
            self.model.to('cuda')
            torch.cuda.synchronize()
        self.description = dict(attention='sdpa', cache='dynamic', engine_mode='eager')

    def reset(self):
        pass

    def run(self, prompts, width, cap):
        torch = self.torch
        cfg = self.config(do_sample=False, max_new_tokens=cap, eos_token_id=[], pad_token_id=self.pad_id,
                          use_cache=True, cache_implementation='dynamic', return_dict_in_generate=True)
        rows = []
        kv_peak = 0
        wall = perf_counter()
        with torch.inference_mode():
            for start_index in range(0, len(prompts), width):
                batch = prompts[start_index:start_index + width]
                start = perf_counter()
                streamer = HFStreamer(batch, start)
                ids = torch.tensor(batch, device='cuda')
                output = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                             generation_config=cfg, use_model_defaults=False, streamer=streamer)
                end = perf_counter()
                for stream in streamer.streams:
                    rows.append(stream.finish(cap, end))
                caches = (value for layer in output.past_key_values.layers for value in (layer.keys, layer.values))
                kv_peak = max(kv_peak, sum(value.numel() * value.element_size() for value in caches))
                del output
        return rows, perf_counter() - wall, dict(hf_final_dynamic_kv_bytes_peak=kv_peak, kv_peak_active_fraction=None)


class VllmEngine:
    def __init__(self, model, args, log, kv_token_bytes):
        with log.span('vllm.import'):
            from vllm import LLM, SamplingParams
            from vllm.sampling_params import RequestOutputKind
        with vllm_init_spans(log), log.span('vllm.construct_engine'):
            self.llm = LLM(model=str(model), dtype=args.dtype, tensor_parallel_size=1,
                           enforce_eager=args.mode == 'eager', max_model_len=args.context,
                           max_num_seqs=args.max_width, max_num_batched_tokens=args.batched_tokens,
                           gpu_memory_utilization=args.memory_fraction, enable_prefix_caching=args.cache,
                           enable_chunked_prefill=True, generation_config='vllm', trust_remote_code=False,
                           skip_tokenizer_init=args.suite != 'diagnostic', load_format='safetensors', seed=0)
        self.params, self.delta = SamplingParams, RequestOutputKind.DELTA
        self.engine = self.llm.llm_engine
        self.scheduler = self.engine.engine_core.engine_core.scheduler
        config = self.engine.vllm_config
        blocks, size = config.cache_config.num_gpu_blocks, config.cache_config.block_size
        if not blocks or not size or config.cache_config.enable_prefix_caching != args.cache:
            raise RuntimeError('Unexpected vLLM KV allocation or prefix caching')
        self.description = dict(engine_mode=args.mode, prefix_cache=args.cache, kv_blocks=blocks, kv_block_size=size,
                                kv_allocated_token_slots=blocks * size, kv_allocated_bytes_est=blocks * size * kv_token_bytes,
                                cudagraph_mode=str(config.compilation_config.cudagraph_mode),
                                chunked_prefill=config.scheduler_config.enable_chunked_prefill)
        self.serial = 0

    def reset(self):
        if self.engine.has_unfinished_requests():
            raise RuntimeError('Engine reset with unfinished requests')
        if self.description['prefix_cache'] and self.scheduler.reset_prefix_cache() is not True:
            raise RuntimeError('vLLM did not confirm prefix reset')

    def run(self, prompts, width, cap):
        kv_padded = max((len(p) + cap + self.description['kv_block_size'] - 1)
                        // self.description['kv_block_size'] for p in prompts) * width
        if kv_padded >= self.description['kv_blocks']:
            raise RuntimeError('Declared concurrency cannot fit the allocated KV cache')
        params = self.params(n=1, temperature=0, max_tokens=cap, ignore_eos=True, detokenize=False,
                             output_kind=self.delta)
        manager = self.scheduler.kv_cache_manager
        peak, steps, next_index = manager.usage, 0, 0
        pending, rows = {}, {}
        start = perf_counter()
        while next_index < len(prompts) or pending:
            while next_index < len(prompts) and len(pending) < width:
                key = str(self.serial)
                prompt = prompts[next_index]
                pending[key] = (next_index, Stream(prompt, perf_counter()))
                self.engine.add_request(key, {'prompt_token_ids': prompt}, params)
                self.serial += 1
                next_index += 1
            outputs = self.engine.step()
            observed = perf_counter()
            steps += 1
            peak = max(peak, manager.usage)
            for output in outputs:
                index, stream = pending[output.request_id]
                completion, = output.outputs
                stream.push(list(completion.token_ids), observed)
                if output.finished:
                    pending.pop(output.request_id)
                    cached = output.num_cached_tokens
                    if (completion.finish_reason != 'length' or list(output.prompt_token_ids) != stream.prompt
                            or type(cached) is not int or not 0 <= cached < len(stream.prompt)
                            or (cached and not self.description['prefix_cache'])):
                        raise RuntimeError('vLLM engine returned unexpected request identity, finish or cache telemetry')
                    rows[index] = stream.finish(cap, observed, cached)
        wall = perf_counter() - start
        if self.engine.has_unfinished_requests():
            raise RuntimeError('Engine did not drain')
        return [rows[i] for i in range(len(prompts))], wall, dict(kv_peak_active_fraction=peak, engine_steps=steps)

    def diagnostic_request(self, prompt):
        output, = self.llm.generate([prompt], self.params(temperature=0, max_tokens=8), use_tqdm=False)
        completion, = output.outputs
        if not output.finished or len(completion.token_ids) != 8:
            raise RuntimeError('Eight-token diagnostic did not complete')
        return dict(prompt_ids=list(output.prompt_token_ids), generated_ids=list(completion.token_ids),
                    finish_reason=completion.finish_reason)
