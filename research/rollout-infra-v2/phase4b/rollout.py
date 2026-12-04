"""In-process pinned vLLM V1 sampler audit and versioned rollout backend."""

from contextlib import contextmanager
from time import perf_counter

from adapter import inspect
from contract import Admission, CAP, CAPTURE_ERROR, SAMPLERS, validate_records
from startup_timing import vllm_init_spans

PROBE_IDS = tuple(range(15, 23))


class SamplerTap:
    """Observe the original sample once and gather from its probability input."""

    def __init__(self, torch):
        self.torch = torch
        self.ids = None
        self.rows = {}

    @contextmanager
    def install(self):
        from vllm.v1.sample.ops import topk_topp_sampler
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner

        original_sample = GPUModelRunner._sample
        original_draw = topk_topp_sampler.random_sample
        torch = self.torch
        tap = self

        def sample(runner, logits, spec_decode_metadata):
            if spec_decode_metadata is not None or logits is None or tap.ids is not None:
                raise RuntimeError('Expected one synchronous native sampler draw')
            tap.ids = tuple(runner.input_batch.req_ids)
            if len(tap.ids) != logits.shape[0] or len(set(tap.ids)) != len(tap.ids):
                raise RuntimeError('Sampler batch identity differs')
            tap.raw = logits.log_softmax(dim=-1, dtype=torch.float32)
            try:
                return original_sample(runner, logits, spec_decode_metadata)
            finally:
                tap.ids = None
                tap.raw = None

        def audited_draw(probs, generators):
            if tap.ids is None or set(generators) != set(range(len(tap.ids))):
                raise RuntimeError('Missing sampler request identity or independent RNG')
            before = probs.clone()  # The native draw may mutate its probability tensor.
            selected = original_draw(probs, generators)
            index = selected.long().reshape(-1, 1)
            support = before > 0
            raw = tap.raw
            evidence = torch.stack((before.gather(1, index).flatten().log(),
                                    raw.gather(1, index).flatten(), support.sum(dim=-1),
                                    raw.exp().masked_fill(support, 0).sum(dim=-1)), dim=-1).tolist()
            probes = raw[:, list(PROBE_IDS)].tolist()
            for key, token, values, probe in zip(tap.ids, selected.tolist(), evidence, probes, strict=True):
                if key in tap.rows:
                    raise RuntimeError('Multiple draws for a request in one engine step')
                tap.rows[key] = (token, *values, probe)
            return selected

        GPUModelRunner._sample = sample
        topk_topp_sampler.random_sample = audited_draw
        try:
            yield
        finally:
            topk_topp_sampler.random_sample = original_draw
            GPUModelRunner._sample = original_sample


class Backend:
    def __init__(self, torch, model, log):
        with log.span('vllm.import'):
            from vllm import LLM, SamplingParams
            from vllm.lora.request import LoRARequest
            from vllm.sampling_params import RequestOutputKind
        with vllm_init_spans(log), log.span('vllm.initialize'):
            self.llm = LLM(model=str(model), dtype='float16', enforce_eager=True, max_model_len=256,
                           max_num_seqs=4, max_num_batched_tokens=512, gpu_memory_utilization=.42,
                           enable_prefix_caching=False, enable_chunked_prefill=True, enable_lora=True,
                           max_lora_rank=8, max_loras=1, max_cpu_loras=2, enable_sleep_mode=False,
                           generation_config='vllm', logprobs_mode='processed_logprobs',
                           trust_remote_code=False, load_format='safetensors', seed=0)
        self.engine = self.llm.llm_engine
        self.scheduler = self.engine.engine_core.engine_core.scheduler
        config = self.engine.vllm_config
        if config.cache_config.enable_prefix_caching or config.model_config.logprobs_mode != 'processed_logprobs':
            raise RuntimeError('Engine started with unexpected cache or logprob configuration')
        self.cache = dict(blocks=config.cache_config.num_gpu_blocks, block_tokens=config.cache_config.block_size)
        self.tap = SamplerTap(torch)
        self.log, self.admission = log, Admission()
        self.params, self.delta, self.request = SamplingParams, RequestOutputKind.DELTA, LoRARequest
        self.lora = None

    def activate(self, path, base):
        policy = inspect(path, base)
        old = self.admission.policy
        if self.engine.has_unfinished_requests():
            raise RuntimeError('Cannot exchange adapters while the engine has pending requests')
        self.admission.activate(policy)
        try:
            with self.log.span('vllm.invalidate_cache', policy=policy.version):
                if self.scheduler.reset_prefix_cache() is not True:
                    raise RuntimeError('Prefix cache reset failed')
            with self.log.span('vllm.synchronize_adapter', policy=policy.version):
                if old is not None and not self.engine.remove_lora(old.adapter_id):
                    raise RuntimeError('Previous adapter was not removed')
                request = self.request(f'phase4b-{policy.version}-{policy.adapter[:12]}', policy.adapter_id, str(path))
                if not self.engine.add_lora(request) or self.engine.list_loras() != {policy.adapter_id}:
                    raise RuntimeError('Adapter install or residency receipt differs')
                self.lora = request
        except Exception:
            self.admission.policy = None
            self.lora = None
            raise
        return policy

    def generate(self, prompts, policy, eos_ids, width, *, cap=CAP):
        """Prompt plans are supplied by the controller with explicit policy identity."""
        longest = max(len(r['prompt_ids']) for r in prompts.values())
        if (not 1 <= width <= 4 or longest * width > 512 or cap < 1
                or longest + cap > self.engine.vllm_config.model_config.max_model_len):
            raise ValueError('Wave exceeds the no-chunk sampling audit geometry')
        rows = []
        start = perf_counter()
        with self.tap.install():
            ordered = list(prompts.items())
            for offset in range(0, len(ordered), width):
                wave = {}
                for key, request in ordered[offset:offset + width]:
                    self.admission.submit(key, policy)
                    plan = dict(SAMPLERS[request['sampler']], max_tokens=cap, n=1, logprobs=0,
                                seed=request['seed'], min_p=0., stop_token_ids=eos_ids,
                                detokenize=False, output_kind=self.delta)
                    self.engine.add_request(key, dict(prompt_token_ids=request['prompt_ids']), self.params(**plan),
                                            lora_request=self.lora)
                    wave[key] = dict(request, request_id=key, policy=policy.receipt(), generated_ids=[],
                                     engine_logp=[], behavior_logp=[], raw_logp=[], support=[], excluded_raw_mass=[])
                while self.engine.has_unfinished_requests():
                    self.tap.rows.clear()
                    for output in self.engine.step():
                        row = wave[output.request_id]
                        completion, = output.outputs
                        if list(output.prompt_token_ids) != row['prompt_ids']:
                            raise RuntimeError('Engine returned a different tokenized prompt')
                        if completion.token_ids:
                            token, = completion.token_ids
                            chosen, = completion.logprobs
                            observed, behavior, raw, support, excluded, probe = self.tap.rows.pop(output.request_id)
                            reported = chosen[token].logprob
                            if observed != token:
                                raise RuntimeError('Actual sampler token differs from engine output token')
                            for key, value in (('generated_ids', token), ('behavior_logp', behavior),
                                               ('engine_logp', reported), ('raw_logp', raw), ('support', int(support)),
                                               ('excluded_raw_mass', excluded)):
                                row[key].append(value)
                            if 'first_probe' not in row:
                                row['first_probe'] = probe
                        if output.finished:
                            row['finish_reason'] = completion.finish_reason
                            self.admission.finish(output.request_id)
                    if self.tap.rows:
                        raise RuntimeError('The sampler produced tokens not joined to output records')
                rows.extend(wave.values())
        validate_records(rows, policy, prompts, eos_ids, cap=cap)
        return rows, perf_counter() - start


def fidelity(rows):
    captures = [abs(x - y) for r in rows for x, y in zip(r['behavior_logp'], r['engine_logp'], strict=True)]
    raw = [abs(x - y) for r in rows if r['sampler'] == 'raw'
           for x, y in zip(r['behavior_logp'], r['raw_logp'], strict=True)]
    return dict(max_output_error=max(captures), max_unfiltered_raw_error=max(raw, default=0.),
                passed=max(captures + raw) <= CAPTURE_ERROR)
