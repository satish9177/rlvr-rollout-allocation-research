"""Sampling and differentiable scoring for the same full-support rollout policy."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib

import torch
from torch.nn import functional as F
from transformers import GenerationConfig, LogitsProcessor, StoppingCriteria

from sampling_contract import EVAL_SAMPLING, TRAIN_SAMPLING

PROMPT = (
    'Solve the following problem. End with a separate line in the exact format '
    '#### followed by the numerical answer.\n\n'
)


def stable_seed(label):
    # Keep logged seeds exactly representable by JSON readers using IEEE-754 doubles.
    return int.from_bytes(hashlib.sha256(label.encode('utf-8')).digest()[:8], 'big') >> 11


def prompt_tokens(tokenizer, question):
    return tuple(tokenizer.apply_chat_template(
        [{'role': 'user', 'content': PROMPT + question}],
        tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False,
    ))


@dataclass(frozen=True)
class Response:
    token_ids: tuple[int, ...]
    text: str
    truncated: bool
    old_logprobs: tuple[float, ...] = ()
    policy_version: int | None = None


class CaptureScores(LogitsProcessor):
    """Observe the unfiltered training policy's current generation scores."""

    def __init__(self):
        self.pending = None
        self.selected = []

    def __call__(self, input_ids, scores):
        self.pending = scores
        return scores


class CaptureSelected(StoppingCriteria):
    """Observe the tokens appended by generate without changing its stopping decision."""

    def __init__(self, capture, batch_size, device):
        self.capture = capture
        self.keep_going = torch.zeros(batch_size, dtype=torch.bool, device=device)

    def __call__(self, input_ids, scores, **kwargs):
        logits = self.capture.pending
        token_logits = logits.gather(1, input_ids[:, -1:]).squeeze(1)
        self.capture.selected.append(token_logits - logits.logsumexp(dim=-1))
        self.capture.pending = None
        return self.keep_going


@contextmanager
def generation_seed(seed, device):
    cuda_devices = [device.index] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        yield


def generate_batch(model, tokenizer, prompts, max_new_tokens, seed, *,
                   policy_version=None, greedy=False, capture_full_scores=False, use_cache=True):
    """Generate one batch. Adding a version selects the training rollout policy."""
    if not prompts or not all(prompts) or max_new_tokens < 1:
        raise ValueError('Generation requires nonempty prompts and a positive token cap')
    training_rollout = policy_version is not None
    if (greedy and training_rollout) or (capture_full_scores and not training_rollout):
        raise ValueError('Generation score capture requires sampled training rollouts')

    model.eval()
    device = next(model.parameters()).device
    pad = tokenizer.pad_token_id
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    if pad is None or None in eos_ids:
        raise ValueError('Generation requires pad and EOS token IDs')
    width = max(map(len, prompts))
    inputs = torch.tensor([[pad] * (width - len(p)) + list(p) for p in prompts], device=device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)

    # An explicit config prevents checkpoint generation defaults from silently warping the policy.
    sampling = TRAIN_SAMPLING if training_rollout else EVAL_SAMPLING
    if greedy:
        sampling = {'do_sample': False}
    config = GenerationConfig(
        max_new_tokens=max_new_tokens, pad_token_id=pad, eos_token_id=list(sorted(eos_ids)),
        use_cache=use_cache, return_dict_in_generate=capture_full_scores, output_scores=capture_full_scores, **sampling,
    )
    kwargs = {}
    if training_rollout:
        capture = CaptureScores()
        kwargs['logits_processor'] = [capture]
        kwargs['stopping_criteria'] = [CaptureSelected(capture, len(prompts), device)]

    with generation_seed(seed, device), torch.inference_mode():
        generated = model.generate(
            input_ids=inputs, attention_mask=mask, generation_config=config,
            use_model_defaults=False, **kwargs,
        )
        sequences = generated.sequences if capture_full_scores else generated
        token_rows = sequences[:, width:].tolist()
        if training_rollout:
            if len(capture.selected) != sequences.shape[1] - width:
                raise RuntimeError('Missing per-token generation scores')
            log_rows = torch.stack(capture.selected, dim=1).tolist()

    responses = []
    for row, tokens in enumerate(token_rows):
        eos_index = next((i for i, token in enumerate(tokens) if token in eos_ids), None)
        stop = eos_index + 1 if eos_index is not None else len(tokens)
        ids = tuple(tokens[:stop])
        responses.append(Response(
            ids, tokenizer.decode(ids, skip_special_tokens=True),
            eos_index is None and stop == max_new_tokens,
            tuple(log_rows[row][:stop]) if training_rollout else (), policy_version,
        ))
    if capture_full_scores:
        # Diagnostic only. Retaining vocabulary scores would be expensive at production batch sizes.
        return responses, generated
    return responses


def score_response(model, prompt, response, *, entropy=False):
    """Teacher force exact input IDs and score only the causal response targets, including EOS."""
    if not prompt or not response:
        raise ValueError('Scoring requires nonempty prompt and response tokens')
    device = next(model.parameters()).device
    input_ids = torch.tensor([list(prompt) + list(response)], device=device)
    outputs = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False)
    logits = outputs.logits[0, len(prompt) - 1:-1, :].float()
    logprobs = F.log_softmax(logits, dim=-1)
    selected = logprobs.gather(1, input_ids[0, len(prompt):].unsqueeze(1)).squeeze(1)
    entropy_sum = 0.0
    if entropy:
        with torch.no_grad():
            entropy_sum = -(logprobs.exp() * logprobs).sum().item()
    return selected, entropy_sum
