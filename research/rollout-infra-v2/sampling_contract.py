"""V2: separate unfiltered training policy from historical evaluation policy."""
import torch
import torch.nn.functional as F

TRAIN_SAMPLING = dict(do_sample=True, temperature=1.0, top_p=1.0,
                      top_k=0, repetition_penalty=1.0, no_repeat_ngram_size=0,
                      typical_p=1.0, epsilon_cutoff=0.0, eta_cutoff=0.0)
EVAL_SAMPLING = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
EVAL_SEED_TAG = 'rlvr-v2-eval-v1'
BF16_MEAN_LOGPROB_ATOL = 0.02


def default_logprob_atol(dtype):
    return 0.05 if dtype in ('bfloat16', 'float16') else 0.0001


def chosen_logprobs(scores, ids):
    """Scores: [tokens, vocab]; ids: generated token IDs (no padding)."""
    if scores.ndim != 2 or ids.ndim != 1 or scores.shape[0] != ids.shape[0] or not ids.numel():
        raise ValueError('expected nonempty aligned token scores and IDs')
    return F.log_softmax(scores.float(), dim=-1).gather(1, ids[:, None]).squeeze(1)


def compare_chosen_logprobs(behavior, teacher, max_tol=0.05, mean_tol=BF16_MEAN_LOGPROB_ATOL):
    if behavior.ndim != 1 or teacher.shape != behavior.shape or not behavior.numel():
        raise ValueError('expected nonempty aligned vectors')
    finite = bool(torch.isfinite(behavior).all() and torch.isfinite(teacher).all())
    delta = (behavior.float() - teacher.float()).abs()
    maximum, mean = float(delta.max()), float(delta.mean())
    return {'tokens': behavior.numel(), 'max_abs_diff': maximum, 'mean_abs_diff': mean,
            'finite': finite, 'passed': finite and maximum <= max_tol and mean <= mean_tol}
