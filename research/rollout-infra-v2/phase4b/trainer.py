"""Independent HF response scoring and bounded adapter optimizer mechanics."""

from collections import defaultdict
from math import isfinite
from time import perf_counter

from adapter import attach
from contract import PROMPTS, score_delta
from grpo_core import build_response_batch, compute_group_advantages
from grpo_update import assert_deterministic_forward, clipped_objective, parameter_delta_norm
from verifier import response_number, verify

ANSWERS = {name: answer for name, _, answer in PROMPTS}


def load_model(torch, path, adapter, base, log, *, trainable=False):
    with log.span('hf.import'):
        from transformers import AutoModelForCausalLM
    with log.span('hf.load_weights'):
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float16, local_files_only=True, use_safetensors=True,
            trust_remote_code=False, attn_implementation='sdpa').eval()
        model.to('cuda')
        policy, parameters = attach(torch, model, adapter, base, trainable=trainable)
        assert_deterministic_forward(model)
        torch.cuda.synchronize()
    return model, policy, parameters


def selected(torch, model, rows, pad):
    original = [r['prompt_ids'] for r in rows]
    responses = [r['generated_ids'] for r in rows]
    ids, attention, _ = build_response_batch(original, responses, pad, torch.device('cuda'))
    output = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
    out = []
    for index, (prompt, gen) in enumerate(zip(original, responses, strict=True)):
        start, count = len(prompt) - 1, len(gen)
        target = ids[index, start + 1:start + count + 1].unsqueeze(-1)
        score = output[index, start:start + count].log_softmax(dim=-1, dtype=torch.float32)
        out.append(score.gather(-1, target).squeeze(-1))
    return out


def rewards(tokenizer, rows, log):
    groups = defaultdict(list)
    start = perf_counter()
    with log.span('reward.verify'):
        for row in rows:
            text = tokenizer.decode(row['generated_ids'], skip_special_tokens=True)
            parsed = response_number(text)
            result = dict(request_id=row['request_id'], group=row['group'], text=text,
                          score=verify(text, ANSWERS[row['prompt_name']]),
                          parsed=str(parsed) if parsed is not None else None)
            groups[row['group']].append(result)
        for group in groups.values():
            if len(group) != 4:
                raise ValueError('Expected a complete four-draw reward group')
            for row, advantage in zip(group, compute_group_advantages([r['score'] for r in group]), strict=True):
                row['advantage'] = advantage
    return list(groups.values()), perf_counter() - start


def compare(torch, model, rows, pad, log):
    measurements = {}
    with torch.inference_mode():
        for width in (1, 4):
            start = perf_counter()
            scored = []
            with log.span('hf.training_forward', width=width):
                for offset in range(0, len(rows), width):
                    scored.extend(x.tolist() for x in selected(torch, model, rows[offset:offset + width], pad))
                torch.cuda.synchronize()
            measurements[str(width)] = dict(seconds=perf_counter() - start,
                                            records=[dict(request_id=r['request_id'], forward_logp=lp,
                                                          **score_delta(r['raw_logp'], lp))
                                                     for r, lp in zip(rows, scored, strict=True)])
    return measurements


def update(torch, model, parameters, rows, groups, pad, log):
    by_id = {r['request_id']: r for r in rows}
    active = [(by_id[item['request_id']], item['advantage']) for group in groups
              for item in group if item['advantage']]
    if not active:
        return dict(status='homogeneous', informative_groups=0, backward_s=None, optimizer_s=None)
    total = sum(len(row['generated_ids']) for row, _ in active)
    old = [param.detach().clone() for param in parameters]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0.)
    start = perf_counter()
    with log.span('trainer.forward_and_backward'):
        forward_s = 0.
        for row, advantage in active:
            tick = perf_counter()
            actual, = selected(torch, model, [row], pad)
            ratio = actual - torch.tensor(row['behavior_logp'], device='cuda')
            torch.cuda.synchronize()
            forward_s += perf_counter() - tick
            (-clipped_objective(ratio, advantage, .2).sum() / total).backward()
        torch.cuda.synchronize()
    backward_s = perf_counter() - start - forward_s
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.).item()
    if not isfinite(norm) or norm <= 0 or any(p.grad is not None for p in model.parameters()
                                             if not p.requires_grad):
        raise RuntimeError('Adapter gradient is invalid or a frozen parameter received a gradient')
    start = perf_counter()
    with log.span('trainer.optimizer'):
        optimizer.step()
        torch.cuda.synchronize()
    change = parameter_delta_norm(parameters, old)
    if not isfinite(change) or change <= 0:
        raise RuntimeError('Invalid trainable-parameter L2 change')
    return dict(status='updated', forward_s=forward_s, backward_s=backward_s,
                optimizer_s=perf_counter() - start, preclip_gradient_l2=norm, parameter_l2_change=change,
                informative_groups=sum(any(row['advantage'] for row in group) for group in groups))
