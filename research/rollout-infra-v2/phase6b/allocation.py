"""Phase 6B rollout-allocation rules and the variable-size (2-4 response) group step.

Rules see only rewards already drawn. `fixed4` keeps the Phase 5D path unchanged (the runner still calls
reference.step for it). `until_mixed` stops at the first reward-mixed prefix. `cellskip3` skips a row before
drawing from the history of earlier visits to its family/level cell.

The training objective is the token-normalized clipped surrogate of reference.step:
    loss = -sum_i sum_t clip_obj(ratio_it, A_i) / T,   T = total generated tokens of the admitted group,
with A_i group-relative over the admitted responses only. The reward-only identity E[g] = W(p) grad p
from Phase 6A holds for 1/n normalization; this token-normalized objective is a different, explicitly
enumerated surrogate (phase6a.allocation_math.toy_surrogate with normalize='tokens').
"""

from math import isfinite
from time import perf_counter

ALLOCATIONS = ('fixed4', 'until_mixed', 'cellskip3')
GROUP = 4
SKIP_RUN = 3
CLIP = .2


def continue_drawing(allocation, rewards):
    """Whether to draw another response, given only the rewards already revealed for this row."""
    n = len(rewards)
    if n >= GROUP:
        return False
    if allocation in ('fixed4', 'cellskip3'):
        return True
    if allocation == 'until_mixed':
        return n < 2 or len(set(rewards)) == 1
    raise ValueError(allocation)


def skip_row(allocation, visits):
    """cellskip3: skip when the last three non-skipped visits to this cell were homogeneous, unless the cell
    has just been skipped three times in a row. `visits` holds True/False (mixed) or 'skipped', oldest first."""
    if allocation != 'cellskip3':
        return False
    recent = [v for v in visits if v != 'skipped'][-SKIP_RUN:]
    run = 0
    for v in reversed(visits):
        if v != 'skipped':
            break
        run += 1
    return len(recent) == SKIP_RUN and not any(recent) and run < SKIP_RUN


def cell_key(task):
    return f"{task['family']}-{task['level']}"


def step_group(torch, model, optimizer, parameters, rows, policy, eos, cap, *, score, objective, validate,
               delta_norm, synchronize=None):
    """reference.step generalized to 2-4 independent responses of one prompt under one policy version."""
    n = len(rows)
    if not 2 <= n <= GROUP or len({row['seed'] for row in rows}) != n:
        raise ValueError('Expected two to four independent draws')
    if len({tuple(row['prompt_ids']) for row in rows}) != 1:
        raise ValueError('A group must share one prompt')
    for row in rows:
        validate(row, policy, eos, cap)
        if not row['capture']['passed'] or not row['numerics']['passed']:
            raise ValueError('An unqualified response cannot enter the objective')
    if not any(row['advantage'] for row in rows):
        raise ValueError('A homogeneous group cannot enter the optimizer')
    sync = synchronize or (lambda: None)
    optimizer.zero_grad(set_to_none=True)
    before = [p.detach().clone() for p in parameters]
    total = sum(len(row['generated_ids']) for row in rows)
    forward_s = backward_s = 0.
    for row in rows:
        tick = perf_counter()
        current, _ = score(model, row['prompt_ids'], row['generated_ids'])
        log_ratio = (current - current.new_tensor(row['behavior_logp'])).double()
        loss = -objective(log_ratio, row['advantage'], CLIP).sum() / total
        sync()
        forward_s += perf_counter() - tick
        tick = perf_counter()
        loss.backward()
        sync()
        backward_s += perf_counter() - tick
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True).item()
    if norm <= 0 or any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError('Missing adapter gradient or unexpected frozen gradient')
    tick = perf_counter()
    optimizer.step()
    sync()
    optimizer_s = perf_counter() - tick
    delta = delta_norm(parameters, before)
    if not isfinite(delta) or delta <= 0:
        raise RuntimeError('No finite parameter change')
    return dict(gradient_l2_preclip=norm, parameter_delta_l2=delta, group_size=n, group_tokens=total,
                autograd_forward_s=forward_s, backward_s=backward_s, optimizer_s=optimizer_s)


def endpoint_versions(checkpoints, updates=24, budget=3000):
    """Matched-update and matched-token endpoints from qualified checkpoint receipts.

    `checkpoints` maps version -> cumulative tokens through that version's post-update qualification
    (initial v0 qualification + all training draws + all post-update qualification draws). Version 0 is the
    zero adapter with only the v0 qualification charged. E_tok is the last fully qualified version within the
    budget; E_upd is v24 if reached, else None (P2 then cannot be established for that run)."""
    within = [v for v, tokens in checkpoints.items() if tokens <= budget]
    e_tok = max(within) if within else None
    e_upd = updates if updates in checkpoints else None
    return dict(e_tok=e_tok, e_upd=e_upd, last=max(checkpoints))
