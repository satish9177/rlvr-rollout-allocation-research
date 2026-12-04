"""Bounded reward-driven HF reference with real generation-time probabilities."""

import argparse
from math import isfinite
from pathlib import Path
import re
from time import monotonic, perf_counter
from unittest.mock import patch

from common import append, boundary, load_model, memory, setup, write_json
from adapter import FILES, KEYS, attach, inspect, publish
from contract import Admission
from grpo_core import compute_group_advantages
from grpo_update import assert_deterministic_forward, clipped_objective, parameter_delta_norm
from rollout_policy import generate_batch, score_response
from sampling_contract import compare_chosen_logprobs, default_logprob_atol
from verifier import response_number, verify

import torch
from safetensors.torch import load_file

VERSION = 'phase4c-hf-reference-rl-v1.2'
MAX_ERROR = default_logprob_atol('float32')
CAPTURE_ERROR = 1e-5
TARGET_STEPS = 3
MAX_GROUPS = 20
GROUP = 4
PILOT_CAPS = (16, 32)
MAX_TOKENS = 4416
TASKS = (
    ('a0', 'Compute 7 + 5.', '12'),
    ('a1', 'Compute 17 - 9.', '8'),
    ('a2', 'Compute 7 × 8.', '56'),
    ('a3', 'Compute 27 + 48.', '75'),
    ('a4', 'Compute 93 - 47.', '46'),
    ('a5', 'You have 3 bags with 7 apples each. You give away 5 apples. How many apples remain?', '16'),
    ('a6', 'What is the remainder when 43 is divided by 6?', '1'),
    ('a7', 'Compute 6 + 4 × 3 using standard order of operations.', '18'),
)
CHECKS = (('q0', 'Compute 9 + 8.', '17'), ('q1', 'Compute 43 - 18.', '25'))
ORDER_TASKS = tuple((f'o{i}', f'Compute {a} + {b} × {c} using standard order of operations.', str(a + b*c))
                    for i, (a, b, c) in enumerate(((5, 3, 4), (7, 5, 2), (8, 2, 6), (4, 7, 3),
                                                  (9, 4, 3), (3, 6, 4), (2, 5, 7), (8, 6, 2))))


def prompt_ids(tokenizer, task, equations=False):
    format_hint = (' Reply with one line as Answer: <integer> or Answer: <calculation> = <integer>'
                   if equations else ' Reply with one line in this format: Answer: <integer>')
    text = task[1] + format_hint
    tokens = tokenizer.apply_chat_template([dict(role='user', content=text)], tokenize=True,
                                           return_dict=False, add_generation_prompt=True, enable_thinking=False)
    if not 0 < len(tokens) <= 192:
        raise ValueError('Prompt exceeds the frozen prefill envelope')
    return list(tokens)


def choose_cap(pilots):
    return min(pilots, key=lambda row: (-row['mixed_groups'], row['truncated'], row['cap']))['cap']


def draw(model, tokenizer, prompt, seed, policy, cap):
    """Observe the actual FP32 tensor passed into the original multinomial call."""
    sampled = []
    original = torch.multinomial

    def capture(probs, num_samples, *args, **kwargs):
        if probs.ndim != 2 or probs.shape[0] != 1 or num_samples != 1 or probs.dtype != torch.float32:
            raise RuntimeError('Unexpected Transformers sampling geometry')
        ids = original(probs, num_samples, *args, **kwargs)
        sampled.append(torch.stack((ids.flatten().to(torch.float64),
                                    probs.gather(1, ids).flatten().log().to(torch.float64)), dim=1))
        return ids

    with patch.object(torch, 'multinomial', capture):
        result, = generate_batch(model, tokenizer, [prompt], cap, seed, policy_version=policy.version)
    if not sampled or len(sampled) != len(result.token_ids):
        raise RuntimeError('Missing actual multinomial draws')
    observed = torch.cat(sampled).tolist()
    ids = [int(row[0]) for row in observed]
    if ids != list(result.token_ids):
        raise RuntimeError('Multinomial IDs differ from returned generated IDs')
    behavior = [row[1] for row in observed]
    capture_check = compare_chosen_logprobs(torch.tensor(behavior), torch.tensor(result.old_logprobs),
                                            max_tol=CAPTURE_ERROR, mean_tol=CAPTURE_ERROR)
    return dict(seed=seed, prompt_ids=prompt, generated_ids=ids, text=result.text, truncated=result.truncated,
                behavior_logp=behavior, phase1_logp=list(result.old_logprobs),
                capture=capture_check, policy=policy.receipt())


def equation_answer(text):
    for line in reversed(text.splitlines()):
        marked = re.fullmatch(r'\s*Answer:\s*(.+?)\s*', line, flags=re.IGNORECASE)
        if marked:
            expression, separator, final = marked[1].rpartition('=')
            if (separator and re.fullmatch(r'[+-]?[0-9]+', final.strip()) and
                    all(part.strip() and re.fullmatch(r'[0-9()+*/×÷− .-]+', part)
                        for part in expression.split('='))):
                return int(final)
    return None


def verify_group(rows, task, equations=False):
    if len(rows) != GROUP:
        raise ValueError('Reward requires a complete group')
    for row in rows:
        parsed = response_number(row['text'])
        if equations and parsed is None:
            parsed = equation_answer(row['text'])
        reward = int(parsed == int(task[2])) if equations else verify(row['text'], f'#### {task[2]}')
        row.update(parsed=str(parsed) if parsed is not None else None, reward=reward)
    rewards = [row['reward'] for row in rows]
    for row, advantage in zip(rows, compute_group_advantages(rewards), strict=True):
        row['advantage'] = advantage
    return len(set(rewards)) > 1


def compare(model, rows):
    with torch.no_grad():
        for row in rows:
            current, _ = score_response(model, row['prompt_ids'], row['generated_ids'])
            actual = current.new_tensor(row['behavior_logp'])
            row['forward_logp'] = current.tolist()
            row['numerics'] = compare_chosen_logprobs(actual, current, max_tol=MAX_ERROR, mean_tol=MAX_ERROR)
            row['mean_ratio'] = (current.double() - actual.double()).exp().mean().item()


def first_distribution(model, prompt):
    with torch.inference_mode():
        ids = torch.tensor([prompt], device='cuda')
        result = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        return result[0, -1].log_softmax(dim=-1, dtype=torch.float32).double().cpu()


def validate_row(row, policy, eos, cap):
    if row['policy'] != policy.receipt():
        raise ValueError('Stale rollout receipt')
    ids = row['generated_ids']
    if (not ids or len(ids) > cap or any(tok in eos for tok in ids[:-1])
            or row['truncated'] == (ids[-1] in eos)
            or (row['truncated'] and len(ids) != cap) or
            len(ids) != len(row['behavior_logp']) or
            any(not isfinite(logp) or logp > 0 for logp in row['behavior_logp'])):
        raise ValueError('Incomplete or invalid rollout')


def step(model, optimizer, parameters, rows, policy, eos, cap):
    if len(rows) != GROUP or len({row['seed'] for row in rows}) != GROUP:
        raise ValueError('Expected four independent draws')
    if len({tuple(row['prompt_ids']) for row in rows}) != 1:
        raise ValueError('A group must share one prompt')
    for row in rows:
        validate_row(row, policy, eos, cap)
        if not row['capture']['passed'] or not row['numerics']['passed']:
            raise ValueError('An unqualified response cannot enter the objective')
    if not any(row['advantage'] for row in rows):
        raise ValueError('A homogeneous group cannot enter the optimizer')
    optimizer.zero_grad(set_to_none=True)
    before = [p.detach().clone() for p in parameters]
    total = sum(len(row['generated_ids']) for row in rows)
    forward_s = backward_s = 0.
    for row in rows:
        tick = perf_counter()
        current, _ = score_response(model, row['prompt_ids'], row['generated_ids'])
        log_ratio = (current - current.new_tensor(row['behavior_logp'])).double()
        loss = -clipped_objective(log_ratio, row['advantage'], .2).sum() / total
        torch.cuda.synchronize()
        forward_s += perf_counter() - tick
        tick = perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        backward_s += perf_counter() - tick
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True).item()
    if norm <= 0 or any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError('Missing adapter gradient or unexpected frozen gradient')
    tick = perf_counter()
    optimizer.step()
    torch.cuda.synchronize()
    optimizer_s = perf_counter() - tick
    delta = parameter_delta_norm(parameters, before)
    if not isfinite(delta) or delta <= 0:
        raise RuntimeError('No finite parameter change')
    return dict(gradient_l2_preclip=norm, parameter_delta_l2=delta,
                autograd_forward_s=forward_s, backward_s=backward_s, optimizer_s=optimizer_s)


def reload_adapter(path, policy, parameters):
    if inspect(path, policy.base) != policy:
        raise RuntimeError('Published version differs from expected policy')
    state = load_file(path / FILES[1], device='cpu')
    with torch.no_grad():
        for parameter, key in zip(parameters, KEYS, strict=True):
            tensor = state[key].to(parameter.device)
            parameter.copy_(tensor)
            if not torch.equal(tensor, parameter):
                raise RuntimeError('Adapter readback differs')


class Reference:
    def __init__(self, args, model, tokenizer, log, base, started):
        self.args, self.model, self.tok, self.log, self.base, self.started = args, model, tokenizer, log, base, started
        self.eos = model.generation_config.eos_token_id
        self.eos = set(self.eos if isinstance(self.eos, list) else [self.eos])
        self.generated = self.completed = self.attempted = self.informative = 0
        self.equations = args.workload == 'order-v2'
        self.tasks = ORDER_TASKS if self.equations else TASKS
        self.seed_offset = 10000 if self.equations else 0

    def sample(self, tasks, policy, seeds, cap, admission, label):
        rows = []
        for index, (task, seed) in enumerate(zip(tasks, seeds, strict=True)):
            boundary(torch, self.started)
            if self.generated + cap > MAX_TOKENS:
                raise RuntimeError('Would exceed the predeclared generated-token budget')
            name = f'{label}/{index}'
            admission.submit(name, policy)
            row = draw(self.model, self.tok, prompt_ids(self.tok, task, self.equations), seed, policy, cap)
            row.update(request_id=name, task=task[0], cap=cap)
            self.generated += len(row['generated_ids'])
            append(self.args.out / 'draws.jsonl', row)
            validate_row(row, policy, self.eos, cap)
            admission.finish(name)
            if not row['capture']['passed']:
                raise RuntimeError('Native multinomial probability capture exceeded tolerance')
            rows.append(row)
        return rows

    def qualify(self, policy, seed, label):
        admission = Admission()
        admission.activate(policy)
        with self.log.span('reference.qualify', label=label):
            start_seed = seed + self.seed_offset
            rows = self.sample([*CHECKS, *CHECKS], policy, range(start_seed, start_seed+4), 16, admission, label)
            compare(self.model, rows)
        passed = all(r['numerics']['passed'] for r in rows)
        write_json(self.args.out / f'{label}.json', dict(passed=passed, rows=rows, memory=memory(torch)))
        if not passed:
            raise RuntimeError(f'FP32 generation/train probability gate failed at {label}')
        return rows

    def pilot(self, policy, admission):
        outcomes = []
        for cap in PILOT_CAPS:
            entries = []
            for group, task in enumerate(self.tasks):
                start = perf_counter()
                seed = 41000 + self.seed_offset + group * GROUP
                rows = self.sample([task] * GROUP, policy, range(seed, seed+GROUP), cap, admission,
                                   f'pilot-{cap}-{group}')
                mixed = verify_group(rows, task, self.equations)
                entry = dict(task=task[0], mixed=mixed, rows=rows, seconds=perf_counter()-start)
                append(self.args.out / 'pilot.jsonl', entry)
                entries.append(entry)
            all_rows = [row for group in entries for row in group['rows']]
            outcomes.append(dict(cap=cap, responses=len(all_rows), truncated=sum(r['truncated'] for r in all_rows),
                                 parsed=sum(r['parsed'] is not None for r in all_rows),
                                 correct=sum(r['reward'] for r in all_rows), mixed_groups=sum(x['mixed'] for x in entries)))
        cap = choose_cap(outcomes)
        write_json(self.args.out / 'pilot-summary.json', dict(cells=outcomes, selected_cap=cap))
        return cap

    def run(self):
        model, out = self.model, self.args.out
        deployed = out / 'policies'
        synthetic = out / 'synthetic'
        deployed.mkdir()
        synthetic.mkdir()
        initial_path, policy = publish(torch, deployed, self.base, 0)
        fixture_path, fixture = publish(torch, synthetic, self.base, 1)
        _, parameters = attach(torch, model, initial_path, self.base, trainable=True)
        assert_deterministic_forward(model)
        first = self.qualify(policy, 40000, 'qualify-v000')
        prefix = self.tok('Answer: ', add_special_tokens=False).input_ids
        prompts = [row['prompt_ids'] for row in first[:len(CHECKS)]]
        before = [first_distribution(model, p + prefix) for p in prompts]
        format_before = first_distribution(model, prompts[0])
        reload_adapter(fixture_path, fixture, parameters)
        second = self.qualify(fixture, 40000, 'qualify-synthetic')
        after = [first_distribution(model, p + prefix) for p in prompts]
        format_after = first_distribution(model, prompts[0])
        probes = [dict(max_logp_delta=(b-a).abs().max().item(), total_variation=.5*(b.exp()-a.exp()).abs().sum().item())
                  for a, b in zip(before, after, strict=True)]
        token = first[0]['generated_ids'][0]
        write_json(out / 'synthetic-check.json', dict(semantic_prefix_ids=prefix, semantic_probes=probes,
                   formatting_token=token, formatting_token_logp_delta=abs(format_after[token]-format_before[token]).item(),
                   formatting_total_variation=.5*(format_after.exp()-format_before.exp()).abs().sum().item(),
                   same_token_ids=[x['generated_ids'] == y['generated_ids'] for x, y in zip(first, second, strict=True)]))
        if not all(isfinite(r['max_logp_delta']) and isfinite(r['total_variation']) and
                   r['max_logp_delta'] > .001 and r['total_variation'] > 1e-5 for r in probes):
            raise RuntimeError('Synthetic adapter did not change both fixed semantic distributions')
        reload_adapter(initial_path, policy, parameters)
        admission = Admission()
        admission.activate(policy)
        cap = self.pilot(policy, admission)
        optimizer = torch.optim.AdamW(parameters, lr=.0003, weight_decay=0.)
        for index in range(MAX_GROUPS):
            begin = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            task = self.tasks[index % len(self.tasks)]
            seed = 42000 + self.seed_offset + GROUP * index
            rows = self.sample([task] * GROUP, policy, range(seed, seed+GROUP), cap, admission, f'train-{index}')
            sampled = perf_counter()
            mixed = verify_group(rows, task, self.equations)
            verified = perf_counter()
            compare(model, rows)
            forward = perf_counter() - verified
            receipt = dict(index=index, task=task[0], policy=policy.receipt(), mixed=mixed, cap=cap, rows=rows,
                           generated=sum(len(r['generated_ids']) for r in rows), generation_s=sampled-begin,
                           reward_s=verified-sampled, preflight_forward_s=forward)
            append(out / 'groups.jsonl', receipt)
            if not all(r['numerics']['passed'] for r in rows):
                raise RuntimeError('Fresh group exceeded the FP32 numerical gate')
            details = None
            if mixed:
                self.informative += 1
                boundary(torch, self.started)
                details = step(model, optimizer, parameters, rows, policy, self.eos, cap)
                self.attempted += 1
                tick = perf_counter()
                path, updated = publish(torch, deployed, self.base, policy.version+1, parameters)
                reload_adapter(path, updated, parameters)
                publication_s = perf_counter() - tick
                append(out / 'updates.jsonl', dict(status='published', source=policy.receipt(), target=updated.receipt(),
                       group=index, publication_and_reload_s=publication_s, memory=memory(torch), **details))
                admission.activate(updated)
                policy = updated
                tick = perf_counter()
                check = self.qualify(policy, 40100 + policy.version * 10, f'qualify-v{policy.version:03d}')
                self.completed += 1
                details = dict(details, policy=policy.receipt(), publication_and_reload_s=publication_s,
                               post_qualify_s=perf_counter()-tick,
                               post_error=max(r['numerics']['max_abs_diff'] for r in check))
            append(out / 'iterations.jsonl', dict(index=index, generated=receipt['generated'], mixed=mixed,
                   generation_s=receipt['generation_s'], reward_s=receipt['reward_s'], preflight_forward_s=forward,
                   update=details, iteration_s=perf_counter()-begin, memory=memory(torch)))
            if self.completed == TARGET_STEPS:
                return 'target_reached'
        return 'group_budget_exhausted'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workload', choices=('original', 'order-v2'), default='original')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    started = monotonic()
    protocol = VERSION if args.workload == 'original' else 'phase4c-hf-reference-order-v2'
    log, base = setup(torch, args, protocol)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = load_model(torch, args.model, torch.float32, log)
    engine = Reference(args, model, tokenizer, log, base, started)
    status, failure = 'failed', None
    try:
        status = engine.run()
    except Exception as exc:
        failure = str(exc)
        raise
    finally:
        write_json(args.out / 'result.json', dict(status=status, failure=failure, workload=args.workload, generated=engine.generated,
                   informative_groups=engine.informative, optimizer_steps=engine.attempted,
                   qualified_updates=engine.completed, wall_s=monotonic()-started, memory=memory(torch)))


if __name__ == '__main__':
    main()
