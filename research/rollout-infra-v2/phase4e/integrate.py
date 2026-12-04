"""A single gated local vLLM rollout → HF update → fresh vLLM cycle."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from math import exp, isfinite
from pathlib import Path
import shutil
from statistics import mean
import sys
from time import monotonic, perf_counter

V2 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(V2 / 'phase4c'), str(V2 / 'phase4d')]
from common import append, boundary, file_sha, load_model, memory, read_json, setup, write_json
from adapter import FILES, KEYS, attach, inspect, publish
from arithmetic_v1 import grade
from contract import score_delta, validate_records
from design import CAP, LIMIT, PROBE, plan, reserve, rms_delta, validate_manifest, waves
from grpo_core import compute_group_advantages
from grpo_update import assert_deterministic_forward, clipped_objective, parameter_delta_norm
from reference import reload_adapter
from rollout import Backend, fidelity
from trainer import selected

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
VERSION = 'phase4e-integrate-v1'
MANIFEST_SHA = 'ff5766c182a25ed9f0ebd8943c02dabb715ab11a253c893872a9330f9d9d9a6e'
STAGES = ('pre-generate', 'pre-score', 'reward-generate', 'update', 'post-generate', 'post-score')


def resident_readback(worker, adapter_id, path):
    """Read the pinned V1 single-rank Q slice that Punica uses on the device."""
    manager = worker.model_runner.lora_manager._adapter_manager
    slot = manager.lora_index_to_id.index(adapter_id)
    name, = [key for key in manager.modules if key.endswith('layers.0.self_attn.qkv_proj')]
    if not manager.packed_modules[name][0].endswith('.q_proj'):
        raise ValueError('Wrong packed Q projection slot')
    module = manager.modules[name]
    disk = load_file(str(Path(path) / FILES[1]), device='cpu')
    pairs = []
    for key, parts in zip(KEYS, (module.lora_a_stacked, module.lora_b_stacked), strict=True):
        expected = disk[key]
        raw = parts[0][slot, 0]
        size0, size1 = expected.shape
        observed = raw[:size0, :size1].cpu().contiguous()
        target = expected.to(observed.dtype).contiguous()
        equal = torch.equal(observed, target)
        padding_zero = raw[size0:].count_nonzero().item() == raw[:, size1:].count_nonzero().item() == 0
        other_zero = all(tensor[slot].count_nonzero().item() == 0 for tensor in parts[1:])
        pairs.append(dict(key=key, gpu_dtype=str(raw.dtype), shape=list(target.shape), exact_cast_match=equal,
                          padding_zero=padding_zero, other_qkv_slices_zero=other_zero,
                          gpu_slice_sha256=sha256(observed.numpy().tobytes()).hexdigest()))
    return dict(passed=all(x['exact_cast_match'] and x['padding_zero'] and x['other_qkv_slices_zero'] for x in pairs),
                adapter_id=adapter_id, slot=slot, tensors=pairs)


def fixed_probe(model, prompt_ids):
    with torch.inference_mode():
        ids = torch.tensor([prompt_ids], device='cuda')
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1]
        return logits.log_softmax(dim=-1, dtype=torch.float32)[list(PROBE)].tolist()


def detached(model, rows, pad, width):
    scored = []
    start = perf_counter()
    with torch.inference_mode():
        for i in range(0, len(rows), width):
            scored.extend(x.tolist() for x in selected(torch, model, rows[i:i+width], pad))
        torch.cuda.synchronize()
    comparisons = [dict(request_id=r['request_id'], forward_logp=lp,
                        **score_delta(r['raw_logp'], lp)) for r, lp in zip(rows, scored, strict=True)]
    return dict(seconds=perf_counter()-start, passed=all(r['passed'] for r in comparisons), rows=comparisons,
                max_error=max(r['max_error'] for r in comparisons),
                worst_response_mean=max(r['mean_error'] for r in comparisons))


def reward_group(rows, task):
    outcomes = [grade(row['text'], task['answer']) for row in rows]
    rewards = [int(item.correct) for item in outcomes]
    return dict(task=task, outcomes=[asdict(item) for item in outcomes], rewards=rewards,
                advantages=compute_group_advantages(rewards), informative=len(set(rewards)) > 1)


class Run:
    def __init__(self, args, spec, log, base, tokenizer):
        self.args, self.spec, self.log, self.base, self.tok = args, spec, log, base, tokenizer
        self.out, self.root = args.out, args.out.parent
        self.policy0 = self.root / 'policies/v000'
        self.policy1 = self.root / 'policies/v001'
        self.pad = tokenizer.pad_token_id
        self.eos = read_json(args.model / 'generation_config.json')['eos_token_id']
        self.tokens = {}
        for item in spec['qualification'] + spec['training']:
            message = dict(role='user', content=item['question'] + spec['suffix'])
            ids = tokenizer.apply_chat_template([message], tokenize=True, return_dict=False,
                                                 add_generation_prompt=True, enable_thinking=False)
            if not 0 < len(ids) <= 128:
                raise ValueError('Prompt exceeds frozen max-batch geometry')
            self.tokens[item['id']] = ids
        self.start = monotonic()

    def allow(self):
        boundary(torch, self.start)
        if monotonic()-self.start > 225:
            raise TimeoutError('Worker boundary reached before the 240-second process ceiling')

    def read(self, stage, file):
        return read_json(self.root / stage / file)

    def require(self, stage, file='result.json'):
        saved = self.read(stage, file)
        if not saved['passed']:
            raise RuntimeError(f'Required gate failed: {stage}/{file}')
        return saved

    def generate(self, lane):
        if lane == 'preflight':
            self.policy0.parent.mkdir()
            shutil.copytree(V2 / 'phase4e-fixtures/v000', self.policy0)
            charged = 0
        elif lane == 'training':
            self.require('pre-score')
            charged = self.require('pre-generate')['charged']
        else:
            self.require('update')
            charged = self.require('reward-generate')['charged']
        path = self.policy1 if lane == 'postflight' else self.policy0
        self.allow()
        engine = Backend(torch, self.args.model, self.log)
        policy = engine.activate(path, self.base)
        with self.log.span('rollout.resident_weights'):
            resident, = engine.llm.collective_rpc(resident_readback, args=(policy.adapter_id, str(path)))
        write_json(self.out / 'resident.json', resident)
        if not resident['passed']:
            raise RuntimeError('GPU LoRA buffer does not match the published adapter')
        if lane == 'postflight':
            old = inspect(self.policy0, self.base)
            try:
                engine.generate({'stale-v0': dict(prompt_ids=self.tokens['q0'], seed=0, sampler='raw')},
                                old, self.eos, 1, cap=CAP)
            except ValueError as exc:
                if str(exc) != 'Stale or unverified policy':
                    raise
            else:
                raise RuntimeError('Stale v0 request was admitted after trained reload')
            write_json(self.out / 'stale.json', dict(rejected=True, stale=old.receipt(), active=policy.receipt()))
        entries = list(plan(self.spec, lane, self.tokens))
        rows, groups = [], []
        task_by_name = {item['id']: item for item in self.spec['training']}
        for index, (width, requests) in enumerate(waves(entries)):
            self.allow()
            reserve(charged, len(requests))
            with self.log.span('rollout.generate', width=width, requests=len(requests)):
                batch, seconds = engine.generate(requests, policy, self.eos, width, cap=CAP)
            charged += sum(len(row['generated_ids']) for row in batch)
            for row in batch:
                row['text'] = self.tok.decode(row['generated_ids'], skip_special_tokens=True)
            capture = fidelity(batch)
            append(self.out / 'waves.jsonl', dict(index=index, width=width, rows=batch, charged=charged,
                   generation_s=seconds, capture=capture, memory=memory(torch)))
            if not capture['passed']:
                write_json(self.out / 'result.json', dict(passed=False, gate='actual_capture', charged=charged))
                return 42
            rows.extend(batch)
            if lane == 'training':
                start = perf_counter()
                assessed = reward_group(batch, task_by_name[batch[0]['group']])
                assessed['seconds'] = perf_counter()-start
                groups.append(assessed)
                append(self.out / 'rewards.jsonl', assessed)
                if assessed['informative']:
                    break
            if lane == 'postflight' and index == 0:
                before = self.require('pre-score')['probe']
                expected = self.require('update')['probe']
                sampled, = batch
                if sampled['request_id'] != self.spec['probe']['after'] or sampled['prompt_ids'] != before['prompt_ids']:
                    raise ValueError('Fixed probe conditional prefix differs')
                comparison = score_delta(sampled['first_probe'], expected['hf_logp'])
                moved = rms_delta(before['vllm_logp'], sampled['first_probe'])
                probe_ok = comparison['passed'] and moved > 0 and expected['hf_motion'] > 0
                write_json(self.out / 'probe.json', dict(passed=probe_ok, hf_agreement=comparison,
                           vllm_motion_rms=moved, before=before, after_vllm=sampled['first_probe'],
                           after_hf=expected, request_id=sampled['request_id'], tokens_charged_for_extra_probe=0))
                if not probe_ok:
                    write_json(self.out / 'result.json', dict(passed=False, gate='trained_distribution_probe', charged=charged))
                    return 42
        self.allow()
        write_json(self.out / 'result.json', dict(passed=True, charged=charged, rows=rows, groups=groups,
                   capture=fidelity(rows), policy=policy.receipt(), memory=memory(torch)))
        return 0

    def model(self, path, trainable=False):
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is not False:
            raise RuntimeError('Reduction-disabled scorer did not retain the frozen setting')
        model = load_model(torch, self.args.model, torch.float16, self.log)
        policy, params = attach(torch, model, path, self.base, trainable=trainable)
        assert_deterministic_forward(model)
        if any(p.dtype != torch.float32 for p in params):
            raise RuntimeError('Adapter master tensors are not FP32')
        return model, policy, params

    def checked_rows(self, source, lane, policy):
        data = self.require(source)
        rows = data['rows']
        expected = {key: row for key, _, row in plan(self.spec, lane, self.tokens)}
        if lane == 'training':
            if not 4 <= len(rows) <= 32 or len(rows) % 4:
                raise ValueError('Incomplete or overbudget training groups')
            expected = dict(list(expected.items())[:len(rows)])
        validate_records(rows, policy, expected, self.eos, cap=CAP)
        if list(expected) != [row['request_id'] for row in rows] or not fidelity(rows)['passed']:
            raise ValueError('Rollout order or actual capture differs')
        return rows

    def score(self, lane):
        post = lane == 'postflight'
        if post:
            self.require('post-generate', 'probe.json')
        model, policy, _ = self.model(self.policy1 if post else self.policy0)
        rows = self.checked_rows('post-generate' if post else 'pre-generate', lane, policy)
        records = {}
        for width in (1, 4):
            self.allow()
            with self.log.span('trainer.detached', width=width):
                records[str(width)] = detached(model, rows, self.pad, width)
            write_json(self.out / f'width-{width}.json', records[str(width)])
        probe = None
        if not post:
            before = rows[0]
            if before['request_id'] != self.spec['probe']['before']:
                raise ValueError('Wrong preflight probe request')
            probe = dict(prompt_ids=before['prompt_ids'], vllm_logp=before['first_probe'],
                         hf_logp=fixed_probe(model, before['prompt_ids']))
        passed = all(value['passed'] for value in records.values())
        self.allow()
        write_json(self.out / 'result.json', dict(passed=passed, trajectories=len(rows), policy=policy.receipt(),
                   flag=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction, probe=probe,
                   failed_rows={k: [r['request_id'] for r in v['rows'] if not r['passed']] for k,v in records.items()},
                   memory=memory(torch)))
        return 0 if passed else 42

    def update(self):
        earlier = self.require('pre-score')
        if self.policy1.exists():
            raise FileExistsError('Already published the single allowed update')
        model, policy, params = self.model(self.policy0, trainable=True)
        rows = self.checked_rows('reward-generate', 'training', policy)
        source = self.require('reward-generate')
        chosen = None
        for i in range(0, len(rows), 4):
            self.allow()
            group = rows[i:i+4]
            task = self.spec['training'][i//4]
            started = perf_counter()
            reward = reward_group(group, task)
            reward_seconds = perf_counter()-started
            published = source['groups'][i//4]
            if any(reward[key] != published[key] for key in reward):
                raise ValueError('Independent rewards disagree')
            records = {str(w): detached(model, group, self.pad, w) for w in (1, 4)}
            append(self.out / 'reward-qualification.jsonl', dict(index=i//4, reward=reward, records=records,
                   reward_seconds=reward_seconds, memory=memory(torch)))
            if not all(v['passed'] for v in records.values()):
                write_json(self.out / 'result.json', dict(passed=False, gate='reward_group_raw_numerics', optimizer_steps=0,
                           group=i//4, failed_rows={k: [r['request_id'] for r in v['rows'] if not r['passed']]
                                                   for k,v in records.items()}))
                return 42
            if reward['informative']:
                if i+4 != len(rows):
                    raise ValueError('Work continued past the first informative group')
                chosen = (group, reward['advantages'])
        if chosen is None:
            write_json(self.out / 'result.json', dict(passed=False, gate='no_informative_group', optimizer_steps=0))
            return 43
        group, advantages = chosen
        optimizer = torch.optim.AdamW(params, lr=.0003, weight_decay=0.)
        before = [p.detach().clone() for p in params]
        count = sum(len(row['generated_ids']) for row in group)
        for row, advantage in zip(group, advantages, strict=True):
            self.allow()
            start = perf_counter()
            actual, = selected(torch, model, [row], self.pad)
            torch.cuda.synchronize()
            lp = actual.detach().tolist()
            compare = score_delta(row['raw_logp'], lp)
            ratio = actual - actual.new_tensor(row['behavior_logp'])
            forward_s = perf_counter()-start
            append(self.out / 'differentiable.jsonl', dict(request_id=row['request_id'], comparison=compare,
                   forward_logp=lp, actual_token_ratios=[exp(x-y) for x,y in zip(lp, row['behavior_logp'], strict=True)],
                   forward_s=forward_s))
            if not compare['passed']:
                write_json(self.out / 'result.json', dict(passed=False, gate='differentiable_raw_numerics', optimizer_steps=0,
                           request_id=row['request_id'], compare=compare))
                return 42
            start = perf_counter()
            loss = -clipped_objective(ratio.double(), advantage, .2).sum()/count
            loss.backward()
            torch.cuda.synchronize()
            append(self.out / 'backward.jsonl', dict(request_id=row['request_id'], seconds=perf_counter()-start,
                   advantage=advantage, loss=loss.item(), memory=memory(torch)))
        frozen = [name for name,p in model.named_parameters() if not p.requires_grad and p.grad is not None]
        grad = [p.grad for p in params]
        finite = all(g is not None and torch.isfinite(g).all().item() for g in grad)
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item() if finite else None
        write_json(self.out / 'gradients.json', dict(frozen_with_grad=frozen, finite=finite, preclip_gradient_l2=norm))
        if frozen or norm is None or not isfinite(norm) or norm <= 0:
            return 42
        self.allow()
        start = perf_counter()
        with self.log.span('trainer.optimizer'):
            optimizer.step()
            torch.cuda.synchronize()
        delta = parameter_delta_norm(params, before)
        write_json(self.out / 'optimizer.json', dict(optimizer_steps=1, seconds=perf_counter()-start,
                   parameter_delta_l2=delta if isfinite(delta) else None, memory=memory(torch)))
        if not isfinite(delta) or delta <= 0:
            return 42
        with self.log.span('trainer.publish_and_verify'):
            path, updated = publish(torch, self.policy0.parent, self.base, policy.version+1, params)
            reload_adapter(path, updated, params)
        prefix = earlier['probe']['prompt_ids']
        new_logp = fixed_probe(model, prefix)
        result = dict(passed=True, optimizer_steps=1, policy=updated.receipt(), previous=policy.receipt(),
                      probe=dict(prompt_ids=prefix, hf_logp=new_logp,
                                 hf_motion=rms_delta(earlier['probe']['hf_logp'], new_logp)), memory=memory(torch))
        write_json(self.out / 'result.json', result)
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    manifest = HERE / 'manifest.json'
    if file_sha(manifest) != MANIFEST_SHA:
        raise ValueError('Frozen manifest bytes differ')
    spec = read_json(manifest)
    validate_manifest(spec)
    log, base = setup(torch, args, VERSION)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    run = Run(args, spec, log, base, tokenizer)
    write_json(args.out / 'plan.json', dict(stage=args.stage, manifest_sha256=file_sha(manifest),
               tokens=run.tokens, eos=run.eos, budget=LIMIT))
    if args.stage == 'update':
        return run.update()
    if args.stage in ('pre-score', 'post-score'):
        return run.score('preflight' if args.stage == 'pre-score' else 'postflight')
    return run.generate({'pre-generate':'preflight', 'reward-generate':'training', 'post-generate':'postflight'}[args.stage])


if __name__ == '__main__':
    raise SystemExit(main())
