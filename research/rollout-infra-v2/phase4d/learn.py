"""Independent-replicate HF learning study with deferred held-out evaluation."""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
from time import monotonic, perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase4c'))
from common import append, boundary, file_sha, load_model, memory, read_json, setup, write_json
from reference import CHECKS, compare, draw, prompt_ids, reload_adapter, step, validate_row
from adapter import attach, inspect, publish
from contract import Admission
from grpo_core import compute_group_advantages
from grpo_update import assert_deterministic_forward
from rollout_policy import generate_batch
from arithmetic_v1 import VERSION as VERIFIER, grade

import torch
from transformers import AutoTokenizer

VERSION = 'phase4d-reference-learning-v1'
HERE = Path(__file__).resolve().parent
MANIFESTS = {
    'original': ('learning_manifest.json', '0c4a74cbdfe20b8bbca23ec61b597c2ace7a86f20261f88b16e08df050947abe'),
    'answer-only': ('learning_manifest_answer_v2.json', '8fdaa31563cb67264ff657aa483f35580b782c2af7dd0f73fa27679f79eb900b'),
}
CAPS = (16, 32)
MAX_STEPS = 3
EVAL_CAP = 32
WALL = {'calibrate': (300, 3136), 'train': (240, 2560), 'evaluate': (540, 23040)}


def bank(manifest, split):
    return {row['id']: row for row in manifest['banks'][split]}


def check_manifest(manifest):
    sets = [bank(manifest, name) for name in ('dev', 'train', 'eval')]
    rows = [row for group in sets for row in group.values()]
    if ([len(d) for d in sets] != [16, 32, 24] or len({r['id'] for r in rows}) != len(rows)
            or len({r['question'] for r in rows}) != len(rows)
            or set(r['id'] for r in manifest['development']) != sets[0].keys()
            or set(r['id'] for r in manifest['evaluation']) != sets[2].keys()):
        raise ValueError('Frozen dataset split or seed plan differs')
    if [r['seed'] for r in manifest['training']] != [71011, 71023, 71047]:
        raise ValueError('Training requires the three frozen seeds')
    for plan in manifest['training']:
        groups = plan['groups']
        if (len(groups) != 18 or len({r['id'] for r in groups}) != len(groups)
                or any(r['id'] not in sets[1] or len(r['seeds']) != 4 for r in groups)
                or len({seed for r in groups for seed in r['seeds']}) != 72):
            raise ValueError('Training seed plan differs')


def choose_cap(cells):
    return min(cells, key=lambda row: (-row['informative'], row['truncated'], row['cap']))


def award(rows, reference):
    if len(rows) != 4:
        raise ValueError('Expected a complete four-response group')
    for row in rows:
        outcome = grade(row['text'], reference)
        row.update(grading=asdict(outcome), reward=int(outcome.correct))
    rewards = [row['reward'] for row in rows]
    for row, advantage in zip(rows, compute_group_advantages(rewards), strict=True):
        row['advantage'] = advantage
    return len(set(rewards)) > 1


class Pilot:
    def __init__(self, args, model, tokenizer, log, base, manifest):
        self.args, self.model, self.tok, self.log, self.base = args, model, tokenizer, log, base
        self.manifest = manifest
        self.out = args.out
        self.eos = set(model.generation_config.eos_token_id)
        self.admission = Admission()
        self.generated = self.group_count = self.informative = self.steps = self.qualified = 0
        self.started = monotonic()
        self.limit, self.token_cap = WALL[args.action]

    def reserve(self, cap):
        boundary(torch, self.started)
        if monotonic() - self.started >= self.limit-10:
            raise TimeoutError('Internal stage wall budget exhausted')
        if self.generated + cap > self.token_cap:
            raise RuntimeError('Generation would exceed the stage token allowance')

    def tokens(self, task):
        prompt = task['question'] + self.manifest['prompt_suffix']
        ids = self.tok.apply_chat_template([dict(role='user', content=prompt)], tokenize=True, return_dict=False,
                                            add_generation_prompt=True, enable_thinking=False)
        if not 0 < len(ids) <= 192:
            raise ValueError('Prefill exceeds the fixed envelope')
        return list(ids)

    def sample(self, name, policy, ids, seed, cap, *, greedy=False):
        self.reserve(cap)
        self.admission.submit(name, policy)
        if greedy:
            r, = generate_batch(self.model, self.tok, [ids], cap, seed, greedy=True)
            row = dict(seed=seed, prompt_ids=ids, generated_ids=list(r.token_ids), text=r.text,
                       truncated=r.truncated, policy=policy.receipt())
        else:
            row = draw(self.model, self.tok, ids, seed, policy, cap)
        row.update(request_id=name, cap=cap)
        self.generated += len(row['generated_ids'])
        if not greedy:
            # Preserve actual draws even if a later identity or score check rejects them.
            append(self.out / 'draws.jsonl', row)
            validate_row(row, policy, self.eos, cap)
            if not row['capture']['passed']:
                raise RuntimeError('Actual sampling capture failed')
        self.admission.finish(name)
        return row

    def qualify(self, policy, seed, filename):
        with self.log.span('hf.qualify', version=policy.version):
            rows = [self.sample(f'{filename}/{i}', policy, prompt_ids(self.tok, task), seed+i, 16)
                    for i, task in enumerate([*CHECKS, *CHECKS])]
            compare(self.model, rows)
        passed = all(r['numerics']['passed'] for r in rows)
        write_json(self.out / f'{filename}.json', dict(passed=passed, policy=policy.receipt(), rows=rows,
                   memory=memory(torch)))
        if not passed:
            raise RuntimeError(f'Historical FP32 numerical gate failed at {filename}')

    def calibrate(self):
        root = self.out / 'policies'
        root.mkdir()
        path, _ = publish(torch, root, self.base, 0)
        policy, _ = attach(torch, self.model, path, self.base)
        assert_deterministic_forward(self.model)
        self.admission.activate(policy)
        self.qualify(policy, 69000, 'qualified-v0')
        cases = []
        for cap in CAPS:
            total = dict(cap=cap, responses=0, parsed=0, correct=0, compliant=0, truncated=0, informative=0, tokens=0)
            start = perf_counter()
            for item in self.manifest['development']:
                task = bank(self.manifest, 'dev')[item['id']]
                ids = self.tokens(task)
                rows = [self.sample(f'dev-{cap}/{task["id"]}/{i}', policy, ids, seed, cap)
                        for i, seed in enumerate(item['seeds'])]
                mixed = award(rows, task['answer'])
                total['responses'] += len(rows)
                total['informative'] += int(mixed)
                total['tokens'] += sum(len(r['generated_ids']) for r in rows)
                for key in ('correct', 'compliant'):
                    total[key] += sum(r['grading'][key] for r in rows)
                total['parsed'] += sum(r['grading']['status'] == 'parsed' for r in rows)
                total['truncated'] += sum(r['truncated'] for r in rows)
                append(self.out / 'development.jsonl', dict(task=task, cap=cap, mixed=mixed, rows=rows))
            cases.append(dict(total, wall_s=perf_counter()-start))
        selected = choose_cap(cases)
        write_json(self.out / 'calibration.json', dict(cases=cases, selected=selected, admitted=selected['informative'] >= 3))
        return 'calibrated'

    def train(self):
        prior = self.out.parent / 'calibration'
        calibration = read_json(prior / 'calibration.json')
        if not calibration['admitted']:
            return 'insufficient_development_signal'
        cap = calibration['selected']['cap']
        root = self.out / 'policies'
        root.mkdir()
        base_path = prior / 'policies/v000'
        policy, parameters = attach(torch, self.model, base_path, self.base, trainable=True)
        assert_deterministic_forward(self.model)
        self.admission.activate(policy)
        plan, = [p for p in self.manifest['training'] if p['seed'] == self.args.seed]
        self.qualify(policy, plan['qualification_base'], 'qualified-v0')
        optimizer = torch.optim.AdamW(parameters, lr=.0003, weight_decay=0.)
        tasks = bank(self.manifest, 'train')
        for i, item in enumerate(plan['groups']):
            task = tasks[item['id']]
            begin = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            ids = self.tokens(task)
            rows = [self.sample(f'train-{i}/{draw_index}', policy, ids, seed, cap)
                    for draw_index, seed in enumerate(item['seeds'])]
            generated = sum(len(row['generated_ids']) for row in rows)
            gen = perf_counter()
            mixed = award(rows, task['answer'])
            rewarded = perf_counter()
            compare(self.model, rows)
            forward = perf_counter()
            self.group_count += 1
            self.informative += int(mixed)
            receipt = dict(group=i, task=task, rows=rows, mixed=mixed, generated=generated, policy=policy.receipt(),
                           generation_s=gen-begin, reward_s=rewarded-gen, forward_s=forward-rewarded)
            append(self.out / 'groups.jsonl', receipt)
            if not all(row['numerics']['passed'] for row in rows):
                raise RuntimeError('FP32 agreement failed on a training group')
            update = None
            if mixed:
                update = step(self.model, optimizer, parameters, rows, policy, self.eos, cap)
                self.steps += 1
                publish_started = perf_counter()
                path, new = publish(torch, root, self.base, policy.version+1, parameters)
                reload_adapter(path, new, parameters)
                update['publication_and_reload_s'] = perf_counter()-publish_started
                append(self.out / 'updates.jsonl', dict(group=i, source=policy.receipt(), target=new.receipt(), **update))
                self.admission.activate(new)
                policy = new
                tick = perf_counter()
                self.qualify(policy, plan['qualification_base']+10*policy.version, f'qualified-v{policy.version}')
                self.qualified += 1
                update['post_qualification_s'] = perf_counter()-tick
                write_json(self.out / f'checkpoint-{policy.version}.json', dict(policy=policy.receipt(),
                           group=i, training_seed=self.args.seed, update=update))
            append(self.out / 'iterations.jsonl', dict(group=i, generated=generated, mixed=mixed,
                   iteration_s=perf_counter()-begin, memory=memory(torch), update=update))
            if self.qualified == MAX_STEPS:
                return 'target_reached'
            if self.group_count == 6 and self.informative == 0:
                return 'feasibility_signal_absent'
        return 'group_budget_exhausted'

    def evaluate(self):
        parent = self.out.parent
        targets = [('control', parent / 'calibration/policies/v000', None, 0)]
        for plan in self.manifest['training']:
            seed = plan['seed']
            home = parent / f'train-{seed}'
            for version in range(1, MAX_STEPS+1):
                accepted = home / f'checkpoint-{version}.json'
                if not accepted.exists():
                    break
                policy_path = home / f'policies/v{version:03}'
                if inspect(policy_path, self.base).receipt() != read_json(accepted)['policy']:
                    raise ValueError('Evaluation checkpoint identity differs')
                targets.append((f'{seed}-v{version}', policy_path, seed, version))
        policy, parameters = attach(torch, self.model, targets[0][1], self.base)
        tasks = bank(self.manifest, 'eval')
        for name, path, seed, version in targets:
            start = perf_counter()
            policy = inspect(path, self.base)
            reload_adapter(path, policy, parameters)
            self.admission = Admission()
            self.admission.activate(policy)
            n, n_tokens = 0, 0
            for item in self.manifest['evaluation']:
                task = tasks[item['id']]
                ids = self.tokens(task)
                seeds = [('greedy', item['greedy_seed'])] + [('sampled', s) for s in item['sampled_seeds']]
                for i, (mode, draw_seed) in enumerate(seeds):
                    row = self.sample(f'{name}/{task["id"]}/{i}', policy, ids, draw_seed, EVAL_CAP, greedy=mode=='greedy')
                    score = asdict(grade(row['text'], task['answer']))
                    append(self.out / f'{name}.jsonl', dict(row, task=task, mode=mode, draw_index=i, grading=score))
                    n += 1
                    n_tokens += len(row['generated_ids'])
            write_json(self.out / f'{name}.json', dict(policy=policy.receipt(), training_seed=seed, version=version,
                       records=n, generated=n_tokens, seconds=perf_counter()-start, memory=memory(torch)))
        return 'evaluated'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=WALL)
    parser.add_argument('--seed', type=int, choices=(71011, 71023, 71047))
    parser.add_argument('--profile', choices=MANIFESTS, default='original')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    if (args.action == 'train') != (args.seed is not None):
        parser.error('Only the training stage accepts a training seed')
    name, expected_sha = MANIFESTS[args.profile]
    manifest_path = HERE / name
    if file_sha(manifest_path) != expected_sha:
        raise ValueError('Frozen learning manifest bytes differ')
    manifest = read_json(manifest_path)
    check_manifest(manifest)
    log, base = setup(torch, args, manifest['protocol'])
    write_json(args.out / 'design.json', dict(manifest_sha256=expected_sha, verifier=VERIFIER,
               profile=args.profile, stage=args.action, seed=args.seed, wall_and_token_budget=WALL[args.action]))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = load_model(torch, args.model, torch.float32, log)
    experiment = Pilot(args, model, tokenizer, log, base, manifest)
    status, error = 'failed', None
    try:
        status = getattr(experiment, args.action)()
    except Exception as exc:
        error = str(exc)
        raise
    finally:
        write_json(args.out / 'result.json', dict(status=status, failure=error, generated=experiment.generated,
                   groups=experiment.group_count, informative_groups=experiment.informative,
                   optimizer_steps=experiment.steps, qualified_updates=experiment.qualified,
                   seconds=monotonic()-experiment.started, memory=memory(torch)))


if __name__ == '__main__':
    main()
