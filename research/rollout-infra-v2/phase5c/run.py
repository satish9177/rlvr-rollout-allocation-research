"""Phase 5C recovered HF FP32 learning campaign: screen, confirm, qualify, train, evaluate."""

import argparse
from dataclasses import asdict
from fractions import Fraction
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform
import sys
from time import monotonic, perf_counter

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'phase4c'), str(V2 / 'phase5b'), str(V2 / 'phase5a'), str(V2 / 'phase4d'), str(HERE),
                str(V2 / 'phase6b'), str(V2 / 'phase7a'), str(V2 / 'phase7c'), str(V2 / 'phase8b')]
from common import GIB, STARTED, append, digest, file_sha, memory, read_json, write_json  # noqa: E402
from infra_v1 import verify_snapshot  # noqa: E402
from startup_timing import StartupLog  # noqa: E402
from contract import Admission, Policy  # noqa: E402
from reference import CAPTURE_ERROR, compare, draw, step, validate_row  # noqa: E402
from grpo_core import compute_group_advantages  # noqa: E402
from grpo_update import assert_deterministic_forward, clipped_objective, parameter_delta_norm  # noqa: E402
from rollout_policy import generate_batch, score_response  # noqa: E402
from sampling_contract import compare_chosen_logprobs  # noqa: E402
import arithmetic_v1  # noqa: E402
import arithmetic_v2  # noqa: E402
from freeze_hf_bank import FAMILIES, derived_seed  # noqa: E402
import design  # noqa: E402
import adapter8  # noqa: E402
import allocation  # noqa: E402
import batched  # noqa: E402
import schedules as extension  # noqa: E402
import graph_decode  # noqa: E402

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

VERSION = 'phase5c-hf-fp32-recovered-learning-v1'
WORKLOAD = HERE / 'workload_answer_only_v1.json'
ANSWER_V2 = V2 / 'phase4d' / 'learning_manifest_answer_v2.json'
PINS = {'torch': '2.8.0+cu128', 'transformers': '4.57.1', 'triton': '3.4.0', 'safetensors': '0.8.0'}
DEVICES = {(8, 0): 'cloud A100', (12, 0): 'local RTX 5050'}
GROUP = 4
SEEDS = (84121, 84143, 84163)
LR, BETAS, EPS = 5e-5, (0.9, 0.999), 1e-8
PILOT_UPDATES, PILOT_GROUPS = 8, 32
SEED_UPDATES, SEED_GROUPS = 24, 96
EVAL_CAP = 64
SCREEN_CAP, SCREEN_DERIVED = 128, (32, 64, 128)
# Frozen cap-64 token ceilings from the V1 protocol, divided per seed where the protocol pools seeds.
TOKENS = dict(screen=2 * 8 * GROUP * SCREEN_CAP, confirm=design.CALIBRATION_TOKENS, synthetic=4096,
              train=SEED_GROUPS * GROUP * 64, qualification=19_200 // 3, curve=5_120, held_out=40_960)
WALL = dict(screen=1800, confirm=3600, qualify=1800, train=90 * 60, evaluate=90 * 60)
SMOKE = os.environ.get('PHASE5C_SMOKE') == '1'
BACKENDS = ('hf-serial', 'batched', 'graph')  # Opt-in batched (7A) and graph (8C); hf-serial stays the default.
# Phase 8C: CUDA-graph decoding of shared-prefill fixed4 training groups only; qualification and evaluation of a
# graph run use the Phase 7 eager batched decoder, the teacher stays the historical B = 1 forward.
GRAPH_LENGTH = 128
GRAPH_ACTIONS = ('train', 'evaluate', 'evaluate-targets')
EVAL_BATCH = 8
ENVELOPE = 192


class Ledger:
    """Atomic worst-case admission of each complete group against a stage ceiling."""

    def __init__(self, name, ceiling, charged=0):
        self.name, self.ceiling, self.charged = name, ceiling, charged

    def admit(self, worst_case):
        design.token_admission(self.charged, worst_case, self.ceiling)

    def charge(self, rows):
        self.charged += sum(len(r['generated_ids']) for r in rows)


def snapshot():
    report = memory(torch)
    with open('/proc/meminfo', encoding='ascii') as source:
        report['guest_available_kib'] = next(int(line.split()[1]) for line in source
                                             if line.startswith('MemAvailable:'))
    return report


def boundary(started, limit, offset=0.):
    report = snapshot()
    if offset + monotonic() - started >= limit:
        raise TimeoutError('Stage wall budget exhausted')
    if report['free'] < 1.25 * GIB or report['guest_available_kib'] < 4 * GIB // 1024:
        raise MemoryError(f'Frozen memory boundary failed: {report}')
    return report


def setup(args, stage):
    log = StartupLog(VERSION, args.out / 'startup', started=STARTED)
    spec = read_json(V2 / 'phase2a/protocol.json')['models']['control']
    verify_snapshot(args.model, spec['files'], log=log)
    installed = {name: version(name) for name in PINS}
    if installed != PINS:
        raise RuntimeError(f'Unexpected packages {installed}')
    try:
        vllm = version('vllm')
    except PackageNotFoundError:
        vllm = None
    with log.span('cuda.initialize'):
        capability = torch.cuda.get_device_capability()
        if torch.cuda.device_count() != 1 or capability not in DEVICES:
            raise RuntimeError(f'Expected one qualified device class, found {capability}')
        torch.cuda.set_per_process_memory_fraction(.65)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.ones(1, device='cuda').sum().item()
        if torch.cuda.mem_get_info()[0] < 5.75 * GIB:
            raise MemoryError('CUDA startup requires at least 5.75 GiB free')
    write_json(args.out / 'identity.json', dict(
        protocol=VERSION, stage=stage, smoke=SMOKE, packages=installed, vllm_installed=vllm,
        python=platform.python_version(), system=platform.platform(), gpu=torch.cuda.get_device_name(),
        capability=list(capability), device_class=DEVICES[capability], model=spec, memory=memory(torch),
        source_sha256={p.relative_to(V2).as_posix(): file_sha(p) for p in sorted(V2.glob('phase5c/*.py'))},
        workload=str(args.workload.name), rollout_backend=getattr(args, 'rollout_backend', 'hf-serial'),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        tf32_cudnn=torch.backends.cudnn.allow_tf32, revision=os.environ.get('PHASE5C_REVISION')))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    with log.span('hf.load_weights'):
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float32, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, attn_implementation='sdpa').eval().to('cuda')
        model.requires_grad_(False)
        torch.cuda.synchronize()
    assert_deterministic_forward(model)
    eos = model.generation_config.eos_token_id
    return log, digest(spec), tokenizer, model, set(eos if isinstance(eos, list) else [eos])


def workload(path=WORKLOAD):
    frozen = read_json(path)
    answer = read_json(ANSWER_V2)
    bank_path = V2 / frozen.get('bank', 'phase5a/hf_arithmetic_bank_v3.json')
    verifier = dict(arithmetic_v1=arithmetic_v1, arithmetic_v2=arithmetic_v2)[frozen.get('verifier', 'arithmetic_v1')]
    source = frozen.get('verifier_source')
    if (file_sha(ANSWER_V2) != frozen['suffix_source']['sha256'] or answer['prompt_suffix'] != frozen['suffix']
            or file_sha(bank_path) != frozen['bank_sha256']
            or (source and file_sha(V2 / source['file']) != source['sha256'])):
        raise ValueError('Workload no longer matches its frozen sources')
    raw = read_json(bank_path)
    errors = extension.extension_errors(raw, SEEDS)
    if errors:
        raise ValueError(f'Training-schedule extension rejected: {errors}')
    # Phase 7C: extension seeds come from their own key; the historical schedules are read exactly as before.
    added = raw.get('training_extension', {}).get('schedules', {})
    return dict(frozen=frozen, workload_sha256=file_sha(path), instruction=raw.get('instruction'),
                families=raw.get('families', list(FAMILIES)), grade=verifier.grade, verifier=verifier.VERSION,
                development={r['id']: r for r in raw['banks']['development']},
                training={r['id']: r for r in raw['banks']['training']},
                held_out={r['id']: r for r in raw['banks']['held_out']}, calibration=raw['calibration'],
                evaluation=raw['evaluation'], schedules={**{str(s): raw['training'][str(s)] for s in SEEDS}, **added})


def prompt(tokenizer, task, data, arm='answer_only'):
    if arm == 'answer_only':
        text = task['question'] + data['frozen']['suffix']
    elif arm == 'phase5b':
        text = f"{task['question']}\n{data['instruction']}"
    else:
        raise ValueError(arm)
    ids = tokenizer.apply_chat_template([dict(role='user', content=text)], tokenize=True, return_dict=False,
                                        add_generation_prompt=True, enable_thinking=False)
    if not 0 < len(ids) <= 192:
        raise ValueError('Prefill exceeds the fixed envelope')
    return list(ids)


def answer(task):
    return Fraction(task['answer_numerator'], task['answer_denominator'])


def award(rows, task, grade):
    if len(rows) != GROUP:
        raise ValueError('Expected a complete four-response group')
    for row in rows:
        row.update(grading=asdict(grade(row['text'], answer(task))))
        row['reward'] = int(row['grading']['correct'])
    rewards = [row['reward'] for row in rows]
    for row, advantage in zip(rows, compute_group_advantages(rewards), strict=True):
        row['advantage'] = advantage
    return len(set(rewards)) > 1


def at_cap(row, cap, tokenizer, eos):
    """The outcome a draw would have had at a smaller cap, from its exact token prefix."""
    ids = row['generated_ids']
    if len(ids) <= cap and (cap == row['cap'] or ids[-1] in eos):
        return dict(row, cap=cap)
    ids = ids[:cap]
    return dict(row, cap=cap, generated_ids=ids, text=tokenizer.decode(ids, skip_special_tokens=True),
                truncated=ids[-1] not in eos, behavior_logp=row['behavior_logp'][:cap],
                phase1_logp=row['phase1_logp'][:cap], derived_from_cap=row['cap'])


def probe_ids(data):
    """Lowest development ID per family and level, in frozen family order."""
    ids = [f'development-{family}-{level}-00' for family in data['families'] for level in (1, 2)]
    if any(i not in data['development'] for i in ids):
        raise ValueError('Frozen probe IDs are missing')
    return ids[:2] if SMOKE else ids


def passes(cell):
    n = cell['responses']
    return dict(informative=4 * cell['informative'] >= cell['groups'], parseable=4 * cell['parseable'] >= 3 * n,
                cap_stops=4 * cell['cap_stops'] <= n)


def graph_refusals(allocation_rule, cap, longest, group=None):
    """Why a training run cannot use the graph backend (empty when it can)."""
    group = GROUP if group is None else group
    reasons = []
    if allocation_rule != 'fixed4':
        reasons.append(f'graph decoding serves fixed4 groups only, not {allocation_rule}')
    if group > graph_decode.ROWS:
        reasons.append(f'groups of {group} exceed the {graph_decode.ROWS} graph rows')
    if longest + cap > GRAPH_LENGTH:
        reasons.append(f'longest training prompt {longest} plus cap {cap} exceeds the static length {GRAPH_LENGTH}')
    return reasons


def graph_receipts(tok, policy, names, prompts, seeds, decoded, cap, backend, batch_size):
    """Training-row receipts of one decoded group, exactly the fields Stage.batch writes for sampled rows."""
    rows = []
    for name, ids, seed, result in zip(names, prompts, seeds, decoded, strict=True):
        row = dict(seed=seed, prompt_ids=list(ids), generated_ids=result.generated_ids,
                   text=tok.decode(result.generated_ids, skip_special_tokens=True),
                   truncated=result.truncated, policy=policy.receipt(),
                   behavior_logp=result.behavior_logp, phase1_logp=result.phase1_logp,
                   capture=compare_chosen_logprobs(torch.tensor(result.behavior_logp),
                                                   torch.tensor(result.phase1_logp),
                                                   max_tol=CAPTURE_ERROR, mean_tol=CAPTURE_ERROR))
        row.update(request_id=name, cap=cap, finish_reason='cap' if row['truncated'] else 'eos',
                   backend=backend, batch_size=batch_size)
        rows.append(row)
    return rows


class Stage:
    def __init__(self, args, name):
        self.args, self.name, self.out = args, name, args.out
        self.started = monotonic()
        self.limit = WALL[name]
        self.log, self.base, self.tok, self.model, self.eos = setup(args, name)
        self.data = workload(args.workload)

    def boundary(self, offset=0.):
        return boundary(self.started, self.limit, offset)

    def sample(self, policy, admission, name, ids, seed, cap, sink, ledger, *, greedy=False):
        admission.submit(name, policy)
        if greedy:
            r, = generate_batch(self.model, self.tok, [ids], cap, seed, greedy=True)
            row = dict(seed=seed, prompt_ids=ids, generated_ids=list(r.token_ids), text=r.text,
                       truncated=r.truncated, policy=policy.receipt())
        else:
            row = draw(self.model, self.tok, ids, seed, policy, cap)
        row.update(request_id=name, cap=cap, finish_reason='cap' if row['truncated'] else 'eos')
        ledger.charged += len(row['generated_ids'])
        append(sink, row)
        if not greedy:
            validate_row(row, policy, self.eos, cap)
            if not row['capture']['passed']:
                raise RuntimeError('Actual FP32 multinomial capture failed')
        admission.finish(name)
        return row

    def batch(self, policy, admission, names, prompts, seeds, cap, sink, ledger, *, greedy=False):
        """Phase 7A batched decoding of several requests on one policy; each keeps its own seed and receipt."""
        for name in names:
            admission.submit(name, policy)
        decoded, _ = batched.decode(self.model, prompts, cap, self.eos, self.tok.pad_token_id,
                                    mode='greedy' if greedy else 'sample', seeds=None if greedy else seeds)
        rows = []
        for name, ids, seed, result in zip(names, prompts, seeds, decoded, strict=True):
            row = dict(seed=seed, prompt_ids=list(ids), generated_ids=result.generated_ids,
                       text=self.tok.decode(result.generated_ids, skip_special_tokens=True),
                       truncated=result.truncated, policy=policy.receipt())
            if not greedy:
                row.update(behavior_logp=result.behavior_logp, phase1_logp=result.phase1_logp,
                           capture=compare_chosen_logprobs(torch.tensor(result.behavior_logp),
                                                           torch.tensor(result.phase1_logp),
                                                           max_tol=CAPTURE_ERROR, mean_tol=CAPTURE_ERROR))
            row.update(request_id=name, cap=cap, finish_reason='cap' if row['truncated'] else 'eos',
                       backend='batched', batch_size=len(prompts))
            ledger.charged += len(row['generated_ids'])
            append(sink, row)
            if not greedy:
                validate_row(row, policy, self.eos, cap)
                if not row['capture']['passed']:
                    raise RuntimeError('Actual FP32 multinomial capture failed')
            admission.finish(name)
            rows.append(row)
        return rows

    def graph_group(self, policy, admission, names, ids, seeds, cap, sink, ledger):
        """Phase 8C: one fixed4 training group on the CUDA-graph decoder (shared prefill, own seed per request).
        The static cache is reset first; the parameter-storage fingerprint is checked inside decode (recapture if it
        moved). Returns the rows and the group's graph receipt."""
        for name in names:
            admission.submit(name, policy)
        decoder = self.graph
        before = dict(captures=decoder.stats['captures'], recaptures=decoder.stats['recaptures'],
                      capture_s=len(decoder.stats['capture_s']))
        tick = perf_counter()
        decoder.reset()
        reset_host = perf_counter() - tick
        prompts = [ids] * len(seeds)
        decoded, trace = decoder.decode(prompts, cap, self.eos, self.tok.pad_token_id, seeds=seeds)
        receipt = dict(steps=trace.steps, row_steps=trace.row_steps, widths=trace.widths,
                       reset_host_ms=1e3 * reset_host, **self.graph_timer.collect(),
                       new_captures=decoder.stats['captures'] - before['captures'],
                       new_recaptures=decoder.stats['recaptures'] - before['recaptures'],
                       capture_s=decoder.stats['capture_s'][before['capture_s']:],
                       fingerprint=decoder.fingerprint_sha())
        rows = graph_receipts(self.tok, policy, names, prompts, seeds, decoded, cap, 'graph', len(prompts))
        for row in rows:
            ledger.charged += len(row['generated_ids'])
            append(sink, row)
            validate_row(row, policy, self.eos, cap)
            if not row['capture']['passed']:
                raise RuntimeError('Actual FP32 multinomial capture failed')
            admission.finish(row['request_id'])
        return rows, receipt

    def group(self, policy, admission, label, ids, seeds, cap, ledger, sink):
        ledger.admit(len(seeds) * cap)
        self.boundary()
        start = perf_counter()
        rows = [self.sample(policy, admission, f'{label}/{i}', ids, seed, cap, sink, ledger)
                for i, seed in enumerate(seeds)]
        return rows, perf_counter() - start


def base_policy(stage):
    policy = Policy(0, stage.base, digest({'placement': 'base_only'}))
    admission = Admission()
    admission.activate(policy)
    return policy, admission


def screen(args):
    stage = Stage(args, 'screen')
    data, policy, (admission) = stage.data, *base_policy(stage)
    ledger = Ledger('screen', TOKENS['screen'])
    seeds = {item['id']: item['seeds'] for item in data['calibration']}
    groups = {arm: [] for arm in ('phase5b', 'answer_only')}
    prompts = {}
    for ident in probe_ids(data):
        task = data['development'][ident]
        for arm in groups:
            ids = prompts.setdefault(f'{arm}/{ident}', prompt(stage.tok, task, data, arm))
            rows, seconds = stage.group(policy, admission, f'screen-{arm}/{ident}', ids, seeds[ident],
                                        SCREEN_CAP, ledger, args.out / 'draws.jsonl')
            groups[arm].append(dict(task=task, arm=arm, rows=rows, generation_s=seconds))
    cells = []
    for arm, entries in groups.items():
        for cap in SCREEN_DERIVED:
            derived = []
            for entry in entries:
                rows = [at_cap(r, cap, stage.tok, stage.eos) for r in entry['rows']]
                mixed = award(rows, entry['task'], data['grade'])
                derived.append(dict(task=entry['task']['id'], arm=arm, cap=cap, mixed=mixed, rows=rows))
                append(args.out / 'graded.jsonl', derived[-1])
            cell = dict(arm=arm, cap=cap, **design.summarize_groups(derived))
            cell['criteria'] = passes(cell)
            cell['passed'] = all(cell['criteria'].values())
            cells.append(cell)
    promising = any(c['passed'] for c in cells if c['arm'] == 'answer_only' and c['cap'] in (32, 64))
    write_json(args.out / 'screen.json', dict(
        version=VERSION, workload=data['frozen']['version'], workload_sha256=data['workload_sha256'],
        promising=promising, cells=cells, generated_tokens=ledger.charged, prompts=prompts,
        prompt_digest=digest(prompts), policy=policy.receipt(), elapsed_s=monotonic() - stage.started,
        memory=stage.boundary()))
    print(f'Screen promising: {promising}', flush=True)
    return 0 if promising or SMOKE else 43


def confirm(args):
    stage = Stage(args, 'confirm')
    data, policy, admission = stage.data, *base_policy(stage)
    ledger = Ledger('confirm', TOKENS['confirm'])
    calibration = data['calibration'][:4] if SMOKE else data['calibration']
    prompts = {item['id']: prompt(stage.tok, data['development'][item['id']], data) for item in calibration}
    write_json(args.out / 'development_prompts.json', prompts)
    top = design.CAPS[-1]
    by_cap = {cap: [] for cap in design.CAPS}
    for item in calibration:
        task = data['development'][item['id']]
        rows, seconds = stage.group(policy, admission, f'confirm-{top}/{item["id"]}', prompts[item['id']],
                                    item['seeds'], top, ledger, args.out / 'draws.jsonl')
        for cap in design.CAPS:
            derived = [at_cap(r, cap, stage.tok, stage.eos) for r in rows]
            mixed = award(derived, task, data['grade'])
            receipt = dict(cap=cap, task=task, mixed=mixed, rows=derived, generation_s=seconds,
                           memory=snapshot())
            append(args.out / 'development.jsonl', receipt)
            by_cap[cap].append(receipt)
    # Re-verify the exact-prefix property on this device with actual cap-32 generations.
    prefix_checks = []
    for item in calibration[:2 if SMOKE else 8]:
        rows, _ = stage.group(policy, admission, f'confirm-prefix-32/{item["id"]}', prompts[item['id']],
                              item['seeds'], design.CAPS[0], ledger, args.out / 'prefix_draws.jsonl')
        derived = next(r for r in by_cap[design.CAPS[0]] if r['task']['id'] == item['id'])['rows']
        prefix_checks += [dict(id=item['id'], draw=i, equal_ids=a['generated_ids'] == b['generated_ids'],
                               equal_truncated=a['truncated'] == b['truncated'],
                               max_logp_diff=max(abs(x-y) for x, y in zip(a['behavior_logp'], b['behavior_logp'],
                                                                         strict=True)))
                          for i, (a, b) in enumerate(zip(rows, derived, strict=True))]
    if not all(c['equal_ids'] and c['equal_truncated'] for c in prefix_checks):
        raise RuntimeError('Exact-prefix cap derivation does not hold on this device')
    cells = [dict(cap=cap, **design.summarize_groups(groups)) for cap, groups in by_cap.items()]
    if SMOKE:
        for cell in cells:
            cell['criteria'] = passes(cell)
            cell['passed'] = all(cell['criteria'].values())
        selected = min((c['cap'] for c in cells if c['passed']), default=design.CAPS[0])
    else:
        selected = design.select_cap(cells)
    write_json(args.out / 'calibration.json', dict(
        version=VERSION, workload=data['frozen']['version'], workload_sha256=data['workload_sha256'],
        selected_cap=selected, cells=cells, prefix_checks=prefix_checks, policy=policy.receipt(),
        verifier=data['verifier'], smoke=SMOKE,
        generated_tokens=ledger.charged, prompt_digest=digest(prompts), elapsed_s=monotonic() - stage.started,
        memory=stage.boundary()))
    print(f'Selected cap: {selected}', flush=True)
    return 0 if selected is not None else 42


def admission_equivalent(confirmed, candidate):
    """True when two workloads share every input that development admission depends on."""
    a, b = read_json(confirmed), read_json(candidate)
    banks = [read_json(V2 / w['bank']) for w in (a, b)]
    keys = ('suffix', 'verifier', 'verifier_source', 'caps', 'admission')
    # A training-schedule extension (Phase 7C) is admitted only when it regenerates exactly from the training bank
    # compared here; the historical schedules stay inside the comparison.
    return (all(a.get(k) == b.get(k) for k in keys)
            and all(banks[0][k] == banks[1][k] for k in ('calibration', 'training', 'families'))
            and all(banks[0]['banks'][k] == banks[1]['banks'][k] for k in ('development', 'training'))
            and not any(extension.extension_errors(bank, SEEDS) for bank in banks))


def selected_cap(args):
    if args.cap is not None:
        return args.cap  # Infrastructure-only qualification at a fixed geometry, independent of admission.
    calibration = read_json(args.calibration / 'calibration.json')
    admitted = calibration['workload_sha256'] == file_sha(args.workload)
    if not admitted and args.admission_workload is not None:
        admitted = (calibration['workload_sha256'] == file_sha(args.admission_workload)
                    and admission_equivalent(args.admission_workload, args.workload))
    if calibration['selected_cap'] not in design.CAPS or not admitted:
        raise ValueError('No admitted calibration for the frozen corrected workload')
    return calibration['selected_cap']


def first_logits(model, ids):
    with torch.no_grad():
        tensor = torch.tensor([ids], device='cuda')
        return model(input_ids=tensor, attention_mask=torch.ones_like(tensor), use_cache=False).logits[0, -1].double().cpu()


def qualification_rows(stage, policy, admission, cap, seed, label, ledger, sink):
    """Four fresh draws on the first four development IDs, one per draw."""
    rows = []
    ledger.admit(GROUP * cap)
    stage.boundary()
    items = list(enumerate(stage.data['calibration'][:GROUP]))
    prompts = [prompt(stage.tok, stage.data['development'][item['id']], stage.data) for _, item in items]
    seeds = [derived_seed('qualification', seed, label, index) for index, _ in items]
    if getattr(stage.args, 'rollout_backend', 'hf-serial') in ('batched', 'graph'):
        rows = stage.batch(policy, admission, [f'{label}/{index}' for index, _ in items], prompts, seeds, cap, sink,
                           ledger)
    else:
        for (index, _), ids, draw_seed in zip(items, prompts, seeds, strict=True):
            rows.append(stage.sample(policy, admission, f'{label}/{index}', ids, draw_seed, cap, sink, ledger))
    # The independent teacher stays the historical B = 1 no-cache forward for every backend.
    compare(stage.model, rows)
    return rows


def qualify(args):
    """Fresh-process qualification of v0 or the synthetic adapter, plus a maximum-shape warmup."""
    stage = Stage(args, 'qualify')
    cap = selected_cap(args)
    root = args.out / 'policies'
    root.mkdir()
    path, policy = adapter8.publish(torch, root, stage.base, int(args.kind == 'synthetic'),
                                    adapter8.fixture(torch, 'synthetic' if args.kind == 'synthetic' else 'zero'))
    probe = prompt(stage.tok, stage.data['development'][stage.data['calibration'][0]['id']], stage.data)
    base_logits = first_logits(stage.model, probe)
    attached, parameters = adapter8.attach(torch, stage.model, path, stage.base, trainable=True)
    if attached != policy:
        raise RuntimeError('Attached adapter identity differs')
    adapter8.reload(torch, path, policy, parameters)
    admission = Admission()
    admission.activate(policy)
    ledger = Ledger('synthetic', TOKENS['synthetic'])
    rows = qualification_rows(stage, policy, admission, cap, SEEDS[0], args.kind, ledger, args.out / 'draws.jsonl')
    adapter_logits = first_logits(stage.model, probe)
    change = (adapter_logits.log_softmax(-1) - base_logits.log_softmax(-1)).abs().max().item()
    if args.kind == 'synthetic' and not (change > 1e-3 and torch.isfinite(adapter_logits).all()):
        raise RuntimeError('Synthetic adapter did not change the fixed development distribution')
    if args.kind == 'v0' and change != 0:
        raise RuntimeError('Zero adapter changed the base distribution')
    # Differentiable warmup at the maximum configured shape: the 192-token prefill envelope every workload
    # enforces, built from the longest training prompt, plus a full cap of response tokens.
    longest = max((prompt(stage.tok, task, stage.data) for task in stage.data['training'].values()), key=len)
    longest = (longest * (ENVELOPE // len(longest) + 1))[:ENVELOPE]
    responses = [(stage.tok(digit, add_special_tokens=False).input_ids * cap)[:cap] for digit in '7319']
    torch.cuda.reset_peak_memory_stats()
    tick = perf_counter()
    for p in parameters:
        p.grad = None
    for advantage, response in zip(compute_group_advantages([1, 0, 0, 0]), responses, strict=True):
        current, _ = score_response(stage.model, longest, response)
        (-(advantage * current).sum() / (GROUP * cap)).backward()
    torch.cuda.synchronize()
    norms = [p.grad.double().norm().item() if p.grad is not None else None for p in parameters]
    frozen_grads = [n for n, p in stage.model.named_parameters() if not p.requires_grad and p.grad is not None]
    warmup = dict(prompt_tokens=len(longest), response_tokens=cap, seconds=perf_counter() - tick,
                  gradient_l2=norms, frozen_gradients=frozen_grads, memory=stage.boundary())
    for p in parameters:
        p.grad = None
    finite = all(n is not None and n == n and n != float('inf') for n in norms)
    nonzero = any(n for n in norms[1::2]) and (args.kind == 'v0' or any(n for n in norms[0::2]))
    passed = all(r['numerics']['passed'] for r in rows) and finite and nonzero and not frozen_grads
    write_json(args.out / 'qualification.json', dict(
        kind=args.kind, cap=cap, passed=passed, policy=policy.receipt(), rows=rows, max_logp_change=change,
        warmup=warmup, trainable=sum(p.numel() for p in parameters), keys=list(adapter8.KEYS),
        generated_tokens=ledger.charged, elapsed_s=monotonic() - stage.started))
    if not passed:
        raise RuntimeError(f'{args.kind} qualification failed')
    return 0


def base_fingerprint(model, adapter):
    """Phase 7B: SHA-256 over every frozen (non-adapter) parameter as held in memory, in module order."""
    import hashlib
    trainable = {id(p) for p in adapter}
    sha = hashlib.sha256()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if id(parameter) not in trainable:
                sha.update(name.encode())
                sha.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


def save_optimizer(optimizer, path):
    torch.save(optimizer.state_dict(), path)
    with path.open('rb') as stream:
        os.fsync(stream.fileno())
    return file_sha(path)


def train(args):
    if args.rollout_backend in ('batched', 'graph') and args.allocation == 'until_mixed':
        raise ValueError(f'until_mixed draws sequentially and cannot use the {args.rollout_backend} backend')
    if str(args.seed) not in workload(args.workload)['schedules']:
        raise ValueError(f'No frozen training schedule for seed {args.seed}')
    stage = Stage(args, 'train')
    cap = selected_cap(args)
    seed = args.seed
    rule = args.allocation
    out = args.out
    schedule = stage.data['schedules'][str(seed)]
    tasks = stage.data['training']
    state_path = out / 'state.json'
    root = out / 'policies'
    if state_path.exists():
        state = read_json(state_path)
        if (state['seed'] != seed or state['cap'] != cap or state.get('allocation', 'fixed4') != rule
                or state.get('rollout_backend', 'hf-serial') != args.rollout_backend):
            raise ValueError('Resume state belongs to a different run')
        path = root / f'v{state["version"]:03}'
        policy, parameters = adapter8.attach(torch, stage.model, path, stage.base, trainable=True)
        if policy.receipt() != state['policy']:
            raise ValueError('Resume checkpoint identity differs')
        optimizer = torch.optim.AdamW(parameters, lr=LR, betas=BETAS, eps=EPS, weight_decay=0.)
        saved = out / 'optimizer' / f'v{state["version"]:03}.pt'
        if file_sha(saved) != state['optimizer_sha256']:
            raise ValueError('Optimizer state differs from its checkpoint receipt')
        optimizer.load_state_dict(torch.load(saved, map_location='cuda'))
        append(out / 'resumes.jsonl', dict(state=state, memory=snapshot()))
    else:
        root.mkdir()
        (out / 'optimizer').mkdir()
        path, policy = adapter8.publish(torch, root, stage.base, 0, adapter8.fixture(torch, 'zero'))
        attached, parameters = adapter8.attach(torch, stage.model, path, stage.base, trainable=True)
        if attached != policy:
            raise RuntimeError('Attached adapter identity differs')
        optimizer = torch.optim.AdamW(parameters, lr=LR, betas=BETAS, eps=EPS, weight_decay=0.)
        state = dict(seed=seed, cap=cap, version=0, policy=policy.receipt(), next_group=0, groups=0, informative=0,
                     train_tokens=0, qualification_tokens=0, elapsed_s=0., optimizer_sha256=None,
                     allocation=rule, skipped=0, cell_history={})
        if args.rollout_backend != 'hf-serial':
            state['rollout_backend'] = args.rollout_backend
    if args.rollout_backend == 'graph':
        # One decoder per process, built after the adapter is attached (a resume attaches fresh parameters, so
        # its capture sees the current storage and a new, empty static cache).
        longest = max(len(prompt(stage.tok, task, stage.data)) for task in tasks.values())
        reasons = graph_refusals(rule, cap, longest)
        if reasons:
            raise ValueError('; '.join(reasons))
        torch.cuda.synchronize()
        before = snapshot()
        tick = perf_counter()
        stage.graph = graph_decode.GraphDecoder(stage.model, GRAPH_LENGTH)
        stage.graph.ensure()
        stage.graph_timer = graph_decode.GroupTimer(stage.graph)
        append(out / 'graph.jsonl', dict(event='capture', group=state['next_group'], version=state['version'],
                                         seconds=perf_counter() - tick, capture_s=stage.graph.stats['capture_s'],
                                         fingerprint=stage.graph.fingerprint_sha(), length=GRAPH_LENGTH,
                                         longest_prompt=longest, memory_before=before, memory_after=snapshot()))
    fingerprint = dict(start=base_fingerprint(stage.model, parameters)) if args.base_fingerprint else None
    admission = Admission()
    admission.activate(policy)
    train_ledger = Ledger('train', TOKENS['train'], state['train_tokens'])
    qual_ledger = Ledger('qualification', TOKENS['qualification'], state['qualification_tokens'])
    offset = state['elapsed_s']
    if state['version'] == 0 and state['groups'] == 0:
        rows = qualification_rows(stage, policy, admission, cap, seed, 0, qual_ledger, out / 'draws.jsonl')
        write_json(out / 'qualified-v000.json', dict(passed=all(r['numerics']['passed'] for r in rows),
                   policy=policy.receipt(), rows=rows, memory=snapshot()))
        if not all(r['numerics']['passed'] for r in rows):
            raise RuntimeError('Historical FP32 numerical gate failed at v0')
    max_updates, max_groups = args.max_updates, args.max_groups
    status = 'group_budget_exhausted'
    while state['next_group'] < len(schedule):
        if state['version'] >= max_updates:
            status = 'update_target_reached'
            break
        if state['groups'] >= max_groups:
            break
        index = state['next_group']
        item = schedule[index]
        task = tasks[item['id']]
        visits = state.setdefault('cell_history', {}).setdefault(allocation.cell_key(task), [])
        if allocation.skip_row(rule, visits):
            # Decided before any draw, from earlier visits only; a skipped row generates nothing.
            append(out / 'skips.jsonl', dict(row=index, id=item['id'], cell=allocation.cell_key(task),
                                             visits=list(visits)))
            visits.append('skipped')
            state.update(next_group=index + 1, skipped=state.get('skipped', 0) + 1)
            continue
        begin = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        ids = prompt(stage.tok, task, stage.data)
        train_ledger.admit(GROUP * cap)
        stage.boundary(offset)
        if rule == 'until_mixed':
            rows = []
            while allocation.continue_drawing(rule, [r['reward'] for r in rows]):
                i = len(rows)
                row = stage.sample(policy, admission, f'train-{index}/{i}', ids, item['seeds'][i], cap,
                                   out / 'draws.jsonl', train_ledger)
                row.update(grading=asdict(stage.data['grade'](row['text'], answer(task))))
                row['reward'] = int(row['grading']['correct'])
                rows.append(row)
        elif args.rollout_backend == 'batched':
            rows = stage.batch(policy, admission, [f'train-{index}/{i}' for i in range(GROUP)], [ids] * GROUP,
                               item['seeds'], cap, out / 'draws.jsonl', train_ledger)
        elif args.rollout_backend == 'graph':
            rows, graph_receipt = stage.graph_group(policy, admission, [f'train-{index}/{i}' for i in range(GROUP)],
                                                    ids, item['seeds'], cap, out / 'draws.jsonl', train_ledger)
            if graph_receipt['new_captures']:
                append(out / 'graph.jsonl', dict(event='recapture', group=index, version=policy.version,
                                                 recaptures=graph_receipt['new_recaptures'],
                                                 capture_s=graph_receipt['capture_s'],
                                                 fingerprint=graph_receipt['fingerprint']))
        else:
            rows = [stage.sample(policy, admission, f'train-{index}/{i}', ids, s, cap, out / 'draws.jsonl',
                                 train_ledger) for i, s in enumerate(item['seeds'])]
        generated = perf_counter()
        if rule == 'until_mixed':
            rewards = [r['reward'] for r in rows]
            for row, advantage in zip(rows, compute_group_advantages(rewards), strict=True):
                row['advantage'] = advantage
            mixed = len(set(rewards)) > 1
        else:
            mixed = award(rows, task, stage.data['grade'])
        rewarded = perf_counter()
        compare(stage.model, rows)
        forward = perf_counter()
        receipt = dict(group=index, task=task, rows=rows, mixed=mixed, policy=policy.receipt(),
                       generated=sum(len(r['generated_ids']) for r in rows), generation_s=generated - begin,
                       reward_s=rewarded - generated, forward_s=forward - rewarded, allocation=rule,
                       group_size=len(rows))
        if args.rollout_backend == 'graph':
            receipt['graph'] = graph_receipt
        append(out / 'groups.jsonl', receipt)
        if not all(r['numerics']['passed'] for r in rows):
            raise RuntimeError('FP32 agreement failed on a training group')
        state.update(groups=state['groups'] + 1, informative=state['informative'] + int(mixed),
                     next_group=index + 1, train_tokens=train_ledger.charged)
        visits.append(mixed)
        update = None
        if mixed:
            if rule == 'until_mixed':
                update = allocation.step_group(torch, stage.model, optimizer, parameters, rows, policy, stage.eos,
                                               cap, score=score_response, objective=clipped_objective,
                                               validate=validate_row, delta_norm=parameter_delta_norm,
                                               synchronize=torch.cuda.synchronize)
            else:
                update = step(stage.model, optimizer, parameters, rows, policy, stage.eos, cap)
            tick = perf_counter()
            path, new = adapter8.publish(torch, root, stage.base, policy.version + 1, parameters)
            adapter8.reload(torch, path, new, parameters)
            optimizer_sha = save_optimizer(optimizer, out / 'optimizer' / f'v{new.version:03}.pt')
            update['publication_and_reload_s'] = perf_counter() - tick
            append(out / 'updates.jsonl', dict(group=index, source=policy.receipt(), target=new.receipt(),
                                               optimizer_sha256=optimizer_sha, **update))
            admission.activate(new)
            policy = new
            tick = perf_counter()
            check = qualification_rows(stage, policy, admission, cap, seed, policy.version, qual_ledger,
                                       out / 'draws.jsonl')
            passed = all(r['numerics']['passed'] for r in check)
            write_json(out / f'qualified-v{policy.version:03}.json', dict(passed=passed, policy=policy.receipt(),
                       rows=check, memory=snapshot()))
            if not passed:
                raise RuntimeError(f'Historical FP32 numerical gate failed at v{policy.version}')
            update['post_qualification_s'] = perf_counter() - tick
            state.update(version=policy.version, policy=policy.receipt(), optimizer_sha256=optimizer_sha,
                         qualification_tokens=qual_ledger.charged)
            write_json(out / f'checkpoint-{policy.version:03}.json', dict(policy=policy.receipt(), group=index,
                       training_seed=seed, update=update, state=state))
        state['elapsed_s'] = offset + monotonic() - stage.started
        append(out / 'iterations.jsonl', dict(group=index, mixed=mixed, iteration_s=perf_counter() - begin,
                                              memory=snapshot(), update=update, state=state))
        if update is not None:
            # A resume always restarts from the latest qualified checkpoint and the following schedule row.
            write_json(state_path, state)
    state['elapsed_s'] = offset + monotonic() - stage.started
    result = dict(status=status, state=state, max_updates=max_updates, max_groups=max_groups, memory=snapshot())
    if fingerprint:
        # Taken after the loop's elapsed time is recorded, so the check does not enter loop timing.
        fingerprint['end'] = base_fingerprint(stage.model, parameters)
        fingerprint['unchanged'] = fingerprint['end'] == fingerprint['start']
        result['base_fingerprint'] = fingerprint
    write_json(out / 'result.json', result)
    if fingerprint and not fingerprint['unchanged']:
        raise RuntimeError('Frozen base weights changed during training')
    return 0


def pilot_gate(args):
    result = read_json(args.out / 'result.json')
    state = result['state']
    target = 2 if SMOKE else PILOT_UPDATES
    projected = state['elapsed_s'] * SEED_UPDATES / max(state['version'], 1)
    gate = dict(qualified_updates=state['version'] >= target, groups_within_pilot=state['groups'] <= PILOT_GROUPS,
                projected_seed_seconds=projected, time=projected <= WALL['train'],
                train_tokens_within=state['train_tokens'] <= TOKENS['train'])
    gate['passed'] = all(v for k, v in gate.items() if k != 'projected_seed_seconds')
    write_json(args.out / 'pilot_gate.json', gate)
    print(f'Pilot gate: {gate}', flush=True)
    return 0 if gate['passed'] else 44


def evaluate(args):
    stage = Stage(args, 'evaluate')
    data = stage.data
    root = args.out / 'policies'
    root.mkdir()
    control_path, control = adapter8.publish(torch, root, stage.base, 0, adapter8.fixture(torch, 'zero'))
    _, parameters = adapter8.attach(torch, stage.model, control_path, stage.base)
    probe = prompt(stage.tok, data['development'][probe_ids(data)[0]], data)
    reference = first_logits(stage.model, probe)
    targets = [('control', control_path, control, None)]
    initial = []
    for seed in SEEDS:
        home = args.runs / f'train-{seed}'
        state = read_json(home / 'result.json')['state']
        v0 = adapter8.inspect(home / 'policies/v000', stage.base)
        adapter8.reload(torch, home / 'policies/v000', v0, parameters)
        logits = first_logits(stage.model, probe)
        initial.append(dict(seed=seed, policy=v0.receipt(), identical_to_control=bool(torch.equal(logits, reference))))
        if state['version'] == 0:
            # A seed without any qualified update keeps its zero-adapter start as the endpoint.
            targets.append((f'{seed}-v000', home / 'policies/v000', v0, seed))
        for version in sorted({8, 16, 24, state['version']}):
            if version > state['version'] or version == 0:
                continue
            path = home / f'policies/v{version:03}'
            policy = adapter8.inspect(path, stage.base)
            checkpoint = read_json(home / f'checkpoint-{version:03}.json')
            qualified = read_json(home / f'qualified-v{version:03}.json')
            if checkpoint['policy'] != policy.receipt() or not qualified['passed']:
                raise ValueError('Evaluation checkpoint identity or qualification differs')
            targets.append((f'{seed}-v{version:03}', path, policy, seed))
    write_json(args.out / 'zero_adapter_check.json', dict(control=control.receipt(), initial=initial))
    if not all(row['identical_to_control'] and row['policy'] == control.receipt() for row in initial):
        raise RuntimeError('Zero-adapter initializations differ from the frozen control')
    curve_ledger = Ledger('curve', TOKENS['curve'])
    held_ledger = Ledger('held_out', TOKENS['held_out'])
    endpoints = {seed: max((t for t in targets if t[3] == seed), key=lambda t: t[2].version) for seed in SEEDS}
    greedy = data['evaluation']['greedy'][:4] if SMOKE else data['evaluation']['greedy']
    sampled = data['evaluation']['sampled'][:2] if SMOKE else data['evaluation']['sampled']
    for name, path, policy, seed in targets:
        start = perf_counter()
        adapter8.reload(torch, path, policy, parameters)
        admission = Admission()
        admission.activate(policy)
        sink = args.out / f'{name}.jsonl'
        version = policy.version
        if version in (0, 8, 16, 24):
            for ident in probe_ids(data):
                task = data['development'][ident]
                curve_ledger.admit(EVAL_CAP)
                stage.boundary()
                row = stage.sample(policy, admission, f'{name}/curve/{ident}', prompt(stage.tok, task, data),
                                   derived_seed('curve', ident), EVAL_CAP, args.out / f'{name}.curve.jsonl',
                                   curve_ledger, greedy=True)
                append(args.out / 'curve.jsonl', dict(target=name, seed=seed, version=version, id=ident,
                       family=task['family'], level=task['level'], grading=asdict(data['grade'](row['text'], answer(task))),
                       truncated=row['truncated'], tokens=len(row['generated_ids'])))
        is_endpoint = seed is None or endpoints[seed][0] == name
        if not is_endpoint:
            continue
        plan = [('greedy', r['id'], r['seed'], 0) for r in greedy]
        plan += [('sampled', r['id'], s, d) for r in sampled for d, s in enumerate(r['seeds'])]
        for mode, ident, draw_seed, index in plan:
            task = data['held_out'][ident]
            held_ledger.admit(EVAL_CAP)
            stage.boundary()
            row = stage.sample(policy, admission, f'{name}/{mode}/{ident}/{index}', prompt(stage.tok, task, data),
                               draw_seed, EVAL_CAP, args.out / f'{name}.draws.jsonl', held_ledger,
                               greedy=mode == 'greedy')
            append(sink, dict(target=name, training_seed=seed, version=version, mode=mode, id=ident, draw=index,
                              family=task['family'], level=task['level'], text=row['text'],
                              tokens=len(row['generated_ids']), truncated=row['truncated'],
                              grading=asdict(data['grade'](row['text'], answer(task)))))
        write_json(args.out / f'{name}.json', dict(policy=policy.receipt(), training_seed=seed, version=version,
                   endpoint=is_endpoint, seconds=perf_counter() - start, memory=snapshot()))
    write_json(args.out / 'result.json', dict(status='evaluated', curve_tokens=curve_ledger.charged,
               held_out_tokens=held_ledger.charged, endpoints={s: t[0] for s, t in endpoints.items()},
               elapsed_s=monotonic() - stage.started))
    return 0


def evaluate_targets(args):
    """Held-out evaluation of a frozen target list (control plus selected endpoints), chosen from receipts only."""
    stage = Stage(args, 'evaluate')
    data = stage.data
    plan_file = read_json(args.targets)
    root = args.out / 'policies'
    root.mkdir()
    control_path, control = adapter8.publish(torch, root, stage.base, 0, adapter8.fixture(torch, 'zero'))
    _, parameters = adapter8.attach(torch, stage.model, control_path, stage.base)
    probe = prompt(stage.tok, data['development'][probe_ids(data)[0]], data)
    reference = first_logits(stage.model, probe)
    targets, initial = [('control', control_path, control)], []
    for run in plan_file['runs']:
        home = Path(run['dir'])
        v0 = adapter8.inspect(home / 'policies/v000', stage.base)
        adapter8.reload(torch, home / 'policies/v000', v0, parameters)
        initial.append(dict(run=run['name'], policy=v0.receipt(),
                            identical_to_control=bool(torch.equal(first_logits(stage.model, probe), reference))))
        for version in sorted(set(run['versions'])):
            path = home / f'policies/v{version:03}'
            policy = adapter8.inspect(path, stage.base)
            if version:
                checkpoint = read_json(home / f'checkpoint-{version:03}.json')
                qualified = read_json(home / f'qualified-v{version:03}.json')
                if checkpoint['policy'] != policy.receipt() or not qualified['passed']:
                    raise ValueError('Evaluation checkpoint identity or qualification differs')
            targets.append((f"{run['name']}-v{version:03}", path, policy))
    write_json(args.out / 'zero_adapter_check.json', dict(control=control.receipt(), initial=initial))
    if not all(row['identical_to_control'] and row['policy'] == control.receipt() for row in initial):
        raise RuntimeError('Zero-adapter initializations differ from the frozen control')
    greedy, sampled = data['evaluation']['greedy'], data['evaluation']['sampled']
    per_target = len(greedy) + sum(len(r['seeds']) for r in sampled)
    held_ledger = Ledger('held_out', len(targets) * per_target * EVAL_CAP)
    for name, path, policy in targets:
        start = perf_counter()
        adapter8.reload(torch, path, policy, parameters)
        admission = Admission()
        admission.activate(policy)
        plan = [('greedy', r['id'], r['seed'], 0) for r in greedy]
        plan += [('sampled', r['id'], s, d) for r in sampled for d, s in enumerate(r['seeds'])]
        # The historical backend runs one request at a time; the batched one runs plan-order chunks of one mode.
        size = EVAL_BATCH if args.rollout_backend in ('batched', 'graph') else 1  # graph runs evaluate batched
        chunks = [part[i:i + size] for part in ([e for e in plan if e[0] == 'greedy'],
                                                [e for e in plan if e[0] == 'sampled'])
                  for i in range(0, len(part), size)]
        for chunk in chunks:
            mode = chunk[0][0]
            held_ledger.admit(EVAL_CAP * len(chunk))
            stage.boundary()
            names = [f'{name}/{mode}/{ident}/{index}' for _, ident, _, index in chunk]
            prompts = [prompt(stage.tok, data['held_out'][ident], data) for _, ident, _, _ in chunk]
            if size == 1:
                rows = [stage.sample(policy, admission, names[0], prompts[0], chunk[0][2], EVAL_CAP,
                                     args.out / f'{name}.draws.jsonl', held_ledger, greedy=mode == 'greedy')]
            else:
                rows = stage.batch(policy, admission, names, prompts, [e[2] for e in chunk], EVAL_CAP,
                                   args.out / f'{name}.draws.jsonl', held_ledger, greedy=mode == 'greedy')
            for (_, ident, _, index), row in zip(chunk, rows, strict=True):
                task = data['held_out'][ident]
                append(args.out / f'{name}.jsonl', dict(target=name, version=policy.version, mode=mode, id=ident,
                       draw=index, family=task['family'], level=task['level'], text=row['text'],
                       tokens=len(row['generated_ids']), truncated=row['truncated'],
                       grading=asdict(data['grade'](row['text'], answer(task)))))
        write_json(args.out / f'{name}.json', dict(policy=policy.receipt(), version=policy.version,
                   seconds=perf_counter() - start, memory=snapshot()))
    write_json(args.out / 'result.json', dict(status='evaluated', targets=[t[0] for t in targets],
               held_out_tokens=held_ledger.charged, elapsed_s=monotonic() - stage.started))
    return 0


def synthetic_group(stage, policy, admission, cap, label, ledger, sink):
    """Four draws of one development prompt with fixed non-reward advantages: infrastructure only."""
    item = stage.data['calibration'][0]
    ids = prompt(stage.tok, stage.data['development'][item['id']], stage.data)
    ledger.admit(GROUP * cap)
    stage.boundary()
    rows = [stage.sample(policy, admission, f'{label}/{i}', ids, derived_seed('infrastructure', label, i), cap, sink,
                         ledger) for i in range(GROUP)]
    for row, advantage in zip(rows, compute_group_advantages([1, 0, 0, 0]), strict=True):
        row.update(advantage=advantage, reward=None, advantage_source='synthetic fixed [1, 0, 0, 0]')
    compare(stage.model, rows)
    if not all(r['numerics']['passed'] for r in rows):
        raise RuntimeError('FP32 agreement failed on an infrastructure group')
    return rows


def objective(model, rows):
    """The exact loss reference.step differentiates, kept as one graph for the finite-difference check."""
    total = sum(len(r['generated_ids']) for r in rows)
    loss = 0.
    for row in rows:
        current, _ = score_response(model, row['prompt_ids'], row['generated_ids'])
        log_ratio = (current - current.new_tensor(row['behavior_logp'])).double()
        loss = loss - clipped_objective(log_ratio, row['advantage'], .2).sum() / total
    return loss


def gradient_check(model, parameters, rows, gate_eps=1e-3, steps=(1e-2, 1e-3, 1e-4)):
    """Central finite differences along the normalized autograd gradient; the gate uses eps 1e-3, small
    enough that perturbed token ratios stay inside the 0.2 clip region."""
    for p in parameters:
        p.grad = None
    objective(model, rows).backward()
    grads = [p.grad.detach().clone() for p in parameters]
    norm = sum(g.double().square().sum().item() for g in grads) ** .5
    saved = [p.detach().clone() for p in parameters]
    checks = []
    with torch.no_grad():
        for eps in steps:
            values = []
            for sign in (1., -1.):
                for p, g, s in zip(parameters, grads, saved, strict=True):
                    p.copy_(s + sign * eps * g / norm)
                values.append(objective(model, rows).item())
            directional = (values[0] - values[1]) / (2 * eps)
            checks.append(dict(eps=eps, finite_difference=directional, relative_error=abs(directional - norm) / norm))
        for p, s in zip(parameters, saved, strict=True):
            p.copy_(s)
    for p in parameters:
        p.grad = None
    gate = next(c for c in checks if c['eps'] == gate_eps)
    return dict(gradient_l2=norm, checks=checks, gate_eps=gate_eps, relative_error=gate['relative_error'],
                passed=norm > 0 and gate['relative_error'] <= 1e-2)


def infra(args):
    """Infrastructure-only update, checkpoint and resume test. Synthetic advantages, never reward-driven."""
    stage = Stage(args, 'qualify')
    cap = args.cap
    out = args.out
    ledger = Ledger('synthetic', TOKENS['synthetic'])
    sink = out / 'draws.jsonl'
    if args.phase == 'first':
        (out / 'policies').mkdir()
        (out / 'optimizer').mkdir()
        path, policy = adapter8.publish(torch, out / 'policies', stage.base, 0, adapter8.fixture(torch, 'zero'))
        _, parameters = adapter8.attach(torch, stage.model, path, stage.base, trainable=True)
        optimizer = torch.optim.AdamW(parameters, lr=LR, betas=BETAS, eps=EPS, weight_decay=0.)
        admission = Admission()
        admission.activate(policy)
        report = dict(phase='first', cap=cap, steps=[])
        for label in ('g1', 'g2'):
            torch.cuda.reset_peak_memory_stats()
            rows = synthetic_group(stage, policy, admission, cap, label, ledger, sink)
            check = gradient_check(stage.model, parameters, rows) if label == 'g1' else None
            update = step(stage.model, optimizer, parameters, rows, policy, stage.eos, cap)
            path, new = adapter8.publish(torch, out / 'policies', stage.base, policy.version + 1, parameters)
            adapter8.reload(torch, path, new, parameters)
            optimizer_sha = save_optimizer(optimizer, out / 'optimizer' / f'v{new.version:03}.pt')
            admission.activate(new)
            policy = new
            qualified = qualification_rows(stage, policy, admission, cap, 'infrastructure', policy.version, ledger, sink)
            report['steps'].append(dict(group=label, rows=rows, gradient_check=check, update=update,
                                        policy=policy.receipt(), optimizer_sha256=optimizer_sha,
                                        qualification=[r['numerics'] for r in qualified], memory=stage.boundary()))
        passed = (report['steps'][0]['gradient_check']['passed']
                  and all(n['passed'] for s in report['steps'] for n in s['qualification']))
    else:
        first = read_json(args.runs / 'infra.json')
        source = args.runs / 'policies/v001'
        policy, parameters = adapter8.attach(torch, stage.model, source, stage.base, trainable=True)
        if policy.receipt() != first['steps'][0]['policy']:
            raise ValueError('Resumed checkpoint identity differs')
        saved = args.runs / 'optimizer/v001.pt'
        if file_sha(saved) != first['steps'][0]['optimizer_sha256']:
            raise ValueError('Optimizer state differs from its receipt')
        optimizer = torch.optim.AdamW(parameters, lr=LR, betas=BETAS, eps=EPS, weight_decay=0.)
        optimizer.load_state_dict(torch.load(saved, map_location='cuda'))
        admission = Admission()
        admission.activate(policy)
        rows = synthetic_group(stage, policy, admission, cap, 'g2', ledger, sink)
        original = first['steps'][1]['rows']
        same_draws = all(a['generated_ids'] == b['generated_ids'] and a['behavior_logp'] == b['behavior_logp']
                         for a, b in zip(rows, original, strict=True))
        update = step(stage.model, optimizer, parameters, rows, policy, stage.eos, cap)
        (out / 'policies').mkdir()
        _, new = adapter8.publish(torch, out / 'policies', stage.base, 2, parameters)
        reference = adapter8.load(torch, args.runs / 'policies/v002')
        diffs = [(a - b.to(a.device)).abs().max().item() for a, b in zip(parameters, reference, strict=True)]
        state = torch.load(args.runs / 'optimizer/v002.pt', map_location='cuda')['state']
        moments = optimizer.state_dict()['state']
        moment_diff = max((moments[k][m] - state[k][m]).abs().max().item() for k in state
                          for m in ('exp_avg', 'exp_avg_sq'))
        report = dict(phase='resume', cap=cap, same_draws=same_draws, update=update, policy=new.receipt(),
                      original_policy=first['steps'][1]['policy'],
                      identical_policy=new.receipt() == first['steps'][1]['policy'],
                      max_adapter_diff=max(diffs), max_moment_diff=moment_diff, memory=stage.boundary())
        passed = same_draws and report['identical_policy'] and max(diffs) == 0 and moment_diff == 0
    report.update(passed=passed, generated_tokens=ledger.charged, elapsed_s=monotonic() - stage.started,
                  trainable=sum(p.numel() for p in parameters))
    write_json(out / 'infra.json', report)
    print(f'Infrastructure {args.phase}: passed={passed}', flush=True)
    if not passed:
        raise RuntimeError(f'Infrastructure {args.phase} check failed')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('screen', 'confirm', 'qualify', 'infra', 'train', 'pilot-gate', 'evaluate',
                                                 'evaluate-targets'))
    parser.add_argument('--model', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--runs', type=Path)
    parser.add_argument('--kind', choices=('v0', 'synthetic'))
    parser.add_argument('--seed', type=int, help='a historical seed, or an extension seed of the workload (Phase 7C)')
    parser.add_argument('--max-updates', type=int, choices=range(1, SEED_UPDATES + 1))
    parser.add_argument('--max-groups', type=int, choices=range(1, SEED_GROUPS + 1))
    parser.add_argument('--workload', type=Path, default=WORKLOAD)
    parser.add_argument('--cap', type=int, choices=design.CAPS)
    parser.add_argument('--phase', choices=('first', 'resume'))
    parser.add_argument('--allocation', choices=allocation.ALLOCATIONS, default='fixed4')
    parser.add_argument('--admission-workload', type=Path)
    parser.add_argument('--targets', type=Path)
    parser.add_argument('--rollout-backend', choices=BACKENDS, default='hf-serial')
    parser.add_argument('--base-fingerprint', action='store_true',
                        help='Phase 7B: hash the frozen base weights in memory before and after training')
    args = parser.parse_args()
    if args.rollout_backend == 'graph' and args.action not in GRAPH_ACTIONS:
        parser.error('--rollout-backend graph is for ' + ', '.join(GRAPH_ACTIONS) + ' only')
    if args.action == 'pilot-gate':
        return pilot_gate(args)
    if args.action == 'train':
        args.out.mkdir(exist_ok=True)
    else:
        args.out.mkdir(exist_ok=False)
    return dict(screen=screen, confirm=confirm, qualify=qualify, infra=infra, train=train,
                evaluate=evaluate, **{'evaluate-targets': evaluate_targets})[args.action](args)


if __name__ == '__main__':
    sys.exit(main())
