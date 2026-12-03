"""One pinned vLLM V1 engine per invocation, with native token-in/token-out stepping."""
import argparse
import asyncio
from importlib.metadata import version
import json
import os
from pathlib import Path
from subprocess import check_output
import sys
from threading import Event, Thread
from time import monotonic

from policy import Result, Schedule, run
from workload import HERE, load_inputs
from common import digest, load_json, runtime_pins, seed, write_json
from engines import Completion, checked_completion
from verifier import response_number, verify


METHODS = ('round', 'event', 'fixed', 'dapo')
TABLE_COLUMNS = ('method', 'cache', 'seed', 'generated_tokens', 'mixed_groups', 'process_seconds', 'requests', 'abandoned')


class Engine:
    def __init__(self, model, plan, cache, eos):
        os.environ['VLLM_USE_V1'] = '1'
        os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import RequestOutputKind

        self.params, self.output_kind = SamplingParams, RequestOutputKind.FINAL_ONLY
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
        self.llm = LLM(model=str(model), dtype=plan['dtype'], tensor_parallel_size=1,
                       trust_remote_code=False, load_format='safetensors', skip_tokenizer_init=True,
                       generation_config='vllm', max_model_len=plan['context'], max_num_seqs=plan['width'],
                       max_num_batched_tokens=32768, gpu_memory_utilization=plan['memory_fraction'],
                       enable_prefix_caching=cache, enable_chunked_prefill=False)
        self.engine = self.llm.llm_engine
        self.eos = eos
        self.pending = {}

    def configure(self, rows, repeat, cap, cache):
        if self.pending or self.engine.has_unfinished_requests():
            raise RuntimeError('Previous run has unfinished requests')
        if cache:
            self.engine.reset_prefix_cache()
        self.rows, self.repeat, self.cap = rows, repeat, cap

    def submit(self, request):
        row = self.rows[request.group]
        key = f'{request.group}-{request.sample}'
        params = self.params(n=1, temperature=1.0, top_k=-1, top_p=1.0, min_p=0.0,
                             max_tokens=self.cap, seed=seed(self.repeat, row['id'], request.sample),
                             stop_token_ids=self.eos, detokenize=False, output_kind=self.output_kind)
        self.engine.add_request(key, {'prompt_token_ids': row['token_ids']}, params)
        self.pending[key] = request

    def step(self):
        result = []
        for output in self.engine.step():
            if not output.finished or len(output.outputs) != 1:
                raise RuntimeError('Expected one final output per request')
            request = self.pending.pop(output.request_id)
            row = self.rows[request.group]
            if list(output.prompt_token_ids) != row['token_ids']:
                raise RuntimeError('Input IDs changed')
            item = output.outputs[0]
            ids = tuple(item.token_ids)
            checked_completion(Completion(ids, item.finish_reason), self.cap, fixed=False, eos_ids=self.eos)
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            cached = output.num_cached_tokens
            if cached is not None and not 0 <= cached <= len(row['token_ids']):
                raise RuntimeError(f'Invalid cached prefix length: {cached}')
            result.append((request, Result(ids, verify(text, row['answer']),
                                           item.finish_reason == 'length' and ids[-1] not in self.eos,
                                           response_number(text) is not None, cached)))
        return result


class BoardMemory:
    def __init__(self):
        name, total = self.query('name,memory.total').split(', ')
        self.name = name
        self.total = int(total) * 2**20
        if 'A100' not in self.name or self.total < 75 * 2**30:
            raise RuntimeError(f'Required A100 80 GB, found {self.name} {self.total / 2**30:.1f} GiB')

    @staticmethod
    def query(fields):
        return check_output(['nvidia-smi', '-i', '0', f'--query-gpu={fields}',
                             '--format=csv,noheader,nounits'], text=True, timeout=5).strip()

    def usage(self):
        return int(self.query('memory.used')) * 2**20

    def __enter__(self):
        self.peak = self.usage()
        self.error = None
        self.stop = Event()

        def sample():
            try:
                while not self.stop.wait(0.2):
                    self.peak = max(self.peak, self.usage())
            except Exception as exc:
                self.error = exc

        self.thread = Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.usage())
        if self.error:
            raise self.error


def order(rows, repeat):
    return sorted(rows, key=lambda row: digest([repeat, row['id']]))


def experiment(engine, mem, rows, plan, method, cache, repeat, out):
    from tqdm import tqdm

    cap = plan['cap']
    engine.configure(rows, repeat, cap, cache)
    state = Schedule(method, len(rows), plan['budget'], cap, width=plan['width'])
    with tqdm(total=plan['budget'], unit='tok', desc=f'{method}/{repeat}', mininterval=5) as progress, mem:
        def update(_):
            progress.update(state.generated - progress.n)
        info = run(state, engine, update)
    mixed = info.pop('mixed_indices')
    info.update(method=method, cache=cache, seed=repeat, peak_board_bytes=mem.peak,
                board_bytes=mem.total, gpu=mem.name, mixed_level5=sum(rows[i]['level'] == 5 for i in mixed),
                mixed_per_100k=100000 * info['mixed_groups'] / info['generated_tokens'],
                mixed_per_gpu_hour=3600 * info['mixed_groups'] / info['process_seconds'])
    timeline = {f"{rows[i]['id']}:{j}": {'ids': result.ids, 'reward': result.reward,
                                          'truncated': result.truncated, 'parsed': result.parsed,
                                          'cached': result.cached}
                for i, group in enumerate(state.groups) for j, result in group.results.items()}
    if cache and info['cached_tokens'] is None:
        raise ValueError('Cache telemetry unavailable from pinned engine')
    write_json(out / f'{method}-{repeat}.json', {'metrics': info, 'responses': timeline})
    print(json.dumps(info), flush=True)
    return info, timeline


async def capture(records):
    import qualia
    table = qualia.table('v2-event-scheduling-20261203', title='Frozen-policy rollout scheduling on A100')
    rows = [{key: row[key] for key in TABLE_COLUMNS} for row in records]
    ids = [f"{r['method']}-cache{int(r['cache'])}-{r['seed']}" for r in rows]
    print(await table.write(rows, row_ids=ids), flush=True)


def concordance(left, right):
    common = left.keys() & right.keys()
    n = len(common)
    return dict(common_keys=n,
                token_agreement=sum(left[k]['ids'] == right[k]['ids'] for k in common) / n if n else None,
                reward_agreement=sum(left[k]['reward'] == right[k]['reward'] for k in common) / n if n else None)


def assess(plan, records, pair):
    a, b = (next(row for row in records if row['method'] == method) for method in METHODS[:2])
    enough = all(r['mixed_groups'] >= plan['minimum_mixed_per_arm_repeat'] for r in (a, b))
    parity = (pair['common_keys'] >= plan['minimum_common_keys_per_pair']
              and pair['token_agreement'] >= plan['minimum_overlap_token_agreement']
              and pair['reward_agreement'] >= plan['minimum_overlap_reward_agreement'])
    utilization = all(r['generated_tokens'] >= plan['minimum_budget_fraction'] * plan['budget'] for r in (a, b))
    speed_ratio = b['process_seconds'] / a['process_seconds']
    yield_ratio = b['mixed_per_100k'] / a['mixed_per_100k'] if a['mixed_groups'] else None
    tolerance = plan['yield_relative_tolerance']
    return dict(enough_mixed=enough, parity_pass=parity, budget_pass=utilization,
                speed_ratio=speed_ratio, yield_ratio=yield_ratio,
                pair_pass=bool(enough and parity and utilization and speed_ratio <= plan['speed_ratio_max']
                               and 1 - tolerance <= yield_ratio <= 1 + tolerance))


def smoke(engine, mem, packet, plan, cache, out):
    out.mkdir()
    repeat = plan['repeat_seeds'][0]
    rows = order(packet['warmup'], repeat)
    smoke_plan = dict(plan, budget=len(rows) * 4 * plan['cap'], width=4)
    responses = {method: experiment(engine, mem, rows, smoke_plan, method, cache, repeat, out)[1]
                 for method in METHODS[:2]}
    pair = concordance(responses['round'], responses['event'])
    exact = (pair['common_keys'] > 0 and pair['token_agreement'] == pair['reward_agreement'] == 1
             and responses['round'].keys() == responses['event'].keys())
    write_json(out / 'summary.json', dict(pair=pair, exact_pass=exact))
    if not exact:
        raise RuntimeError(f'GPU smoke did not preserve exact response/decision pairing: {pair}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'prior', 'workload', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--mode', choices=['smoke', 'primary', 'fallback', 'cache'], required=True)
    parser.add_argument('--primary-summary', type=Path)
    parser.add_argument('--seconds', required=True, type=int, help='Per-invocation active-node time allocation')
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('--seconds must be positive')
    plan, packet = load_inputs(args.workload, args.prior)
    if args.mode in ('fallback', 'cache'):
        if args.primary_summary is None:
            parser.error('Secondary runs need --primary-summary from the original experiment')
        previous = load_json(args.primary_summary)
        if previous['workload'] != packet['workload_sha256'] or previous['mode'] != 'primary':
            parser.error('Wrong original Phase 2B summary')
        if args.mode == 'fallback':
            if previous['status'] != 'insufficient_mixed':
                parser.error('Fallback requires a prespecified sparse-reward stop in Phase 2B')
            plan.update(load_json(HERE / 'fallback-plan.json'))
        elif previous['status'] != 'complete':
            parser.error('Cache comparison requires a complete original Phase 2B experiment')
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError('Phase 2A runtime requires Python 3.11')
    actual = {package: version(package) for package in runtime_pins('vllm')}
    if actual != runtime_pins('vllm'):
        raise RuntimeError(f'Runtime does not match the Phase 2A vLLM pins: {actual}')
    args.out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    write_json(args.out / 'configuration.json', dict(mode=args.mode, versions=actual, plan=plan,
                                                      workload=packet['workload_sha256']))
    mem = BoardMemory()
    cache = args.mode == 'cache'
    engine = Engine(args.model, plan, cache, packet['eos'])
    warmup = packet['warmup']
    repeat_seeds = plan['repeat_seeds']
    engine.configure(warmup, -1, plan['cap'], cache)
    run(Schedule('fixed', len(warmup), len(warmup) * plan['cap'] * 4, plan['cap']), engine)
    write_json(args.out / 'startup.json', {'setup_and_warmup_seconds': monotonic() - started})
    smoke(engine, mem, packet, plan, cache, args.out / 'smoke')
    if args.mode == 'smoke':
        return
    records, pairs = [], []
    status = 'complete'
    estimate = None
    for index, repeat in enumerate(repeat_seeds):
        elapsed = monotonic() - started
        # The unseen pair is allowed only when both tasks fit, with a 50% margin.
        if elapsed >= args.seconds or estimate is not None and args.seconds - elapsed < 1.5 * estimate:
            status = 'insufficient_time'
            break
        rows = order(packet['questions'], repeat)
        responses, paired_records = {}, []
        methods = METHODS[:2] if index % 2 == 0 else tuple(reversed(METHODS[:2]))
        for method in methods:
            info, responses[method] = experiment(engine, mem, rows, plan, method, cache, repeat, args.out)
            paired_records.append(info)
            records.append(info)
        pair = dict(seed=repeat, **concordance(responses['round'], responses['event']))
        pair.update(assess(plan, paired_records, pair))
        pairs.append(pair)
        estimate = sum(r['process_seconds'] for r in paired_records)
        if not pair['parity_pass']:
            status = 'insufficient_parity'
            break
        if not pair['budget_pass']:
            status = 'insufficient_budget_use'
            break
        if not pair['enough_mixed']:
            status = 'insufficient_mixed'
            break
    if status == 'complete' and args.mode == 'primary':
        for repeat in repeat_seeds:
            if args.seconds - (monotonic() - started) < 1.5 * estimate:
                status = 'controls_time_limit'
                break
            rows = order(packet['questions'], repeat)
            fixed = {}
            for method in METHODS[2:]:
                info, fixed[method] = experiment(engine, mem, rows, plan, method, cache, repeat, args.out)
                records.append(info)
            if fixed['fixed'] != fixed['dapo']:
                status = 'controls_nonidentical'
                break
    summary = dict(records=records, pairs=pairs, status=status, mode=args.mode, workload=packet['workload_sha256'],
                   qualifies=bool(args.mode in ('primary', 'fallback') and len(pairs) == 3
                                  and status == 'complete' and all(p['pair_pass'] for p in pairs)))
    if args.mode == 'cache':
        reference = {p['seed']: p for p in previous['pairs']}
        summary['cache_interaction'] = [
            dict(seed=p['seed'], cache_on_speed_ratio=p['speed_ratio'],
                 cache_off_speed_ratio=reference[p['seed']]['speed_ratio'],
                 ratio_of_speed_ratios=p['speed_ratio'] / reference[p['seed']]['speed_ratio'])
            for p in pairs
        ]
    write_json(args.out / 'summary.json', summary)
    if args.capture and records:
        labels = ([dict(row, method='fallback-' + row['method']) for row in records]
                  if args.mode == 'fallback' else records)
        asyncio.run(capture(labels))


if __name__ == '__main__':
    main()
