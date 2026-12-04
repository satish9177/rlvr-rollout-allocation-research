"""Versioned, batched frozen-policy calibration. GPU generation and CPU scoring are separate."""

import os
from time import monotonic

_STARTED = monotonic()
if __name__ == '__main__' and os.getenv('PHASE3_STARTUP_JOURNAL'):
    print('Phase 3 cap entered Python', flush=True)
from startup_timing import StartupLog, vllm_init_spans

STARTUP_LOG = StartupLog('cap', started=_STARTED)
STARTUP_LOG.event('runner.imports', 'begin')

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from pathlib import Path
import sys

from infra_v1 import (HERE, RUNTIME, V2, cost, digest, gpu_environment, positive, read_json,
                      require_time, source_sha, verify_snapshot, write_json)

STARTUP_LOG.event('runner.imports', 'end')

VERSION = 'phase3-cap-vllm-v1'
MANIFEST = HERE / 'cap-calibration' / 'manifest-budget-v2.json'
MANIFEST_SHA = 'c18589bb8ac24ac5fbfded6988de80c2f4674b89ba1179776417ce086b19be05'
PACKET_SHA = '41c5d8a0afd8566d65f62949e8fdff7a23c31782c20890264ecd02a6737efa86'
VERIFIER = V2.parent / 'experiments' / 'verifier.py'
CAPS = (256, 512, 1024, 2048)
SMOKE_CAP = 8
BATCH = 8
POLICY = dict(dtype='bfloat16', temperature=0.7, top_p=0.8, top_k=20, min_p=0.0,
              enable_thinking=False, model_revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e')
ENGINE = dict(tensor_parallel_size=1, gpu_memory_utilization=0.50, max_num_seqs=BATCH,
              max_num_batched_tokens=8192, enable_prefix_caching=False, enable_chunked_prefill=True,
              generation_config='vllm', trust_remote_code=False, load_format='safetensors')
STARTUP = 200
TOKENS_PER_SECOND = 200
WAVE_OVERHEAD = 5
FINALIZE = 15


def frozen_manifest(path=MANIFEST):
    raw = path.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError('Frozen six-prompt manifest hash differs')
    manifest = read_json(path)
    for key in ('dtype', 'temperature', 'top_p', 'top_k', 'enable_thinking', 'model_revision'):
        if manifest['policy'][key] != POLICY[key]:
            raise ValueError(f'Frozen manifest policy differs: {key}')
    return manifest


def request_seed(prompt_id, sample):
    data = f'{VERSION}:{prompt_id}:{sample}'.encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4], 'big')


def requests(manifest):
    rows = [{'prompt_id': prompt['id'], 'sample_index': sample, 'seed': request_seed(prompt['id'], sample)}
            for prompt in manifest['calibration'] for sample in range(4)]
    smoke = dict(prompt_id=manifest['smoke']['id'], sample_index='smoke',
                 seed=request_seed(manifest['smoke']['id'], 'smoke'))
    if len({row['seed'] for row in [smoke, *rows]}) != 25 or len(rows) != 24:
        raise ValueError('Expected 24 fresh calibration seeds plus a distinct smoke seed')
    return smoke, [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)]


def budget(waves, rate, tokens_per_second=TOKENS_PER_SECOND):
    maximum = sum(len(wave) * CAPS[-1] for wave in waves)
    steady = maximum / tokens_per_second + WAVE_OVERHEAD * len(waves)
    active = STARTUP + SMOKE_CAP / tokens_per_second + steady + FINALIZE
    return dict(waves=len(waves), maximum_calibration_tokens=maximum, maximum_smoke_tokens=SMOKE_CAP,
                assumed_tokens_per_second=tokens_per_second, startup_and_preflight_allowance_seconds=STARTUP,
                steady_state_and_writes_seconds=steady, active_estimate_seconds=active,
                estimated_active_usd=cost(active, rate))


def tokenizer_and_packet(model, manifest):
    if any(version(package) != RUNTIME[package] for package in ('transformers', 'tokenizers')):
        raise RuntimeError('Use the pinned Transformers and tokenizers versions for prompt encoding and scoring')
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    prompts = {}
    for row in [manifest['smoke'], *manifest['calibration']]:
        if hashlib.sha256(row['question'].encode()).hexdigest() != row['id']:
            raise ValueError('Prompt ID does not match its question')
        rendered = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': manifest['policy']['prompt_prefix'] + row['question']}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        # Match the historical tokenizer call, including its default special-token handling.
        prompts[row['id']] = tokenizer(rendered)['input_ids']
    if len(prompts) != 7 or any(not tokens for tokens in prompts.values()):
        raise ValueError('Empty or duplicate calibration prompt')
    raw_eos = read_json(model / 'generation_config.json')['eos_token_id']
    eos = sorted(set(raw_eos if isinstance(raw_eos, list) else [raw_eos]))
    if not eos or type(tokenizer.eos_token_id) is not int or tokenizer.eos_token_id not in eos:
        raise ValueError('Tokenizer and frozen generation EOS disagree')
    context = max(map(len, prompts.values())) + CAPS[-1]
    config = read_json(model / 'config.json')
    if context > config['max_position_embeddings'] or max(map(len, prompts.values())) * BATCH > ENGINE['max_num_batched_tokens']:
        raise ValueError('Frozen prompts exceed the model or scheduler context allowance')
    smoke, waves = requests(manifest)
    packet = dict(protocol=VERSION, manifest_sha256=MANIFEST_SHA, model_files=manifest['model_file_sha256'],
                  policy=POLICY, engine=ENGINE, caps=list(CAPS), smoke_cap=SMOKE_CAP,
                  model_context=context, eos=eos, vocab_size=config['vocab_size'],
                  prompt_token_ids=prompts, smoke=smoke, waves=waves)
    if digest(packet) != PACKET_SHA:
        raise ValueError('Rendered calibration packet differs from the frozen tokenization')
    return tokenizer, packet


def terminal_kind(ids, reason, stop_reason, eos, limit, vocab_size):
    if not 0 < len(ids) <= limit or any(type(t) is not int or not 0 <= t < vocab_size for t in ids):
        raise ValueError('Invalid generated token sequence')
    if any(t in eos for t in ids[:-1]):
        raise ValueError('EOS appeared before the final token')
    if reason == 'stop' and ids[-1] in eos and (stop_reason is None or stop_reason == ids[-1]):
        return 'eos'
    if reason == 'length' and len(ids) == limit and stop_reason is None:
        # In vLLM 0.11.0 the length check precedes EOS on the final allowed token.
        return 'eos' if ids[-1] in eos else 'cap'
    raise ValueError(f'Unexpected finish: {reason=}, {stop_reason=}, {limit=}, tokens={len(ids)}')


def load_staged_packet(path):
    packet = read_json(path)
    if digest(packet) != PACKET_SHA:
        raise ValueError('CPU-staged token packet differs from the frozen canonical digest')
    return packet


def validate_rows(rows, expected, packet, limit):
    if len(rows) != len(expected):
        raise ValueError('Incomplete or oversized wave')
    for row, request in zip(rows, expected, strict=True):
        if any(row[key] != value for key, value in request.items()):
            raise ValueError('Saved request identity, order or seed differs')
        tokens = packet['prompt_token_ids'][request['prompt_id']]
        if row['prompt_sha256'] != digest(tokens):
            raise ValueError('Saved prompt does not match frozen prompt token IDs')
        if row['termination'] != terminal_kind(row['token_ids'], row['finish_reason'], row['stop_reason'],
                                                packet['eos'], limit, packet['vocab_size']):
            raise ValueError('Invalid saved EOS or cap classification')


def generate(llm, sampling_params, expected, packet, limit):
    prompts = [packet['prompt_token_ids'][row['prompt_id']] for row in expected]
    params = [sampling_params(n=1, seed=row['seed'], max_tokens=limit, min_tokens=0,
                              stop_token_ids=packet['eos'], ignore_eos=False, detokenize=False,
                              **{k: POLICY[k] for k in ('temperature', 'top_p', 'top_k', 'min_p')})
              for row in expected]
    outputs = llm.generate([{'prompt_token_ids': p} for p in prompts], params, use_tqdm=False)
    rows = []
    for request, prompt, output in zip(expected, prompts, outputs, strict=True):
        if not output.finished or output.prompt_token_ids != prompt or len(output.outputs) != 1:
            raise RuntimeError('vLLM output identity or cardinality differs from request')
        item = output.outputs[0]
        ids = list(item.token_ids)
        kind = terminal_kind(ids, item.finish_reason, item.stop_reason, packet['eos'], limit, packet['vocab_size'])
        rows.append(dict(**request, prompt_sha256=digest(prompt), token_ids=ids, termination=kind,
                         finish_reason=item.finish_reason, stop_reason=item.stop_reason))
    return rows


def admit_identity(path, identity):
    if path.exists():
        if read_json(path) != identity:
            raise ValueError('Run identity mismatch. Keep the existing bank and use a fresh output directory.')
    else:
        write_json(path, identity)


def save_wave(output, index, wave):
    path = output / f'wave-{index:02d}.json'
    if path.exists():
        raise FileExistsError(path)
    write_json(path, dict(payload=wave, sha256=digest(wave)))


def load_bank(output, identity, packet):
    saved = []
    for path in sorted(output.glob('wave-*.json')):
        index = len(saved)
        if path.name != f'wave-{index:02d}.json' or index >= len(packet['waves']):
            raise ValueError('Wave files are out of order or outside the plan')
        record = read_json(path)
        wave = record['payload']
        if digest(wave) != record['sha256'] or wave['identity_sha256'] != digest(identity) or wave['index'] != index:
            raise ValueError('Wave checksum or identity mismatch')
        validate_rows(wave['rows'], packet['waves'][index], packet, CAPS[-1])
        saved.append(wave)
    return saved


@contextmanager
def writer_lock(output):
    import fcntl

    with (output / '.writer.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def require_output_namespace(output):
    identity = output / 'identity.json'
    if identity.exists():
        if read_json(identity).get('protocol') == VERSION:
            return
        raise ValueError('Output identity belongs to another protocol')
    allowed = ('.phase3-tmp-', 'attempt-')
    if any(path.name != '.writer.lock' and not path.name.startswith(allowed) for path in output.iterdir()):
        raise ValueError('Select a fresh cap output directory or the original vLLM run directory')


def run(args, manifest, start):
    from infra_v1 import ENGINE_ENV

    with STARTUP_LOG.span('output.validate_namespace'):
        os.environ.update(ENGINE_ENV)
        args.out.mkdir(parents=True, exist_ok=True)
        require_output_namespace(args.out)
    STARTUP_LOG.event('output.acquire_lock', 'begin')
    with writer_lock(args.out):
        STARTUP_LOG.event('output.acquire_lock', 'end')
        attempt = args.out / f"attempt-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
        state = dict(status='started', deadline_seconds=args.seconds, rate_usd_per_hour=args.rate)
        with STARTUP_LOG.span('output.publish_attempt'):
            write_json(attempt, state)
        try:
            with STARTUP_LOG.span('input.verify_cpu_staged_packet'):
                packet = load_staged_packet(args.packet)
            verify_snapshot(args.model, manifest['model_file_sha256'], log=STARTUP_LOG)
            board, environment, packages = gpu_environment(log=STARTUP_LOG)
            with STARTUP_LOG.span('environment.hash_sources'):
                paths = [Path(__file__), HERE / 'infra_v1.py', HERE / 'startup_timing.py', VERIFIER]
                source = {path.name: source_sha(path) for path in paths}
                identity = dict(protocol=VERSION, packet_sha256=PACKET_SHA, source=source, environment=environment)
            state['observed_identity'] = identity
            identity_path = args.out / 'identity.json'
            with STARTUP_LOG.span('environment.publish_identity'):
                admit_identity(identity_path, identity)
            with STARTUP_LOG.span('environment.publish_inventory'):
                write_json(args.out / 'environment-packages.json', packages)
            with STARTUP_LOG.span('output.validate_saved_waves'):
                saved = load_bank(args.out, identity, packet)
            waves = packet['waves'][len(saved):]
            state.update(preflight_seconds=monotonic() - start, committed_waves=len(saved),
                         forecast=budget(waves, args.rate))
            if not waves:
                state['status'] = 'bank_complete'
                return state['status']
            needed = state['forecast']['active_estimate_seconds'] - min(STARTUP, state['preflight_seconds'])
            deadline = start + args.seconds
            if not require_time(deadline, needed):
                state['status'] = 'insufficient_time_before_engine'
                return state['status']
            write_json(attempt, state)

            tick = monotonic()
            with STARTUP_LOG.span('vllm.import'):
                from vllm import LLM, SamplingParams

            state['backend_import_seconds'] = monotonic() - tick
            tick = monotonic()
            with vllm_init_spans(STARTUP_LOG), STARTUP_LOG.span('vllm.construct_engine'):
                llm = LLM(model=str(args.model), dtype=POLICY['dtype'], max_model_len=packet['model_context'], **ENGINE)
            config = llm.llm_engine.vllm_config
            state.update(engine_startup_seconds=monotonic() - tick,
                         actual_context=config.model_config.max_model_len, gpu_blocks=config.cache_config.num_gpu_blocks,
                         gpu_block_size=config.cache_config.block_size)
            if (state['actual_context'] != packet['model_context']
                    or config.cache_config.enable_prefix_caching is not False
                    or config.scheduler_config.max_num_seqs != BATCH
                    or str(config.model_config.dtype) != 'torch.bfloat16'
                    or not state['gpu_blocks'] or not state['gpu_block_size']):
                raise RuntimeError('vLLM runtime does not match the frozen context, precision, batch or cache settings')
            write_json(attempt, state)
            if not require_time(deadline, FINALIZE + 5):
                state['status'] = 'insufficient_time_after_engine'
                return state['status']
            tick = monotonic()
            with STARTUP_LOG.span('vllm.first_generation'):
                smoke = generate(llm, SamplingParams, [packet['smoke']], packet, SMOKE_CAP)
            state.update(smoke_seconds=monotonic() - tick, smoke=smoke, board_after_smoke_bytes=board.used())
            write_json(attempt, state)
            for index, wave in enumerate(waves, len(saved)):
                needed = len(wave) * CAPS[-1] / TOKENS_PER_SECOND + WAVE_OVERHEAD + FINALIZE
                if not require_time(deadline, needed):
                    state['status'] = 'insufficient_time_before_wave'
                    return state['status']
                state['inflight_wave'] = index
                write_json(attempt, state)
                tick = monotonic()
                rows = generate(llm, SamplingParams, wave, packet, CAPS[-1])
                seconds = monotonic() - tick
                validate_rows(rows, wave, packet, CAPS[-1])
                save_wave(args.out, index, dict(index=index, identity_sha256=digest(identity), rows=rows,
                                               attempt=attempt.name, generation_seconds=seconds,
                                               sampled_end_board_bytes=board.used()))
                state.update(committed_waves=index + 1, inflight_wave=None)
                write_json(attempt, state)
            state['status'] = 'bank_complete'
        except BaseException as exc:
            state.update(status='failed', error=repr(exc))
            raise
        finally:
            elapsed = monotonic() - start
            state.update(process_seconds=elapsed, estimated_active_usd=cost(elapsed, args.rate))
            write_json(attempt, state)
            print(state['status'], flush=True)
    return state['status']


def score(rows, packet, manifest, decode, response_number, verify):
    prompts = {p['id']: p for p in manifest['calibration']}
    results = []
    counts = {}
    for row in rows:
        prompt = prompts[row['prompt_id']]
        for cap in CAPS:
            prefix = row['token_ids'][:cap]
            text = decode(prefix)
            correct = bool(verify(text, prompt['answer']))
            key = row['prompt_id'], cap
            counts[key] = counts.get(key, 0) + int(correct)
            results.append(dict(prompt_id=row['prompt_id'], level=prompt['level'], sample_index=row['sample_index'],
                                seed=row['seed'], cap=cap, generated_tokens=len(prefix), prefix_sha256=digest(prefix),
                                eos_at_or_before_cap=row['termination'] == 'eos' and len(row['token_ids']) <= cap,
                                truncated=len(row['token_ids']) > cap or row['termination'] == 'cap',
                                parsed=response_number(text) is not None, correct=correct))
    for row in results:
        count = counts[row['prompt_id'], row['cap']]
        row.update(group_correct_count=count, group_mixed=0 < count < 4)
    expected = sum(map(len, packet['waves'])) * len(CAPS)
    if len(results) != expected:
        raise ValueError('Complete cap-by-response matrix required')
    return results


def analyze(args, manifest):
    verify_snapshot(args.model, manifest['model_file_sha256'], tokenizer_only=True)
    tokenizer, packet = tokenizer_and_packet(args.model, manifest)
    identity = read_json(args.out / 'identity.json')
    if (identity['protocol'] != VERSION or identity['packet_sha256'] != digest(packet)
            or identity['source'][VERIFIER.name] != source_sha(VERIFIER)):
        raise ValueError('CPU scoring requires the original packet and verifier source')
    saved = load_bank(args.out, identity, packet)
    if len(saved) != len(packet['waves']):
        raise ValueError(f'Incomplete bank ({len(saved)}/{len(packet["waves"])} waves). No cap comparison produced.')
    sys.path.insert(0, str(VERIFIER.parent))
    from verifier import response_number, verify

    rows = [row for wave in saved for row in wave['rows']]
    results = score(rows, packet, manifest, lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
                    response_number, verify)
    by_cap = {}
    for cap in CAPS:
        capped = [row for row in results if row['cap'] == cap]
        groups = {row['prompt_id']: row['group_correct_count'] for row in capped}
        counts = {field: sum(r[field] for r in capped)
                  for field in ('truncated', 'parsed', 'correct', 'eos_at_or_before_cap')}
        by_cap[str(cap)] = dict(**counts, tokens=sum(r['generated_tokens'] for r in capped),
                                groups_with_correct=sum(n > 0 for n in groups.values()),
                                mixed_groups=sum(0 < n < 4 for n in groups.values()))
    write_json(args.out / 'cap-rows.json', results)
    write_json(args.out / 'comparison.json',
               dict(status='complete', protocol=VERSION, identity_sha256=digest(identity), responses=len(rows),
                    cap_rows=len(results), cap_rows_sha256=digest(results), by_cap=by_cap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'stage', 'run', 'analyze'))
    parser.add_argument('--model', type=Path)
    parser.add_argument('--packet', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--seconds', type=positive)
    parser.add_argument('--rate', type=positive, default=2.87)
    args = parser.parse_args()
    if args.action == 'run' and args.out:
        STARTUP_LOG.use_output(args.out)
        STARTUP_LOG.event('runner.arguments', 'end')
    with STARTUP_LOG.span('input.verify_frozen_manifest'):
        manifest = frozen_manifest()
    if args.action == 'plan':
        import json
        _, waves = requests(manifest)
        print(json.dumps({str(rate): budget(waves, args.rate, rate) for rate in (200, 400, 800)}, indent=2))
        return 0
    if args.model is None or (args.action in ('stage', 'run') and args.packet is None):
        parser.error('--model and, for stage/run, --packet are required')
    if args.action == 'stage':
        verify_snapshot(args.model, manifest['model_file_sha256'], tokenizer_only=True)
        _, packet = tokenizer_and_packet(args.model, manifest)
        args.packet.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.packet, packet)
        print(f"Longest prompt {max(map(len, packet['prompt_token_ids'].values()))}, context {packet['model_context']}, "
              f"packet {digest(packet)}")
        return 0
    if args.out is None or (args.action == 'run' and args.seconds is None):
        parser.error('--out and, for run, --seconds are required')
    if args.action == 'analyze':
        analyze(args, manifest)
        return 0
    return 0 if run(args, manifest, _STARTED) == 'bank_complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
