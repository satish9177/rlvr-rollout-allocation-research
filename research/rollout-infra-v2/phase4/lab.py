"""Frozen workload geometry and host-observed streaming records."""

from dataclasses import asdict, dataclass
import hashlib
from time import perf_counter

VERSION = 'phase4a-local-inference-v1'
PROMPT_CORPUS = (
    'A careful experiment begins with a question, a measurement, and an explanation. '
    'Clouds drift above the quiet harbor while a small boat crosses the water. '
    'A notebook records the temperature, the hour, the wind, and the color of the sky. '
    'A baker weighs the flour, mixes the dough, waits, and starts again the next morning. '
    'Each example uses words about travel, music, numbers, weather, gardens, and books.'
)


@dataclass(frozen=True)
class Workload:
    name: str
    requests: int
    width: int
    prompt: int
    generated: int
    prefix: str = 'unique'
    prime: bool = False

    def check(self, context, max_width):
        if not 1 <= self.width <= min(self.requests, max_width) or self.requests > 16:
            raise ValueError(f'Invalid admission width or request count: {self}')
        if not 1 <= self.prompt or not 1 <= self.generated <= 256 or self.prompt + self.generated > context:
            raise ValueError(f'Workload exceeds the context or output cap: {self}')
        if self.prefix not in ('unique', 'shared') or (self.prefix == 'shared' and self.prompt <= 8):
            raise ValueError(f'Invalid prefix geometry: {self}')


MATCHED = (
    Workload('short', 1, 1, 32, 32),
    *(Workload(f'batch-{b}', b, b, 128, 64) for b in (1, 2, 4, 8, 16)),
    Workload('long-prompt', 4, 4, 512, 32),
    Workload('long-output', 4, 4, 128, 256),
    Workload('sequential', 8, 1, 128, 32),
    Workload('concurrent', 8, 8, 128, 32),
    Workload('unique-prime', 4, 4, 512, 32, prime=True),
    Workload('shared-prime', 4, 4, 512, 32, prefix='shared', prime=True),
)
SUITES = {
    'matched': MATCHED,
    'admission': MATCHED[-4:-2],
    'prefix': MATCHED[-2:],
    'shape': tuple(Workload(f'shape-{prompt}-{generated}', 4, 4, prompt, generated)
                   for prompt, generated in ((32, 32), (128, 32), (512, 32), (128, 64), (128, 256))),
    'capacity': (Workload('baseline', 1, 1, 128, 32),
                 Workload('capacity-4', 4, 4, 512, 128),
                 Workload('capacity-8', 8, 8, 512, 256)),
    'diagnostic': (),
}


def make_prompts(pool, workload, trial):
    """Stable, exact-length input IDs. Only the suffix differs in the shared case."""
    if len(pool) < 16:
        raise ValueError('The ordinary-token pool is too small')

    seed_name = 'concurrent' if workload.name == 'sequential' else workload.name
    if workload.name.startswith('shape-'):
        seed_name = 'shape'

    def materialize(label, count):
        raw = hashlib.shake_256(f'{VERSION}:{seed_name}:{trial}:{label}'.encode()).digest(count * 2)
        return [pool[int.from_bytes(raw[i:i + 2], 'big') % len(pool)] for i in range(0, len(raw), 2)]

    if workload.prefix == 'shared':
        stem = materialize('common', workload.prompt - 8)
        ids = [stem + materialize(i, 8) for i in range(workload.requests)]
        prime = stem + materialize('prime', 8)
    else:
        ids = [materialize(i, workload.prompt) for i in range(workload.requests)]
        prime = materialize('prime', workload.prompt)
    if len({tuple(p) for p in [*ids, prime]}) != workload.requests + 1:
        raise RuntimeError('Prompt collision')
    return ids, prime


def kv_bytes_per_token(config, element_bytes):
    return 2 * config['num_hidden_layers'] * config['num_key_value_heads'] * config['head_dim'] * element_bytes


class Stream:
    """Capture real client-visible output events on one monotonic clock."""

    def __init__(self, prompt, start):
        self.prompt = prompt
        self.start = start
        self.ids = []
        self.deliveries = []

    def push(self, ids, now):
        if ids:
            self.ids.extend(ids)
            self.deliveries.append([now - self.start, len(ids)])

    def finish(self, expected, end, cached=None):
        if len(self.ids) != expected or not self.deliveries:
            raise RuntimeError(f'Expected exactly {expected} observed tokens, got {len(self.ids)}')
        times = [row[0] for row in self.deliveries]
        if times != sorted(times) or not 0 <= times[0] <= times[-1] <= end - self.start:
            raise RuntimeError('Invalid delivery clock')
        return dict(prompt_ids=self.prompt, generated_ids=self.ids, deliveries=self.deliveries,
                    submitted_monotonic=self.start, ttft_s=times[0],
                    inter_token_s=[second - first for (first, n), (second, m)
                                   in zip(self.deliveries, self.deliveries[1:]) if n == m == 1],
                    e2e_s=end - self.start, cached_prompt_tokens=cached)


class HFStreamer:
    def __init__(self, prompts, start, clock=perf_counter):
        self.streams = [Stream(prompt, start) for prompt in prompts]
        self.initial = True
        self.clock = clock

    def put(self, tensor):
        now = self.clock()
        if self.initial:
            self.initial = False
            if tensor.tolist() != [stream.prompt for stream in self.streams]:
                raise RuntimeError('HF streamer prompt differs')
            return
        for stream, token in zip(self.streams, tensor.tolist(), strict=True):
            stream.push([token], now)

    def end(self):
        pass


def workload_metrics(workload, rows, wall, extra):
    if len(rows) != workload.requests or wall <= 0:
        raise ValueError('Incomplete workload')
    return dict(workload=asdict(workload), wall_s=wall,
                prompt_tokens=sum(len(row['prompt_ids']) for row in rows),
                generated_tokens=sum(len(row['generated_ids']) for row in rows),
                prompt_tokens_per_wall_s=sum(len(row['prompt_ids']) for row in rows) / wall,
                generated_tokens_per_wall_s=sum(len(row['generated_ids']) for row in rows) / wall,
                requests=rows, **extra)
