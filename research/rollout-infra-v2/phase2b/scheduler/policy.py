"""Shared policy, request identities, and conservative token budget accounting."""
from dataclasses import dataclass, field
from time import perf_counter


@dataclass(frozen=True, order=True)
class Request:
    group: int
    sample: int


@dataclass(frozen=True)
class Result:
    ids: tuple[int, ...]
    reward: int
    truncated: bool = False
    parsed: bool = True
    cached: int | None = None


@dataclass
class Group:
    issued: int = 0
    results: dict[int, Result] = field(default_factory=dict)

    @property
    def mixed(self):
        return len({x.reward for x in self.results.values()}) == 2

    def target(self, sequential):
        if not sequential or self.mixed:
            return 4
        return 2 if len(self.results) < 2 else 3

    def terminal(self, sequential):
        return len(self.results) == self.target(sequential) and len(self.results) >= 3


class Schedule:
    """At most one cohort active in wave mode; sliding group window in event mode."""

    def __init__(self, method, population, budget, cap, width=32):
        if method not in ('fixed', 'dapo', 'round', 'event') or width < 4 or width % 4:
            raise ValueError('Unsupported method or width')
        self.method = method
        self.sequential = method in ('round', 'event')
        self.event = method == 'event'
        self.width = width
        self.window = width // (2 if self.sequential else 4)
        self.population, self.budget, self.cap = population, budget, cap
        self.groups = []
        self.active = {}
        self.pending = set()
        self.generated = 0

    def admit(self):
        if not self.event and self.pending:
            return []
        requests = []
        slots = min(self.width - len(self.pending), (self.budget - self.generated) // self.cap - len(self.pending))
        if not self.active or self.event:
            while len(self.active) < self.window and len(self.groups) < self.population and slots > 0:
                group = Group()
                self.active[len(self.groups)] = group
                self.groups.append(group)
        for i, group in self.active.items():
            target = group.target(self.sequential)
            while group.issued < target and slots > 0:
                request = Request(i, group.issued)
                group.issued += 1
                self.pending.add(request)
                requests.append(request)
                slots -= 1
        return requests

    def finish(self, request, result):
        if not 0 < len(result.ids) <= self.cap or result.reward not in (0, 1):
            raise ValueError('Invalid result')
        self.pending.remove(request)
        self.generated += len(result.ids)
        if self.generated + self.cap * len(self.pending) > self.budget:
            raise RuntimeError('Budget reservation broken')
        group = self.active[request.group]
        group.results[request.sample] = result
        if group.terminal(self.sequential):
            del self.active[request.group]

    def metrics(self):
        if self.pending:
            raise ValueError('Drain pending requests before accounting')
        complete = [group for group in self.groups if len(group.results) == 4]
        results = [result for group in self.groups for result in group.results.values()]
        mixed = [i for i, group in enumerate(self.groups) if len(group.results) == 4 and group.mixed]
        if self.generated != sum(len(r.ids) for r in results):
            raise RuntimeError('Request ledger does not add to charged tokens')
        return dict(generated_tokens=self.generated, requests=len(results),
                    mixed_groups=len(mixed), mixed_indices=mixed,
                    abandoned=sum(len(g.results) for g in self.groups if 0 < len(g.results) < 4),
                    funded_groups=len(complete) if self.method == 'fixed' else len(mixed),
                    unused_tokens=self.budget - self.generated,
                    truncated=sum(r.truncated for r in results), parsed=sum(r.parsed for r in results),
                    correct=sum(r.reward for r in results),
                    cached_tokens=sum(r.cached for r in results) if results and all(r.cached is not None for r in results) else None,
                    cache_hit_requests=sum(r.cached > 0 for r in results) if results and all(r.cached is not None for r in results) else None)


def run(schedule, backend, on_progress=lambda n: None):
    start = perf_counter()
    policy_time = occupancy = unsaturated = idle = step_time = 0.0
    steps = admitted = 0
    while True:
        tick = perf_counter()
        requests = schedule.admit()
        for request in requests:
            backend.submit(request)
        policy_time += perf_counter() - tick
        if not schedule.pending:
            break
        n = len(schedule.pending)
        tick = perf_counter()
        results = backend.step()
        elapsed = perf_counter() - tick
        step_time += elapsed
        occupancy += elapsed * n
        unsaturated += elapsed * (schedule.width - n) / schedule.width
        idle += elapsed * (schedule.width - n) / schedule.width if schedule.method != 'event' else 0.0
        steps += 1
        tick = perf_counter()
        for request, result in results:
            schedule.finish(request, result)
        policy_time += perf_counter() - tick
        admitted += len(requests)
        on_progress(admitted)
    wall = perf_counter() - start
    return dict(**schedule.metrics(), process_seconds=wall, policy_seconds=policy_time,
                mean_inflight=occupancy / step_time if steps else None,
                underfilled_slot_fraction=unsaturated / step_time if steps else None,
                wave_idle_slot_fraction=idle / step_time if steps and not schedule.event else None,
                engine_steps=steps)
