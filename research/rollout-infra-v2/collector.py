"""Budgeted, round-synchronous collectors for the three Version 2 arms."""

from dataclasses import dataclass
import random
from time import perf_counter

from rollout_policy import Response


GROUP_SIZE = 4
ARMS = {'fixed_grpo': 8, 'dapo_ds_grpo': 8, 'sara_n23_grpo': 16}


@dataclass(frozen=True)
class Prompt:
    id: str
    level: str
    answer: str
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class Group:
    prompt: Prompt
    responses: tuple[Response, ...]
    rewards: tuple[int, ...]

    @property
    def mixed(self):
        return 0 < sum(self.rewards) < GROUP_SIZE


class PromptStream:
    def __init__(self, prompts, seed):
        self.prompts = list(prompts)
        if not self.prompts:
            raise ValueError('Training prompt stream is empty')
        self.rng = random.Random(seed)
        self.pending = []

    def take(self, count):
        batch = []
        for _ in range(count):
            if not self.pending:
                self.pending = self.prompts.copy()
                self.rng.shuffle(self.pending)
            batch.append(self.pending.pop())
        return batch


@dataclass
class CollectionStats:
    generated_tokens: int = 0
    generated_rollouts: int = 0
    generation_calls: int = 0
    generation_seconds: float = 0.0
    abandoned_prompts: int = 0
    discarded_groups: int = 0


def collect(arm, stream, generate, reward, *, budget, max_new_tokens, batch_size,
            policy_version, target=4, wave_size=None):
    """Return every admitted complete group from one frozen behavior-policy snapshot.

    Reserve four full-length responses per fresh prompt, charge actual tokens, and
    release unused reservation at the end of each wave. A known-mixed prefix
    always completes under this reservation, even when it exceeds the target.
    """
    default_width = ARMS[arm]
    width = default_width if wave_size is None else wave_size
    if budget < 0 or min(width, target, max_new_tokens, batch_size) < 1:
        raise ValueError('Invalid collection budget, target, wave size, batch size, or response cap')

    stats = CollectionStats()
    groups = []
    reservation = GROUP_SIZE * max_new_tokens

    def run_round(tasks, prompts, responses, rewards):
        for start in range(0, len(tasks), batch_size):
            indices = tasks[start:start + batch_size]
            tick = perf_counter()
            results = generate([prompts[i].token_ids for i in indices], stats.generation_calls)
            stats.generation_seconds += perf_counter() - tick
            stats.generation_calls += 1
            if len(results) != len(indices):
                raise RuntimeError('Generation returned the wrong number of rollouts')
            for i, response in zip(indices, results, strict=True):
                size = len(response.token_ids)
                if not 1 <= size <= max_new_tokens:
                    raise RuntimeError('Generated response violates the reserved token cap')
                if response.policy_version != policy_version or len(response.old_logprobs) != size:
                    raise RuntimeError('Generated response is missing its current behavior-policy scores')
                outcome = reward(response.text, prompts[i].answer)
                if outcome not in (0, 1):
                    raise ValueError('GRPO collectors require binary verifier rewards')
                stats.generated_tokens += size
                stats.generated_rollouts += 1
                responses[i].append(response)
                rewards[i].append(outcome)

    while len(groups) < target:
        count = min(width, (budget - stats.generated_tokens) // reservation)
        if count == 0:
            break
        prompts = stream.take(count)
        responses = [[] for _ in prompts]
        rewards = [[] for _ in prompts]
        sequential = arm == 'sara_n23_grpo'
        first = 2 if sequential else GROUP_SIZE
        run_round([i for i in range(count) for _ in range(first)], prompts, responses, rewards)
        if sequential:
            # With the frozen Beta(1,1), G=4, tau=0.35 rule, homogeneous prefixes
            # continue from n=2 (p_eff=0.40) and stop at n=3 (p_eff=0.20).
            followups = [i for i, values in enumerate(rewards) for _ in range(2 if sum(values) == 1 else 1)]
            run_round(followups, prompts, responses, rewards)
            commits = [i for i, values in enumerate(rewards) if len(values) == 3 and 0 < sum(values) < 3]
            run_round(commits, prompts, responses, rewards)

        for prompt, items, values in zip(prompts, responses, rewards, strict=True):
            if len(items) < GROUP_SIZE:
                stats.abandoned_prompts += 1
                continue
            group = Group(prompt, tuple(items), tuple(values))
            if group.mixed or arm == 'fixed_grpo':
                groups.append(group)
            else:
                stats.discarded_groups += 1
        if arm == 'fixed_grpo':
            break

    return groups, stats
