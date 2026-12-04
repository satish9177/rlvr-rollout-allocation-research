"""Versioned identities, admission, provenance and numerical gates."""

from dataclasses import asdict, dataclass
from math import exp, isfinite
from statistics import mean

VERSION = 'phase4b-local-trainer-rollout-v1'
MAX_ERROR, MEAN_ERROR, CAPTURE_ERROR = 0.05, 0.02, 0.00001
CAP = 8
PROMPTS = (
    ('short', 'What is 2 + 2? Reply with exactly one line: Answer: <number>\n', '#### 4'),
    ('long', 'Calculate the total from the story. Mia first counts six red pencils. '
     'She gives two of those pencils away. She then finds three blue pencils in her desk and adds them. '
     'The red and blue pencils both count toward the total. No other pencil is added or removed from her collection. '
     'What is the total number of pencils she has now? Reply with exactly one line: Answer: <number>\n', '#### 7'),
)
SAMPLERS = dict(raw=dict(temperature=1., top_p=1., top_k=-1),
                filtered=dict(temperature=.7, top_p=.8, top_k=20))


@dataclass(frozen=True)
class Policy:
    version: int
    base: str
    adapter: str

    @property
    def adapter_id(self):
        return self.version + 1

    def receipt(self):
        return asdict(self)


class Admission:
    """Single policy, no outstanding work across the exchange barrier."""

    def __init__(self):
        self.policy = None
        self.pending = set()
        self.seen = set()

    def activate(self, policy):
        if (self.pending or policy.version < 0 or
                (self.policy is not None and (policy.base != self.policy.base
                                              or policy.version != self.policy.version + 1))):
            raise ValueError('Policy exchange requires a drained consecutive version of the same base')
        self.policy = policy

    def submit(self, request_id, policy):
        if policy != self.policy or self.policy is None:
            raise ValueError('Stale or unverified policy')
        if request_id in self.seen:
            raise ValueError('Duplicate request identity')
        self.seen.add(request_id)
        self.pending.add(request_id)

    def finish(self, request_id):
        if request_id not in self.pending:
            raise ValueError('Unadmitted or already finished request')
        self.pending.remove(request_id)


def score_delta(reference, candidate):
    if not reference or len(reference) != len(candidate):
        raise ValueError('Missing or incomplete response scores')
    if any(not isfinite(x) or x > CAPTURE_ERROR for x in (*reference, *candidate)):
        raise ValueError('Invalid selected log probability')
    signed = [b - a for a, b in zip(reference, candidate, strict=True)]
    errors = [abs(x) for x in signed]
    maximum, average = max(errors), mean(errors)
    return dict(max_error=maximum, mean_error=average, signed=signed,
                token_ratios=[exp(x) for x in signed], trajectory_ratio=exp(sum(signed)),
                passed=maximum <= MAX_ERROR and average <= MEAN_ERROR)


def validate_records(rows, policy, expected, eos_ids, *, cap=CAP):
    """Validate the exact controller request plan before trusting scores or rewards."""
    if len(rows) != len(expected) or len({r['request_id'] for r in rows}) != len(expected):
        raise ValueError('Incomplete or duplicate rollout records')
    for row in rows:
        request = expected.get(row['request_id'])
        if request is None or row['policy'] != policy.receipt():
            raise ValueError('Unexpected rollout identity or stale policy')
        if any(row.get(key) != value for key, value in request.items()):
            raise ValueError('Rollout does not match the controller request')
        ids = row['generated_ids']
        if (not 0 < len(ids) <= cap or any(type(x) is not int or x < 0 for x in ids)
                or any(x in eos_ids for x in ids[:-1])):
            raise ValueError('Invalid generated tokens or EOS position')
        finish = row['finish_reason']
        # V1 checks the length cap first, including when EOS lands on that step.
        if not ((finish == 'length' and len(ids) == cap)
                or (finish == 'stop' and ids[-1] in eos_ids)):
            raise ValueError('Rollout does not satisfy the frozen stopping rule')
        for key in ('behavior_logp', 'engine_logp', 'raw_logp'):
            if (len(row[key]) != len(ids) or any(not isfinite(x) or x > CAPTURE_ERROR for x in row[key])):
                raise ValueError('Missing or invalid rollout scores')


def stable_prefix(left, right):
    count = 0
    for a, b in zip(left['generated_ids'], right['generated_ids']):
        if a != b:
            break
        count += 1
    return count
