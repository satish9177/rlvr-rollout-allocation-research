"""Phase 7C training-schedule extension: new seeds over the unchanged C-V2 training bank.

`training_schedule` is the per-seed body of `phase5c/freeze_banks.schedules` (cell-balanced waves, order and
draw seeds derived from a namespace); the tests show it reproduces the three historical schedules exactly.
`extension_errors` rebuilds every extension schedule from the bank it ships in, so a workload whose extension
was edited, or built over a different training bank, is rejected rather than silently accepted.
"""

import hashlib
import json

GROUP = 4


def derived(namespace, *parts):
    data = json.dumps([namespace, *parts], separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'big') % (2**63 - 1)


def training_schedule(namespace, seed, training, families):
    cells = {f'{f}-{level}': sorted([row['id'] for row in training if (row['family'], row['level']) == (f, level)],
                                    key=lambda key: derived(namespace, 'order', seed, key))
             for f in families for level in (1, 2)}
    order = [ident for wave in zip(*cells.values(), strict=True) for ident in wave]
    return [dict(id=ident, seeds=[derived(namespace, 'train', seed, ident, d) for d in range(GROUP)])
            for ident in order]


def extension_errors(bank, historical):
    """Problems with bank['training_extension'] (empty when it is absent or valid)."""
    extension = bank.get('training_extension')
    if extension is None:
        return []
    errors = []
    seeds = extension.get('seeds', [])
    if sorted(map(str, seeds)) != sorted(extension.get('schedules', {})):
        errors.append('extension seeds and schedules differ')
    for seed in seeds:
        if seed in historical or str(seed) in bank['training']:
            errors.append(f'extension seed {seed} reuses a historical seed')
        expected = training_schedule(extension['namespace'], seed, bank['banks']['training'], bank['families'])
        if extension['schedules'].get(str(seed)) != expected:
            errors.append(f'extension schedule {seed} is not the frozen generator output over this training bank')
    return errors
