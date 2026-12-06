"""Phase 9E board telemetry and thermal safeguards (nvidia-smi under WSL; read-only, no limit is ever changed).

read()            one sample: temperature, power draw, SM clock, P-state, clocks-event (throttle) reasons, enforced
                  power limit. Unavailable or unparsable fields are None, never 0.
cool(t, wait)     symmetric pre-run cooling: poll every second until a *valid* reading is <= t or `wait` seconds
                  pass. `reached` is True only for a valid reading at or below the target; unavailable telemetry
                  never counts as cool. The caller stops the campaign when `reached` is False.
too_hot()         True at or above STOP_C, and also when telemetry is unavailable (fail safe).
stop_requested()  the reason written by the external watchdog (run_local.sh) to $PHASE9E_STOP_FILE when the GPU
                  reaches STOP_C, AC power is lost or telemetry fails; None otherwise. Checked between timed runs;
                  the watchdog also terminates the GPU process itself, so it never instruments a model forward.
"""

import os
from pathlib import Path
import subprocess
import time

SMI = '/usr/lib/wsl/lib/nvidia-smi'
FIELDS = ('temperature.gpu', 'power.draw', 'clocks.sm', 'pstate', 'clocks_event_reasons.active',
          'enforced.power.limit')
STOP_C = 88


def _query():
    out = subprocess.run([SMI, f'--query-gpu={",".join(FIELDS)}', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, timeout=10)
    return out.stdout.strip().split(', ')


def read(query=None):
    try:
        values = (query or _query)()
    except Exception as exc:                                 # telemetry failure is reported, never guessed
        return dict(temp_c=None, error=f'{type(exc).__name__}: {exc}')
    row = dict(zip(FIELDS, values))

    def num(key):
        try:
            return float(row[key])
        except (KeyError, ValueError, TypeError):
            return None
    return dict(temp_c=num('temperature.gpu'), power_w=num('power.draw'), sm_mhz=num('clocks.sm'),
                pstate=row.get('pstate'), event_reasons=row.get('clocks_event_reasons.active'),
                power_limit_w=num('enforced.power.limit'), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


def cool(target_c, max_wait_s, reader=read, sleep=time.sleep, clock=time.monotonic):
    start = clock()
    first = last = reader()
    while (last.get('temp_c') is None or last['temp_c'] > target_c) and clock() - start < max_wait_s:
        sleep(1.)
        last = reader()
    reached = last.get('temp_c') is not None and last['temp_c'] <= target_c
    return dict(target_c=target_c, max_wait_s=max_wait_s, waited_s=clock() - start, before=first, after=last,
                reached=reached, telemetry=last.get('temp_c') is not None)


def too_hot(reader=read):
    t = reader().get('temp_c')
    return t is None or t >= STOP_C


def stop_requested():
    path = os.environ.get('PHASE9E_STOP_FILE')
    if path and Path(path).exists():
        return Path(path).read_text(encoding='utf-8').strip() or 'stop requested'
    return None
