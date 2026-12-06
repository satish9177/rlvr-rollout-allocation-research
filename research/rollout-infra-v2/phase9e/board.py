"""Phase 9E board telemetry and thermal safeguards (nvidia-smi under WSL; read-only, no limit is ever changed).

read()       one sample: temperature, power draw, SM clock, P-state, clocks-event (throttle) reasons bitmask.
cool(...)    symmetric pre-run cooling: poll every second until temperature <= target or max_wait elapses;
             returns the wait and the readings. The same rule is applied before every timed run of every arm.
STOP_C       hard stop: a measurement section ends if the GPU reaches this temperature.
"""

import subprocess
import time

SMI = '/usr/lib/wsl/lib/nvidia-smi'
FIELDS = ('temperature.gpu', 'power.draw', 'clocks.sm', 'pstate', 'clocks_event_reasons.active',
          'enforced.power.limit')
STOP_C = 88


def read():
    try:
        out = subprocess.run([SMI, f'--query-gpu={",".join(FIELDS)}', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10).stdout.strip().split(', ')
    except Exception as exc:                                 # telemetry must never stop a run by itself
        return dict(error=f'{type(exc).__name__}: {exc}')
    row = dict(zip(FIELDS, out))

    def num(key):
        try:
            return float(row[key])
        except (KeyError, ValueError):
            return None
    return dict(temp_c=num('temperature.gpu'), power_w=num('power.draw'), sm_mhz=num('clocks.sm'),
                pstate=row.get('pstate'), event_reasons=row.get('clocks_event_reasons.active'),
                power_limit_w=num('enforced.power.limit'), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


def cool(target_c, max_wait_s):
    start = time.monotonic()
    first = read()
    last = first
    while (last.get('temp_c') or 0) > target_c and time.monotonic() - start < max_wait_s:
        time.sleep(1.)
        last = read()
    return dict(target_c=target_c, max_wait_s=max_wait_s, waited_s=time.monotonic() - start, before=first,
                after=last, reached=(last.get('temp_c') or 0) <= target_c)


def too_hot():
    t = read().get('temp_c')
    return t is not None and t >= STOP_C
