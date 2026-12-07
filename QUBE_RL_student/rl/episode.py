"""Run one frozen controller through the rig, and score the episode.

Success: the pendulum reaches |alpha| <= 10 deg and from then on stays within
|alpha| <= 20 deg until the episode ends, with no termination. Time to upright:
the start of that final within-20-deg stretch. Angles are the measured ones.
"""
import math

import numpy as np

from .rig import Rig

REACH_DEG, HOLD_DEG = 10.0, 20.0
MIN_HOLD_S = 2.0      # the final stretch inside HOLD_DEG must last this long (no end-of-episode pass-throughs)


def run_episode(controller, seed, delay_steps, duration=None, state=None):
    """Row k holds the measurement the controller saw at step k, its command and the
    voltage the motor applied during step k."""
    rig = Rig(delay_steps, None if duration is None else {'duration': float(duration)})
    m = rig.reset(seed=seed, state=state)
    controller.reset()
    keys = ('t', 'theta', 'theta_dot', 'alpha', 'alpha_dot', 'voltage_cmd', 'voltage_applied', 'voltage_limit')
    rows = {k: [] for k in keys}
    while True:
        v = controller.step(m)
        t = rig.t
        m_used = m
        m, info = rig.step(v)
        for key, val in zip(keys, (t, m_used['theta'], m_used['theta_dot'], m_used['alpha'], m_used['alpha_dot'],
                                   v, info['applied_voltage'], info['voltage_limit'])):
            rows[key].append(float(val))
        if info['terminated'] or info['truncated']:
            break
    traj = {k: np.array(v) for k, v in rows.items()}
    traj.update(reason=info['reason'], upright_seen=rig.upright_seen, seed=seed, delay_steps=delay_steps)
    return traj


def episode_metrics(traj):
    t, alpha = np.asarray(traj['t']), np.abs(np.degrees(traj['alpha']))
    outside = np.flatnonzero(alpha > HOLD_DEG)
    start = 0 if outside.size == 0 else int(outside[-1]) + 1
    held = alpha[start:]
    end = t[-1] + (t[1] - t[0] if len(t) > 1 else 0.0)
    success = bool(traj['reason'] == 'time_limit' and held.size > 0 and held.min() <= REACH_DEG
                   and end - t[start] >= MIN_HOLD_S - 1e-9)
    last5 = t >= end - 5.0 - 1e-9
    rms = lambda x: float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0
    return dict(success=success,
                time_to_upright_s=float(t[start]) if success else math.nan,
                rms_alpha_last5_deg=rms(alpha[last5]),
                rms_voltage=rms(traj['voltage_applied']),
                max_theta_deg=float(np.degrees(np.max(np.abs(traj['theta'])))),
                reason=traj['reason'])
