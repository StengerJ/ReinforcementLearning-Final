"""Simulated QUBE rig: the supplied plant plus what the real loop adds around it.

The supplied QubeEnv supplies the physics, encoder quantization and termination
guards (pendulum_limit_deg=180 disables the balance-task pendulum termination,
so swing-up episodes run). Around it the rig reproduces three things from the
real networked setup:

* the hardware helper's measurement (qube_connection.py): alpha wrapped from the
  continuous raw pendulum angle, and rate-100 derivative estimates of theta and of
  the *continuous* raw pendulum angle, warm-started on the first sample, so there
  is no velocity spike when alpha wraps across +/-pi;
* the server's voltage limit: +/-15 V until |alpha| <= 45 deg is first seen, then
  +/-10 V for the rest of the episode (latched);
* loop delay: the command computed from the measurement at step k reaches the
  motor at step k + delay_steps; until then the motor holds the last command that
  arrived (0 V before any arrives).

Controllers see only the measurement dict, never info['state_true'].
"""
import math
from collections import deque

import numpy as np

from .controllers import ddt_filter
from .envs import make_env

UPRIGHT_DEG = 45.0
LIMIT_BEFORE, LIMIT_AFTER = 15.0, 10.0
HELPER_RATE = 100.0


def swingup_start(rng):
    """theta, theta_dot, alpha_dot ~ U(-0.1, 0.1); alpha = pi + U(-0.1, 0.1)."""
    x = rng.uniform(-0.1, 0.1, 4)
    x[2] += math.pi
    return x


class Rig:
    def __init__(self, delay_steps=0, config_overrides=None):
        if int(delay_steps) != delay_steps or delay_steps < 0:
            raise ValueError('delay_steps must be a non-negative integer')
        self.delay_steps = int(delay_steps)
        overrides = dict(pendulum_limit_deg=180.0, duration=10.0)
        overrides.update(config_overrides or {})
        self.env = make_env(**overrides)
        self.ts = self.env.config.ts
        self.fifo = deque()
        self.k, self.t, self.upright_seen, self.motor_voltage = 0, 0.0, False, 0.0

    def reset(self, seed=None, state=None):
        if state is None:
            state = swingup_start(np.random.default_rng(seed))
        self.env.reset(seed=seed, options={'state': np.asarray(state, float)})
        self.fifo.clear()
        self.k, self.t, self.upright_seen, self.motor_voltage = 0, 0.0, False, 0.0
        self.theta_memory = self.alpha_memory = None
        return self._measure()

    @property
    def voltage_limit(self):
        return LIMIT_AFTER if self.upright_seen else LIMIT_BEFORE

    def _measure(self):
        raw = self.env.raw_angles
        theta, pendulum = -float(raw[0]), float(raw[1])
        if self.theta_memory is None:          # warm start, as the helper does
            self.theta_memory, self.alpha_memory = [theta, 0.0], [pendulum, 0.0]
        theta_dot, self.theta_memory = ddt_filter(theta, self.theta_memory, HELPER_RATE, self.ts)
        alpha_dot, self.alpha_memory = ddt_filter(pendulum, self.alpha_memory, HELPER_RATE, self.ts)
        alpha = pendulum % (2 * math.pi) - math.pi
        if abs(alpha) <= math.radians(UPRIGHT_DEG):
            self.upright_seen = True
        return dict(theta=theta, theta_dot=theta_dot, alpha=alpha, alpha_dot=alpha_dot,
                    voltage_limit=self.voltage_limit, new_sample=True, dt=self.ts)

    def step(self, voltage):
        voltage = float(voltage)
        if not math.isfinite(voltage):
            raise ValueError('Controller produced a nonfinite voltage.')
        self.fifo.append((self.k + self.delay_steps, voltage))
        while self.fifo and self.fifo[0][0] <= self.k:
            self.motor_voltage = self.fifo.popleft()[1]
        limit = self.voltage_limit
        applied = max(-limit, min(limit, self.motor_voltage))
        _, _, terminated, truncated, info = self.env.step(applied / 15.0)
        self.k += 1
        self.t = info['time_s']
        m = self._measure()
        info.update(applied_voltage=applied, commanded_voltage=voltage, voltage_limit=limit,
                    terminated=terminated, truncated=truncated, delay_steps=self.delay_steps)
        return m, info
