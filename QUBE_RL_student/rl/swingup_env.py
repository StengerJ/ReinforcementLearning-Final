"""Gym-style SAC training environment for the full swing-up + balance task.

One decision every `period` rig steps (20 ms at period 10); the command 15*a is
held in between, exactly as SacController does on the rig and on hardware
(tests/test_swingup_env.py::test_env_matches_rig_with_sac_controller). The loop
delay is fixed within an episode and drawn from U{0..delay_max_steps} at each
reset. Observation: features(measurement, previous actions), never the delay.

Reward, per rig step of length ts, on the measured state:
    ts * (cos a - w_theta th^2 - w_theta_dot thd^2 - w_alpha_dot ad^2
          - w_spin ad^2 (1 + cos a)/2 - w_u (V/15)^2 + bonus [|a| < 10 deg])
The pendulum-speed terms make spinning through upright (a local optimum the
first pilot found: the pendulum has no damping) worth less than balancing.
summed over the decision, minus failure_penalty on termination (arm limit or
speed guard). The bootstrap mask is `terminated` only.
"""
import math

import numpy as np

from .controllers import ACTION_TO_VOLTAGE, features
from .rig import Rig, swingup_start

DEFAULT_REWARD = dict(w_theta=0.1, w_theta_dot=0.001, w_alpha_dot=0.005, w_spin=0.0, w_u=0.05, bonus=1.0,
                      failure_penalty=10.0)
BONUS_DEG = 10.0


def step_reward(m, applied_v, ts, cfg):
    u = applied_v / ACTION_TO_VOLTAGE
    r = (math.cos(m['alpha']) - cfg['w_theta'] * m['theta'] ** 2 - cfg['w_theta_dot'] * m['theta_dot'] ** 2
         - cfg['w_alpha_dot'] * m['alpha_dot'] ** 2
         - cfg['w_spin'] * m['alpha_dot'] ** 2 * (1 + math.cos(m['alpha'])) / 2 - cfg['w_u'] * u * u)
    if abs(m['alpha']) < math.radians(BONUS_DEG):
        r += cfg['bonus']
    return ts * r


class SwingUpEnv:
    def __init__(self, delay_max_steps=0, period=10, history=2, reward_cfg=None, rng=None, duration=None):
        cfg = dict(DEFAULT_REWARD)
        for key, value in (reward_cfg or {}).items():
            if key not in cfg:
                raise KeyError(f'unknown reward key {key!r}')
            cfg[key] = float(value)
        self.reward_cfg = cfg
        self.delay_max_steps, self.period, self.history = int(delay_max_steps), int(period), int(history)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.rig = Rig(0, None if duration is None else {'duration': float(duration)})
        self.obs_dim = 5 + self.history

    @property
    def delay_steps(self):
        return self.rig.delay_steps

    def reset(self, seed=None, delay_steps=None, state=None):
        d = int(self.rng.integers(0, self.delay_max_steps + 1)) if delay_steps is None else int(delay_steps)
        if d < 0:
            raise ValueError('delay_steps must be non-negative')
        self.rig.delay_steps = d
        if state is not None:
            self.m = self.rig.reset(seed=seed, state=state)
        elif seed is None:
            self.m = self.rig.reset(state=swingup_start(self.rng))
        else:
            self.m = self.rig.reset(seed=seed)
        self.actions = [0.0] * self.history
        return np.array(features(self.m, self.actions))

    def step(self, action):
        a = float(np.clip(np.asarray(action, float).reshape(-1)[0], -1.0, 1.0))
        volts = ACTION_TO_VOLTAGE * a
        reward, applied, alphas, thetas = 0.0, [], [], []
        for _ in range(self.period):
            self.m, info = self.rig.step(volts)
            applied.append(info['applied_voltage'])
            alphas.append(self.m['alpha'])
            thetas.append(self.m['theta'])
            reward += step_reward(self.m, info['applied_voltage'], self.rig.ts, self.reward_cfg)
            if info['terminated'] or info['truncated']:
                break
        terminated, truncated = info['terminated'], info['truncated']
        if terminated:
            reward -= self.reward_cfg['failure_penalty']
        if self.history:
            self.actions = [a] + self.actions[:-1]
        info.update(applied_voltages=applied, alphas=alphas, thetas=thetas, t=self.rig.t)
        return np.array(features(self.m, self.actions)), reward, terminated, truncated, info
