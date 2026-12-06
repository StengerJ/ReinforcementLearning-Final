"""Swing-up hand-over analysis and training-time initial conditions.

* swingup_voltage / generate_bank reproduce the supplied energy swing-up
  (carter_example.py constants) inside the unchanged QubeEnv plant and record
  the state at the moment the pendulum enters the catch region. Used for
  analysis: in this simulator those states arrive at ~12 rad/s and are not
  catchable even by the supplied LQR (see the ledger / report).
* sample_catch_state draws the "catch box" used for training variation:
  states inside the region a catching controller must handle, with a warm
  velocity estimator (memory consistent with the state, as on hardware).
"""
import argparse
import math
from pathlib import Path

import numpy as np

from .envs import make_env

MU = 38.0
TARGET_ENERGY = 0.03
SWING_LIMIT = 37.5
PENDULUM_MASS = 0.024
PENDULUM_LENGTH = 0.129
GRAVITY = 9.81


def swingup_voltage(alpha, alpha_dot):
    """Carter's energy-based swing-up voltage in volts (unclipped by the server limit)."""
    alpha, alpha_dot = float(alpha), float(alpha_dot)
    energy = (0.5 * PENDULUM_MASS * PENDULUM_LENGTH ** 2 * alpha_dot ** 2
              + PENDULUM_MASS * GRAVITY * PENDULUM_LENGTH * (math.cos(alpha) - 1))
    phase = alpha_dot * math.cos(alpha)
    direction = (phase > 0) - (phase < 0)
    voltage = MU * (energy - TARGET_ENERGY) * direction
    return max(-SWING_LIMIT, min(SWING_LIMIT, voltage))


def swingup_env():
    # Wide pendulum/arm limits so the swing itself is not terminated; warm
    # estimator start like the hardware helper. Plant parameters unchanged.
    return make_env(pendulum_limit_deg=180.0, arm_limit_rad=50.0, estimator_reset='warm')


def generate_bank(n, seed, catch_deg=30.0, max_time=20.0):
    rng = np.random.default_rng(seed)
    env = swingup_env()
    catch = math.radians(catch_deg)
    xs, mems, obss = [], [], []
    attempts = 0
    while len(xs) < n:
        attempts += 1
        if attempts > 20 * n + 20:
            raise RuntimeError(f'swing-up failed too often: {len(xs)}/{n}')
        start = np.array([rng.uniform(-0.05, 0.05), 0.0,
                          np.pi + rng.uniform(-0.05, 0.05), rng.uniform(-0.2, 0.2)])
        obs, _ = env.reset(seed=int(rng.integers(1 << 31)), options={'state': start})
        for _ in range(int(max_time / env.config.ts)):
            if abs(obs[2]) < catch:
                xs.append(env.x.copy()); mems.append(env.memory.copy()); obss.append(obs.copy())
                break
            a = float(np.clip(swingup_voltage(obs[2], obs[3]) / env.config.voltage_limit, -1, 1))
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
    return dict(x=np.array(xs), memory=np.array(mems), obs=np.array(obss))


def restore_snapshot(env, snap_x, snap_memory, snap_obs):
    """Start a fresh episode of `env` from a hand-over snapshot."""
    env.reset(options={'state': np.asarray(snap_x, float)})
    env.memory = np.array(snap_memory, dtype=float)
    env.obs = np.array(snap_obs, dtype=np.float64)
    env.first_read = False
    return env.obs.copy()


# Half-widths of the catch box for [theta, theta_dot, alpha, alpha_dot].
CATCH_BOX = np.array([1.5, 3.0, 0.35, 3.0])


def sample_catch_state(rng, box=CATCH_BOX):
    """Uniform state in the catch box with a warm (state-consistent) estimator."""
    x = rng.uniform(-box, box)
    memory = np.array([[x[0], x[2]], [x[1], x[3]]])
    return x, memory, x.copy()


class TrainingResetSampler:
    """Mix of supplied resets and catch-box starts; optional +/-10 V clip episodes."""

    def __init__(self, rng, p_catch=0.5, p_clip=0.5, box=CATCH_BOX):
        self.rng, self.p_catch, self.p_clip, self.box = rng, p_catch, p_clip, box

    def reset(self, env):
        core = getattr(env, 'env', env)
        if self.rng.random() < self.p_catch:
            obs = restore_snapshot(core, *sample_catch_state(self.rng, self.box))
        else:
            obs, _ = core.reset(seed=int(self.rng.integers(1 << 31)))
        return obs, bool(self.rng.random() < self.p_clip)


def load_bank(path):
    with np.load(path) as d:
        return {k: d[k] for k in ('x', 'memory', 'obs')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--catch-deg', type=float, default=30.0)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    bank = generate_bank(a.n, a.seed, a.catch_deg)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **bank)
    ad = bank['obs'][:, 3]
    print(f'{len(ad)} snapshots -> {a.out}; alpha_dot_hat at catch: '
          f'min {ad.min():.2f}, max {ad.max():.2f}, mean|.| {np.abs(ad).mean():.2f} rad/s; '
          f'|theta| max {np.abs(bank["obs"][:, 0]).max():.2f} rad')


if __name__ == '__main__':
    main()
