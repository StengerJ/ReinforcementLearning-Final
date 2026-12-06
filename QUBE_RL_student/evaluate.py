"""Fixed-seed deterministic evaluation of learned policies and baselines.

    python evaluate.py --controllers zero random lqr ddpg sac --seeds 100-129 --out results/main
    python evaluate.py --controllers lqr ddpg sac --clip10 --out results/clip10
    python evaluate.py --controllers lqr ddpg sac --catch 30 --out results/catch
    python evaluate.py --controllers lqr ddpg sac --handover 30 --out results/handover

Every controller sees the same initial conditions and duration. Learned
policies run in deterministic mode (no exploration noise). Writes
metrics.csv (one row per episode), summary.csv (mean and std) and one
trajectory CSV per controller for the first seed.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from qube_sim import legacy_lqr, wrap
from rl.envs import VoltageClip, make_env
from rl.handover import CATCH_BOX, generate_bank, restore_snapshot, sample_catch_state
from rl.pure_policy import PurePolicy

MODEL_DIR = Path(__file__).resolve().parent / 'models'
CATCH_SEED = 99


def make_controller(name, seed=0, model=None):
    """Return obs -> normalized action in [-1, 1]."""
    if name == 'zero':
        return lambda obs: 0.0
    if name == 'random':
        rng = np.random.default_rng(seed + 10_000)
        return lambda obs: float(rng.uniform(-1.0, 1.0))
    if name == 'lqr':
        return lambda obs: float(np.clip(legacy_lqr(obs) / 15.0, -1.0, 1.0))
    path = Path(model) if model else MODEL_DIR / f'{name.split(":")[0]}_actor.json'
    policy = PurePolicy(path)
    return lambda obs: policy.act(list(obs))


def catch_states(n, seed=CATCH_SEED):
    rng = np.random.default_rng(seed)
    return np.array([sample_catch_state(rng, CATCH_BOX)[0] for _ in range(n)])


HANDOVER_DEG = 20.0   # the client's catch angle


def handover_states(n, seed=CATCH_SEED, catch_deg=HANDOVER_DEG):
    """States where the energy swing-up first enters the hand-over window.

    The arm angle is wrapped to [-pi, pi), as the hardware client does before
    calling the policy. Returns a list of (x, memory, obs) snapshots.
    """
    bank = generate_bank(n, seed, catch_deg)
    snaps = []
    for x, memory, obs in zip(bank['x'], bank['memory'], bank['obs']):
        x, memory, obs = x.copy(), memory.copy(), obs.copy()
        shift = wrap(obs[0]) - obs[0]
        x[0] += shift
        memory[0][0] += shift
        obs[0] += shift
        snaps.append((x, memory, obs))
    return snaps


def rollout(controller, seed, clip10=False, start=None, duration=None):
    core = make_env(**({'duration': duration} if duration else {}))
    env = VoltageClip(core, 10.0) if clip10 else core
    if start is None:
        obs, _ = core.reset(seed=seed)
    elif isinstance(start, tuple):          # full snapshot (x, estimator memory, obs)
        obs = restore_snapshot(core, *start)
    else:
        x = np.asarray(start, float)
        obs = restore_snapshot(core, x, np.array([[x[0], x[2]], [x[1], x[3]]]), x.copy())
    rows = dict(t=[], theta=[], theta_dot=[], alpha=[], alpha_dot=[], action=[], voltage=[], reward=[])

    def log(o, t, a, v, r):
        for k, val in zip(('t', 'theta', 'theta_dot', 'alpha', 'alpha_dot', 'action', 'voltage', 'reward'),
                          (t, o[0], o[1], wrap(o[2]), o[3], a, v, r)):
            rows[k].append(float(val))

    log(obs, 0.0, 0.0, 0.0, 0.0)
    while True:
        a = float(controller(obs.copy()))
        obs, r, term, trunc, info = env.step(a)
        log(obs, info['time_s'], a, info['voltage_applied'], r)
        if term or trunc:
            break
    traj = {k: np.array(v) for k, v in rows.items()}
    traj.update(reason=info['reason'], survival_s=float(core.elapsed))
    return traj


def metrics(traj):
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
    return dict(success=traj['reason'] == 'time_limit', survival_s=traj['survival_s'],
                reason=traj['reason'], **{'return': float(np.sum(traj['reward']))},
                rms_alpha_deg=float(np.degrees(rms(traj['alpha']))),
                rms_theta_deg=float(np.degrees(rms(traj['theta']))),
                rms_voltage=rms(traj['voltage'][1:]) if len(traj['voltage']) > 1 else 0.0,
                max_alpha_deg=float(np.degrees(np.max(np.abs(traj['alpha'])))),
                max_theta_deg=float(np.degrees(np.max(np.abs(traj['theta'])))),
                max_voltage=float(np.max(np.abs(traj['voltage']))))


def parse_seeds(text):
    lo, _, hi = text.partition('-')
    return list(range(int(lo), int(hi or lo) + 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--controllers', nargs='+', default=['zero', 'random', 'lqr', 'ddpg', 'sac'],
                    help="zero random lqr ddpg sac, or label=path/to/actor.json")
    ap.add_argument('--seeds', default='100-129')
    ap.add_argument('--clip10', action='store_true', help='emulate the hardware +/-10 V clip')
    ap.add_argument('--catch', type=int, default=0, help='start from N fixed catch-box states instead')
    ap.add_argument('--handover', type=int, default=0,
                    help='start from N simulated swing-up hand-over states instead')
    ap.add_argument('--duration', type=float, default=None)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = parse_seeds(args.seeds)
    starts = [None] * len(seeds)
    if args.catch:
        starts, seeds = list(catch_states(args.catch)), list(range(args.catch))
    elif args.handover:
        starts, seeds = handover_states(args.handover), list(range(args.handover))
    records = []
    for spec in args.controllers:
        label, _, path = spec.partition('=')
        for i, (seed, start) in enumerate(zip(seeds, starts)):
            ctrl = make_controller(label if not path else 'model', seed=seed, model=path or None)
            traj = rollout(ctrl, seed, clip10=args.clip10, start=start, duration=args.duration)
            records.append(dict(controller=label, seed=seed, **metrics(traj)))
            if i == 0:
                pd.DataFrame({k: v for k, v in traj.items() if isinstance(v, np.ndarray)}).to_csv(
                    args.out / f'traj_{label}.csv', index=False)
        print(f'{label}: done', flush=True)
    df = pd.DataFrame(records)
    df.to_csv(args.out / 'metrics.csv', index=False)
    cols = ['success', 'survival_s', 'return', 'rms_alpha_deg', 'rms_theta_deg', 'rms_voltage',
            'max_alpha_deg', 'max_theta_deg', 'max_voltage']
    summary = df.assign(success=df.success.astype(float)).groupby('controller', sort=False)[cols].agg(['mean', 'std'])
    summary.to_csv(args.out / 'summary.csv')
    with pd.option_context('display.width', 200, 'display.max_columns', 30):
        print(summary.round(3))


if __name__ == '__main__':
    main()
