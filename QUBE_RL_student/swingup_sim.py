"""SIMULATION ONLY: the hardware client's swing-up + learned-balance logic in QubeEnv.

    python swingup_sim.py --algo sac --seed 0 --out results/swingup/sac_s0.csv

Runs rl.modes.ModeController (the same file the hardware client uses as
qube_modes.py) from the hanging position, with the supplied plant and sensors.
Pendulum/arm termination guards are widened so the swing itself is allowed;
balance failure is reported by the controller's 'fallen' mode instead.
Writes the same CSV columns as student_client.py.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from rl.handover import swingup_env
from rl.modes import ModeController
from rl.pure_policy import PurePolicy

MODEL_DIR = Path(__file__).resolve().parent / 'models'
COLUMNS = ('client_elapsed_s', 'sample_id', 'server_time_s', 'theta', 'theta_dot', 'alpha', 'alpha_dot',
           'mode', 'action', 'voltage_sent', 'applied_voltage', 'voltage_limit', 'new_sample')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--algo', choices=('ddpg', 'sac'), required=True)
    ap.add_argument('--model', default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--duration', type=float, default=20.0)
    ap.add_argument('--catch-deg', type=float, default=20.0)
    ap.add_argument('--reswing', action='store_true')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)

    policy = PurePolicy(args.model or MODEL_DIR / f'{args.algo}_actor.json')
    ctrl = ModeController(policy, catch_deg=args.catch_deg, reswing=args.reswing)
    env = swingup_env()
    rng = np.random.default_rng(args.seed)
    start = np.array([0.0, 0.0, np.pi + rng.uniform(-0.05, 0.05), rng.uniform(-0.2, 0.2)])
    obs, info = env.reset(seed=args.seed, options={'state': start})
    upright_seen = False
    rows = []
    balance_time = 0.0
    for k in range(int(args.duration / env.config.ts)):
        upright_seen = upright_seen or abs(obs[2]) <= np.radians(45.0)
        limit = 10.0 if upright_seen else 15.0          # hardware server behaviour
        volts, mode = ctrl.step(obs[0], obs[1], obs[2], obs[3], limit, dt=env.config.ts)
        obs2, _, term, trunc, info = env.step(volts / env.config.voltage_limit)
        rows.append((k * env.config.ts, k + 1, info['time_s'], *obs, mode, ctrl.last_action, volts,
                     info['voltage_applied'], limit, 1))
        balance_time += env.config.ts if mode == 'balance' else 0.0
        obs = obs2
        if term or trunc:
            break
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    modes = [r[7] for r in rows]
    summary = dict(algo=args.algo, seed=args.seed, mode_at_end=modes[-1],
                   catch_time_s=next((r[0] for r in rows if r[7] == 'balance'), None),
                   balance_time_s=round(balance_time, 3), sim_time_s=rows[-1][2])
    print('SIMULATION ONLY', summary)
    return summary


if __name__ == '__main__':
    main()
