"""Compare a recorded hardware run with a simulated replay of the same policy.

    python compare_hardware.py --csv ../student_run_sac_YYYYMMDD_HHMMSS.csv --algo sac \
        --out report/figures/hw_vs_sim.pdf

Finds the first BALANCE sample in the client CSV, starts the simulator from
that measured state, runs the same deterministic actor for the length of the
hardware balance segment (at most 10 s) under the +/-10 V clip, and overlays
alpha, theta and voltage. The simulated curve is labelled SIMULATION.

The replay's initial state is the logged state: the velocities are the
helper's filtered estimates, used as the true velocities, with the
simulator's velocity filter initialised consistently (no start-up
transient). The arm angle is wrapped at hand-over and kept continuous
afterwards, exactly as the client feeds it to the policy.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import make_controller, rollout
from qube_sim import wrap

MODEL_DIR = Path(__file__).resolve().parent / 'models'


def load_run(path):
    return pd.read_csv(path)


def first_balance_index(run):
    idx = np.flatnonzero(run['mode'].to_numpy() == 'balance')
    if len(idx) == 0:
        raise ValueError('The run never entered balance mode; nothing to compare.')
    return int(idx[0])


def balance_rows(run):
    """The first contiguous block of BALANCE rows."""
    seg = run.iloc[first_balance_index(run):]
    after = np.flatnonzero(seg['mode'].to_numpy() != 'balance')
    return seg.iloc[:after[0]] if len(after) else seg


def hardware_segment(run):
    """Time since hand-over, the arm angle the client's policy saw, and the hand-over state.

    The client removes the multiple of 2*pi present at hand-over and keeps the
    arm angle continuous afterwards (rl/modes.py), so the hardware arm angle is
    shifted the same way here; the simulated replay starts from wrap(theta).
    """
    seg = balance_rows(run)
    t = seg['client_elapsed_s'].to_numpy() - seg['client_elapsed_s'].iloc[0]
    theta = seg['theta'].to_numpy(dtype=float)
    theta = theta - (theta[0] - wrap(theta[0]))
    r0 = seg.iloc[0]
    start = np.array([theta[0], r0.theta_dot, r0.alpha, r0.alpha_dot], dtype=float)
    return t, theta, start


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', type=Path, required=True)
    ap.add_argument('--algo', choices=('ddpg', 'sac'), required=True)
    ap.add_argument('--model', default=None)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)

    run = load_run(args.csv)
    t_hw, theta_hw, start = hardware_segment(run)
    seg = balance_rows(run)
    duration = float(min(max(t_hw[-1], 0.01), 10.0))

    ctrl = make_controller(args.algo, model=args.model or MODEL_DIR / f'{args.algo}_actor.json')
    sim = rollout(ctrl, seed=0, clip10=True, start=start, duration=duration)

    fig, axes = plt.subplots(3, 1, figsize=(6.5, 6), sharex=True)
    pairs = [(np.degrees(seg['alpha']), np.degrees(sim['alpha']), r'$\alpha$ [deg]'),
             (np.degrees(theta_hw), np.degrees(sim['theta']), r'$\theta$ [deg]'),
             (seg['voltage_sent'], sim['voltage'], 'voltage [V]')]
    for ax, (hw, sm, label) in zip(axes, pairs):
        ax.plot(t_hw, hw, label='hardware', lw=1.2)
        ax.plot(sim['t'], sm, '--', label='SIMULATION (replay)', lw=1.2)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(loc='upper right', fontsize=8)
    axes[-1].set_xlabel('time since hand-over [s]')
    fig.suptitle(f'{args.algo.upper()}: hardware vs simulated replay from the same hand-over state')
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    print(f'hand-over state {np.round(start, 3)}; hardware balance {t_hw[-1]:.2f}s, '
          f'sim {sim["survival_s"]:.2f}s ({sim["reason"]}); figure {args.out}')


if __name__ == '__main__':
    main()
