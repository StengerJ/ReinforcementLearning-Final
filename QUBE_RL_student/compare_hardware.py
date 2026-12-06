"""Compare a recorded hardware run with a simulated replay of the same policy.

    python compare_hardware.py --csv ../student_run_sac_YYYYMMDD_HHMMSS.csv --algo sac \
        --out report/figures/hw_vs_sim.pdf

Finds the first BALANCE sample in the client CSV, starts the simulator from
that measured state (theta wrapped as the client does, warm velocity estimator),
runs the same deterministic actor for the length of the hardware balance
segment (at most 10 s) under the +/-10 V clip, and overlays alpha, theta and
voltage. The simulated curve is labelled SIMULATION.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import make_controller, rollout
from rl.modes import wrap

MODEL_DIR = Path(__file__).resolve().parent / 'models'


def load_run(path):
    return pd.read_csv(path)


def first_balance_index(run):
    idx = np.flatnonzero(run['mode'].to_numpy() == 'balance')
    if len(idx) == 0:
        raise ValueError('The run never entered balance mode; nothing to compare.')
    return int(idx[0])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', type=Path, required=True)
    ap.add_argument('--algo', choices=('ddpg', 'sac'), required=True)
    ap.add_argument('--model', default=None)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)

    run = load_run(args.csv)
    i0 = first_balance_index(run)
    seg = run.iloc[i0:]
    after = np.flatnonzero(seg['mode'].to_numpy() != 'balance')
    seg = seg.iloc[:after[0]] if len(after) else seg
    t_hw = seg['client_elapsed_s'].to_numpy() - seg['client_elapsed_s'].iloc[0]
    duration = float(min(max(t_hw[-1], 0.01), 10.0))
    r0 = seg.iloc[0]
    start = np.array([wrap(r0.theta), r0.theta_dot, r0.alpha, r0.alpha_dot], dtype=float)

    ctrl = make_controller(args.algo, model=args.model or MODEL_DIR / f'{args.algo}_actor.json')
    sim = rollout(ctrl, seed=0, clip10=True, start=start, duration=duration)

    fig, axes = plt.subplots(3, 1, figsize=(6.5, 6), sharex=True)
    pairs = [(np.degrees(seg['alpha']), np.degrees(sim['alpha']), r'$\alpha$ [deg]'),
             (np.degrees([wrap(v) for v in seg['theta']]), np.degrees(sim['theta']), r'$\theta$ [deg]'),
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
