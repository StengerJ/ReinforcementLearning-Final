"""Angular-velocity/voltage plots (simulation) and per-episode training curves.

    python make_extra_figures.py

Writes PNGs to ../report/figures/extra/. Reads only results/ (no QUBE test logs).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from make_figures import COLORS, GROUPS, NAMES, trajectory_labels  # also sets the report's plot style

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
OUT = HERE.parent / 'report' / 'figures' / 'extra'
DELAYS = (0, 20, 40, 60)
COMMANDED, NOTE = '#222222', '#888888'


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('wrote', OUT / f'{name}.png')


def simulation():
    """One figure per controller: velocities and voltage (columns are loop delays)."""
    deployed = (RESULTS / 'selection' / 'chosen.txt').read_text().splitlines()[0].strip()
    labels = trajectory_labels(RESULTS / 'sweep', deployed)
    for group in GROUPS:
        fig, axes = plt.subplots(3, len(DELAYS), figsize=(12, 6.5), sharex=True, sharey='row')
        for j, delay in enumerate(DELAYS):
            tr = pd.read_csv(RESULTS / 'sweep' / f'traj_{labels[group]}_{delay}ms.csv')
            axes[0, j].plot(tr.t, tr.alpha_dot, color=COLORS[group], lw=0.9)
            axes[1, j].plot(tr.t, tr.theta_dot, color=COLORS[group], lw=0.9)
            axes[2, j].plot(tr.t, tr.voltage_applied, color=COLORS[group], lw=1.0, label='applied (after delay and limit)')
            axes[2, j].plot(tr.t, tr.voltage_cmd, color=COMMANDED, lw=0.6, ls='--', label='commanded')
            axes[2, j].plot(tr.t, tr.voltage_limit, color=NOTE, lw=0.9, ls=':', label='voltage limit')
            axes[2, j].plot(tr.t, -tr.voltage_limit, color=NOTE, lw=0.9, ls=':')
            stopped = abs(tr.theta.iloc[-1]) > 3.0  # the episode ends when the arm reaches +/- pi
            axes[0, j].set_title(f'{delay} ms delay' + (f', arm limit at {tr.t.iloc[-1]:.1f} s' if stopped else ''))
            axes[2, j].set_xlabel('time [s]')
        axes[0, 0].set_ylabel(r'pendulum velocity $\dot\alpha$ [rad/s]')
        axes[1, 0].set_ylabel(r'arm velocity $\dot\theta$ [rad/s]')
        axes[2, 0].set_ylabel('voltage [V]')
        fig.legend(*axes[2, 0].get_legend_handles_labels(), loc='lower center', ncol=3)
        suffix = '' if labels[group] == group else f' ({labels[group]})'
        fig.suptitle(f'Simulation: {NAMES[group]}{suffix}')
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        save(fig, f'sim_{group}')


def training():
    """Per-episode return and SAC losses, one column per seed (never averaged across seeds)."""
    rows = (('return', 'episode return'), ('critic_loss', 'critic loss (log)'),
            ('actor_loss', 'actor loss'), ('alpha_ent', 'entropy temperature (log)'))
    for group in GROUPS[1:]:
        fig, axes = plt.subplots(len(rows), 3, figsize=(11, 8), sharex=True, sharey='row')
        for j in range(3):
            log = pd.read_csv(RESULTS / 'training' / f'{group}_s{j}' / 'train_log.csv')
            for i, (column, label) in enumerate(rows):
                ax = axes[i, j]
                if column == 'return':
                    ax.plot(log.step / 1e3, log[column], color=COLORS[group], lw=0.6, alpha=0.35, label='each episode')
                    ax.plot(log.step / 1e3, log[column].rolling(20, min_periods=1).mean(), color=COLORS[group],
                            lw=1.6, label='mean of last 20 episodes')
                else:
                    ax.plot(log.step / 1e3, log[column], color=COLORS[group], lw=1.0)
                if column in ('critic_loss', 'alpha_ent'):
                    ax.set_yscale('log')
                if j == 0:
                    ax.set_ylabel(label)
            axes[0, j].set_title(f'seed {j}')
            axes[-1, j].set_xlabel('training decisions [thousands]')
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=2)
        fig.suptitle(f'Training: {NAMES[group]}')
        fig.tight_layout(rect=(0, 0.03, 1, 0.97))
        save(fig, f'training_{group}')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    simulation()
    training()


if __name__ == '__main__':
    main()
