"""Build the report figures and the metrics table from results/ (committed).

    python make_figures.py                     # defaults below
    python make_figures.py --runs results/training --results results \
        --figures ../report/figures --tables ../report/tables

Each figure is drawn only if its inputs exist; the names written are printed
and returned. Every number in the table comes from results/*/metrics.csv.
"""
import argparse
import re
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
# Validated categorical palette (fixed per entity, never cycled).
# Narrow-box variants share their algorithm's hue and are told apart by a dashed line and the legend.
COLORS = {'ddpg': '#257de0', 'sac': '#f47230', 'lqr': '#00b894', 'zero': '#f2a600', 'random': '#ee7fac',
          'sac_theta0.5': '#6a4ce2', 'ddpg_narrow': '#257de0', 'sac_narrow': '#f47230'}
NAMES = {'zero': 'Zero', 'random': 'Random', 'lqr': 'LQR', 'ddpg': 'DDPG', 'sac': 'SAC',
         'ddpg_narrow': 'DDPG', 'sac_narrow': r'SAC ($\theta$ weight 0.05)',
         'sac_theta0.5': r'SAC ($\theta$ weight 0.5)'}


def _style(label):
    return '--' if 'narrow' in label else '-'
CONDITIONS = [('main', 'Nominal reset, 30 seeds'), ('clip10', r'Nominal reset, $\pm$10 V clip'),
              ('catch', 'Catch-box starts'), ('handover', 'Swing-up hand-over states'), ('ablation', r'Reward ablation ($\theta$ weight)')]
TEXT2 = '#666666'

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': TEXT2, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.6, 'lines.linewidth': 1.4, 'legend.frameon': False,
                     'savefig.bbox': 'tight'})


def _seed_curves(runs, prefix):
    """{seed_dir: eval_log df} for runs/<prefix>_s<N>."""
    out = {}
    for d in sorted(runs.glob(f'{prefix}_s[0-9]*')):
        f = d / 'eval_log.csv'
        if f.exists() and f.stat().st_size > 0:
            df = pd.read_csv(f)
            if len(df):
                out[d.name] = df
    return out


def _band(ax, curves, col, color, label, style='-'):
    """Mean across seeds with a min-max band, on the steps all seeds share."""
    n = min(len(c) for c in curves.values())
    steps = list(curves.values())[0]['step'].to_numpy()[:n]
    ys = np.stack([c[col].to_numpy()[:n] for c in curves.values()])
    ax.plot(steps, ys.mean(0), style, color=color, label=f'{label} (n={len(curves)})')
    ax.fill_between(steps, ys.min(0), ys.max(0), color=color, alpha=0.15, linewidth=0)


def training_curves(runs, out):
    groups = [(a, _seed_curves(runs, a)) for a in ('ddpg', 'sac')]
    groups = [(a, c) for a, c in groups if c]
    if not groups:
        return False
    wide = [(a, _seed_curves(runs / 'wide', a)) for a in ('ddpg', 'sac')]
    base = [(a, _seed_curves(runs / 'k1_baseline', a)) for a in ('ddpg', 'sac')]
    up = {'ddpg': 'DDPG', 'sac': 'SAC'}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.1))
    for a, c in groups:
        for ax, col in ((ax1, 'mean_return'), (ax2, 'mean_survival_s')):
            _band(ax, c, col, COLORS[a], up[a] + ' catch box, k=10')
    for a, c in wide:
        if c:
            for ax, col in ((ax1, 'mean_return'), (ax2, 'mean_survival_s')):
                _band(ax, c, col, COLORS[a], up[a] + ' wide box, k=10', style='--')
    for a, c in base:
        if c:
            _band(ax2, c, 'mean_survival_s', COLORS[a], up[a] + ' catch box, k=1 (pre-fix)', style=':')
    ax1.set(xlabel='environment steps (2 ms each)', ylabel='eval return (5 episodes)', yscale='symlog')
    ax2.set(xlabel='environment steps (2 ms each)', ylabel='eval survival [s]', ylim=(0, 10.5))
    for ax in (ax1, ax2):
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v / 1000:.0f}k'))
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.1))
    fig.savefig(out)
    plt.close(fig)
    return True


def _trajs(folder, labels):
    return {lab: pd.read_csv(folder / f'traj_{lab}.csv') for lab in labels if (folder / f'traj_{lab}.csv').exists()}


def _traj_figure(trajs, out, rows=(('alpha', r'$\alpha$ [deg]', True), ('theta', r'$\theta$ [deg]', True),
                                   ('voltage', 'voltage [V]', False))):
    if not trajs:
        return False
    fig, axes = plt.subplots(len(rows), 1, figsize=(7.0, 1.05 * len(rows)), sharex=True)
    for ax, (col, ylabel, deg) in zip(np.atleast_1d(axes), rows):
        for lab, df in trajs.items():
            y = np.degrees(df[col]) if deg else df[col]
            ax.plot(df['t'], y, _style(lab), color=COLORS.get(lab, TEXT2), label=NAMES.get(lab, lab),
                    linewidth=1.1)
        ax.set_ylabel(ylabel)
    np.atleast_1d(axes)[0].legend(ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    np.atleast_1d(axes)[-1].set_xlabel('time [s]')
    fig.savefig(out)
    plt.close(fig)
    return True


def ablation_figure(folder, out):
    """Arm angle theta(t) on eval seed 100 for every training seed of each reward."""
    files = sorted(folder.glob('traj_sac*_s[0-9]*.csv'))
    if not files:
        return False
    fig, ax = plt.subplots(figsize=(7.0, 1.6))
    styles = ['-', '--', ':']
    for f in files:
        label = f.stem[len('traj_'):]
        method, seed = re.match(r'(.*)_s(\d+)$', label).groups()
        df = pd.read_csv(f)
        ax.plot(df['t'], np.degrees(df['theta']), styles[int(seed) % 3], color=COLORS.get(method, TEXT2),
                label=f'{NAMES.get(method, method)}, seed {seed}', linewidth=1.1)
    ax.set(xlabel='time [s]', ylabel=r'$\theta$ [deg]')
    ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.28))
    fig.savefig(out)
    plt.close(fig)
    return True


def swingup_figure(folder, out):
    files = [(a, folder / f'{a}_s0.csv') for a in ('ddpg', 'sac')]
    files = [(a, f) for a, f in files if f.exists()]
    if not files:
        return False
    frames = {a: pd.read_csv(f) for a, f in files}
    ends = [d['server_time_s'][d['mode'] == 'balance'] for d in frames.values()]
    ends = [e.iloc[-1] for e in ends if len(e)]
    t_end = max(ends) + 0.5 if ends else None     # swing, hand-over and the fall; not the free spin after
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 2.7), sharex=True)
    for a, df in frames.items():
        if t_end is not None:
            df = df[df['server_time_s'] <= t_end].reset_index(drop=True)
        t = df['server_time_s']
        alpha = np.degrees(np.angle(np.exp(1j * df['alpha'])))
        alpha[np.abs(np.diff(alpha, prepend=alpha[0])) > 180] = np.nan   # break lines at the wrap
        axes[0].plot(t, alpha, color=COLORS[a], label=NAMES[a], linewidth=1.0)
        axes[1].plot(t, np.degrees(df['theta']), color=COLORS[a], linewidth=1.0)
        axes[2].plot(t, df['applied_voltage'], color=COLORS[a], linewidth=0.8)
        caught = df.index[df['mode'] == 'balance']
        if len(caught):
            axes[0].axvline(t[caught[0]], color=COLORS[a], linestyle=':', linewidth=1.0)
    axes[0].set_ylabel(r'$\alpha$ [deg]')
    axes[1].set_ylabel(r'$\theta$ [deg]')
    axes[2].set_ylabel('applied voltage [V]')
    axes[2].set_xlabel('time [s] (dotted: hand-over to learned policy)')
    axes[0].legend(loc='upper right')
    fig.savefig(out)
    plt.close(fig)
    return True


def _pm(series, fmt='{:.2f}'):
    s = series.astype(float)
    std = s.std() if len(s) > 1 else 0.0
    return f'{fmt.format(s.mean())} $\\pm$ {fmt.format(std)}'


def metrics_table(frames):
    """frames: {condition: per-episode metrics df} -> LaTeX tabular string."""
    lines = [r'\begin{tabular}{lrrrrrr}', r'\hline',
             r'Controller & Success & Survival [s] & Return & RMS $\alpha$ [deg] & RMS $\theta$ [deg] & RMS V \\',
             r'\hline']
    titles = dict(CONDITIONS)
    for cond, df in frames.items():
        lines.append(rf'\multicolumn{{7}}{{l}}{{\textit{{{titles.get(cond, cond)}}}}} \\')
        method = df['controller'].map(lambda c: re.sub(r'_s\d+$', '', c))   # pool training seeds
        for ctrl, g in df.groupby(method, sort=False):
            succ = f'{100 * g["success"].astype(float).mean():.0f}\\%'
            lines.append(' & '.join([NAMES.get(ctrl, ctrl), succ, _pm(g['survival_s']), _pm(g['return']),
                                     _pm(g['rms_alpha_deg']), _pm(g['rms_theta_deg']),
                                     _pm(g['rms_voltage'])]) + r' \\')
    lines += [r'\hline', r'\end{tabular}', '']
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', type=Path, default=HERE / 'results' / 'training',
                    help='eval_log.csv per run (results/training is the committed archive of runs/)')
    ap.add_argument('--results', type=Path, default=HERE / 'results')
    ap.add_argument('--figures', type=Path, default=HERE.parent / 'report' / 'figures')
    ap.add_argument('--tables', type=Path, default=HERE.parent / 'report' / 'tables')
    args = ap.parse_args(argv)
    args.figures.mkdir(parents=True, exist_ok=True)
    args.tables.mkdir(parents=True, exist_ok=True)
    made = []
    if training_curves(args.runs, args.figures / 'training_curves.pdf'):
        made.append('training_curves.pdf')
    main_dir = args.results / 'main'
    if _traj_figure(_trajs(main_dir, ['lqr', 'ddpg', 'sac', 'ddpg_narrow', 'sac_narrow', 'zero', 'random']), args.figures / 'trajectories.pdf'):
        made.append('trajectories.pdf')
    if ablation_figure(args.results / 'ablation', args.figures / 'ablation.pdf'):
        made.append('ablation.pdf')
    if swingup_figure(args.results / 'swingup', args.figures / 'swingup_sim.pdf'):
        made.append('swingup_sim.pdf')
    frames = {c: pd.read_csv(args.results / c / 'metrics.csv') for c, _ in CONDITIONS
              if (args.results / c / 'metrics.csv').exists()}
    if frames:
        (args.tables / 'metrics.tex').write_text(metrics_table(frames))
        made.append('metrics.tex')
    print('wrote:', ', '.join(made) or 'nothing (no inputs found)')
    return made


if __name__ == '__main__':
    main()
