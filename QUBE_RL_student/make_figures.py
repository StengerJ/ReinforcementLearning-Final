"""Report figures and the metrics table, from the committed results/ only.

    python make_figures.py --results results --out ../report

Writes <out>/figures/{trajectories,delay_sweep,training_curves}.pdf, the data
behind each plot as <out>/figures/data/<figure>.csv, and <out>/tables/metrics.tex.
The deployed actor's label is read from results/selection/chosen.txt.
"""
import argparse
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluate import select_actor  # noqa: E402

# Categorical slots 1-3 of the validated reference palette, fixed per controller.
# Contrast vs white is below 3:1 for slots 2-3, so every figure also carries a
# legend, a distinct line style per controller and its data CSV.
COLORS = {'baseline': '#257de0', 'sac_nodelay': '#f47230', 'sac_delay': '#00b894'}
STYLES = {'baseline': '-', 'sac_nodelay': '--', 'sac_delay': '-'}
NAMES = {'baseline': 'Energy swing-up + LQR (retuned)', 'sac_nodelay': 'SAC, trained without delay',
         'sac_delay': 'SAC, trained with 0-40 ms delay'}
GROUPS = ('baseline', 'sac_nodelay', 'sac_delay')
TRAJ_DELAYS = (0, 20, 40, 60)
TABLE_DELAYS = (0, 20, 40, 60)
INK, GRID = '#333333', '#e6e6e6'

plt.rcParams.update({'font.size': 8, 'axes.edgecolor': '#999999', 'axes.labelcolor': INK, 'xtick.color': INK,
                     'ytick.color': INK, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'lines.linewidth': 1.4})


def _group(label):
    return re.sub(r'_s\d+$', '', label)


def _save(fig, out, name, data):
    (out / 'data').mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    data.to_csv(out / 'data' / f'{name}.csv', index=False)
    return f'{name}.pdf'


def trajectory_labels(sweep, deployed):
    per_seed = pd.read_csv(sweep / 'summary_per_seed.csv')
    return {'baseline': 'baseline', 'sac_nodelay': select_actor(per_seed, group='sac_nodelay'), 'sac_delay': deployed}


def trajectories(sweep, deployed, out):
    labels = trajectory_labels(sweep, deployed)
    fig, axes = plt.subplots(2, len(TRAJ_DELAYS), figsize=(7.0, 3.4), sharex=True, sharey='row')
    frames = []
    for j, d in enumerate(TRAJ_DELAYS):
        for group in GROUPS:
            path = sweep / f'traj_{labels[group]}_{d}ms.csv'
            if not path.exists():
                continue
            tr = pd.read_csv(path)
            kw = dict(color=COLORS[group], ls=STYLES[group], label=NAMES[group])
            axes[0, j].plot(tr.t, np.degrees(tr.alpha), **kw)
            axes[1, j].plot(tr.t, tr.voltage_applied, lw=0.9, **kw)
            frames.append(tr[['t', 'alpha', 'voltage_applied']].assign(controller=labels[group], group=group,
                                                                        delay_ms=d))
        axes[0, j].set_title(f'{d} ms delay', color=INK)
        axes[1, j].set_xlabel('time [s]')
    axes[0, 0].set_ylabel(r'pendulum angle $\alpha$ [deg]')
    axes[1, 0].set_ylabel('applied voltage [V]')
    axes[0, 0].set_yticks([-180, -90, 0, 90, 180])
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return _save(fig, out, 'trajectories', pd.concat(frames, ignore_index=True))


def sweep_data(sweep):
    per_seed = pd.read_csv(sweep / 'summary_per_seed.csv')
    per_seed['group'] = per_seed.controller.map(_group)
    g = per_seed.groupby(['group', 'delay_ms'])
    data = g.agg(success_mean=('success', 'mean'), success_std=('success', lambda s: s.std(ddof=0)),
                 t_up_mean=('time_to_upright_s', 'mean'), t_up_std=('time_to_upright_s', lambda s: s.std(ddof=0)),
                 n_seeds=('controller', 'nunique')).reset_index()
    return data


def delay_sweep(sweep, out):
    data = sweep_data(sweep)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for group in GROUPS:
        d = data[data.group == group].sort_values('delay_ms')
        if d.empty:
            continue
        kw = dict(color=COLORS[group], ls=STYLES[group], marker='o', ms=4, label=NAMES[group])
        ax1.plot(d.delay_ms, 100 * d.success_mean, **kw)
        ax2.plot(d.delay_ms, d.t_up_mean, **kw)
        if d.n_seeds.max() > 1:
            ax1.fill_between(d.delay_ms, 100 * (d.success_mean - d.success_std),
                             100 * (d.success_mean + d.success_std), color=COLORS[group], alpha=0.15, lw=0)
            ax2.fill_between(d.delay_ms, d.t_up_mean - d.t_up_std, d.t_up_mean + d.t_up_std,
                             color=COLORS[group], alpha=0.15, lw=0)
    for ax in (ax1, ax2):
        ax.axvspan(40, data.delay_ms.max() + 2, color='#f2f2f2', lw=0, zorder=0)
        ax.set_xlabel('loop delay [ms]  (shaded: beyond the 0-40 ms training range)')
    ax1.set_ylabel('success rate [%]')
    ax1.set_ylim(-3, 103)
    ax2.set_ylabel('time to upright [s] (successful runs)')
    handles, names = ax1.get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(fig, out, 'delay_sweep', data)


def training_data(training):
    frames = []
    for run in sorted(p for p in training.iterdir() if p.is_dir() and (p / 'eval_log.csv').exists()):
        group = _group(run.name)
        if group not in GROUPS:
            continue
        log = pd.read_csv(run / 'eval_log.csv')
        frames.append(log.groupby('step', as_index=False)[['mean_return', 'success_rate']].mean()
                      .assign(group=group, run=run.name))
    return pd.concat(frames, ignore_index=True)


def training_curves(training, out):
    data = training_data(training)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for group in GROUPS[1:]:
        d = data[data.group == group]
        if d.empty:
            continue
        stats = d.groupby('step').agg(r=('mean_return', 'mean'), r_sd=('mean_return', lambda s: s.std(ddof=0)),
                                      s=('success_rate', 'mean'), s_sd=('success_rate', lambda s: s.std(ddof=0)))
        kw = dict(color=COLORS[group], ls=STYLES[group], label=NAMES[group] + f' ({d.run.nunique()} seeds)')
        ax1.plot(stats.index / 1e3, stats.r, **kw)
        ax1.fill_between(stats.index / 1e3, stats.r - stats.r_sd, stats.r + stats.r_sd, color=COLORS[group],
                         alpha=0.15, lw=0)
        ax2.plot(stats.index / 1e3, 100 * stats.s, **kw)
        ax2.fill_between(stats.index / 1e3, 100 * (stats.s - stats.s_sd), 100 * (stats.s + stats.s_sd),
                         color=COLORS[group], alpha=0.15, lw=0)
    ax1.set_ylabel('eval return (mean over eval delays)')
    ax2.set_ylabel('eval success [%]')
    ax2.set_ylim(-3, 103)
    for ax in (ax1, ax2):
        ax.set_xlabel('training decisions [thousands]  (20 ms each)')
    handles, names = ax1.get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _save(fig, out, 'training_curves', data)


def metrics_table(summary, delays=TABLE_DELAYS):
    def cell(row):
        if row is None:
            return '--'
        t = '--' if row.time_to_upright_s is None or math.isnan(row.time_to_upright_s) else \
            f'{row.time_to_upright_s:.2f}'
        return f'{100 * row.success:.0f} / {t}'

    lines = [r'\begin{tabular}{l' + 'c' * len(delays) + '}', r'\toprule',
             'Controller & ' + ' & '.join(f'{d} ms' for d in delays) + r' \\', r'\midrule']
    for group in GROUPS:
        rows = summary[summary.group == group]
        if rows.empty:
            continue
        cells = []
        for d in delays:
            r = rows[rows.delay_ms == d]
            cells.append(cell(None if r.empty else r.iloc[0]))
        lines.append(NAMES[group].replace('Energy swing-up + LQR (retuned)', 'Baseline (energy + LQR)')
                     + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    ap.add_argument('--results', type=Path, default=here / 'results')
    ap.add_argument('--out', type=Path, default=here.parent / 'report')
    args = ap.parse_args(argv)
    sweep, figs, tables = args.results / 'sweep', args.out / 'figures', args.out / 'tables'
    figs.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    deployed = (args.results / 'selection' / 'chosen.txt').read_text().splitlines()[0].strip()
    made = [trajectories(sweep, deployed, figs), delay_sweep(sweep, figs),
            training_curves(args.results / 'training', figs)]
    (tables / 'metrics.tex').write_text(metrics_table(pd.read_csv(sweep / 'summary.csv')))
    made.append('metrics.tex')
    print('wrote', ', '.join(made))
    return made


if __name__ == '__main__':
    main()
