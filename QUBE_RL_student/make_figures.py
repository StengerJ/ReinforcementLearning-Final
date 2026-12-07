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
TABLE_DELAYS = (0, 10, 20, 30, 40, 60)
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


def sweep_data(sweep, deployed):
    per_seed = pd.read_csv(sweep / 'summary_per_seed.csv')
    per_seed['group'] = per_seed.controller.map(_group)
    per_seed['deployed'] = per_seed.controller == deployed
    return per_seed[['controller', 'group', 'delay_ms', 'success', 'time_to_upright_s', 'deployed']]


def delay_sweep(sweep, deployed, out):
    """One line per trained seed: the delay-trained seeds are bimodal, so a mean +- std band would mislead."""
    data = sweep_data(sweep, deployed)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for group in GROUPS:
        g = data[data.group == group]
        labelled = False
        for label, d in g.groupby('controller'):
            d = d.sort_values('delay_ms')
            main = group == 'baseline' or label == deployed
            name = NAMES[group] + (' (deployed seed)' if label == deployed else '')
            kw = dict(color=COLORS[group], ls=STYLES[group], marker='o', ms=4 if main else 2.5,
                      lw=1.6 if main else 0.9, alpha=1.0 if main else 0.6)
            show = main or not labelled
            ax1.plot(d.delay_ms, 100 * d.success, label=(name if main else NAMES[group] + (' (other seeds)' if deployed in set(g.controller) else ' (each seed)'))
                     if show else None, **kw)
            ax2.plot(d.delay_ms, d.time_to_upright_s, **kw)
            labelled = labelled or not main
    for ax in (ax1, ax2):
        ax.axvspan(40, data.delay_ms.max() + 2, color='#f2f2f2', lw=0, zorder=0)
        ax.set_xlabel('loop delay [ms]')
        ax.set_xticks(sorted(data.delay_ms.unique()))
    ax1.set_ylabel('success rate [%]')
    ax1.set_ylim(-3, 103)
    ax2.set_ylabel('time to upright [s]')
    handles, names = ax1.get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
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
        for i, (run, r) in enumerate(d.groupby('run')):
            kw = dict(color=COLORS[group], ls=STYLES[group], lw=1.1,
                      label=NAMES[group] + f' ({d.run.nunique()} seeds)' if i == 0 else None)
            ax1.plot(r.step / 1e3, r.mean_return, **kw)
            ax2.plot(r.step / 1e3, 100 * r.success_rate, **kw)
    ax1.set_ylabel('eval return')
    ax2.set_ylabel('eval success [%]')
    ax2.set_ylim(-3, 103)
    for ax in (ax1, ax2):
        ax.set_xlabel('training decisions [thousands]')
    handles, names = ax1.get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _save(fig, out, 'training_curves', data)


def metrics_table(summary, delays=TABLE_DELAYS, per_seed=None, deployed=None):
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
    if per_seed is not None and deployed is not None:
        rows = per_seed[per_seed.controller == deployed]
        cells = [cell(None if rows[rows.delay_ms == d].empty else rows[rows.delay_ms == d].iloc[0]) for d in delays]
        name = deployed.replace('_', r'\_')
        lines.append(rf'\quad deployed seed ({name}) & ' + ' & '.join(cells) + r' \\')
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
    made = [trajectories(sweep, deployed, figs), delay_sweep(sweep, deployed, figs),
            training_curves(args.results / 'training', figs)]
    (tables / 'metrics.tex').write_text(metrics_table(pd.read_csv(sweep / 'summary.csv'),
                                                     per_seed=pd.read_csv(sweep / 'summary_per_seed.csv'),
                                                     deployed=deployed))
    made.append('metrics.tex')
    print('wrote', ', '.join(made))
    return made


if __name__ == '__main__':
    main()
