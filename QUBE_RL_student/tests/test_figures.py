import math

import numpy as np
import pandas as pd

import make_figures

DELAYS = [0, 10, 20, 30, 40, 50, 60]
LABELS = ['baseline', 'sac_nodelay_s0', 'sac_nodelay_s1', 'sac_delay_s0', 'sac_delay_s1']


def fake_results(root):
    sweep = root / 'sweep'
    sweep.mkdir(parents=True)
    rows = []
    for label in LABELS:
        for d in DELAYS:
            ok = max(0.0, 1.0 - d / (20.0 if 'delay_s' not in label else 80.0))
            rows.append(dict(controller=label, delay_ms=d, success=ok,
                             time_to_upright_s=1.5 + d / 100 if ok > 0 else math.nan))
            t = np.arange(50) * 0.002
            pd.DataFrame(dict(t=t, alpha=np.pi * np.exp(-t), theta=0.1 * t, voltage_cmd=np.sin(t),
                              voltage_applied=np.sin(t), voltage_limit=np.full(50, 15.0))).to_csv(
                sweep / f'traj_{label}_{d}ms.csv', index=False)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(sweep / 'summary_per_seed.csv', index=False)
    summary = (per_seed.assign(group=per_seed.controller.str.replace(r'_s\d+$', '', regex=True))
               .groupby(['group', 'delay_ms'], sort=False)[['success', 'time_to_upright_s']].mean().reset_index())
    summary.to_csv(sweep / 'summary.csv', index=False)
    (root / 'selection').mkdir()
    (root / 'selection' / 'chosen.txt').write_text('sac_delay_s1\nreason: test\n')
    for group in ('sac_nodelay', 'sac_delay'):
        for s in range(2):
            run = root / 'training' / f'{group}_s{s}'
            run.mkdir(parents=True)
            delays = [0] if group == 'sac_nodelay' else [0, 40]
            pd.DataFrame([dict(step=step, delay_ms=d, mean_return=step / 1000 - d / 100, success_rate=step / 3000,
                               wall_s=step) for step in (1000, 2000, 3000) for d in delays]).to_csv(
                run / 'eval_log.csv', index=False)


def test_make_figures_writes_pdfs_tables_and_data(tmp_path):
    fake_results(tmp_path / 'results')
    made = make_figures.main(['--results', str(tmp_path / 'results'), '--out', str(tmp_path / 'report')])
    for name in ('trajectories', 'delay_sweep', 'training_curves'):
        assert (tmp_path / 'report' / 'figures' / f'{name}.pdf').stat().st_size > 0
        assert (tmp_path / 'report' / 'figures' / 'data' / f'{name}.csv').stat().st_size > 0
        assert f'{name}.pdf' in made
    tex = (tmp_path / 'report' / 'tables' / 'metrics.tex').read_text()
    assert r'\begin{tabular}' in tex and 'Baseline' in tex


def test_metrics_table_formats_cells():
    summary = pd.DataFrame([
        dict(group='baseline', delay_ms=0, success=1.0, time_to_upright_s=1.76),
        dict(group='baseline', delay_ms=20, success=0.0, time_to_upright_s=math.nan),
        dict(group='sac_delay', delay_ms=0, success=0.9667, time_to_upright_s=1.42),
        dict(group='sac_delay', delay_ms=20, success=0.5, time_to_upright_s=2.0),
    ])
    tex = make_figures.metrics_table(summary, delays=(0, 20))
    assert '97 / 1.42' in tex and '100 / 1.76' in tex and r'0 / --' in tex


def test_sweep_data_is_per_seed_and_marks_the_deployed_actor(tmp_path):
    fake_results(tmp_path / 'results')
    make_figures.main(['--results', str(tmp_path / 'results'), '--out', str(tmp_path / 'report')])
    data = pd.read_csv(tmp_path / 'report' / 'figures' / 'data' / 'delay_sweep.csv')
    assert {'controller', 'group', 'delay_ms', 'success', 'time_to_upright_s', 'deployed'} <= set(data.columns)
    assert len(data) == len(LABELS) * len(DELAYS)
    assert set(data[data.deployed].controller) == {'sac_delay_s1'}


def test_metrics_table_adds_a_row_for_the_deployed_seed():
    summary = pd.DataFrame([dict(group='sac_delay', delay_ms=0, success=1 / 3, time_to_upright_s=0.55)])
    per_seed = pd.DataFrame([dict(controller='sac_delay_s0', delay_ms=0, success=1.0, time_to_upright_s=0.55),
                             dict(controller='sac_delay_s1', delay_ms=0, success=0.0, time_to_upright_s=math.nan)])
    tex = make_figures.metrics_table(summary, delays=(0,), per_seed=per_seed, deployed='sac_delay_s0')
    assert '33 / 0.55' in tex
    assert 'deployed seed' in tex and '100 / 0.55' in tex


def test_training_data_keeps_each_seed(tmp_path):
    fake_results(tmp_path / 'results')
    data = make_figures.training_data(tmp_path / 'results' / 'training')
    assert data.run.nunique() == 4 and set(data.group) == {'sac_nodelay', 'sac_delay'}
