import csv

import evaluate
import make_figures


def _fake_run(path, returns):
    path.mkdir(parents=True)
    with open(path / 'eval_log.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'mean_return', 'success_rate', 'mean_survival_s', 'wall_s'])
        for i, r in enumerate(returns):
            w.writerow([(i + 1) * 25000, r, float(r > -5), 10.0 if r > -5 else 1.0, i])


def test_make_figures_writes_pdfs_and_table(tmp_path):
    runs, results = tmp_path / 'runs', tmp_path / 'results'
    for algo in ('ddpg', 'sac', 'sac_theta0.5'):
        for s in range(2):
            _fake_run(runs / f'{algo}_s{s}', [-10.0, -1.0, -0.5])
    _fake_run(runs / 'k1_baseline' / 'sac_s0', [-10.0, -10.0])
    evaluate.main(['--controllers', 'zero', 'lqr', '--seeds', '100-101', '--duration', '0.5',
                   '--out', str(results / 'main')])
    figs, tables = tmp_path / 'fig', tmp_path / 'tab'
    made = make_figures.main(['--runs', str(runs), '--results', str(results),
                              '--figures', str(figs), '--tables', str(tables)])
    assert (figs / 'training_curves.pdf').stat().st_size > 0
    assert (figs / 'trajectories.pdf').stat().st_size > 0
    assert 'training_curves.pdf' in made and 'trajectories.pdf' in made
    tex = (tables / 'metrics.tex').read_text()
    assert r'\begin{tabular}' in tex and 'LQR' in tex and 'Zero' in tex


def test_metrics_table_formats_mean_and_std():
    import pandas as pd
    df = pd.DataFrame({'controller': ['lqr', 'lqr'], 'success': [True, False],
                       'survival_s': [10.0, 4.0], 'return': [-1.0, -3.0],
                       'rms_alpha_deg': [1.0, 3.0], 'rms_theta_deg': [2.0, 2.0],
                       'rms_voltage': [0.5, 0.5], 'max_voltage': [1.0, 1.0]})
    tex = make_figures.metrics_table({'main': df})
    assert '50\\%' in tex          # success rate 1 of 2
    assert '7.00 $\\pm$ 4.24' in tex  # survival mean +/- sample std


def test_ablation_rows_group_seeds_by_method():
    import pandas as pd
    df = pd.DataFrame({'controller': ['sac_narrow_s0', 'sac_narrow_s1', 'sac_theta0.5_s0'], 'success': [True] * 3,
                       'survival_s': [10.0] * 3, 'return': [-1.0, -3.0, -0.5], 'rms_alpha_deg': [1.0] * 3,
                       'rms_theta_deg': [2.0] * 3, 'rms_voltage': [0.5] * 3, 'max_voltage': [1.0] * 3})
    tex = make_figures.metrics_table({'ablation': df})
    assert r'-2.00 $\pm$ 1.41' in tex           # sac_narrow_s0 and _s1 pooled
    assert 'sac_narrow_s0' not in tex and r'SAC ($\theta$ weight 0.5)' in tex
    assert r'SAC ($\theta$ weight 0.05)' in tex
