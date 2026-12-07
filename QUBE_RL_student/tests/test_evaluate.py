import math

import pandas as pd
import pytest
import torch

import evaluate
from rl.export import export_actor
from rl.sac import SACAgent


def test_group_label_pools_seeds():
    assert evaluate.group_label('sac_delay_s2') == 'sac_delay'
    assert evaluate.group_label('sac_nodelay_s0') == 'sac_nodelay'
    assert evaluate.group_label('baseline') == 'baseline'


def test_select_actor_prefers_success_then_speed():
    df = pd.DataFrame([
        dict(controller='sac_delay_s0', delay_ms=0, success=1.0, time_to_upright_s=2.0),
        dict(controller='sac_delay_s0', delay_ms=40, success=0.5, time_to_upright_s=3.0),
        dict(controller='sac_delay_s1', delay_ms=0, success=1.0, time_to_upright_s=1.5),
        dict(controller='sac_delay_s1', delay_ms=40, success=0.9, time_to_upright_s=2.5),
        dict(controller='sac_delay_s2', delay_ms=0, success=1.0, time_to_upright_s=1.0),
        dict(controller='sac_delay_s2', delay_ms=40, success=0.9, time_to_upright_s=2.0),
        dict(controller='sac_delay_s2', delay_ms=60, success=0.0, time_to_upright_s=math.nan),  # outside band
        dict(controller='sac_nodelay_s0', delay_ms=0, success=1.0, time_to_upright_s=0.5),
    ])
    assert evaluate.select_actor(df, group='sac_delay', max_delay_ms=40) == 'sac_delay_s2'


def test_parse_controller_specs(tmp_path):
    export_actor(SACAgent(torch.device('cpu')), tmp_path / 'a.json', dict(period=10, history=2))
    specs = evaluate.parse_controllers(['baseline', f'sac_delay_s0={tmp_path / "a.json"}'])
    assert [s[0] for s in specs] == ['baseline', 'sac_delay_s0']
    ctrl = evaluate.make_controller(specs[1])
    assert ctrl.period == 10 and ctrl.history == 2


def test_evaluate_cli_writes_outputs(tmp_path):
    out = tmp_path / 'ev'
    evaluate.main(['--controllers', 'baseline', '--delays-ms', '0', '20', '--seeds', '100-101',
                   '--duration', '1.0', '--workers', '1', '--out', str(out)])
    metrics = pd.read_csv(out / 'metrics.csv')
    assert len(metrics) == 4
    assert {'controller', 'group', 'seed', 'delay_ms', 'success', 'time_to_upright_s', 'rms_alpha_last5_deg',
            'rms_voltage', 'max_theta_deg', 'reason'} <= set(metrics.columns)
    summary = pd.read_csv(out / 'summary.csv')
    assert list(summary.delay_ms) == [0, 20] and set(summary.group) == {'baseline'}
    assert {'success', 'success_std', 'n_success', 'n', 'time_to_upright_s', 'time_to_upright_s_std'} <= set(summary.columns)
    assert (out / 'summary_per_seed.csv').exists()
    for d in (0, 20):
        traj = pd.read_csv(out / f'traj_baseline_{d}ms.csv')
        assert {'t', 'alpha', 'theta', 'voltage_cmd', 'voltage_applied', 'voltage_limit'} <= set(traj.columns)
        assert len(traj) == 500


def test_all_controllers_see_same_starts(tmp_path):
    export_actor(SACAgent(torch.device('cpu')), tmp_path / 'a.json', dict(period=10, history=2))
    out = tmp_path / 'ev'
    evaluate.main(['--controllers', 'baseline', f'x_s0={tmp_path / "a.json"}', '--delays-ms', '0', '10',
                   '--seeds', '100', '--duration', '0.1', '--workers', '1', '--out', str(out)])
    first = [pd.read_csv(out / f'traj_{c}_{d}ms.csv').iloc[0][['theta', 'alpha']].tolist()
             for c in ('baseline', 'x_s0') for d in (0, 10)]
    assert all(row == pytest.approx(first[0]) for row in first)


def test_delays_must_be_even(tmp_path):
    with pytest.raises(SystemExit):
        evaluate.main(['--controllers', 'baseline', '--delays-ms', '5', '--out', str(tmp_path / 'x')])
