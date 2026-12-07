import math

import numpy as np
import pandas as pd
import torch

import compare_hardware
from rl.export import export_actor
from rl.sac import SACAgent


def hardware_csv(path, n=300, age=0.012):
    t = np.arange(n) * 0.002
    pd.DataFrame(dict(client_elapsed_s=t, sample_id=np.arange(1, n + 1), server_time_s=t,
                      theta=0.01 * np.sin(t), theta_dot=0.0, alpha=np.pi - 0.05 + 0.0 * t, alpha_dot=0.0,
                      action=0.0, voltage_sent=0.0, applied_voltage=np.sin(t), voltage_limit=15.0,
                      command_age_s=age, new_sample=1)).to_csv(path, index=False)
    return path


def test_compare_estimates_delay_from_command_age(tmp_path):
    run = pd.read_csv(hardware_csv(tmp_path / 'run.csv', age=0.012))
    assert compare_hardware.estimate_delay_ms(run) == 12
    run['command_age_s'] = 0.0131
    assert compare_hardware.estimate_delay_ms(run) == 14          # rounded to the 2 ms rig step
    run['command_age_s'] = math.nan
    assert compare_hardware.estimate_delay_ms(run) == 0


def test_compare_writes_figure(tmp_path):
    path = hardware_csv(tmp_path / 'student_run_sac_x.csv')
    model = tmp_path / 'a.json'
    export_actor(SACAgent(torch.device('cpu')), model, dict(period=10, history=2))
    d = compare_hardware.main(['--csv', str(path), '--model', str(model)])
    assert d == 12
    assert (tmp_path / 'student_run_sac_x_compare.pdf').stat().st_size > 0
    data = pd.read_csv(tmp_path / 'student_run_sac_x_compare.csv')
    assert set(data.source) == {'hardware', 'simulation'}
    sim = data[data.source == 'simulation']
    # same start, up to one simulated encoder count (2*pi/2048)
    assert abs(sim.alpha.iloc[0] - data[data.source == 'hardware'].alpha.iloc[0]) <= 2 * math.pi / 2048
