import csv
import math

import pytest
import torch

from compare_hardware import first_balance_index, load_run, main
from rl.export import export_actor
from rl.sac import SACAgent
from swingup_sim import COLUMNS


def write_run(path, n_swing=30, n_balance=200):
    with open(path, 'w', newline='') as handle:
        w = csv.writer(handle)
        w.writerow(COLUMNS)
        for k in range(n_swing + n_balance):
            mode = 'swing' if k < n_swing else 'balance'
            alpha = 2.5 if k < n_swing else 0.1 * math.exp(-(k - n_swing) / 50)
            w.writerow([k * 0.002, k + 1, k * 0.002, 0.2, 0.0, alpha, -0.5, mode, 0.1, 1.5, 1.5, 10.0, 1])


def test_first_balance_index(tmp_path):
    write_run(tmp_path / 'r.csv')
    run = load_run(tmp_path / 'r.csv')
    assert first_balance_index(run) == 30


def test_compare_writes_figure(tmp_path):
    write_run(tmp_path / 'r.csv')
    export_actor(SACAgent(torch.device('cpu'), obs_dim=4, obs_scale=[1.0, 10.0, 0.3, 10.0], obs_order=['theta', 'theta_dot', 'alpha', 'alpha_dot']), tmp_path / 'm.json')
    out = tmp_path / 'cmp.pdf'
    main(['--csv', str(tmp_path / 'r.csv'), '--algo', 'sac', '--model', str(tmp_path / 'm.json'),
          '--out', str(out)])
    assert out.exists() and out.stat().st_size > 1000


def test_compare_without_balance_raises(tmp_path):
    write_run(tmp_path / 'r.csv', n_swing=50, n_balance=0)
    with pytest.raises(ValueError, match='balance'):
        first_balance_index(load_run(tmp_path / 'r.csv'))


def test_hardware_arm_angle_is_continuous_like_the_client_policy_input(tmp_path):
    from compare_hardware import hardware_segment
    path = tmp_path / 'r.csv'
    with open(path, 'w', newline='') as handle:
        w = csv.writer(handle)
        w.writerow(COLUMNS)
        for k in range(40):
            mode = 'swing' if k < 10 else 'balance'
            theta = 2 * math.pi + 3.0 + 0.01 * k        # crosses +pi (wrapped) during balance
            w.writerow([k * 0.002, k + 1, k * 0.002, theta, 0.0, 0.05, 0.0, mode, 0.0, 0.0, 0.0, 10.0, 1])
    t, theta_arm, start = hardware_segment(load_run(path))
    assert start[0] == pytest.approx(3.1)                  # wrap(theta) at hand-over
    assert theta_arm[0] == pytest.approx(3.1) and theta_arm[-1] == pytest.approx(3.39)
    assert max(abs(d) for d in (theta_arm[1:] - theta_arm[:-1])) < 0.02   # no 2*pi jump
    assert t[0] == 0.0 and len(t) == 30
