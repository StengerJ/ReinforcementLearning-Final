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
    export_actor(SACAgent(torch.device('cpu')), 'sac', tmp_path / 'm.json')
    out = tmp_path / 'cmp.pdf'
    main(['--csv', str(tmp_path / 'r.csv'), '--algo', 'sac', '--model', str(tmp_path / 'm.json'),
          '--out', str(out)])
    assert out.exists() and out.stat().st_size > 1000


def test_compare_without_balance_raises(tmp_path):
    write_run(tmp_path / 'r.csv', n_swing=50, n_balance=0)
    with pytest.raises(ValueError, match='balance'):
        first_balance_index(load_run(tmp_path / 'r.csv'))
