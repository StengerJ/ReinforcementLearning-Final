import ast
import csv
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))   # repo root: the hardware client files

from rl.export import export_actor  # noqa: E402
from rl.sac import SACAgent  # noqa: E402


def actor(tmp_path):
    path = tmp_path / 'sac_actor.json'
    export_actor(SACAgent(torch.device('cpu')), path, dict(period=10, history=2))
    return path


class FakeConnection:
    sent = []
    arm_out_at = None

    def __init__(self, ip, port=5005):
        self.n = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def receive(self):
        self.n += 1
        theta = 3.2 if FakeConnection.arm_out_at and self.n >= FakeConnection.arm_out_at else 0.01 * self.n
        alpha = math.radians(170) if self.n < 20 else math.radians(10)
        return dict(theta=theta, theta_dot=0.1, alpha=alpha, alpha_dot=0.5, time_s=0.002 * self.n,
                    dt=0.002, measurement_dt=0.002, new_sample=self.n % 5 != 0, sample_id=self.n,
                    applied_voltage=0.0, voltage_limit=15.0 if self.n < 20 else 10.0,
                    upright_seen=self.n >= 20, command_age_s=0.004)

    def send_voltage(self, v):
        assert math.isfinite(v)
        FakeConnection.sent.append(v)


@pytest.fixture
def client(monkeypatch, tmp_path):
    import student_client
    monkeypatch.setattr(student_client, 'QubeConnection', FakeConnection)
    monkeypatch.chdir(tmp_path)
    FakeConnection.sent, FakeConnection.arm_out_at = [], None
    return student_client


def read_log(tmp_path):
    logs = list(tmp_path.glob('student_run_*.csv'))
    assert len(logs) == 1
    with open(logs[0]) as handle:
        return list(csv.DictReader(handle))


def test_client_runs_with_fake_connection(client, tmp_path):
    client.main(['--duration', '0.2', '--model', str(actor(tmp_path))])
    assert len(FakeConnection.sent) > 20
    rows = read_log(tmp_path)
    assert list(rows[0]) == list(client.COLUMNS)
    assert set(client.COLUMNS) >= {'client_elapsed_s', 'sample_id', 'server_time_s', 'theta', 'theta_dot', 'alpha',
                                   'alpha_dot', 'action', 'voltage_sent', 'applied_voltage', 'voltage_limit',
                                   'command_age_s', 'new_sample'}
    assert all(abs(float(r['voltage_sent'])) <= float(r['voltage_limit']) for r in rows)


def test_client_arm_guard_stops_with_zero_volts(client, tmp_path):
    FakeConnection.arm_out_at = 5
    client.main(['--duration', '5', '--model', str(actor(tmp_path))])
    assert FakeConnection.sent[-1] == 0.0
    assert len(FakeConnection.sent) == 5            # four control samples, then 0 V and stop
    assert read_log(tmp_path)[-1]['voltage_sent'] == '0.0'


def test_client_baseline_option(client, tmp_path):
    client.main(['--duration', '0.2', '--baseline'])
    assert len(FakeConnection.sent) > 20
    assert list(tmp_path.glob('student_run_baseline_*.csv'))


def test_client_rejects_model_with_other_inputs(client, tmp_path):
    path = tmp_path / 'old.json'
    export_actor(SACAgent(torch.device('cpu'), obs_dim=4, obs_scale=[1, 10, 0.3, 10],
                          obs_order=['theta', 'theta_dot', 'alpha', 'alpha_dot']), path)
    with pytest.raises(ValueError):
        client.main(['--duration', '0.1', '--model', str(path)])


def test_root_client_files_match_sources():
    for src, dst in [('rl/pure_policy.py', 'pure_policy.py'), ('rl/controllers.py', 'qube_controllers.py')]:
        assert (ROOT / src).read_bytes() == (ROOT.parent / dst).read_bytes(), dst
    assert (ROOT / 'models' / 'sac_actor.json').read_bytes() == \
        (ROOT.parent / 'client_models' / 'sac_actor.json').read_bytes()


def test_root_client_is_stdlib_only():
    src = (ROOT.parent / 'student_client.py').read_text()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or '').split('.')[0])
    assert mods <= {'argparse', 'csv', 'json', 'math', 'os', 'time', 'qube_connection', 'qube_controllers',
                    'pure_policy'}


def test_stdlib_wrap_matches_simulator_wrap():
    import numpy as np
    from qube_sim import wrap as sim_wrap
    from rl.controllers import wrap as client_wrap
    for a in np.linspace(-20.0, 20.0, 401):
        assert client_wrap(float(a)) == pytest.approx(float(sim_wrap(a)), abs=1e-12)


def test_student_policy_runs_in_run_sim(tmp_path, monkeypatch):
    import run_sim
    import student_policy
    monkeypatch.setattr(student_policy, 'MODEL_DIR', tmp_path)
    actor(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['run_sim.py', '--policy', 'student', '--seed', '1', '--duration', '0.2',
                                      '--output', str(tmp_path / 'out')])
    run_sim.main()
    assert any((tmp_path / 'out').iterdir())
