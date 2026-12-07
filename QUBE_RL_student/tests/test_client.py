import csv
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
from rl.modes import ModeController  # noqa: E402


class FixedPolicy:
    def __init__(self, a):
        self.a = a

    def act(self, obs):
        return self.a


def test_modes_swing_balance_fallen_sequence():
    mc = ModeController(FixedPolicy(0.5))
    _, mode = mc.step(0.0, 0.0, math.radians(170), 1.0, 15.0)
    assert mode == 'swing'
    v, mode = mc.step(0.0, 0.0, math.radians(15), 0.0, 10.0)
    assert mode == 'balance' and v == pytest.approx(7.5)
    v, mode = mc.step(0.0, 0.0, math.radians(50), 0.0, 10.0)
    assert mode == 'fallen' and v == 0.0
    v, mode = mc.step(0.0, 0.0, math.radians(10), 0.0, 10.0)
    assert mode == 'fallen' and v == 0.0      # latched without reswing


def test_reswing_returns_to_swing():
    mc = ModeController(FixedPolicy(0.5), reswing=True)
    mc.step(0.0, 0.0, math.radians(15), 0.0, 10.0)
    _, mode = mc.step(0.0, 0.0, math.radians(50), 0.0, 10.0)
    assert mode == 'swing'


def test_voltage_respects_changing_limit():
    mc = ModeController(FixedPolicy(1.0))
    v1, _ = mc.step(0.0, 0.0, 0.1, 0.0, 15.0)
    v2, _ = mc.step(0.0, 0.0, 0.1, 0.0, 10.0)
    assert v1 == pytest.approx(15.0) and v2 == pytest.approx(10.0)


def test_authority_scales_policy_voltage():
    mc = ModeController(FixedPolicy(1.0), authority=0.5)
    v, _ = mc.step(0.0, 0.0, 0.1, 0.0, 15.0)
    assert v == pytest.approx(7.5)


def test_policy_sees_wrapped_theta_and_given_velocities():
    seen = []

    class Spy:
        def act(self, obs):
            seen.append(list(obs))
            return 0.0

    mc = ModeController(Spy())
    mc.step(2 * math.pi + 0.3, 1.5, 0.1, -2.0, 10.0)
    assert seen[0] == pytest.approx([0.3, 1.5, 0.1, -2.0])


def test_swing_voltage_matches_carter_example():
    # Carter: zero-memory ddt filter on wrapped alpha, first dt = 1/500, rate 100
    mc = ModeController(FixedPolicy(0.0))
    alpha = math.pi - 0.2
    v, mode = mc.step(0.0, 0.0, alpha, 0.0, 15.0)
    a_dt = 100 * 0.002
    alpha_dot = (2 * 100 * alpha) / (2 + a_dt)
    energy = 0.5 * 0.024 * 0.129 ** 2 * alpha_dot ** 2 + 0.024 * 9.81 * 0.129 * (math.cos(alpha) - 1)
    phase = alpha_dot * math.cos(alpha)
    expected = 38.0 * (energy - 0.03) * ((phase > 0) - (phase < 0))
    expected = max(-15.0, min(15.0, expected))
    assert mode == 'swing' and v == pytest.approx(expected)


class FakeConnection:
    sent = []

    def __init__(self, ip, port=5005):
        self.n = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def receive(self):
        self.n += 1
        alpha = math.radians(170) if self.n < 20 else math.radians(10)
        return dict(theta=0.01 * self.n, theta_dot=0.1, alpha=alpha, alpha_dot=0.5, time_s=0.002 * self.n,
                    dt=0.002, measurement_dt=0.002, new_sample=True, sample_id=self.n,
                    applied_voltage=0.0, voltage_limit=15.0 if self.n < 20 else 10.0,
                    upright_seen=self.n >= 20)

    def send_voltage(self, v):
        assert math.isfinite(v)
        FakeConnection.sent.append(v)


def test_client_runs_with_fake_connection(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT.parent))
    import student_client
    monkeypatch.setattr(student_client, 'QubeConnection', FakeConnection)
    monkeypatch.chdir(tmp_path)
    FakeConnection.sent = []
    import torch
    from rl.export import export_actor
    from rl.sac import SACAgent
    export_actor(SACAgent(torch.device('cpu'), obs_dim=4, obs_scale=[1.0, 10.0, 0.3, 10.0], obs_order=['theta', 'theta_dot', 'alpha', 'alpha_dot']), tmp_path / 'sac_actor.json')
    student_client.main(['--algo', 'sac', '--duration', '0.2', '--model', str(tmp_path / 'sac_actor.json')])
    assert len(FakeConnection.sent) > 20
    logs = list(tmp_path.glob('student_run_sac_*.csv'))
    assert len(logs) == 1
    with open(logs[0]) as handle:
        rows = list(csv.DictReader(handle))
    assert {'swing', 'balance'} <= {r['mode'] for r in rows}
    assert all(abs(float(r['voltage_sent'])) <= float(r['voltage_limit']) for r in rows)


def test_root_client_files_match_sources():
    for src, dst in [('rl/pure_policy.py', 'pure_policy.py'), ('rl/modes.py', 'qube_modes.py')]:
        assert (ROOT / src).read_bytes() == (ROOT.parent / dst).read_bytes(), dst


def test_swingup_sim_writes_client_format_csv(tmp_path):
    import torch
    from rl.export import export_actor
    from rl.sac import SACAgent
    import swingup_sim
    sys.path.insert(0, str(ROOT.parent))
    import student_client
    export_actor(SACAgent(torch.device('cpu'), obs_dim=4, obs_scale=[1.0, 10.0, 0.3, 10.0], obs_order=['theta', 'theta_dot', 'alpha', 'alpha_dot']), tmp_path / 'm.json')
    out = tmp_path / 'sim.csv'
    summary = swingup_sim.main(['--algo', 'sac', '--model', str(tmp_path / 'm.json'), '--seed', '0',
                                '--duration', '0.5', '--out', str(out)])
    with open(out) as handle:
        header = next(csv.reader(handle))
    assert tuple(header) == student_client.COLUMNS
    assert summary['mode_at_end'] in ('swing', 'balance', 'fallen')


def test_policy_arm_angle_is_continuous_from_handover_and_guarded_at_pi():
    seen = []

    class Spy:
        def act(self, obs):
            seen.append(obs[0])
            return 0.5

    mc = ModeController(Spy())
    base = 2 * math.pi
    _, mode = mc.step(base - 3.0, 0.0, 0.1, 0.0, 10.0)      # hand-over with arm at -3.0 rad (wrapped)
    assert mode == 'balance' and seen[-1] == pytest.approx(-3.0)
    mc.step(base - 3.1, 0.0, 0.1, 0.0, 10.0)
    assert seen[-1] == pytest.approx(-3.1)                   # no 2*pi jump in the policy input
    v, mode = mc.step(base - 3.2, 0.0, 0.1, 0.0, 10.0)      # past -pi: training would have terminated
    assert mode == 'fallen' and v == 0.0 and mc.fall_reason == 'arm_limit'


def test_stdlib_wrap_matches_simulator_wrap():
    import numpy as np
    from qube_sim import wrap as sim_wrap
    from rl.modes import wrap as client_wrap
    for a in np.linspace(-20.0, 20.0, 401):
        assert client_wrap(float(a)) == pytest.approx(float(sim_wrap(a)), abs=1e-12)
