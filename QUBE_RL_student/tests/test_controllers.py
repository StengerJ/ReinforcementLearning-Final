import ast
import math
from pathlib import Path

import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root: supplied qube_connection.py
import qube_sim  # noqa: E402
from rl import controllers
from rl.controllers import (BASELINE, CARTER, FEATURE_ORDER, FEATURE_SCALE, BaselineController,
                            SacController, features)


def meas(theta=0.0, theta_dot=0.0, alpha=math.pi - 0.1, alpha_dot=0.0, limit=15.0, new=True):
    return dict(theta=theta, theta_dot=theta_dot, alpha=alpha, alpha_dot=alpha_dot,
                voltage_limit=limit, new_sample=new)


class StubPolicy:
    """Records every input; returns a fixed sequence of actions."""

    def __init__(self, actions=(0.1, -0.2, 0.3, -0.4, 0.5)):
        self.actions = list(actions)
        self.inputs = []

    @property
    def calls(self):
        return len(self.inputs)

    def act(self, obs):
        self.inputs.append(list(obs))
        return self.actions[(self.calls - 1) % len(self.actions)]


def test_feature_constants():
    assert FEATURE_ORDER == ['theta', 'theta_dot', 'sin_alpha', 'cos_alpha', 'alpha_dot', 'action_1', 'action_2']
    assert FEATURE_SCALE == [1.0, 10.0, 1.0, 1.0, 10.0, 1.0, 1.0]


def test_features_values():
    f = features(meas(theta=0.2, theta_dot=-1.0, alpha=math.pi / 2, alpha_dot=3.0), [0.1, -0.2])
    assert f[:3] == pytest.approx([0.2, -1.0, 1.0])
    assert f[3] == pytest.approx(0.0, abs=1e-12)
    assert f[4:] == pytest.approx([3.0, 0.1, -0.2])


def test_sac_controller_holds_for_period():
    pol = StubPolicy()
    ctrl = SacController(pol, period=10, history=2)
    volts = [ctrl.step(meas()) for _ in range(25)]
    assert pol.calls == 3                      # decisions at samples 0, 10, 20
    assert volts[0] == volts[9] == pytest.approx(15 * 0.1)
    assert volts[10] == pytest.approx(15 * -0.2)
    assert volts[24] == pytest.approx(15 * 0.3)
    assert ctrl.last_action == pytest.approx(0.3)


def test_sac_controller_history_newest_first():
    pol = StubPolicy()
    ctrl = SacController(pol, period=10, history=2)
    for _ in range(21):
        ctrl.step(meas())
    assert pol.inputs[0][5:] == [0.0, 0.0]
    assert pol.inputs[1][5:] == pytest.approx([0.1, 0.0])
    assert pol.inputs[2][5:] == pytest.approx([-0.2, 0.1])


def test_sac_controller_ignores_repeated_samples():
    pol = StubPolicy()
    ctrl = SacController(pol, period=10, history=2)
    for _ in range(10):
        assert ctrl.step(meas(new=True)) == pytest.approx(1.5)
        assert ctrl.step(meas(new=False)) == pytest.approx(1.5)
    assert pol.calls == 1


def test_sac_controller_decides_every_10_server_samples_when_packets_are_dropped():
    pol = StubPolicy()
    ctrl = SacController(pol, period=10, history=2)
    decided = []
    for sid in [1, 2, 3, 7, 8, 11, 12, 13, 30, 31]:       # Wi-Fi bunching: only the newest packet is kept
        before = pol.calls
        ctrl.step(dict(meas(), sample_id=sid))
        if pol.calls > before:
            decided.append(sid)
    assert decided == [1, 11, 30]                          # 20 ms of server time between decisions, not 10 packets


def test_controllers_reset_clears_history():
    pol = StubPolicy()
    ctrl = SacController(pol, period=10, history=2)
    for _ in range(15):
        ctrl.step(meas())
    ctrl.reset()
    ctrl.step(meas())
    assert pol.calls == 3 and pol.inputs[-1][5:] == [0.0, 0.0]


def _carter_swing(alpha, alpha_dot, target=0.03, mu=38.0, limit=37.5):
    energy = 0.5 * 0.024 * 0.129 ** 2 * alpha_dot ** 2 + 0.024 * 9.81 * 0.129 * (math.cos(alpha) - 1)
    phase = alpha_dot * math.cos(alpha)
    v = mu * (energy - target) * ((phase > 0) - (phase < 0))
    return max(-limit, min(limit, v))


def test_baseline_swing_matches_carter_formula():
    # Carter: zero-memory ddt filter on wrapped alpha, first dt = 1/500, rate 100
    ctrl = BaselineController(**CARTER)
    alpha = math.pi - 0.2
    v = ctrl.step(meas(alpha=alpha))
    alpha_dot = (2 * 100 * alpha) / (2 + 100 * 0.002)
    assert ctrl.mode == 'swing'
    assert v == pytest.approx(_carter_swing(alpha, alpha_dot))


def test_baseline_captures_and_uses_lqr():
    ctrl = BaselineController(**CARTER)
    ctrl.step(meas(theta=2 * math.pi + 0.05, alpha=math.radians(15)))   # capture: offset = 2*pi
    a = math.radians(15.5)
    v = ctrl.step(meas(theta=2 * math.pi + 0.1, alpha=a))
    assert ctrl.mode == 'balance'
    th_dot, al_dot = ctrl.theta_memory[1], ctrl.alpha_memory[1]
    expected = -sum(k * x for k, x in zip(controllers.K, (0.1, th_dot, a, al_dot)))
    assert v == pytest.approx(expected)


def test_baseline_returns_to_swing_past_fall():
    ctrl = BaselineController(**CARTER)
    ctrl.step(meas(alpha=math.radians(10)))
    assert ctrl.mode == 'balance'
    ctrl.step(meas(alpha=math.radians(50)))
    assert ctrl.mode == 'swing'


def test_baseline_reset_returns_to_swing_with_zero_memory():
    ctrl = BaselineController(**CARTER)
    ctrl.step(meas(alpha=math.radians(10)))
    ctrl.reset()
    assert ctrl.mode == 'swing' and ctrl.alpha_memory == [0.0, 0.0] and ctrl.theta_memory == [0.0, 0.0]


def test_baseline_constants_are_complete():
    assert set(BASELINE) == set(CARTER) == {'target_energy', 'mu', 'swing_limit'}


def test_lqr_gain_matches_simulator():
    assert controllers.K == tuple(float(v) for v in qube_sim.K)


def test_controllers_module_is_stdlib_only():
    src = Path(controllers.__file__).read_text()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or '').split('.')[0])
    assert mods <= {'math'}


def test_baseline_filter_uses_measurement_dt_not_loop_dt():
    # carter_example.py: filter dt = state.get('measurement_dt', dt); 'dt' is the loop period
    a = BaselineController(**CARTER)
    b = BaselineController(**CARTER)
    for ctrl in (a, b):
        ctrl.step(meas(alpha=math.pi - 0.2))
    a.step(dict(meas(alpha=math.pi - 0.25), dt=0.002, measurement_dt=0.004))
    b.step(dict(meas(alpha=math.pi - 0.25), dt=0.004))
    assert a.alpha_memory == b.alpha_memory and a.theta_memory == b.theta_memory


def test_baseline_hysteresis_between_catch_and_fall():
    ctrl = BaselineController(**CARTER)
    ctrl.step(meas(alpha=math.radians(30)))
    assert ctrl.mode == 'swing'                     # 30 deg is outside the 20 deg catch
    ctrl.step(meas(alpha=math.radians(15)))
    ctrl.step(meas(alpha=math.radians(30)))
    assert ctrl.mode == 'balance'                   # but inside the 45 deg fall limit


def test_baseline_repeated_sample_keeps_filter_and_voltage():
    ctrl = BaselineController(**CARTER)
    ctrl.step(meas(alpha=math.pi - 0.2))
    v1 = ctrl.step(meas(alpha=math.pi - 0.25))
    mem = (list(ctrl.theta_memory), list(ctrl.alpha_memory))
    v2 = ctrl.step(meas(alpha=math.pi - 0.25, new=False))
    assert (ctrl.theta_memory, ctrl.alpha_memory) == mem and v2 == pytest.approx(v1)


def test_baseline_matches_carter_filter_over_many_samples():
    import qube_connection
    ctrl = BaselineController(**CARTER)
    th_mem, al_mem = [0.0, 0.0], [0.0, 0.0]
    for k in range(300):
        theta, alpha = 0.3 * math.sin(k / 30), wrap_alpha(math.pi + 0.4 * math.sin(k / 17))
        new = k % 7 != 3
        v = ctrl.step(dict(meas(theta=theta, alpha=alpha, new=new), measurement_dt=0.002))
        if new:
            dt = 0.002   # first sample uses NOMINAL_DT = 0.002 too
            th_dot, th_mem = qube_connection.ddt_filter(theta, th_mem, 100, dt)
            al_dot, al_mem = qube_connection.ddt_filter(alpha, al_mem, 100, dt)
        assert ctrl.mode == 'swing'
        assert v == pytest.approx(_carter_swing(alpha, al_mem[1]))
        assert ctrl.theta_memory[1] == pytest.approx(th_mem[1])


def wrap_alpha(a):
    return (a + math.pi) % (2 * math.pi) - math.pi
