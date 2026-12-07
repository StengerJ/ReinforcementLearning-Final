import math

import numpy as np
import pytest

from rl.controllers import BASELINE, BaselineController, SacController
from rl.episode import episode_metrics, run_episode

TS = 0.002


def trace(alpha_deg, reason='time_limit', theta=None, voltage=None):
    n = len(alpha_deg)
    return dict(t=np.arange(n) * TS, alpha=np.radians(alpha_deg),
                theta=np.zeros(n) if theta is None else np.asarray(theta, float),
                voltage_applied=np.zeros(n) if voltage is None else np.asarray(voltage, float),
                reason=reason)


def test_metrics_success_and_time_to_upright():
    t = np.arange(5000) * TS
    alpha = np.where(t < 2.5, 180.0, 5.0 + 10.0 * np.sin(t))      # 5 deg at 2.5 s, then within 15
    m = episode_metrics(trace(alpha))
    assert m['success'] is True
    assert m['time_to_upright_s'] == pytest.approx(2.5)


def test_metrics_failure_when_leaving_band():
    t = np.arange(5000) * TS
    alpha = np.where(t < 1.0, 180.0, np.where(t < 9.0, 5.0, 30.0))
    m = episode_metrics(trace(alpha))
    assert m['success'] is False and math.isnan(m['time_to_upright_s'])


def test_metrics_failure_when_never_within_10_deg():
    m = episode_metrics(trace(np.full(5000, 15.0)))      # inside 20 deg but never reaches 10
    assert m['success'] is False and math.isnan(m['time_to_upright_s'])


def test_metrics_pass_through_at_the_end_is_not_success():
    t = np.arange(5000) * TS
    alpha = np.where(t < 9.6, 180.0, 5.0)             # swings into the band 0.4 s before the end
    m = episode_metrics(trace(alpha))
    assert m['success'] is False and math.isnan(m['time_to_upright_s'])


def test_metrics_success_needs_2s_of_hold():
    t = np.arange(5000) * TS
    alpha = np.where(t < 7.9, 180.0, 5.0)             # held for 2.1 s
    assert episode_metrics(trace(alpha))['success'] is True


def test_metrics_failure_on_termination():
    m = episode_metrics(trace(np.full(300, 2.0), reason='arm_limit'))
    assert m['success'] is False and m['reason'] == 'arm_limit'


def test_rms_alpha_uses_last_5s():
    t = np.arange(5000) * TS
    alpha = np.where(t < 5.0, 90.0, 3.0)
    m = episode_metrics(trace(alpha, voltage=np.full(5000, 2.0), theta=np.full(5000, -0.5)))
    assert m['rms_alpha_last5_deg'] == pytest.approx(3.0)
    assert m['rms_voltage'] == pytest.approx(2.0)
    assert m['max_theta_deg'] == pytest.approx(math.degrees(0.5))


class ZeroPolicy:
    def act(self, obs):
        return 0.0


def test_same_seed_same_start_for_all_controllers():
    a = run_episode(BaselineController(**BASELINE), seed=7, delay_steps=0, duration=0.1)
    b = run_episode(SacController(ZeroPolicy()), seed=7, delay_steps=5, duration=0.1)
    for key in ('theta', 'theta_dot', 'alpha', 'alpha_dot'):
        assert a[key][0] == b[key][0]


def test_run_episode_records_aligned_arrays():
    traj = run_episode(SacController(ZeroPolicy()), seed=3, delay_steps=4, duration=0.2)
    n = len(traj['t'])
    assert n == 100 and traj['reason'] == 'time_limit'
    for key in ('theta', 'theta_dot', 'alpha', 'alpha_dot', 'voltage_cmd', 'voltage_applied', 'voltage_limit'):
        assert len(traj[key]) == n
    assert traj['t'][1] == pytest.approx(TS)
    assert np.all(traj['voltage_applied'] == 0.0)


def test_run_episode_resets_controller():
    ctrl = SacController(ZeroPolicy())
    run_episode(ctrl, seed=1, delay_steps=0, duration=0.05)
    ctrl.counter = 7
    run_episode(ctrl, seed=1, delay_steps=0, duration=0.01)
    assert ctrl.counter == 5


def test_baseline_gate_selection_seeds():
    """Spec gate: the retuned baseline swings up and holds on >= 90% of selection starts at 0 ms."""
    from rl.episode import episode_metrics
    wins = [episode_metrics(run_episode(BaselineController(**BASELINE), s, 0))['success'] for s in range(2000, 2010)]
    assert sum(wins) >= 9


def test_supplied_carter_constants_fail_at_zero_delay():
    """Why the baseline is retuned: Carter's constants arrive too fast for LQR (builder check)."""
    from rl.controllers import CARTER
    from rl.episode import episode_metrics
    assert not episode_metrics(run_episode(BaselineController(**CARTER), 2000, 0))['success']


def test_baseline_gate_survives_small_delay():
    """The retuned baseline is not a knife edge: it still catches at 4 ms of loop delay (selection seeds)."""
    from rl.episode import episode_metrics
    wins = [episode_metrics(run_episode(BaselineController(**BASELINE), s, 2))['success'] for s in range(2000, 2010)]
    assert sum(wins) >= 9
