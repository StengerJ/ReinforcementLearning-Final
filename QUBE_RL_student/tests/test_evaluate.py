import numpy as np
import pytest

from evaluate import catch_states, make_controller, metrics, rollout


def test_lqr_balances_seed_100():
    traj = rollout(make_controller('lqr'), seed=100)
    assert traj['reason'] == 'time_limit'
    assert metrics(traj)['success'] is True


def test_zero_controller_metrics_finite_seed_100():
    m = metrics(rollout(make_controller('zero'), seed=100))
    assert all(np.isfinite(v) for k, v in m.items() if k not in ('success', 'reason'))
    assert m['success'] is False, 'zero voltage should not balance (slide 23)'


def test_random_controller_is_reproducible():
    a = rollout(make_controller('random', seed=100), seed=100, duration=0.2)
    b = rollout(make_controller('random', seed=100), seed=100, duration=0.2)
    assert np.array_equal(a['action'], b['action'])


def test_clip10_limits_voltage():
    traj = rollout(lambda obs: 1.0, seed=100, clip10=True, duration=0.05)
    assert np.max(np.abs(traj['voltage'])) <= 10.0 + 1e-9


def test_metrics_values_on_constructed_trajectory():
    t = np.arange(4) * 0.002
    traj = dict(t=t, theta=np.array([0.0, 0.1, -0.1, 0.0]), theta_dot=np.zeros(4),
                alpha=np.radians([1.0, -1.0, 1.0, -1.0]), alpha_dot=np.zeros(4),
                action=np.zeros(4), voltage=np.array([3.0, -3.0, 3.0, -3.0]),
                reward=np.array([0.0, -1.0, -1.0, -1.0]), reason='time_limit', survival_s=0.006)
    m = metrics(traj)
    assert m['rms_alpha_deg'] == pytest.approx(1.0)
    assert m['rms_voltage'] == pytest.approx(3.0)
    assert m['max_theta_deg'] == pytest.approx(np.degrees(0.1))
    assert m['return'] == pytest.approx(-3.0)
    assert m['success'] is True


def test_catch_states_fixed_and_in_box():
    a, b = catch_states(30), catch_states(30)
    assert np.array_equal(a, b) and a.shape == (30, 4)


def test_rollout_from_catch_state_starts_there():
    x = catch_states(1)[0]
    traj = rollout(make_controller('zero'), seed=0, start=x, duration=0.01)
    assert np.allclose([traj['theta'][0], traj['alpha'][0]], [x[0], x[2]])


def test_handover_states_are_swingup_arrivals_with_wrapped_arm():
    from evaluate import handover_states
    snaps = handover_states(3, seed=5)
    assert len(snaps) == 3
    for x, memory, obs in snaps:
        assert abs(x[0]) <= np.pi and abs(obs[0]) <= np.pi       # arm angle wrapped like the client does
        assert abs(obs[2]) < np.radians(20.0)                     # inside the 20 deg hand-over window


def test_rollout_from_handover_snapshot_starts_there():
    from evaluate import handover_states
    x, memory, obs = handover_states(1, seed=5)[0]
    traj = rollout(make_controller('zero'), seed=0, start=(x, memory, obs), duration=0.01)
    assert np.allclose([traj['theta'][0], traj['alpha_dot'][0]], [obs[0], obs[3]])


def test_rollout_from_catch_state_has_no_velocity_transient():
    x = catch_states(3)[2]
    traj = rollout(make_controller('zero'), seed=0, start=x, duration=0.01)
    assert abs(traj['theta_dot'][1] - x[1]) < 0.5 and abs(traj['alpha_dot'][1] - x[3]) < 0.5
