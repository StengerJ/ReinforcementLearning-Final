import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root: supplied qube_connection.py
import qube_connection  # noqa: E402
from qube_sim import wrap  # noqa: E402
from rl.envs import make_env  # noqa: E402
from rl.rig import Rig, swingup_start  # noqa: E402

HANG = np.array([0.0, 0.0, math.pi - 0.05, 0.0])


def test_zero_delay_matches_direct_env():
    rig = Rig(delay_steps=0)
    rig.reset(state=HANG)
    env = make_env(pendulum_limit_deg=180, duration=10.0)
    env.reset(options={'state': HANG})
    for k in range(400):
        v = 8.0 * math.sin(k / 20)
        _, info = rig.step(v)
        _, _, _, _, ref = env.step(v / 15.0)
        np.testing.assert_array_equal(info['state_true'], ref['state_true'])


def test_delay_shifts_applied_voltage():
    rig = Rig(delay_steps=7)
    rig.reset(state=HANG)
    applied = [rig.step(5.0 if k >= 3 else 0.0)[1]['applied_voltage'] for k in range(20)]
    assert applied[:10] == [0.0] * 10
    assert applied[10:] == pytest.approx([5.0] * 10)


def test_delay_longer_than_period_applies_newest_arrived():
    rig = Rig(delay_steps=25)
    rig.reset(state=HANG)
    applied = [rig.step(float(k % 9 + 1))[1]['applied_voltage'] for k in range(60)]
    assert applied[:25] == [0.0] * 25
    for k in range(25, 60):
        assert applied[k] == pytest.approx(float((k - 25) % 9 + 1))


def test_voltage_latch_persists_after_fall():
    rig = Rig()
    m = rig.reset(state=[0.0, 0.0, 0.3, 0.0])
    assert m['voltage_limit'] == 10.0 and rig.upright_seen
    for _ in range(1000):
        m, info = rig.step(0.0)
        if abs(m['alpha']) > math.radians(60):
            break
    assert abs(m['alpha']) > math.radians(45)
    assert m['voltage_limit'] == 10.0
    assert Rig().reset(state=HANG)['voltage_limit'] == 15.0


def test_clip_uses_latched_limit():
    rig = Rig()
    rig.reset(state=HANG)
    assert rig.step(14.0)[1]['applied_voltage'] == pytest.approx(14.0)
    rig = Rig()
    rig.reset(state=[0.0, 0.0, 0.1, 0.0])
    _, info = rig.step(14.0)
    assert info['applied_voltage'] == pytest.approx(10.0) and info['voltage_limit'] == 10.0


def test_helper_estimate_has_no_spike_at_wrap():
    rig = Rig()
    m = rig.reset(state=[0.0, 0.0, math.pi - 0.05, 1.0])   # free swing through hanging down
    signs, peak = set(), 0.0
    for k in range(1500):
        m, _ = rig.step(0.0)
        signs.add(m['alpha'] > 0)
        peak = max(peak, abs(m['alpha_dot']))
    assert signs == {True, False}          # alpha wrapped across +/-pi
    assert peak < 50.0


def test_helper_estimate_matches_qube_connection_filter():
    rig = Rig()
    m = rig.reset(state=HANG)
    raw = rig.env.raw_angles
    th_mem, al_mem = [-raw[0], 0.0], [raw[1], 0.0]
    for k in range(200):
        m, _ = rig.step(3.0 * math.cos(k / 15))
        raw = rig.env.raw_angles
        th_dot, th_mem = qube_connection.ddt_filter(-raw[0], th_mem, 100, 0.002)
        al_dot, al_mem = qube_connection.ddt_filter(raw[1], al_mem, 100, 0.002)
        assert m['theta_dot'] == pytest.approx(th_dot, abs=1e-12)
        assert m['alpha_dot'] == pytest.approx(al_dot, abs=1e-12)
        assert m['alpha'] == pytest.approx(raw[1] % (2 * math.pi) - math.pi, abs=1e-12)
        assert m['theta'] == pytest.approx(-raw[0], abs=1e-12)


def test_reset_clears_rig_state():
    rig = Rig(delay_steps=20)
    rig.reset(state=[0.0, 0.0, 0.1, 0.0])
    for k in range(50):
        rig.step(4.0)
    m = rig.reset(state=HANG)
    assert len(rig.fifo) == 0 and not rig.upright_seen and rig.t == 0.0 and rig.k == 0
    assert m['theta_dot'] == 0.0 and m['alpha_dot'] == 0.0 and m['voltage_limit'] == 15.0
    assert rig.step(0.0)[1]['applied_voltage'] == 0.0     # no stale command in flight


def test_seeded_reset_is_reproducible_and_uses_swingup_start():
    a, b = Rig(), Rig()
    ma, mb = a.reset(seed=123), b.reset(seed=123)
    assert ma == mb
    np.testing.assert_array_equal(a.env.x, swingup_start(np.random.default_rng(123)))


def test_swingup_start_distribution():
    rng = np.random.default_rng(0)
    xs = np.array([swingup_start(rng) for _ in range(1000)])
    assert np.all(np.abs(xs[:, [0, 1, 3]]) <= 0.1)
    assert np.all(np.abs(xs[:, 2] - math.pi) <= 0.1)
    assert np.all(np.abs(wrap(xs[:, 2])) >= math.pi - 0.1)


def test_rig_runs_to_time_limit_without_pendulum_termination():
    rig = Rig()
    rig.reset(seed=1)
    n = 0
    while True:
        _, info = rig.step(0.0)
        n += 1
        if info['terminated'] or info['truncated']:
            break
    assert n == 5000 and info['reason'] == 'time_limit' and info['truncated']
    with pytest.raises(RuntimeError):
        rig.step(0.0)


def test_negative_delay_rejected():
    with pytest.raises(ValueError):
        Rig(delay_steps=-1)
