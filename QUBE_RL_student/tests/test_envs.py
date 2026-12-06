import numpy as np
import pytest

from rl.envs import VoltageClip, make_env
from rl.handover import (CATCH_BOX, TrainingResetSampler, generate_bank, restore_snapshot,
                         sample_catch_state, swingup_voltage)


def test_voltage_clip_limits_to_10v():
    env = VoltageClip(make_env(), max_volts=10.0)
    env.reset(seed=1)
    _, _, _, _, info = env.step(1.0)
    assert info['voltage_applied'] == pytest.approx(10.0)
    _, _, _, _, info = env.step(-1.0)
    assert info['voltage_applied'] == pytest.approx(-10.0)


def test_swingup_voltage_sign_follows_phase():
    # Carter: V = MU (E - E_ref) sign(alpha_dot cos alpha); hanging => E < E_ref
    assert swingup_voltage(np.pi - 0.1, 1.0) > 0     # phase < 0, (E-E_ref) < 0
    assert swingup_voltage(np.pi - 0.1, -1.0) < 0
    assert swingup_voltage(np.pi, 0.0) == 0.0


@pytest.fixture(scope='module')
def bank():
    return generate_bank(5, seed=0)


def test_bank_entries_are_caught_and_finite(bank):
    assert bank['x'].shape == (5, 4) and bank['memory'].shape == (5, 2, 2) and bank['obs'].shape == (5, 4)
    assert np.all(np.abs(bank['obs'][:, 2]) < np.radians(30.0))
    assert np.isfinite(bank['x']).all() and np.isfinite(bank['obs']).all()


def test_restore_snapshot_returns_snapshot_obs_and_fresh_episode(bank):
    env = make_env()
    obs = restore_snapshot(env, bank['x'][0], bank['memory'][0], bank['obs'][0])
    assert np.array_equal(obs, bank['obs'][0])
    assert env.k == 0 and env.elapsed == 0.0 and not env.done
    assert np.array_equal(env.x, bank['x'][0])


def test_restored_episode_is_not_cut_short(bank):
    env = make_env()
    restore_snapshot(env, bank['x'][0], bank['memory'][0], bank['obs'][0])
    steps = 0
    while True:
        _, _, term, trunc, _ = env.step(0.0)
        steps += 1
        if term or trunc:
            break
    assert term or steps == 5000


def test_catch_state_within_box_and_warm():
    rng = np.random.default_rng(3)
    for _ in range(100):
        x, memory, obs = sample_catch_state(rng)
        assert np.all(np.abs(x) <= CATCH_BOX)
        assert np.array_equal(memory, [[x[0], x[1]], [x[2], x[3]]])   # rows: theta, alpha; cols: value, velocity
        assert np.array_equal(obs, x)


def test_catch_box_values():
    assert np.allclose(CATCH_BOX, [1.5, 3.0, 0.35, 3.0])


def test_sampler_mixes_sources_and_clip():
    rng = np.random.default_rng(0)
    sampler = TrainingResetSampler(rng, p_catch=0.5, p_clip=0.5)
    env = make_env()
    wide, clips = 0, []
    for _ in range(60):
        obs, use_clip = sampler.reset(env)
        assert obs.shape == (4,) and not env.done and env.k == 0
        wide += abs(obs[0]) > 0.02 or abs(obs[2]) > 0.035
        clips.append(use_clip)
    assert 10 < wide < 50
    assert 10 < sum(clips) < 50


def test_restored_catch_state_has_no_velocity_transient():
    from rl.envs import make_env
    rng = np.random.default_rng(11)
    for _ in range(20):
        x, memory, obs = sample_catch_state(rng)
        env = make_env()
        restore_snapshot(env, x, memory, obs)
        o, *_ = env.step(0.0)
        assert abs(o[1] - x[1]) < 0.5 and abs(o[3] - x[3]) < 0.5
