import math

import numpy as np
import pytest

from rl.controllers import SacController
from rl.episode import run_episode
from rl.swingup_env import DEFAULT_REWARD, SwingUpEnv, step_reward


class FeaturePolicy:
    """Deterministic, input-dependent stub so any input mismatch changes the actions."""

    def act(self, obs):
        return math.tanh(0.8 * obs[2] - 0.3 * obs[4] + 0.5 * obs[1] - 0.7 * obs[5] + 0.2 * obs[6] - 0.4 * obs[0])


NEAR_UPRIGHT = [0.0, 0.0, 1.0, -10.0]     # 57 deg from upright, moving towards it: crosses the 45 deg latch


@pytest.mark.parametrize('delay,state', [(6, None), (25, None), (0, NEAR_UPRIGHT), (20, NEAR_UPRIGHT)])
def test_env_matches_rig_with_sac_controller(delay, state):
    pol = FeaturePolicy()
    env = SwingUpEnv(delay_max_steps=30)
    obs = env.reset(seed=11, delay_steps=delay, state=state)
    if state is not None:
        assert not env.rig.upright_seen
    applied = []
    while True:
        obs, r, term, trunc, info = env.step(pol.act(obs))
        applied += info['applied_voltages']
        if term or trunc:
            break
    traj = run_episode(SacController(pol), seed=11, delay_steps=delay, state=state)
    if state is not None:
        assert set(traj['voltage_limit']) == {10.0, 15.0}       # latch switched mid-episode
    assert len(applied) == len(traj['voltage_applied'])
    np.testing.assert_array_equal(np.array(applied), traj['voltage_applied'])
    np.testing.assert_array_equal(env.rig.env.x, info['state_true'])


def test_obs_includes_action_history():
    env = SwingUpEnv()
    obs = env.reset(seed=0)
    assert len(obs) == 7 and list(obs[5:]) == [0.0, 0.0]
    env.step(0.3)
    obs, *_ = env.step(-0.5)
    assert list(obs[5:]) == pytest.approx([-0.5, 0.3])


def test_reward_formula():
    m = dict(theta=0.2, theta_dot=-3.0, alpha=0.1, alpha_dot=2.0)
    cfg = dict(DEFAULT_REWARD)
    expected = 0.002 * (math.cos(0.1) - 0.1 * 0.04 - 0.001 * 9.0 - 0.005 * 4.0 - 0.05 * (6.0 / 15) ** 2 + 1.0)
    assert step_reward(m, 6.0, 0.002, cfg) == pytest.approx(expected)
    m['alpha'] = math.radians(15)                       # outside the 10 deg bonus band
    expected = 0.002 * (math.cos(m['alpha']) - 0.1 * 0.04 - 0.001 * 9.0 - 0.005 * 4.0 - 0.05 * (6.0 / 15) ** 2)
    assert step_reward(m, 6.0, 0.002, cfg) == pytest.approx(expected)


def test_delay_sampling_range():
    env = SwingUpEnv(delay_max_steps=20, rng=np.random.default_rng(0))
    seen = set()
    for _ in range(500):
        env.reset()
        seen.add(env.delay_steps)
    assert seen == set(range(21))


def test_no_delay_env_always_zero():
    env = SwingUpEnv(delay_max_steps=0, rng=np.random.default_rng(0))
    for _ in range(20):
        env.reset()
        assert env.delay_steps == 0


def test_termination_reports_penalty():
    env = SwingUpEnv()
    env.reset(seed=0)
    while True:
        obs, r, term, trunc, info = env.step(1.0)
        if term or trunc:
            break
    assert term and not trunc and info['reason'] in ('arm_limit', 'speed_guard')
    assert r < -DEFAULT_REWARD['failure_penalty'] + 0.05


def test_truncation_is_not_termination():
    env = SwingUpEnv()
    env.reset(seed=0)
    n = 0
    while True:
        obs, r, term, trunc, info = env.step(0.0)
        n += 1
        if term or trunc:
            break
    assert trunc and not term and n == 500 and info['reason'] == 'time_limit'


def test_unseeded_resets_differ_but_rng_reproducible():
    a = SwingUpEnv(rng=np.random.default_rng(5))
    b = SwingUpEnv(rng=np.random.default_rng(5))
    oa, ob = [a.reset() for _ in range(3)], [b.reset() for _ in range(3)]
    np.testing.assert_array_equal(oa, ob)
    assert not np.array_equal(oa[0], oa[1])


def test_reward_override_reaches_env():
    env = SwingUpEnv(reward_cfg=dict(bonus=0.0))
    assert env.reward_cfg['bonus'] == 0.0 and env.reward_cfg['w_theta'] == DEFAULT_REWARD['w_theta']
    with pytest.raises(KeyError):
        SwingUpEnv(reward_cfg=dict(nonsense=1.0))


def test_step_reports_every_rig_measurement():
    env = SwingUpEnv()
    env.reset(seed=0)
    obs, r, term, trunc, info = env.step(0.2)
    assert len(info['alphas']) == len(info['thetas']) == len(info['applied_voltages']) == 10
    assert info['alphas'][-1] == env.m['alpha'] and info['thetas'][-1] == env.m['theta']


def test_spin_penalty_only_near_upright():
    cfg = dict(DEFAULT_REWARD, w_alpha_dot=0.0, w_spin=0.02, w_theta=0.0, w_theta_dot=0.0, w_u=0.0, bonus=0.0)
    top = dict(theta=0.0, theta_dot=0.0, alpha=0.0, alpha_dot=10.0)
    bottom = dict(theta=0.0, theta_dot=0.0, alpha=math.pi, alpha_dot=10.0)
    assert step_reward(top, 0.0, 0.002, cfg) == pytest.approx(0.002 * (1.0 - 0.02 * 100.0))
    assert step_reward(bottom, 0.0, 0.002, cfg) == pytest.approx(0.002 * -1.0)
