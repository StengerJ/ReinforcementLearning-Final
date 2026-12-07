import numpy as np
import pytest
import torch

from rl.sac import SACAgent

CPU = torch.device('cpu')
AGENTS = [SACAgent]


def make_batch(done, n=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(obs=torch.randn(n, 7, generator=g), act=torch.rand(n, 1, generator=g) * 2 - 1,
                rew=torch.randn(n, 1, generator=g), obs2=torch.randn(n, 7, generator=g),
                done=torch.full((n, 1), float(done)))


@pytest.mark.parametrize('cls', AGENTS)
def test_deterministic_action_in_range(cls):
    agent = cls(CPU)
    obs = np.array([0.1, -0.5, 0.05, 0.99, 1.0, 0.2, -0.1])
    a1, a2 = agent.act(obs, explore=False), agent.act(obs, explore=False)
    assert a1 == a2
    assert -1.0 <= a1 <= 1.0


@pytest.mark.parametrize('cls', AGENTS)
def test_explore_action_in_range(cls):
    agent = cls(CPU)
    for _ in range(50):
        assert -1.0 <= agent.act(np.random.randn(7), explore=True) <= 1.0


@pytest.mark.parametrize('cls', AGENTS)
def test_td_target_equals_reward_when_terminated(cls):
    agent = cls(CPU)
    batch = make_batch(done=1)
    y = agent._td_target(batch)
    assert torch.allclose(y, batch['rew'])


@pytest.mark.parametrize('cls', AGENTS)
def test_td_target_bootstraps_when_not_terminated(cls):
    agent = cls(CPU)
    batch = make_batch(done=0)
    y = agent._td_target(batch)
    assert not torch.allclose(y, batch['rew'])


@pytest.mark.parametrize('cls', AGENTS)
def test_updates_stay_finite(cls):
    agent = cls(CPU)
    batch = make_batch(done=0, n=64)
    for _ in range(200):
        info = agent.update(batch)
    assert all(np.isfinite(v) for v in info.values())


@pytest.mark.parametrize('cls', AGENTS)
def test_state_dict_roundtrip(cls):
    a, b = cls(CPU), cls(CPU)
    b.load_state_dict(a.state_dict())
    obs = np.random.randn(7)
    assert a.act(obs, explore=False) == b.act(obs, explore=False)


def test_sac_reports_temperature():
    info = SACAgent(CPU).update(make_batch(done=0, n=32))
    assert 'alpha_ent' in info and info['alpha_ent'] > 0


def test_sac_default_input_is_the_feature_vector():
    from rl.controllers import FEATURE_SCALE
    agent = SACAgent(CPU)
    assert agent.obs_dim == 7 and list(agent.obs_scale) == FEATURE_SCALE
    assert agent.actor[0].in_features == 7 and agent.q1[0].in_features == 8
