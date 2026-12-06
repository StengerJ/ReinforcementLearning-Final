import ast
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from rl.ddpg import DDPGAgent
from rl.export import export_actor
from rl.pure_policy import PurePolicy
from rl.sac import SACAgent

CPU = torch.device('cpu')


@pytest.mark.parametrize('cls', [DDPGAgent, SACAgent])
def test_pure_policy_matches_torch(cls, tmp_path):
    torch.manual_seed(0)
    agent = cls(CPU)
    path = tmp_path / 'actor.json'
    export_actor(agent, agent.algo, path)
    pure = PurePolicy(path)
    rng = np.random.default_rng(0)
    diffs = [abs(pure.act(list(o)) - agent.act(o, explore=False))
             for o in rng.normal(0, [1, 5, 0.3, 5], size=(1000, 4))]
    assert max(diffs) < 1e-5


def test_pure_policy_is_stdlib_only():
    src = Path(__file__).resolve().parents[1] / 'rl' / 'pure_policy.py'
    mods = set()
    for node in ast.walk(ast.parse(src.read_text())):
        if isinstance(node, ast.Import):
            mods |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or '').split('.')[0])
    assert mods <= {'json', 'math'}


def test_student_policy_loads_selected_algo(tmp_path, monkeypatch):
    import student_policy
    agent = DDPGAgent(CPU)
    export_actor(agent, 'ddpg', tmp_path / 'ddpg_actor.json')
    monkeypatch.setattr(student_policy, 'MODEL_DIR', tmp_path)
    pol = student_policy.Policy(algo='ddpg')
    pol.reset()
    a = pol.act(np.array([0.0, 0.0, 0.05, 0.0]))
    assert -1.0 <= a <= 1.0 and pol.algo == 'ddpg'


def test_student_policy_reads_env_var(tmp_path, monkeypatch):
    import student_policy
    export_actor(SACAgent(CPU), 'sac', tmp_path / 'sac_actor.json')
    monkeypatch.setattr(student_policy, 'MODEL_DIR', tmp_path)
    monkeypatch.setenv('QUBE_ALGO', 'sac')
    assert student_policy.Policy().algo == 'sac'


def test_pure_policy_inference_time(tmp_path):
    export_actor(SACAgent(CPU), 'sac', tmp_path / 'a.json')
    pure = PurePolicy(tmp_path / 'a.json')
    obs = [0.1, 0.2, 0.05, -0.3]
    t0 = time.perf_counter()
    for _ in range(2000):
        pure.act(obs)
    mean_us = (time.perf_counter() - t0) / 2000 * 1e6
    print(f'pure-python actor: {mean_us:.0f} us/call')
    assert mean_us < 500
