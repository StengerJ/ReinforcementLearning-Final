"""Learned QUBE balance policy (DDPG or SAC), deterministic evaluation mode.

Select the algorithm with Policy(algo='ddpg'|'sac') or the QUBE_ALGO
environment variable (default 'sac'); e.g. for the supplied rollout tool:
    QUBE_ALGO=ddpg python run_sim.py --policy student --seed 1
Only the four-dimensional observation is used; no privileged simulator info.
"""
import os
from pathlib import Path

from rl.pure_policy import PurePolicy

MODEL_DIR = Path(__file__).resolve().parent / 'models'
ALGOS = ('ddpg', 'sac')


class Policy:
    def __init__(self, algo=None, path=None):
        algo = (algo or os.environ.get('QUBE_ALGO') or 'sac').lower()
        if algo not in ALGOS:
            raise ValueError(f'algo must be one of {ALGOS}, got {algo!r}')
        self.algo = algo
        self.net = PurePolicy(path or Path(MODEL_DIR) / f'{algo}_actor.json')

    def reset(self):
        """Feed-forward policy: no recurrent state to clear."""
        pass

    def act(self, observation):
        """[theta, theta_dot_hat, alpha, alpha_dot_hat] -> normalized action in [-1, 1]."""
        return self.net.act([float(v) for v in observation])
