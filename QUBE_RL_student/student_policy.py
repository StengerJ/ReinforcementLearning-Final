"""Deployed SAC swing-up + balance policy for the supplied rollout tool.

    python run_sim.py --policy student --seed 1

Wraps the same SacController the hardware client runs (one decision every 10
samples, command held in between). The four-dimensional simulator observation
is mapped to the controller's measurement dict; no privileged simulator info.
Note that run_sim.py uses the supplied balance task (starts near upright), so it
exercises the balance part only; evaluate.py runs the full swing-up task.
"""
import json
from pathlib import Path

from rl.controllers import ACTION_TO_VOLTAGE, SacController, wrap
from rl.pure_policy import PurePolicy

MODEL_DIR = Path(__file__).resolve().parent / 'models'


class Policy:
    def __init__(self, path=None):
        path = Path(path or Path(MODEL_DIR) / 'sac_actor.json')
        meta = json.loads(path.read_text()).get('meta', {})
        self.controller = SacController(PurePolicy(path), period=meta.get('period', 10),
                                        history=meta.get('history', 2))

    def reset(self):
        self.controller.reset()

    def act(self, observation):
        """[theta, theta_dot_hat, alpha, alpha_dot_hat] -> normalized action in [-1, 1]."""
        theta, theta_dot, alpha, alpha_dot = (float(v) for v in observation)
        m = dict(theta=theta, theta_dot=theta_dot, alpha=wrap(alpha), alpha_dot=alpha_dot,
                 voltage_limit=15.0, new_sample=True)
        return self.controller.step(m) / ACTION_TO_VOLTAGE
