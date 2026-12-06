"""Environment construction and training-only wrappers (the plant is untouched)."""
import json
from pathlib import Path

import numpy as np

from qube_sim import Config, Parameters, QubeEnv

CONFIG_PATH = Path(__file__).resolve().parents[1] / 'config.json'


def load_config(config_path=None, **overrides):
    settings = json.loads(Path(config_path or CONFIG_PATH).read_text())
    settings['parameters'] = Parameters(**settings.get('parameters', {}))
    settings.update(overrides)
    return Config(**settings)


def make_env(config_path=None, **overrides):
    return QubeEnv(load_config(config_path, **overrides))


class VoltageClip:
    """Emulate the hardware server's +/-10 V clip after upright is seen.

    Keeps the 15*a action-to-voltage mapping (voltage_limit stays 15) and only
    clips the normalized action to +/- max_volts/15, exactly as the server clips.
    """

    def __init__(self, env, max_volts=10.0):
        self.env = env
        self.limit = max_volts / env.config.voltage_limit

    def reset(self, **kw):
        return self.env.reset(**kw)

    def step(self, action):
        a = float(np.clip(np.asarray(action, float).reshape(-1)[0], -self.limit, self.limit))
        return self.env.step(a)

    def __getattr__(self, name):
        return getattr(self.env, name)
