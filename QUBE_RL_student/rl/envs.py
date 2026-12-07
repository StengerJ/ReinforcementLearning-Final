"""Construct the supplied QUBE simulator from config.json (the plant is untouched)."""
import json
from pathlib import Path


from qube_sim import Config, Parameters, QubeEnv

CONFIG_PATH = Path(__file__).resolve().parents[1] / 'config.json'


def load_config(config_path=None, **overrides):
    settings = json.loads(Path(config_path or CONFIG_PATH).read_text())
    settings['parameters'] = Parameters(**settings.get('parameters', {}))
    settings.update(overrides)
    return Config(**settings)


def make_env(config_path=None, **overrides):
    return QubeEnv(load_config(config_path, **overrides))
