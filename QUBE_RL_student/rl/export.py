"""Export a trained actor to a JSON file that the stdlib-only policy can run."""
import json
from pathlib import Path

import torch

from .common import OBS_SCALE


def export_actor(agent, algo, path, extra=None):
    linears = [m for m in agent.actor if isinstance(m, torch.nn.Linear)]
    layers = []
    for i, lin in enumerate(linears):
        W = lin.weight.detach().cpu().double()
        b = lin.bias.detach().cpu().double()
        if i == len(linears) - 1:
            W, b = W[:1], b[:1]      # SAC: keep only the mean head (deterministic mode)
        layers.append(dict(W=W.tolist(), b=b.tolist()))
    doc = dict(algo=algo, obs_order=['theta', 'theta_dot', 'alpha', 'alpha_dot'],
               obs_scale=[float(v) for v in OBS_SCALE], hidden_activation='relu',
               output='tanh', action_to_voltage=15.0, layers=layers)
    if extra:
        doc['meta'] = extra
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
