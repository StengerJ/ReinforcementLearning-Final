"""Export a trained actor to a JSON file that the stdlib-only policy can run."""
import json
from pathlib import Path

import torch



def export_actor(agent, path, extra=None):
    linears = [m for m in agent.actor if isinstance(m, torch.nn.Linear)]
    layers = []
    for i, lin in enumerate(linears):
        W = lin.weight.detach().cpu().double()
        b = lin.bias.detach().cpu().double()
        if i == len(linears) - 1:
            W, b = W[:1], b[:1]      # SAC: keep only the mean head (deterministic mode)
        layers.append(dict(W=W.tolist(), b=b.tolist()))
    doc = dict(algo=agent.algo, obs_order=list(agent.obs_order),
               obs_scale=[float(v) for v in agent.obs_scale], hidden_activation='relu',
               output='tanh', action_to_voltage=15.0, layers=layers)
    if extra:
        doc['meta'] = extra
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
