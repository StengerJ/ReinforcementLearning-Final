"""Deterministic actor forward pass using only the Python standard library.

Shared by the simulator policy and the hardware client (which must not need
numpy or torch). Input: [theta, theta_dot, alpha, alpha_dot] in rad, rad/s.
Output: normalized action in [-1, 1]; voltage = 15 * action.
"""
import json
import math


class PurePolicy:
    def __init__(self, path):
        with open(path, 'r') as handle:
            doc = json.load(handle)
        self.algo = doc['algo']
        self.scale = [float(v) for v in doc['obs_scale']]
        self.layers = [([list(map(float, row)) for row in layer['W']], list(map(float, layer['b'])))
                       for layer in doc['layers']]

    def act(self, obs):
        if len(obs) != len(self.scale):
            raise ValueError('Policy expects %d inputs, got %d.' % (len(self.scale), len(obs)))
        h = [float(v) / s for v, s in zip(obs, self.scale)]
        last = len(self.layers) - 1
        for i, (W, b) in enumerate(self.layers):
            out = [bias + sum(w * x for w, x in zip(row, h)) for row, bias in zip(W, b)]
            h = out if i == last else [v if v > 0.0 else 0.0 for v in out]
        return math.tanh(h[0])
