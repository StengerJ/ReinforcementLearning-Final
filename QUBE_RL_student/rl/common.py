"""Shared building blocks for the DDPG and SAC learners."""
import random

import numpy as np
import torch
from torch import nn

# Fixed observation normalization for [theta, theta_dot, alpha, alpha_dot].
# Constant (not running statistics) so the identical values ship with the
# exported actor and are reproduced exactly on hardware.
OBS_SCALE = np.array([1.0, 10.0, 0.3, 10.0], dtype=np.float64)


def mlp(in_dim, out_dim, hidden):
    layers, last = [], in_dim
    for width in hidden:
        layers += [nn.Linear(last, width), nn.ReLU()]
        last = width
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class ReplayBuffer:
    """Fixed-capacity ring buffer of (S, A, R, S', d) transitions."""

    def __init__(self, capacity, obs_dim=4, act_dim=1):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), np.float32)
        self.act = np.zeros((self.capacity, act_dim), np.float32)
        self.rew = np.zeros((self.capacity, 1), np.float32)
        self.obs2 = np.zeros((self.capacity, obs_dim), np.float32)
        self.done = np.zeros((self.capacity, 1), np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, obs, act, rew, obs2, done):
        i = self.ptr
        self.obs[i] = obs
        self.act[i] = act
        self.rew[i] = rew
        self.obs2[i] = obs2
        self.done[i] = float(done)
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self):
        return self.size

    def sample(self, batch, device):
        idx = np.random.randint(0, self.size, size=batch)
        return {k: torch.as_tensor(getattr(self, k)[idx], device=device)
                for k in ('obs', 'act', 'rew', 'obs2', 'done')}


@torch.no_grad()
def soft_update(target, source, tau):
    for t, s in zip(target.parameters(), source.parameters()):
        t.mul_(1.0 - tau).add_(s, alpha=tau)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
