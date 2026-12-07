"""Soft Actor-Critic with twin critics and automatic entropy temperature."""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from .common import mlp, soft_update
from .controllers import FEATURE_ORDER, FEATURE_SCALE

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


class SACAgent:
    algo = 'sac'

    def __init__(self, device, gamma=0.999, tau=0.005, lr=3e-4, actor_hidden=(64, 64),
                 critic_hidden=(256, 256), target_entropy=-1.0, init_alpha=0.2, obs_dim=7,
                 obs_scale=None, obs_order=None):
        self.device, self.gamma, self.tau = device, gamma, tau
        self.target_entropy = target_entropy
        self.obs_dim = int(obs_dim)
        self.obs_scale = [float(v) for v in (FEATURE_SCALE if obs_scale is None else obs_scale)]
        self.obs_order = list(FEATURE_ORDER if obs_order is None else obs_order)
        if not len(self.obs_scale) == len(self.obs_order) == self.obs_dim:
            raise ValueError('obs_scale and obs_order must have obs_dim entries')
        self.scale = torch.as_tensor(self.obs_scale, dtype=torch.float32, device=device)
        self.actor = mlp(self.obs_dim, 2, actor_hidden).to(device)        # -> (mean, log_std)
        self.q1 = mlp(self.obs_dim + 1, 1, critic_hidden).to(device)
        self.q2 = mlp(self.obs_dim + 1, 1, critic_hidden).to(device)
        self.q1_target, self.q2_target = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.log_alpha = torch.tensor([np.log(init_alpha)], dtype=torch.float32,
                                      device=device, requires_grad=True)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def _norm(self, obs):
        return obs / self.scale

    def _dist(self, obs):
        out = self.actor(self._norm(obs))
        mean, log_std = out[..., :1], out[..., 1:].clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def _sample(self, obs):
        """Reparameterised squashed-Gaussian sample and its log-probability."""
        mean, log_std = self._dist(obs)
        std = log_std.exp()
        u = mean + std * torch.randn_like(mean)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1, keepdim=True)
        logp = logp - torch.log(1 - a.pow(2) + 1e-6).sum(-1, keepdim=True)
        return a, logp

    def _q(self, net, obs, act):
        return net(torch.cat([self._norm(obs), act], dim=-1))

    @torch.no_grad()
    def act(self, obs, explore):
        o = torch.as_tensor(np.asarray(obs, np.float32), device=self.device).unsqueeze(0)
        if explore:
            a, _ = self._sample(o)
        else:
            a = torch.tanh(self._dist(o)[0])   # deterministic evaluation mode
        return float(a.item())

    @torch.no_grad()
    def _td_target(self, b):
        a2, logp2 = self._sample(b['obs2'])
        q_next = torch.min(self._q(self.q1_target, b['obs2'], a2), self._q(self.q2_target, b['obs2'], a2))
        return b['rew'] + self.gamma * (1.0 - b['done']) * (q_next - self.alpha * logp2)

    def update(self, b):
        y = self._td_target(b)
        critic_loss = F.mse_loss(self._q(self.q1, b['obs'], b['act']), y) + \
            F.mse_loss(self._q(self.q2, b['obs'], b['act']), y)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        for p in list(self.q1.parameters()) + list(self.q2.parameters()):
            p.requires_grad_(False)
        a_new, logp = self._sample(b['obs'])
        q_new = torch.min(self._q(self.q1, b['obs'], a_new), self._q(self.q2, b['obs'], a_new))
        actor_loss = (self.alpha.detach() * logp - q_new).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        for p in list(self.q1.parameters()) + list(self.q2.parameters()):
            p.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        soft_update(self.q1_target, self.q1, self.tau)
        soft_update(self.q2_target, self.q2, self.tau)
        return dict(critic_loss=critic_loss.item(), actor_loss=actor_loss.item(),
                    alpha_ent=self.alpha.item(), entropy=-logp.mean().item())

    def state_dict(self):
        d = {k: getattr(self, k).state_dict() for k in
             ('actor', 'q1', 'q2', 'q1_target', 'q2_target', 'actor_opt', 'critic_opt', 'alpha_opt')}
        d['log_alpha'] = self.log_alpha.detach().clone()
        return d

    def load_state_dict(self, d):
        for k, v in d.items():
            if k == 'log_alpha':
                with torch.no_grad():
                    self.log_alpha.copy_(v)
            else:
                getattr(self, k).load_state_dict(v)
