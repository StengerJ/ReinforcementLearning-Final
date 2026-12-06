"""Deep Deterministic Policy Gradient (slides 17-21)."""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from .common import OBS_SCALE, mlp, soft_update


class DDPGAgent:
    algo = 'ddpg'

    def __init__(self, device, gamma=0.999, tau=0.005, lr=3e-4, actor_hidden=(64, 64),
                 critic_hidden=(256, 256), noise_std=0.1):
        self.device, self.gamma, self.tau, self.noise_std = device, gamma, tau, noise_std
        self.scale = torch.as_tensor(OBS_SCALE, dtype=torch.float32, device=device)
        self.actor = mlp(4, 1, actor_hidden).to(device)        # mu(S; theta), tanh applied below
        self.critic = mlp(5, 1, critic_hidden).to(device)      # Q(S, A; w)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

    def _norm(self, obs):
        return obs / self.scale

    def _pi(self, net, obs):
        return torch.tanh(net(self._norm(obs)))

    def _q(self, net, obs, act):
        return net(torch.cat([self._norm(obs), act], dim=-1))

    @torch.no_grad()
    def act(self, obs, explore):
        o = torch.as_tensor(np.asarray(obs, np.float32), device=self.device).unsqueeze(0)
        a = float(self._pi(self.actor, o).item())
        if explore:
            a = float(np.clip(a + np.random.normal(0.0, self.noise_std), -1.0, 1.0))
        return a

    @torch.no_grad()
    def _td_target(self, b):
        # Y = R + gamma (1 - d) Q^-(S', mu^-(S'))   with d = terminated only
        a2 = self._pi(self.actor_target, b['obs2'])
        return b['rew'] + self.gamma * (1.0 - b['done']) * self._q(self.critic_target, b['obs2'], a2)

    def update(self, b):
        y = self._td_target(b)
        critic_loss = F.mse_loss(self._q(self.critic, b['obs'], b['act']), y)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        # Actor: maximise Q(S, mu(S)); critic weights are not stepped here.
        for p in self.critic.parameters():
            p.requires_grad_(False)
        actor_loss = -self._q(self.critic, b['obs'], self._pi(self.actor, b['obs'])).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        for p in self.critic.parameters():
            p.requires_grad_(True)

        soft_update(self.actor_target, self.actor, self.tau)
        soft_update(self.critic_target, self.critic, self.tau)
        return dict(critic_loss=critic_loss.item(), actor_loss=actor_loss.item())

    def state_dict(self):
        return {k: getattr(self, k).state_dict() for k in
                ('actor', 'critic', 'actor_target', 'critic_target', 'actor_opt', 'critic_opt')}

    def load_state_dict(self, d):
        for k, v in d.items():
            getattr(self, k).load_state_dict(v)
