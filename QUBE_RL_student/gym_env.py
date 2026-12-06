"""Optional standard Gymnasium adapter; no RL algorithm is provided."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from qube_sim import QubeEnv, Config


class GymQubeEnv(gym.Env):
    metadata={'render_modes':[]}

    def __init__(self, config=None):
        self.core=QubeEnv(config or Config())
        self.action_space=spaces.Box(-1.,1.,shape=(1,),dtype=np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,shape=(4,),dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.core.reset(seed=seed,options=options)

    def step(self, action):
        return self.core.step(action)

    def close(self):
        self.core.close()
