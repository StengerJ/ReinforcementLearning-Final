"""Students implement a learned policy here; no training algorithm is supplied."""
class Policy:
    def reset(self):
        """Reset any recurrent history between independent episodes."""
        pass

    def act(self, observation):
        """Input: [theta, theta_dot_hat, alpha, alpha_dot_hat] in rad, rad/s.

        Return one normalized action in [-1,1]. At deployment retain the same
        observation preprocessing and action-to-voltage mapping as in training.
        Do not read simulator state_true or other privileged info.
        """
        raise NotImplementedError('Implement your RL policy and separate training loop')
