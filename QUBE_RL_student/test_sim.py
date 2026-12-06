"""Small installation and environment-interface check for students."""
import unittest
import numpy as np

from qube_sim import Config, QubeEnv, legacy_lqr


class StudentPackageTests(unittest.TestCase):
    def test_repeatable_reset(self):
        env_a = QubeEnv()
        env_b = QubeEnv()
        obs_a, _ = env_a.reset(seed=4)
        obs_b, _ = env_b.reset(seed=4)
        np.testing.assert_array_equal(obs_a, obs_b)

    def test_step_interface_and_voltage_limit(self):
        env = QubeEnv(Config(duration=0.004))
        obs, _ = env.reset(seed=1)
        self.assertEqual(obs.shape, (4,))
        obs, reward, terminated, truncated, info = env.step([20.0])
        self.assertEqual(obs.shape, (4,))
        self.assertTrue(np.isfinite(reward))
        self.assertEqual(info['voltage_applied'], 15.0)
        self.assertFalse(terminated)
        self.assertFalse(truncated)

    def test_lqr_baseline_completes_short_episode(self):
        env = QubeEnv(Config(duration=0.1))
        obs, _ = env.reset(seed=1)
        while True:
            action = legacy_lqr(obs) / env.config.voltage_limit
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        self.assertFalse(terminated, info)
        self.assertTrue(truncated)


if __name__ == '__main__':
    unittest.main(verbosity=2)
