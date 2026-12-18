import unittest
import random
import numpy as np
from run_v19 import settings, r


class V28Tests(unittest.TestCase):
    def test_mapping(self):
        cfg = settings()
        self.assertEqual([r.deployment_cost(i, cfg) for i in range(3)], [1., 1., 1.])

    def test_environment_modes(self):
        cfg = settings()
        self.assertIn(cfg.environment_mode, ('A', 'B', 'C'))

    def test_selector_zero_threshold(self):
        rng = random.Random(1)
        self.assertEqual({r.select_q_action([1., 1., 0.], rng) for _ in range(30)}, {0, 1})

    def test_private_observation_dimensions(self):
        cfg = settings()
        cfg.private_obs_mode = 'v28_private'
        data = r.CustomerData(cfg, None, 1901)
        env = r.PaperEnv(cfg, data, 50001, 'train')
        shared = env.reset()
        g, l = r.agent_observations(env, shared)
        self.assertEqual(np.asarray(g).shape, (3,))
        self.assertEqual(np.asarray(l).shape, (3,))


if __name__ == '__main__':
    unittest.main()
