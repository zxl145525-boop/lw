import unittest
from unittest.mock import Mock
import torch
import reproduce_deng2025 as r


class TestV5(unittest.TestCase):
    def test_price_timing(self):
        cfg = r.Config(observe_today_price=True)
        env = r.PaperEnv(cfg, r.CustomerData(cfg, None, 7))
        env._price = lambda day: 1.6
        env.current_price = .6
        obs, _, _, info = env.step(5, 2)
        self.assertAlmostEqual(info["price"], .6)
        self.assertAlmostEqual(obs[1], .8)
        cfg.observe_today_price = False
        self.assertAlmostEqual(env._obs()[1], .3)

    def test_double_q(self):
        cfg = r.Config(double_q=True)
        t = r.Trainer(r.PaperEnv(cfg, r.CustomerData(cfg, None, 7)), cfg, True, 7)
        t.net = Mock(return_value=((None, torch.tensor([[4., 0., 2.]])), None, None))
        target = torch.tensor([[1., 5., 3.]])
        self.assertEqual(t._bootstrap(target, head=1).item(), 1.)
        cfg.double_q = False
        self.assertEqual(t._bootstrap(target, head=1).item(), 5.)


if __name__ == "__main__":
    unittest.main()
