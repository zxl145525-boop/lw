import unittest
import numpy as np
import reproduce_deng2025 as r


class TestRoutes(unittest.TestCase):
    def setUp(self):
        cfg = r.Config(customers=3, initial_inventory=5)
        data = r.CustomerData(cfg, None, 7)
        data.coords = np.array([[3., 0.], [3., 4.], [9., 9.]])
        data.sample_demands = lambda *_: np.array([2., 4., 9.])
        self.env = r.PaperEnv(cfg, data)
        self.env.lower._ga_route = self.env.lower._ts_route = lambda *_: [0, 1, 2]
        self.env.lower._aco_next = lambda _, visited, *args: len(visited)

    def test_depletion(self):
        for tier in range(3):
            self.env.reset()
            info = self.env.step(0, tier)[-1]
            self.assertEqual((info["sold"], info["route_len"], info["rho"]), (5, 2, 9))
            self.assertEqual(info["V"], 471)
            self.assertAlmostEqual(info["global_opportunity_contribution"],
                                   2 * .1 * info["price"] * 471)

    def test_timeout(self):
        self.env.cfg.steps_per_day = 8
        for tier in range(3):
            self.env.reset()
            info = self.env.step(0, tier)[-1]
            self.assertEqual((info["sold"], info["route_len"], info["route_time"]), (2, 1, 4))
            self.assertEqual(info["V"], 0)


if __name__ == "__main__":
    unittest.main()
