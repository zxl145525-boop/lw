import unittest
import numpy as np
import reproduce_deng2025 as r
from calibrate_v7 import config
from market_v7 import GRID, SERIES, RMB, TONS, allocate


class MarketTests(unittest.TestCase):
    def test_chart_totals_and_price(self):
        cfg = config()
        data = r.CustomerData(cfg,None,7)
        self.assertEqual(len(set(GRID)),50)
        self.assertNotIn((0,0),GRID)
        self.assertEqual(np.bincount(data.group).tolist(),[20,20,10])
        for market,(prices,totals) in SERIES.items():
            env = r.PaperEnv(cfg,data,7,market)
            self.assertEqual(len(totals),30)
            for day in range(30):
                price = env._price(day)
                self.assertAlmostEqual(price*RMB,prices[day])
                q = allocate(data,price,env.rng,market,day)
                self.assertTrue((q>=0).all())
                self.assertAlmostEqual(q.sum()*TONS,totals[day])

    def test_paired_actions(self):
        cfg = config()
        data = r.CustomerData(cfg,None,7)
        views = []
        for tier in range(3):
            env = r.PaperEnv(cfg,data,7)
            info = env.step(8,tier)[-1]
            self.assertAlmostEqual(info["epsilon"],3-tier)
            views.append(env.prev_demand)
        np.testing.assert_allclose(views,SERIES["train"][1][0]/TONS)

    def test_reproducibility(self):
        cfg = config()
        data = r.CustomerData(cfg,None,7)
        def draw(seed):
            return allocate(data,1.,np.random.default_rng(seed),"train",0)
        np.testing.assert_array_equal(draw(7),draw(7))
        self.assertFalse(np.array_equal(draw(7),draw(11)))
