import unittest
import numpy as np
from calibrate_v7 import config,r
from audit_v8 import measure


class TestAppendix(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.cfg.appendix_routing = True
        self.data = r.CustomerData(self.cfg,None,7)
        self.env = r.PaperEnv(self.cfg,self.data,7)

    def test_one_stop_deposit_and_reset(self):
        lower = self.env.lower
        lower._aco_next = lambda *args: 3
        sold,route = lower.execute(1,2.,np.full(50,3.))
        self.assertEqual((sold,route),(2.,[3]))
        expected = np.full((51,51),.9)
        expected[0,4] += 2.
        np.testing.assert_allclose(lower.pheromone,expected)
        self.env.reset()
        np.testing.assert_array_equal(lower.pheromone,1.)

    def test_crossover_extremes(self):
        for rate in (0.,1.):
            self.cfg.ga_crossover_rate = rate
            path = self.env.lower._ga_route(40.,self.data.mean)
            self.assertEqual(sorted(path),list(range(50)))

    def test_daily_no_revisit(self):
        for tier in range(3):
            sold,path = self.env.lower.execute(tier,1e5,self.data.mean)
            self.assertEqual(len(set(path)),len(path))
            self.assertAlmostEqual(sold,self.data.mean[path].sum())

    def test_ties_not_switches(self):
        a = np.zeros((2,11,3,2))
        a[:,1,0,0] = 1.
        a[0,2,1,0] = 1.
        self.assertEqual(measure(a,0,[0,0,0])["switches"],1)
