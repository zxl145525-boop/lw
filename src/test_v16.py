import unittest
import numpy as np
from report_v16 import TARGET,measure,welfare,audit_pairs,WEIGHTS
from run_v13 import r


class Audit(unittest.TestCase):
    def test_all_496_count_patterns(self):
        counts=np.array([(x,y,30-x-y) for x in range(31) for y in range(31-x)])
        self.assertEqual(len(counts),496)
        scores=welfare(counts)
        old=np.array([[r.weighted_welfare_ratio(c,w) for w in WEIGHTS] for c in counts])
        np.testing.assert_allclose(scores.clip(max=1),old)
        self.assertTrue((scores[(counts==0).any(axis=1)]==0).all())
        for a,b in ((2,4),(3,5),(6,7)):
            np.testing.assert_allclose(scores[:,a-1]*scores[:,b-1],scores[:,0]**2)

    def test_clipping(self):
        self.assertGreater(welfare([[5,10,15]])[0,1],1)
        np.testing.assert_allclose(welfare([[10,10,10]]),1)
        with self.assertRaises(ValueError):
            welfare([[10,10,11]])

    def test_rounding(self):
        self.assertEqual(audit_pairs(),[["I","dial",2,4],["I","dial",3,5],["I","dial",6,7]])

    def test_gates(self):
        self.assertTrue(measure(TARGET,[86]*4)["passed"])
        self.assertFalse(measure(TARGET,[90,90,85,90])["passed"])
        self.assertFalse(measure(TARGET[:,::-1],[90]*4)["passed"])
