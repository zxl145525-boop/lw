from types import SimpleNamespace
import unittest
import numpy as np
import torch
from run_v14 import margin_loss
from bounds_v13 import vectors,bound
from run_v13 import SERIES,augmented,train_path,r


class V13(unittest.TestCase):
    def test_margin(self):
        q=torch.eye(3).repeat(1,10,1)
        self.assertEqual(margin_loss(q).item(),0.)
        exclusive=q.clone()
        exclusive[:,:,2]=-2
        self.assertGreater(margin_loss(exclusive).item(),0.)
        self.assertGreater(margin_loss(q[:,:3]).item(),0.)
        self.assertEqual(margin_loss(q[:,:3],light=True).item(),0.)
        torch.testing.assert_close(margin_loss(exclusive),margin_loss(exclusive+5))

    def test_train_only(self):
        for ep in range(100):
            p,d=augmented(ep)
            self.assertTrue((d>0).all())
            self.assertAlmostEqual(d.sum(),SERIES["train"][1].sum())
            np.testing.assert_array_equal(d,augmented(ep)[1])
            self.assertEqual(np.array_equal(p,SERIES["train"][0]),ep%2==0)
            for k in ("I","II"):
                self.assertFalse(np.array_equal(p,SERIES[k][0]))

    def test_market_restored(self):
        env=SimpleNamespace(market_type="train")
        keys=set(SERIES)
        with self.assertRaises(ValueError):
            with train_path(env,1):
                self.assertEqual(env.market_type,"augmented_v13")
                raise ValueError()
        self.assertEqual(env.market_type,"train")
        self.assertEqual(keys,set(SERIES))

    def test_counts_and_bounds(self):
        v=vectors()
        self.assertEqual(v.shape,(406,7))
        self.assertAlmostEqual(v[:,0].min(),(28/1000)**(1/3))
        self.assertAlmostEqual(v[:,0].min(),r.weighted_welfare_ratio(np.array([28,1,1]),r.SCENARIO_WEIGHTS[0]))
        self.assertLessEqual(bound(0),bound(1)+1e-8)
