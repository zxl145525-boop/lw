import unittest
from copy import deepcopy
import numpy as np
import torch
from probe_v12 import curve,same_weights,SERIES
from run_v12 import make_config,r,schedule,validate
from select_v12 import rank


class TestV12(unittest.TestCase):
    def test_schedule(self):
        c=make_config()
        self.assertEqual(schedule(c,0),(c.epsilon,c.lr))
        self.assertEqual(schedule(c,59),(.05,c.lr))
        self.assertEqual(schedule(c,99),(.05,c.lr*.25))

    def test_heldout(self):
        paths=set()
        for i in range(30):
            kind,p,d=curve(i)
            np.testing.assert_array_equal(curve(i)[1],p)
            self.assertTrue((d>0).all())
            self.assertFalse(any(np.array_equal(p,v[0]) for v in SERIES.values()))
            paths.add(tuple(p))
        self.assertEqual(len(paths),30)

    def test_nested_weights(self):
        for comm in (True,False):
            a=r.AgentNetworks(make_config(),comm).state_dict()
            b=deepcopy(a)
            self.assertTrue(same_weights(a,b))
            next(iter(next(iter(b.values())).values())).add_(1)
            self.assertFalse(same_weights(a,b))

    def test_validation_isolation(self):
        torch.set_num_threads(1)
        cfg=make_config()
        t=r.Trainer(r.PaperEnv(cfg,r.CustomerData(cfg,None,7),7),cfg,False,7)
        before=t.rng.getstate(),deepcopy(t.env.rng.bit_generator.state)
        a=validate(t,7)
        self.assertEqual(before,(t.rng.getstate(),t.env.rng.bit_generator.state))
        self.assertEqual(a["actions"],validate(t,7)["actions"])
        self.assertGreater(rank(dict(covered=1,switched=1,reward=1)),
                           rank(dict(covered=0,switched=9,reward=1000)))
