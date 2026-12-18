import unittest
import numpy as np
import torch
from run_v18 import receive,r
from run_v17 import regimes,SERIES
from probe_v17 import heldout


class V17Tests(unittest.TestCase):
    def test_receiver_only(self):
        net=r.AgentNetworks(r.Config(shared_network=True),True)
        seen=[]
        hook=net._pick(0).msg.register_forward_pre_hook(lambda m,a:seen.append(a[0].clone()))
        args=(torch.zeros(2,1,3),torch.ones(2,1,net._pick(0).msg_dim),torch.zeros(2,dtype=torch.long),torch.arange(2))
        with receive(net,.25):
            net(*args)
        net(*args)
        hook.remove()
        self.assertEqual(seen[0][:,0,0].tolist(),[.25,1.])
        self.assertEqual(seen[1][:,0,0].tolist(),[1.,1.])

    def test_regimes(self):
        price,demand=SERIES["train"]
        for cycle in range(8):
            for i in range(5):
                p,d=regimes(cycle,i)
                np.testing.assert_array_equal(d,regimes(cycle,i)[1])
                self.assertAlmostEqual(p.mean(),price.mean())
                self.assertAlmostEqual(d.sum(),demand.sum()*(1.5 if i==3 else 1.))
                self.assertTrue((d>0).all())
                for key in ("I","II"):
                    self.assertFalse(np.array_equal(p,SERIES[key][0]))

    def test_transfer(self):
        train={tuple(regimes(c,i)[0]) for c in range(8) for i in range(5)}
        paths=[heldout(i) for i in range(30)]
        self.assertEqual(len({tuple(p) for _,p,_ in paths}),30)
        for i,(kind,p,d) in enumerate(paths):
            np.testing.assert_array_equal(p,heldout(i)[1])
            self.assertNotIn(tuple(p),train)
            self.assertTrue((d>0).all())
