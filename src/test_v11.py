from copy import deepcopy
import unittest
import numpy as np
import torch
from run_v11 import branch,collect,make_config,r,unroll,update


class AllActions(unittest.TestCase):
    def setUp(self):
        r.seed_all(42)
        torch.set_num_threads(1)
        self.c = make_config()
        self.c.ga_pop_size=6
        self.c.ga_generations=1
        self.c.reward_scale=.01
        self.env = r.PaperEnv(self.c,r.CustomerData(self.c,None,42),42)

    def test_batch_independence(self):
        model = r.CRNN(3)
        args = (torch.randn(5,1,3),torch.randn(5,1,16),torch.arange(-1,4),torch.arange(5)%2)
        batch,h,m = model(*args)
        for i in range(5):
            one,h1,m1 = model(*(x[i:i+1] for x in args))
            for a,b in zip((*batch,m),(*one,m1)):
                torch.testing.assert_close(a[i:i+1],b)
            for a,b in zip(h,h1):
                torch.testing.assert_close(a[:,i:i+1],b)

    def test_only_selected_branch_advances(self):
        for chosen in range(3):
            before=deepcopy(self.env)
            (g,l),rewards,next_l=branch(self.env,7,chosen)
            self.assertEqual(self.env.day,before.day+1)
            for d in range(3):
                other=deepcopy(before)
                obs,_,_,info=other.step(7,d)
                self.assertEqual(info["global_reward"],rewards[d])
                og,ol=r.agent_observations(other,obs)
                np.testing.assert_array_equal(ol,next_l[d])
                if d==chosen:
                    np.testing.assert_array_equal(g,og)
                    np.testing.assert_array_equal(l,ol)
                    np.testing.assert_array_equal(self.env.lower.pheromone,other.lower.pheromone)
                    self.assertEqual(self.env.inventory,other.inventory)

    def test_bootstrap_and_gradient(self):
        for comm in (False,True):
            t=r.Trainer(self.env,self.c,comm,42)
            month=collect(t,.7)
            with torch.no_grad():
                _,ql,boot=unroll(t.target,[x[None] for x in month],self.c,True)
                taken=boot[0,:-1].gather(1,month[5][:-1,None]).squeeze(1)
                torch.testing.assert_close(taken,ql[0,1:].amax(1))
                self.assertFalse(boot[0,-1].any())
            self.assertTrue(np.isfinite(update(t,[month,month])))
            self.assertTrue(all(p.grad is None for p in t.target.parameters()))
            if comm:
                self.assertGreater(t.net.msg_head.weight.grad.norm().item(),0)
            else:
                self.assertIsNone(t.net.msg_head.weight.grad)
