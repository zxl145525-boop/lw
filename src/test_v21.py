import unittest
import numpy as np
import torch
from run_v21 import replay,settings,r,WINDOWS,episode,DATA_SEED,update


class RecurrentReplay(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        r.seed_all(7)
        self.cfg=settings()
        self.cfg.smooth_demand_input=True
        self.cfg.reward_scale=.001
        self.net=r.AgentNetworks(self.cfg,True)
        self.x=torch.rand(2,30,2,3)
        self.a=torch.zeros(2,30,2,dtype=torch.long)
        self.a[:,0]=-1

    def test_forward_unchanged(self):
        with torch.no_grad():
            gold=replay(self.net,self.x,self.a,30)
            for w in WINDOWS:
                for actual,expected in zip(replay(self.net,self.x,self.a,w),gold):
                    torch.testing.assert_close(actual,expected,atol=0,rtol=0)

    def test_backward_cut(self):
        for w in WINDOWS:
            x=self.x.clone().requires_grad_()
            q=replay(self.net,x,self.a,w)[1]
            grad=torch.autograd.grad(q[0,13].sum(),x)[0]
            # Day 14 is within a full segment for both shorter lengths.
            start=(13//w)*w
            self.assertEqual(grad[0,:start].abs().sum().item(),0)
            self.assertGreater(grad[0,start].abs().sum().item(),0)
            self.assertEqual(grad[0,14:].abs().sum().item(),0)
            self.assertEqual(grad[1].abs().sum().item(),0)

    def test_independent_agents(self):
        x=self.x.clone().requires_grad_()
        q=replay(r.AgentNetworks(self.cfg,False),x,self.a,30)[1]
        grad=torch.autograd.grad(q[0,-1].sum(),x)[0]
        self.assertEqual(grad[:,:,0].abs().sum().item(),0)

    def test_replay_is_on_executed_actions(self):
        t=r.Trainer(r.PaperEnv(self.cfg,r.CustomerData(self.cfg,None,DATA_SEED),50007),self.cfg,True,7)
        rows=[]
        entry=episode(t,0.,None,None,trajectory=rows)
        batch=tuple(map(torch.stack,zip(*rows)))
        obs,prev,chosen,rewards=batch
        self.assertAlmostEqual(float(rewards.double().sum()),entry["reward"],places=3)
        torch.testing.assert_close(prev[1:],chosen[:-1])
        gold=replay(t.net,obs[None],prev[None],30)
        for i,q in enumerate(gold):
            torch.testing.assert_close(q[0].argmax(1),chosen[:,i])
        loss,grad=update(t,[batch],30)
        self.assertTrue(np.isfinite(loss))
        self.assertGreater(grad,0)
