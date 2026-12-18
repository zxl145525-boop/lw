import torch
import unittest
from run_v19 import pack_history,history_context,settings,r,forward,init_state,episode
from run_v21 import replay


class DailyReplay(unittest.TestCase):
    def setUp(self):
        r.seed_all(42)
        torch.set_num_threads(1)
        self.c=settings()
        self.c.smooth_demand_input=True
        self.c.reward_scale=.001

    def test_right_aligned_history(self):
        net=r.AgentNetworks(self.c,True)
        state=init_state(self.c)
        obs=torch.randn(30,2,3)
        prev=torch.zeros(30,2,dtype=torch.long)
        prev[0]=-1
        history=[]
        packed=[]
        gold=[]
        with torch.no_grad():
            for i in range(30):
                if i:
                    packed.append(pack_history(history,7))
                    gold.append(state)
                history.append((state,obs[i],prev[i]))
                state=forward(net,state[None],obs[i:i+1],prev[i:i+1])[1][0]
            x,o,a,v=map(torch.stack,zip(*packed))
            self.assertEqual(v.sum(1).tolist(),[min(i,6) for i in range(1,30)])
            torch.testing.assert_close(history_context(net,x,o,a,v),torch.stack(gold))

    def test_boundary_and_gradients(self):
        net=r.AgentNetworks(self.c,True)
        x=init_state(self.c)[None].repeat(2,1,1)
        obs=torch.randn(2,7,2,3,requires_grad=True)
        prev=torch.zeros(2,7,2,dtype=torch.long)
        valid=torch.ones(2,6,dtype=torch.bool)
        valid[0]=False
        state=history_context(net,x,obs[:,:6],prev[:,:6],valid)
        self.assertEqual(state[0].abs().sum().item(),0.)
        q,_=forward(net,state,obs[:,6],prev[:,6])
        ref=replay(net,obs,prev,7)
        torch.testing.assert_close(q[1][1],ref[1][1,-1])
        q[1].sum().backward()
        self.assertEqual(obs.grad[0,:6].abs().sum().item(),0.)
        self.assertGreater(obs.grad[1,0].abs().sum().item(),0.)

    def test_daily_updates_and_month_reset(self):
        import random
        t=r.Trainer(r.PaperEnv(self.c,r.CustomerData(self.c,None,1901),7),self.c,True,7)
        memory=[]
        sampler=random.Random(42)
        for i in range(2):
            episode(t,.9,memory,sampler,window=7)
            self.assertFalse(memory[-30][3].any())
            self.assertTrue(memory[-1][3].all())
            self.assertEqual(int(t.opt.state[t.net.net.q_gamma.weight]["step"]),30*(i+1))
