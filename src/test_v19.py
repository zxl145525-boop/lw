import unittest
import torch
from run_v19 import settings,init_state,forward,targets,r
from report_v19 import paired


class DailyTD(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        r.seed_all(7)
        self.c=settings()

    def test_paper_inputs(self):
        c=self.c
        self.assertEqual((c.days,c.steps_per_day,c.hidden1,c.hidden2),(30,480,128,64))
        self.assertEqual((c.lr,c.epsilon,c.epsilon_decay,c.reward_scale),(1e-4,.95,.9,1.))
        self.assertTrue(c.strict_paper and c.use_global_reward and not c.holding_normalized)
        self.assertEqual(c.initial_actions(),(-1,-1))
        self.assertEqual(c.message_direction,"bidirectional")

    def test_bootstrap(self):
        q=(torch.tensor([[0.,4.],[1.,8.]]),torch.tensor([[5.,-2.],[3.,4.]]))
        result=targets(torch.tensor([2.,3.]),torch.tensor([False,True]),q,.5)
        torch.testing.assert_close(result,torch.tensor([[4.,4.5],[3.,3.]]))

    def test_packed_matches_online(self):
        for communication in (False,True):
            net=r.AgentNetworks(self.c,communication)
            state=init_state(self.c)[None]
            h=[None,None]
            for day in range(4):
                obs=torch.randn(1,2,3)
                prev=torch.tensor([[-1,-1] if day==0 else [4,2]])
                qs,nxt=forward(net,state,obs,prev)
                for role in (0,1):
                    pair,h[role],sent=net(obs[:,role:role+1],state[:,role:role+1,192:],
                                       prev[:,role],torch.tensor([role]),h[role])
                    torch.testing.assert_close(qs[role],pair[role])
                    torch.testing.assert_close(nxt[:,1-role,192:],sent)
                state=nxt
            qs[1].sum().backward()
            grad=net._pick(0).msg_head.weight.grad
            self.assertEqual(grad is not None and grad.norm().item()>0,communication)

    def test_statistics(self):
        self.assertEqual(paired([0]*10)["p"],1)
        self.assertEqual(paired([1]*10)["p"],2/1024)
