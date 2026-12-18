import unittest
import numpy as np
import torch
from run_v19 import r,settings,DATA_SEED,forward,init_state
from market_v7 import SERIES


class DemandTests(unittest.TestCase):
    def test_only_demand_changes(self):
        c=settings()
        data=r.CustomerData(c,None,DATA_SEED)
        env=r.PaperEnv(c,data,7)
        for x in (0.,.5,1.,1.5,2.,5.):
            env.prev_demand=x*data.mean.sum()
            c.smooth_demand_input=False
            old=env._obs()
            c.smooth_demand_input=True
            new=env._obs()
            np.testing.assert_array_equal(old[:2],new[:2])
            self.assertAlmostEqual(old[2],min(1,x))
            self.assertAlmostEqual(new[2],x/(1+x))

    def test_no_future_information(self):
        c=settings()
        c.smooth_demand_input=True
        data=r.CustomerData(c,None,DATA_SEED)
        env=r.PaperEnv(c,data,11,"I")
        self.assertEqual(env.reset()[2],0)
        for i in range(3):
            obs=env.step(4,1)[0]
            x=SERIES["I"][1][i]/SERIES["train"][1].mean()
            self.assertAlmostEqual(obs[2],x/(1+x))

    def test_interventions_isolated(self):
        torch.set_num_threads(1)
        c=settings()
        net=r.AgentNetworks(c,True)
        state=init_state(c).repeat(3,1,1)
        state[:,:,192:]=.5
        state[1,0,192:]=0
        state[2,1,192:]=0
        qs,_=forward(net,state,torch.ones(3,2,3),torch.zeros(3,2,dtype=torch.long))
        for role,q in enumerate(qs):
            torch.testing.assert_close(q[0],q[2-role])
            self.assertFalse(torch.allclose(q[0],q[1+role]))
