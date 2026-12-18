import json
import unittest
from unittest.mock import patch
import numpy as np
import torch
from run_v6 import paper_config
from market_v7 import SERIES
import reproduce_deng2025 as r


class TestV9(unittest.TestCase):
    def setUp(self):
        r.seed_all(31)
        c = paper_config()
        c.recurrent_dial_target = True
        c.days = c.dial_sequence_len = 3
        c.ga_generations = 1
        self.env = r.PaperEnv(c, r.CustomerData(c, None, 31))
        self.trainer = r.Trainer(self.env,c,True,31)

    def test_frozen_history(self):
        t = self.trainer
        x = torch.tensor([[[.2,.3,.4]]])
        g,l = torch.tensor([4]),torch.tensor([1])
        first = t._target_step(x,x,g,l,None)
        second = t._target_step(x,x,g,l,first[2])
        self.assertFalse(torch.allclose(first[1], second[1]))
        self.assertFalse(second[0].requires_grad)
        self.assertTrue(torch.equal(first[0],t._target_step(x,x,g,l,None)[0]))
        self.assertEqual(second[1].shape,(1,3))
        self.assertEqual(second[0].shape,(1,11))

    def test_live_matches_replay(self):
        t = self.trainer
        with patch.object(t,"_target_step",wraps=t._target_step) as step, \
             patch.object(t,"_td_loss",wraps=t._td_loss) as loss:
            t.train(1)
        self.assertEqual(step.call_count,8)
        self.assertEqual([i for i,c in enumerate(step.call_args_list) if c.args[-1] is None],[0,4])
        self.assertEqual(loss.call_count,12)
        for k in range(6):
            self.assertAlmostEqual(loss.call_args_list[k].args[1].item(),
                                   loss.call_args_list[k+6].args[1].item(),places=5)
        self.assertTrue(all(p.grad is None for p in t.target.parameters()))
        self.assertEqual(len(t.diag["dial_trace"][0]),3)
        json.dumps(t.diag["dial_trace"],allow_nan=False)

    def test_high_demand(self):
        env = self.env
        env.cfg.smooth_demand_input = True
        a = []
        for ratio in (0.,1.,2.,3.):
            env.prev_demand = ratio*env.data.mean.sum()
            a.append(env._obs()[2])
        np.testing.assert_allclose(a,[0.,.5,2/3,.75])
        for _,q in SERIES.values():
            self.assertTrue(np.all(q>0))
