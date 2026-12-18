import unittest
import numpy as np
import torch
from run_v10 import make_config, r


class TestV10(unittest.TestCase):
    def trainer(self,communication):
        cfg = make_config(True)
        cfg.chart_market = False
        cfg.days = cfg.dial_sequence_len = 3
        cfg.customers = 6
        cfg.ga_generations = 1
        cfg.replay_warmup = 2
        cfg.dial_replay_steps_per_episode = 2
        return r.Trainer(r.PaperEnv(cfg,r.CustomerData(cfg,None,7)),cfg,communication,7)

    def test_start_mask(self):
        net = r.CRNN(obs_dim=3)
        def output(code):
            return net(torch.zeros(1,1,3),torch.zeros(1,1,16),torch.tensor([code]),torch.tensor([1]))[0][1]
        start,actual = output(-1),output(0)
        with torch.no_grad():
            net.prev.weight[0].add_(2.)
        self.assertTrue(torch.equal(start,output(-1)))
        self.assertFalse(torch.equal(actual,output(0)))

    def test_private_views_are_contiguous(self):
        t = self.trainer(False)
        t.train(1)
        for role in range(2):
            rows = t.buffer[role::2]
            self.assertEqual(rows[0][2],-1)
            for a,b in zip(rows,rows[1:]):
                np.testing.assert_array_equal(a[6],b[0])
                self.assertEqual(a[4],b[2])

    def test_replay_and_initial_outputs(self):
        t = self.trainer(True)
        t.train(4)
        months = t.diag["replay_months"]
        self.assertEqual(months[:2],[[],[]])
        self.assertEqual(sum(map(len,months)),8)
        self.assertEqual(t.diag["optimizer_steps"],12)
        self.assertEqual(set(months[2][:3]),{0,1,2})
        self.assertEqual(set(months[3]),{0,1,2,3})
        for m in t.seq_buffer:
            self.assertEqual(m[0][2:4],(-1,-1))
        for day in t.diag["dial_trace"][0]:
            self.assertEqual(day["q"],[0.,0.,0.])
