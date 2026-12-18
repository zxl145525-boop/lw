import unittest
from unittest.mock import patch
import numpy as np
import torch
import reproduce_deng2025 as r
from run_v6 import paper_config


class PaperTests(unittest.TestCase):
    def test_distribution_head_in_live_and_replay(self):
        cfg = paper_config()
        cfg.days = 2
        cfg.ga_generations = 1
        env = r.PaperEnv(cfg, r.CustomerData(cfg, None, 7), 7)
        t = r.Trainer(env, cfg, True, 7)
        with torch.no_grad():
            for model in (t.net.net, t.target.net):
                model.q_gamma.weight.zero_()
                model.q_lambda.weight.zero_()
                model.q_gamma.bias.zero_()
                model.q_gamma.bias[0] = 8
                model.q_lambda.bias.copy_(torch.tensor([1., 2., 3.]))
        with patch.object(t, "_td_loss", wraps=t._td_loss) as loss:
            t._train_episode_dial(0.)
        self.assertEqual(t.training_counts, [0, 0, 2])
        self.assertEqual(t.replay_counts, [0, 0, 2])
        self.assertEqual(len(loss.call_args_list), 8)
        for i in (0, 4):
            gamma = loss.call_args_list[i].args[1].item()
            lam = loss.call_args_list[i+1].args[1].item()
            self.assertAlmostEqual(gamma - lam, 5 * cfg.gamma, places=4)

    def test_paper_models(self):
        cfg = paper_config()
        net = r.AgentNetworks(cfg, True)
        self.assertTrue(net.shared)
        self.assertEqual((net.net.gru.hidden_size, net.net.gru2.hidden_size), (128, 64))
        ind = r.AgentNetworks(cfg, False)
        self.assertFalse(ind.shared)
        self.assertFalse(set(ind.net_g.parameters()) & set(ind.net_l.parameters()))
        self.assertTrue(ind.net_g.no_comm and ind.net_l.no_comm)
        self.assertFalse(cfg.double_q or cfg.stratified_windows or cfg.slow_epsilon)
        self.assertEqual((cfg.epsilon, cfg.epsilon_decay, cfg.lr), (.95, .9, .0001))

    def test_exact_zero(self):
        counts = np.array([13, 17, 0])
        for w in r.SCENARIO_WEIGHTS:
            self.assertEqual(r.weighted_welfare_ratio(counts, w), 0)
            self.assertEqual(r.welfare_details(counts, w)["raw_welfare_ratio"], 0)
