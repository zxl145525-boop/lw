import unittest
import numpy as np
import torch
from run_v23 import context, prefix, welfare_audit, settings, r, init_state, forward, balanced_sample


class RebuiltReplay(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        r.seed_all(7)
        self.c = settings()

    def test_full_prefix_matches_current_network_for_both_models(self):
        for communication in (False, True):
            net = r.AgentNetworks(self.c, communication)
            history = [(torch.randn(2,3),torch.tensor([2,1])) for _ in range(20)]
            packed = prefix(history, self.c)
            # Simulate changed weights: reconstruction must not rely on old hidden states.
            with torch.no_grad():
                next(net.parameters()).add_(.05)
                state = init_state(self.c)[None]
                for obs, prev in history:
                    _, state = forward(net, state, obs[None], prev[None])
                rebuilt = context(net, *(x[None] for x in packed), self.c)
            torch.testing.assert_close(rebuilt, state)

    def test_empty_prefix_and_target_weights(self):
        net = r.AgentNetworks(self.c, True)
        packed = prefix([], self.c)
        actual = context(net, *(x[None] for x in packed), self.c)
        self.assertEqual(actual.abs().sum().item(), 0.)
        self.assertEqual(packed[2].sum().item(), 0)

    def test_burnin_detaches_only_early_observations(self):
        net = r.AgentNetworks(self.c, True)
        obs = torch.randn(1,29,2,3,requires_grad=True)
        prev = torch.zeros(1,29,2,dtype=torch.long)
        valid = torch.ones(1,29,dtype=torch.bool)
        h = context(net,obs,prev,valid,self.c,7)
        qs,_ = forward(net,h,torch.randn(1,2,3),torch.zeros(1,2,dtype=torch.long))
        qs[1].sum().backward()
        self.assertEqual(obs.grad[:,:23].abs().sum().item(),0.)
        self.assertGreater(obs.grad[:,23:].abs().sum().item(),0.)

    def test_recipient_loss_reaches_sender_only_through_message(self):
        net = r.AgentNetworks(self.c, True)
        obs = torch.randn(1,2,3,requires_grad=True)
        prev = torch.zeros(1,2,dtype=torch.long)
        _, h = forward(net,init_state(self.c)[None],obs,prev)
        # Lambda hidden depends on Lambda input; Gamma input can reach Lambda only by message.
        qs,_ = forward(net,h,torch.randn(1,2,3),prev)
        grad = torch.autograd.grad(qs[1].sum(),obs,retain_graph=True)[0]
        self.assertGreater(grad[:,0].abs().sum().item(),0.)
        cut = torch.cat((h[:,:,:192],h[:,:,192:].detach()),2)
        qs,_ = forward(net,cut,torch.randn(1,2,3),prev)
        grad = torch.autograd.grad(qs[1].sum(),obs)[0]
        self.assertEqual(grad[:,0].abs().sum().item(),0.)

    def test_welfare_keeps_exact_zeros_and_episode_aggregation(self):
        actions = [[[0,0]]*30, [[0,1]]*30, [[0,2]]*30]
        out = welfare_audit(dict(actions=actions,welfare=[0.]*7))['welfare_audit']
        self.assertEqual(out['unbounded'],[0.]*7)
        self.assertEqual(out['all_one_distributor_episodes'],3)
        self.assertEqual(np.asarray(out['episode_counts']).sum(0).tolist(),[30,30,30])

    def test_counterfactual_does_not_mutate_live_environment(self):
        from copy import deepcopy
        from diagnose_v23 import rollout
        env = r.PaperEnv(self.c,r.CustomerData(self.c,None,1901),13,'II')
        net = r.AgentNetworks(self.c,True)
        obs=torch.from_numpy(np.stack(r.agent_observations(env,env.reset())))[None]
        state=init_state(self.c)[None]
        with torch.no_grad():
            _,h=forward(net,state,obs,torch.tensor([self.c.initial_actions()]))
            before=(env.day,env.inventory,deepcopy(env.rng.bit_generator.state))
            first=rollout(deepcopy(env),net,h.clone(),5,2,5)
            second=rollout(deepcopy(env),net,h.clone(),5,2,5)
        self.assertEqual(first[:2],second[:2])
        self.assertEqual((env.day,env.inventory,env.rng.bit_generator.state),before)

    def test_balanced_replay_covers_available_distributor_actions(self):
        import random
        rows=[]
        for action in (0, 1, 2):
            for _ in range(4 if action == 0 else 1):
                row=[None]*9
                row[5]=torch.tensor([3, action])
                rows.append(row)
        sampled=balanced_sample(rows,random.Random(7),9)
        counts=[sum(int(row[5][1]) == action for row in sampled) for action in range(3)]
        self.assertEqual(counts,[3,3,3])


if __name__ == '__main__':
    unittest.main()
