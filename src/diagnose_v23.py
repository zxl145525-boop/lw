"""Frozen-policy sampled counterfactuals; never used as training targets.

Each branch owns its environment, recurrent state and future observations.
Initial RNG states are paired. This is realized rollout evidence, not an oracle.
"""
import argparse
from copy import deepcopy
import json
import random
from pathlib import Path
import numpy as np
import torch
from run_v23 import settings, r, DATA_SEED, init_state, forward


def reward_reference(cfg, info, distributor):
    # Independent scalar transcription of current literal Eq.5/6,21-24 assumptions.
    p, sold = info['price'], info['sold']
    b = p*sold-cfg.production_cost_ratio*p*info['requested_production']
    holding = cfg.holding_unit_cost*np.exp(info['ending_inventory']-cfg.holding_threshold*cfg.max_inventory)
    opportunity = cfg.lost_sales_rate*p*info['V']
    fee = r.deployment_cost(distributor, cfg)
    return b-holding+opportunity+p*sold-fee+opportunity


def policy(qs, cfg, rng):
    return [r.select_q_action(q.detach().cpu().numpy(), rng,
            threshold=float(cfg.q_tie_threshold) if role == 1 else 0.0,
            temperature=float(cfg.exploration_temperature)) for role,q in enumerate(qs)]


def rollout(env, net, state, production, distributor, horizon, policy_rng=None):
    policy_rng = random.Random(0) if policy_rng is None else policy_rng
    total, immediate, first_info = 0., None, None
    chosen = torch.tensor([[production,distributor]])
    for step in range(horizon):
        obs,_,done,info = env.step(*chosen[0].tolist())
        value = float(info['global_reward'])
        np.testing.assert_allclose(value,reward_reference(env.cfg,info,int(chosen[0,1])),rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(info['inventory_before_production']+info['effective_production']-info['sold'],info['ending_inventory'],atol=1e-9)
        total += env.cfg.gamma**step*value
        if immediate is None:
            immediate, first_info = value, info
        if done or step == horizon-1:
            break
        views = torch.from_numpy(np.stack(r.agent_observations(env,obs)))[None]
        qs,state = forward(net,state,views,chosen)
        chosen = torch.tensor([policy(qs, env.cfg, policy_rng)])
    return total, immediate, first_info


def diagnose(checkpoint, market='II', episodes=30, horizon=5, tolerance=1., output=None,
             eval_seed=None, futures=1):
    torch.set_num_threads(1)
    # Trusted locally generated checkpoint, including version metadata.
    saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
    cfg = settings()
    vars(cfg).update(saved['config'])
    assert not cfg.holding_normalized and cfg.per_distributor_costs is None
    r.seed_all(saved['seed'])
    data = r.CustomerData(cfg,None,saved.get('data_seed',DATA_SEED))
    eval_seed = saved['seed'] if eval_seed is None else eval_seed
    env = r.PaperEnv(cfg,data,eval_seed+(100 if market=='train' else 101),market)
    policy_rng = random.Random(eval_seed)
    net = r.AgentNetworks(cfg,saved['communication'])
    net.load_state_dict(saved['model'])
    net.eval()
    rows = []
    with torch.no_grad():
        for ep in range(episodes):
            obs = torch.from_numpy(np.stack(r.agent_observations(env,env.reset())))[None]
            prev = torch.tensor([cfg.initial_actions()])
            state = init_state(cfg)[None]
            for day in range(cfg.days):
                qs,h = forward(net,state,obs,prev)
                g,l = policy(qs,cfg,policy_rng)
                samples = []
                immediate = []
                for future in range(futures):
                    trial = deepcopy(env)
                    if futures > 1:
                        streams = np.random.SeedSequence([eval_seed,ep,day,future,2027]).spawn(3)
                        trial.rng = np.random.default_rng(streams[0])
                        trial.lower.rng = np.random.default_rng(streams[1])
                        trial._obs_rng = np.random.default_rng(streams[2])
                    branches = [rollout(deepcopy(trial),net,h.clone(),g,d,
                                min(horizon,cfg.days-day),deepcopy(policy_rng)) for d in range(3)]
                    samples.append([b[0] for b in branches])
                    immediate.append([b[1] for b in branches])
                samples = np.asarray(samples)
                returns = samples.mean(0)
                rows.append(dict(episode=ep,day=day,production=g,chosen=l,
                    q_values=qs[1][0].tolist(),returns=returns.tolist(),
                    immediate=np.mean(immediate,axis=0).tolist(),best=int(returns.argmax()),
                    return_samples=samples.tolist(),
                    q_best=int(qs[1].argmax()),
                    sampled_advantage=float(returns.max()-returns[l]),
                    material_miss=bool(returns.max()-returns[l]>tolerance)))
                x,_,_,_ = env.step(g,l)
                obs = torch.from_numpy(np.stack(r.agent_observations(env,x)))[None]
                state,prev = h,torch.tensor([[g,l]])
    counts = np.bincount([x['chosen'] for x in rows],minlength=3)
    result = dict(checkpoint=str(checkpoint),market=market,episodes=episodes,horizon=horizon,
        tolerance=tolerance,eval_seed=eval_seed,futures=futures,selection_counts=counts.tolist(),
        q_sampled_rank_agreement=float(np.mean([x['q_best']==x['best'] for x in rows])),
        best_sampled_counts=np.bincount([x['best'] for x in rows],minlength=3).tolist(),
        material_miss_rate=float(np.mean([x['material_miss'] for x in rows])),
        mean_sampled_advantage=float(np.mean([x['sampled_advantage'] for x in rows])),
        limitations='Paired sampled futures, frozen-policy continuation and finite-horizon comparison. Sample maximum is optimistic; this is not optimal-policy regret. Reference checks arithmetic and conservation, not author data or route implementation.',
        rows=rows)
    dest=Path(output) if output else Path(checkpoint).parent/f'counterfactual_{market}.json'
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,allow_nan=False),encoding='utf-8')
    print({k:v for k,v in result.items() if k!='rows'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--market',choices=['train','I','II'],default='II')
    p.add_argument('--episodes',type=int,default=30)
    p.add_argument('--horizon',type=int,default=5)
    p.add_argument('--tolerance',type=float,default=1.)
    p.add_argument('--output')
    p.add_argument('--eval-seed',type=int)
    p.add_argument('--futures',type=int,default=1)
    args=vars(p.parse_args())
    if args['episodes']<1 or args['horizon']<1 or args['tolerance']<0 or args['futures']<1:
        p.error('episodes/horizon must be positive and tolerance nonnegative')
    diagnose(**args)
