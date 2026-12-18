"""Experimental all-action credit assignment. Real policy evaluation never branches."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F
from run_v10 import make_config, r

ROOT = Path("outputs/v11_verified")


def branch(env, production, chosen):
    # Copy BEFORE execution. Only the chosen branch advances the live environment.
    trials = [deepcopy(env) if d != chosen else env for d in range(3)]
    rewards, next_l = [], []
    for d, trial in enumerate(trials):
        obs, _, _, info = trial.step(production, d)
        views = r.agent_observations(trial, obs)
        if d == chosen:
            live = views
        rewards.append(info["global_reward"])
        next_l.append(views[1])
    return live, rewards, next_l


def collect(t, eps):
    env = t.env
    og,ol = r.agent_observations(env,env.reset())
    mg = ml = np.zeros(t.cfg.message_dim,np.float32)
    pg,pl = t.cfg.initial_actions()
    hg = hl = None
    rows = []
    for _ in range(t.cfg.days):
        g,hg,sg = t.act(og,mg,pg,0,eps,hg)
        l,hl,sl = t.act(ol,ml,pl,1,eps,hl)
        (ng,nl), rewards, alt_obs = branch(env,g,l)
        rows.append((og,ol,pg,pl,g,l,rewards,alt_obs))
        og,ol,pg,pl = ng,nl,g,l
        mg,ml = r.route_messages(sg,sl,t.cfg,t.communication)
    return tuple(torch.as_tensor(np.asarray(col)) for col in zip(*rows))


def unroll(net,batch,cfg,alternatives=False):
    # Separate calls keep independent GRU histories in IDQN as well as DIAL.
    og,ol,pg,pl,_,_,_,next_l = batch
    n = len(og)
    gnet,lnet = net._pick(0),net._pick(1)
    tg = torch.zeros(n,dtype=torch.long)
    tl = torch.ones_like(tg)
    mg = ml = og.new_zeros(n,1,cfg.message_dim)
    hg = hl = None
    gs,ls,boot = [],[],[]
    for day in range(cfg.days):
        (qg,_),hg,sg = gnet(og[:,day:day+1],mg,pg[:,day],tg,hg)
        (_,ql),hl,sl = lnet(ol[:,day:day+1],ml,pl[:,day],tl,hl)
        mg,ml = sl.unsqueeze(1),sg.unsqueeze(1)
        gs.append(qg)
        ls.append(ql)
        if alternatives and day+1 < cfg.days:
            # For each branch, its own next inventory and previous distributor.
            h = tuple(v.repeat_interleave(3,dim=1) for v in hl)
            (_,q),_,_ = lnet(next_l[:,day].reshape(n*3,1,3),ml.repeat_interleave(3,0),
                              torch.arange(3).repeat(n),tl.repeat_interleave(3),h)
            boot.append(q.max(1).values.reshape(n,3))
    return torch.stack(gs,1),torch.stack(ls,1),torch.stack(boot+[torch.zeros_like(ls[0])],1)


def update(t,months):
    batch = tuple(torch.stack(x) for x in zip(*months))
    g,l,rewards = batch[4:7]
    with torch.no_grad():
        future,_,alt = unroll(t.target,batch,t.cfg,True)
        reward = rewards.float()*t.cfg.reward_scale
        yg = reward.gather(-1,l[...,None]).squeeze(-1)
        yg += t.cfg.gamma * F.pad(future[:,1:].amax(-1),(0,1))
        yl = reward + t.cfg.gamma*alt
    qg,ql,_ = unroll(t.net,batch,t.cfg)
    # Separate the state value from action differences in the loss only.
    # The actions at evaluation remain argmax of the original three scores.
    delta = ql-yl
    relative = delta-delta.mean(-1,keepdim=True)
    loss = F.mse_loss(qg.gather(-1,g[...,None]).squeeze(-1),yg)
    loss = loss + delta.mean(-1).square().mean() + 30*relative.square().mean()
    t.opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(t.net.parameters(),t.cfg.gradient_clip,error_if_nonfinite=True)
    t.opt.step()
    return loss.item()


def train(t,episodes):
    memory,log = [],[]
    for ep in range(episodes):
        eps = t.cfg.epsilon*t.cfg.epsilon_decay**ep
        month = collect(t,eps)
        memory.append(month)
        losses = [update(t,random.sample(memory,min(8,len(memory)))) for _ in range(10)]
        if (ep+1)%t.cfg.target_update==0:
            t.target.load_state_dict(t.net.state_dict())
        total = month[6].gather(-1,month[5][:,None]).sum().item()
        log.append(dict(episode=ep,reward=total,epsilon=eps,loss=float(np.mean(losses)),
                        counts=torch.bincount(month[5],minlength=3).tolist()))
    return log


def evaluate(t,seed,market,episodes,mode="none"):
    cfg = deepcopy(t.cfg)
    cfg.message_ablation = mode
    env = r.PaperEnv(cfg,t.env.data,seed+(100 if market=="train" else 101),market)
    actions = []
    step = env.step
    def record(g,l):
        actions.append([int(g),int(l)])
        return step(g,l)
    env.step = record
    t.rng = random.Random(seed)
    m = r.evaluate(env,t,episodes)
    a = np.array(actions).reshape(episodes,cfg.days,2)
    counts = np.array([np.bincount(month[:,1],minlength=3) for month in a])
    m.update(actions=a.tolist(),covered=int(np.all(counts>0,axis=1).sum()),
             switched=int((np.diff(a[:,:,1],axis=1)!=0).any(1).sum()),
             changes=int((np.diff(a[:,:,1],axis=1)!=0).sum()),
             welfare=[float(np.mean([r.weighted_welfare_ratio(c,w) for c in counts])) for w in r.SCENARIO_WEIGHTS])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--model",choices=["dial","idqn"],required=True)
    ap.add_argument("--smoke",action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    seed=args.seed
    r.seed_all(seed)
    cfg=make_config()
    cfg.cycle_months=False
    cfg.replay_warmup=0
    cfg.dial_replay_steps_per_episode=10
    cfg.batch_size=8
    cfg.scale_reward_only=True
    cfg.reward_scale=.01
    cfg.lr=.001
    cfg.smooth_demand_input=True
    out=ROOT/("smoke" if args.smoke else str(seed))/args.model
    out.mkdir(parents=True,exist_ok=True)
    t=r.Trainer(r.PaperEnv(cfg,r.CustomerData(cfg,None,seed),seed),cfg,args.model=="dial",seed)
    log=train(t,2 if args.smoke else 100)
    metadata=dict(seed=seed,config=vars(cfg),communication=t.communication,
                  method="V11 synthetic all-distributor TD extension, relative loss weight 30")
    torch.save(dict(**metadata,model=t.net.state_dict()),out/"policy.pt")
    (out/"training.json").write_text(json.dumps(log,allow_nan=False))
    metrics={}
    for market in ("train","I","II"):
        m=evaluate(t,seed,market,2 if args.smoke else 30)
        metrics[market]=m
        print(seed,args.model,market,m["selection_counts"],m["covered"],m["switched"],m["mean_global_reward"],flush=True)
    (out/"evaluation.json").write_text(json.dumps(dict(**metadata,markets=metrics),allow_nan=False))


if __name__=="__main__":
    main()
