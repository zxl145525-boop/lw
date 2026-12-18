"""Paper-aligned action-only baseline on frozen synthetic customers."""
import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch
from calibrate_v7 import config,r
from run_v11 import evaluate

ROOT=Path("outputs/v19")
SEEDS=(7,11,13,17,19,23,29,31,37,41)
DATA_SEED=1901


def settings():
    c=config(json.loads(Path("outputs/v7/calibration.json").read_text())["params"])
    c.run_mode="strict"
    c.appendix_routing=c.neutral_start=True
    c.holding_normalized=False
    c.holding_threshold=1.
    c.per_distributor_costs=None
    c.deployment_unit_cost=1.
    c.lr,c.epsilon,c.epsilon_decay=1e-4,.95,.90
    c.batch_size=16
    c.target_update=10
    c.td_loss="mse"
    return c


def init_state(c):
    # [agent, hidden1 + hidden2 + message received]
    return torch.zeros(2,128+64+c.message_dim)


def forward(net,state,obs,prev):
    batch=len(obs)
    def side(role):
        x=state[:,role]
        h=(x[None,:,:128].contiguous(),x[None,:,128:192].contiguous())
        ids=torch.full((batch,),role,dtype=torch.long)
        q,(h1,h2),sent=net._pick(role)(obs[:,role,None,:],x[:,None,192:],prev[:,role],ids,h)
        return q[role],torch.cat((h1[0],h2[0]),1),sent
    g,hg,sg=side(0)
    l,hl,sl=side(1)
    nxt=torch.stack((torch.cat((hg,sl),1),torch.cat((hl,sg),1)),1)
    return (g,l),nxt


def targets(reward,terminal,qs,gamma):
    return torch.stack([reward+gamma*(~terminal)*q.amax(1) for q in qs],1)


def history_context(net,state,observations,previous,valid):
    for i in range(valid.shape[1]):
        _,h=forward(net,state,observations[:,i],previous[:,i])
        state=h.masked_fill(~valid[:,i,None,None],0.)
    return state


def pack_history(history,window):
    recent=history[-(window-1):]
    pad=window-1-len(recent)
    state,obs,prev=(recent or history)[0]
    return (state,torch.stack([obs]*pad+[x[1] for x in recent]),
            torch.stack([prev]*pad+[x[2] for x in recent]),torch.arange(window-1)>=pad)


def update(t,rows):
    # Recompute the previous step so that recipients can train the sender.
    # Only stored *actual* transitions contribute to the loss.
    state,old_obs,old_prev,first,obs,prev,chosen,reward,terminal,nxt=(
        torch.stack(col) for col in zip(*rows))
    if first.ndim==1:
        old_obs,old_prev,first=old_obs[:,None],old_prev[:,None],(~first)[:,None]
    context=history_context(t.net,state,old_obs,old_prev,first)
    qs,_=forward(t.net,context,obs,prev)
    with torch.no_grad():
        h=history_context(t.target,state,old_obs,old_prev,first)
        _,h=forward(t.target,h,obs,prev)
        future,_=forward(t.target,h,nxt,chosen)
        y=targets(reward*t.cfg.reward_scale,terminal,future,t.cfg.gamma)
    actual=torch.stack([q.gather(1,chosen[:,i:i+1]).flatten() for i,q in enumerate(qs)],1)
    loss=(actual-y).square().mean()
    t.opt.zero_grad(set_to_none=True)
    loss.backward()
    for net in ([t.net.net] if t.net.shared else [t.net.net_g,t.net.net_l]):
        torch.nn.utils.clip_grad_norm_(net.parameters(),t.cfg.gradient_clip,error_if_nonfinite=True)
    grad=t.net.msg_head.weight.grad
    norm=0. if grad is None else float(grad.norm())
    t.opt.step()
    return loss.item(),norm


def episode(t,eps,memory,sampler,*,trajectory=None,window=2):
    c,env=t.cfg,t.env
    obs=torch.from_numpy(np.stack(r.agent_observations(env,env.reset())))
    prev=torch.tensor(c.initial_actions())
    state=init_state(c)
    old=state,obs,prev
    history=[]
    counts=[0,0,0]
    total=0.
    stats=[]
    for day in range(c.days):
        with torch.no_grad():
            qs,h=forward(t.net,state[None],obs[None],prev[None])
        choices=[]
        for q in qs:
            # Always draw the exploratory candidate, so the paired trials
            # consume equal numbers of random draws even under different Qs.
            explore=t.rng.random()<eps
            candidate=t.rng.randrange(q.shape[-1])
            choices.append(candidate if explore else int(q.argmax()))
        chosen=torch.tensor(choices)
        x,_,done,info=env.step(*choices)
        nxt=torch.from_numpy(np.stack(r.agent_observations(env,x)))
        reward=info["global_reward"]
        total+=reward
        counts[choices[1]]+=1
        if trajectory is not None:
            trajectory.append((obs,prev,chosen,torch.tensor(float(reward))))
            state,obs,prev=h[0],nxt,chosen
            continue
        prefix=(*old,torch.tensor(day==0))
        if window>2:
            if history:
                prefix=pack_history(history,window)
            else:
                prefix=(state,obs.repeat(window-1,1,1),prev.repeat(window-1,1),torch.zeros(window-1,dtype=torch.bool))
            history.append((state,obs,prev))
        row=(*prefix,obs,prev,chosen,torch.tensor(float(reward)),torch.tensor(done),nxt)
        batch=[row]+sampler.sample(memory,min(c.batch_size-1,len(memory)))
        stats.append(update(t,batch))
        memory.append(row)
        if len(memory)>c.replay_size:
            memory.pop(0)
        old=(state,obs,prev)
        state,obs,prev=h[0],nxt,chosen
    if trajectory is not None:
        return dict(reward=float(total),counts=counts,epsilon=eps)
    loss,grad=np.mean(stats,axis=0)
    return dict(reward=float(total),counts=counts,epsilon=eps,loss=float(loss),message_grad=float(grad))


def run(seed,model,scaled=False,smooth=False,*,daily_window=None):
    torch.set_num_threads(1)
    r.seed_all(seed)
    cfg=settings()
    if smooth:
        scaled=True
        cfg.smooth_demand_input=True
    if scaled:
        cfg.reward_scale=.001
        cfg.scale_reward_only=True
    data=r.CustomerData(cfg,None,DATA_SEED)
    t=r.Trainer(r.PaperEnv(cfg,data,seed+50000),cfg,model=="dial",seed)
    out=(ROOT.parent/"v19_scaled" if scaled else ROOT)/str(seed)/model
    if smooth:
        out=ROOT.parent/"v20"/str(seed)/model
    if daily_window is not None:
        assert smooth and daily_window in (2,7)
        out=ROOT.parent/"v22"/str(daily_window)/str(seed)/model
    out.mkdir(parents=True,exist_ok=True)
    memory,log=[],[]
    sampler=random.Random(seed+20000)
    for ep in range(100):
        log.append(episode(t,cfg.epsilon*cfg.epsilon_decay**ep,memory,sampler,window=daily_window or 2))
        if (ep+1)%cfg.target_update==0:
            t.target.load_state_dict(t.net.state_dict())
            (out/"training.json").write_text(json.dumps(log,allow_nan=False))
    meta=dict(seed=seed,data_seed=DATA_SEED,communication=t.communication,config=vars(cfg),
              method="V19 synthetic paper-aligned daily TD, 2-step gradient, final epoch",epoch=100)
    if scaled:
        meta["method"]="V19 diagnostic only, training reward expressed in thousands"
    if smooth:
        meta["method"]="V20 synthetic V19 scaled + smooth demand"
    if daily_window:
        steps=int(t.opt.state[t.net._pick(0).q_gamma.weight]["step"])
        assert steps==3000
        meta.update(method="V22 synthetic daily sliding replay",window=daily_window,updates=steps)
    torch.save(dict(**meta,model=t.net.state_dict()),out/"policy.pt")
    markets={k:evaluate(t,seed,k,30) for k in ("train","I","II")}
    (out/"evaluation.json").write_text(json.dumps(dict(**meta,markets=markets),allow_nan=False))
    if smooth and t.communication:
        muted={k:evaluate(t,seed,k,30,"zero") for k in ("I","II")}
        (out/"muted.json").write_text(json.dumps(muted,allow_nan=False))
    print(seed,model,[x["covered"] for x in markets.values()],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--model",choices=("dial","idqn"),required=True)
    p.add_argument("--scaled",action="store_true")
    p.add_argument("--smooth",action="store_true")
    run(**vars(p.parse_args()))
