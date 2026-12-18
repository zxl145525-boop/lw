"""Matched recurrent replay: only the detach interval varies across arms."""
import argparse
import json
import random
from pathlib import Path
import torch
from run_v19 import settings,SEEDS,DATA_SEED,r,init_state,forward,episode,evaluate

ROOT=Path("outputs/v21")
WINDOWS=(2,7,30)


def replay(net,obs,prev,window):
    state=obs.new_zeros(len(obs),2,192+net._pick(0).msg_dim)
    values=[]
    for day in range(obs.shape[1]):
        if day and day%window==0:
            state=state.detach()
        q,state=forward(net,state,obs[:,day],prev[:,day])
        values.append(q)
    return tuple(torch.stack(xs,1) for xs in zip(*values))


def update(t,months,window):
    obs,prev,chosen,reward=map(torch.stack,zip(*months))
    with torch.no_grad():
        future=replay(t.target,obs,prev,t.cfg.days)
        y=torch.stack([reward*t.cfg.reward_scale+t.cfg.gamma*torch.nn.functional.pad(
            q[:,1:].amax(-1),(0,1)) for q in future],-1)
    qs=replay(t.net,obs,prev,window)
    actual=torch.stack([q.gather(-1,chosen[:,:,i:i+1]).squeeze(-1) for i,q in enumerate(qs)],-1)
    loss=(actual-y).square().mean()
    t.opt.zero_grad(set_to_none=True)
    loss.backward()
    for net in ([t.net.net] if t.net.shared else [t.net.net_g,t.net.net_l]):
        torch.nn.utils.clip_grad_norm_(net.parameters(),t.cfg.gradient_clip,error_if_nonfinite=True)
    grad=t.net.msg_head.weight.grad
    norm=0. if grad is None else float(grad.norm())
    t.opt.step()
    return loss.item(),norm


def run(seed,model,window):
    torch.set_num_threads(1)
    r.seed_all(seed)
    cfg=settings()
    cfg.smooth_demand_input=cfg.scale_reward_only=True
    cfg.reward_scale=.001
    data=r.CustomerData(cfg,None,DATA_SEED)
    t=r.Trainer(r.PaperEnv(cfg,data,seed+50000),cfg,model=="dial",seed)
    path=ROOT/str(window)/str(seed)/model
    path.mkdir(exist_ok=True,parents=True)
    memory,log=[],[]
    sampler=random.Random(seed+20000)
    def save(file,value):
        (path/file).write_text(json.dumps(value,allow_nan=False))
    for ep in range(100):
        eps=cfg.epsilon*cfg.epsilon_decay**ep
        rows=[]
        entry=episode(t,eps,None,None,trajectory=rows)
        assert len(rows)==cfg.days
        month=tuple(map(torch.stack,zip(*rows)))
        batch=[month]+sampler.sample(memory,min(cfg.batch_size-1,len(memory)))
        entry["loss"],entry["message_grad"]=update(t,batch,window)
        memory.append(month)
        log.append(entry)
        if (ep+1)%cfg.target_update==0:
            t.target.load_state_dict(t.net.state_dict())
            save("training.json",log)
    meta=dict(seed=seed,data_seed=DATA_SEED,communication=t.communication,config=vars(cfg),
              window=window,epoch=100,method="V21 synthetic monthly replay, one optimizer step per episode")
    torch.save(dict(**meta,model=t.net.state_dict()),path/"policy.pt")
    markets={k:evaluate(t,seed,k,30) for k in ("train","I","II")}
    save("evaluation.json",dict(**meta,markets=markets))
    if t.communication:
        save("muted.json",{k:evaluate(t,seed,k,30,"zero") for k in ("I","II")})
    print(seed,model,window,[v["covered"] for v in markets.values()],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",nargs="+",type=int,default=SEEDS)
    p.add_argument("--window",nargs="+",type=int,choices=WINDOWS,default=WINDOWS)
    args=p.parse_args()
    for s in args.seed:
        for w in args.window:
            for m in ("dial","idqn"):
                run(s,m,w)
