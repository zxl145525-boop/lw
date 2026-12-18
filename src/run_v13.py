"""Synthetic training extension. No checkpoint selection or validation feedback."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import random
import numpy as np
import torch
from market_v7 import SERIES
from run_v12 import collect,update,evaluate,make_config,r,save,schedule

ROOT=Path("outputs/v13")


def augmented(ep):
    price,demand=SERIES["train"]
    if ep%2==0:
        return price.copy(),demand.copy()
    rng=np.random.default_rng(130000+ep)
    offset=int(rng.integers(-7,8))
    p=np.roll(price,offset)+rng.normal(0,60,len(price))
    d=np.roll(demand,offset)
    # Vary seasonality while preserving monthly total demand.
    d=d.mean()+rng.uniform(.15,1.)*(d-d.mean())
    d=d*rng.lognormal(0,.1,len(d))
    return p,d*(demand.sum()/d.sum())


@contextmanager
def train_path(env,ep):
    key="augmented_v13"
    if key in SERIES:
        raise RuntimeError("nested augmentation")
    original=env.market_type
    SERIES[key]=augmented(ep)
    env.market_type=key
    try:
        yield
    finally:
        env.market_type=original
        del SERIES[key]


def run(seed,model):
    torch.set_num_threads(1)
    r.seed_all(seed)
    cfg=make_config()
    cfg.cycle_months=False
    cfg.replay_warmup=0
    cfg.dial_replay_steps_per_episode=10
    cfg.batch_size=8
    cfg.scale_reward_only=cfg.smooth_demand_input=True
    cfg.reward_scale,cfg.lr=.01,.001
    t=r.Trainer(r.PaperEnv(cfg,r.CustomerData(cfg,None,seed),seed),cfg,model=="dial",seed)
    out=ROOT/str(seed)/model
    out.mkdir(exist_ok=True,parents=True)
    memory,log=[],[]
    for ep in range(100):
        eps,lr=schedule(cfg,ep)
        for group in t.opt.param_groups:
            group["lr"]=lr
        with train_path(t.env,ep):
            month=collect(t,eps)
        memory.append(month)
        losses=[update(t,random.sample(memory,min(8,len(memory)))) for _ in range(10)]
        if (ep+1)%cfg.target_update==0:
            t.target.load_state_dict(t.net.state_dict())
        log.append(dict(episode=ep+1,epsilon=eps,lr=lr,loss=float(np.mean(losses)),
                        augmented=bool(ep%2),reward=month[6].gather(-1,month[5][:,None]).sum().item(),
                        counts=torch.bincount(month[5],minlength=3).tolist()))
        save(out/"training.json",log)
        if (ep+1)%20==0:
            print(seed,model,ep+1,log[-1]["counts"],flush=True)
    meta=dict(method="V13 synthetic domain augmentation, final epoch only",seed=seed,
              communication=t.communication,config=vars(cfg),epoch=100)
    torch.save(dict(**meta,model=t.net.state_dict()),out/"policy.pt")
    markets={k:evaluate(t,seed,k,30) for k in ("train","I","II")}
    save(out/"evaluation.json",dict(**meta,markets=markets))
    from probe_v12 import probe
    probe(out,seed,model)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--model",choices=("idqn","dial"),required=True)
    run(**vars(parser.parse_args()))
