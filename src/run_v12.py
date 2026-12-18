"""Paired V12 runs. Validation sees training prices only."""
import argparse
import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from run_v11 import collect, update, evaluate, make_config, r

ROOT = Path("outputs/v12")


def schedule(cfg, ep):
    return max(.05, cfg.epsilon * cfg.epsilon_decay**ep), cfg.lr * (1 if ep < 60 else .25)


def validate(t,seed):
    # evaluate resets the actor's RNG. Never change subsequent exploration.
    old = t.rng
    try:
        return evaluate(t,seed+2000,"train",5)
    finally:
        t.rng = old


def save(path,obj):
    path.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False),encoding="utf-8")


def run(seed,model,recover=False):
    torch.set_num_threads(1)
    r.seed_all(seed)
    cfg = make_config()
    cfg.cycle_months = False
    cfg.replay_warmup = 0
    cfg.dial_replay_steps_per_episode = 10
    cfg.batch_size = 8
    cfg.scale_reward_only = cfg.smooth_demand_input = True
    cfg.reward_scale, cfg.lr = .01,.001
    t = r.Trainer(r.PaperEnv(cfg,r.CustomerData(cfg,None,seed),seed),cfg,model=="dial",seed)
    out = ROOT/str(seed)/model
    out.mkdir(exist_ok=True,parents=True)
    if recover:
        original=json.loads((out/"training.json").read_text())
        # Reconstruct the best validation-return checkpoint with all three
        # distributors observed in the five validation months.
        valid=[x for x in original if min(x.get("validation_counts",[0]))>0]
        stop=max(valid,key=lambda x:x["validation_reward"])["episode"]
    memory,log = [],[]
    best = -np.inf
    for ep in range(100):
        eps,lr = schedule(cfg,ep)
        for group in t.opt.param_groups:
            group["lr"] = lr
        month = collect(t,eps)
        memory.append(month)
        losses = [update(t,random.sample(memory,min(8,len(memory)))) for _ in range(10)]
        if (ep+1)%cfg.target_update==0:
            t.target.load_state_dict(t.net.state_dict())
        row = dict(episode=ep+1,epsilon=eps,lr=lr,loss=float(np.mean(losses)),
                   reward=month[6].gather(-1,month[5][:,None]).sum().item(),
                   counts=torch.bincount(month[5],minlength=3).tolist())
        if (ep+1)%10==0:
            m = validate(t,seed)
            score = row["validation_reward"] = m["mean_global_reward"]
            row["validation_counts"] = m["selection_counts"]
            if score > best:
                best,epoch,state = score,ep+1,deepcopy(t.net.state_dict())
            print(seed,model,ep+1,round(score,2),row["validation_counts"],flush=True)
        log.append(row)
        if recover:
            if row!=original[ep]:
                raise RuntimeError(f"Non-deterministic replay at epoch {ep+1}")
            if ep+1==stop:
                torch.save(dict(config=vars(cfg),model=t.net.state_dict(),epoch=stop),out/"recovered.pt")
                return
            continue
        save(out/"training.json",log)
    meta = dict(seed=seed,communication=t.communication,config=vars(cfg),
                method="V12 synthetic V11 extension, eps>=.05, lr x.25 after 60, validation reward",
                selected_epoch=epoch,validation_reward=best)
    torch.save(dict(**meta,model=state),out/"policy.pt")
    torch.save(dict(config=vars(cfg),model=t.net.state_dict(),epoch=100),out/"last.pt")
    t.net.load_state_dict(state)
    markets = {k:evaluate(t,seed,k,30) for k in ("train","I","II")}
    save(out/"evaluation.json",dict(**meta,markets=markets))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--model",choices=("idqn","dial"),required=True)
    parser.add_argument("--recover",action="store_true")
    run(**vars(parser.parse_args()))
