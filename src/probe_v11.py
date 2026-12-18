"""Deterministic greedy held-out checks, including fixed-distributor policies."""
import argparse
import json
import numpy as np
import torch
from run_v11 import ROOT,r


@torch.no_grad()
def rollout(cfg,data,net,stream,mode,months=5,market="train"):
    env = r.PaperEnv(cfg,data,stream,market)
    actions,totals,flips = [],[],0
    for _ in range(months):
        og,ol = r.agent_observations(env,env.reset())
        pg,pl = cfg.initial_actions()
        hg = hl = None
        mg = ml = torch.zeros(1,1,cfg.message_dim)
        total = 0.
        month = []
        for day in range(cfg.days):
            def forward(obs,msg,prev,role,hidden):
                return net(torch.tensor(obs).view(1,1,3),msg,torch.tensor([prev]),torch.tensor([role]),hidden)
            (qg,_),hg,sg = forward(og,mg,pg,0,hg)
            (_,ql),new_hl,sl = forward(ol,ml,pl,1,hl)
            g,l = int(qg.argmax()),int(ql.argmax())
            if mode=="greedy":
                # Hold history and price fixed, change only the observed stock.
                low,high = ol.copy(),ol.copy()
                low[0],high[0] = .1,.9
                flips += int(forward(low,ml,pl,1,hl)[0][1].argmax()!=forward(high,ml,pl,1,hl)[0][1].argmax())
            hl = new_hl
            if isinstance(mode,int):
                l = mode
            obs,rewards,_,_ = env.step(g,l)
            total += float(rewards.sum())
            month.append((g,l))
            pg,pl = g,l
            mg,ml = sl[:,None],sg[:,None]
            if mode in ("zero","mute_to_production"):
                mg = torch.zeros_like(mg)
            if mode in ("zero","mute_to_distributor"):
                ml = torch.zeros_like(ml)
            og,ol = r.agent_observations(env,obs)
        actions.append(month)
        totals.append(total)
    a = np.asarray(actions)
    return dict(monthly=totals,reward=float(np.mean(totals)),counts=np.bincount(a[:,:,1].ravel(),minlength=3).tolist(),
                switch_months=int(np.any(np.diff(a[:,:,1],axis=1)!=0,axis=1).sum()),
                stock_flips=flips if mode=="greedy" else None),a


def main(seed):
    torch.set_num_threads(1)
    root = ROOT/str(seed)/"dial"
    ck = torch.load(root/"policy.pt",map_location="cpu")
    cfg = r.Config(**ck["config"])
    data = r.CustomerData(cfg,None,seed)
    net = r.AgentNetworks(cfg,True)
    net.load_state_dict(ck["model"])
    net.eval()
    results = {}
    for mode in ("greedy","zero",0,1,2):
        row,actions = rollout(cfg,data,net,seed+5000,mode)
        if mode=="greedy":
            ref = actions
        row["changes_vs_greedy"] = (ref!=actions).sum(axis=(0,1)).tolist()
        results[str(mode)]=row
    (root/"heldout.json").write_text(json.dumps(results,indent=2))
    print(seed,[(k,round(v["reward"],2),v["counts"],v["stock_flips"],v["changes_vs_greedy"]) for k,v in results.items()])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    main(parser.parse_args().seed)
