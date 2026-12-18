"""Frozen DIAL, same simulator streams with and without both messages."""
import argparse
import json
import torch
from run_v19 import ROOT,r,settings,DATA_SEED,evaluate


def intervene(seed,scaled=False):
    torch.set_num_threads(1)
    cfg=settings()
    data=r.CustomerData(cfg,None,DATA_SEED)
    folder=(ROOT.parent/"v19_scaled" if scaled else ROOT)/str(seed)/"dial"
    model=torch.load(folder/"policy.pt",map_location="cpu",weights_only=True)
    t=r.Trainer(r.PaperEnv(cfg,data,seed),cfg,True,seed)
    t.net.load_state_dict(model["model"])
    t.net.eval()
    results={k:evaluate(t,seed,k,30,"zero") for k in ("I","II")}
    (folder/"muted.json").write_text(json.dumps(results,allow_nan=False))
    print(seed,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,nargs="+",required=True)
    p.add_argument("--scaled",action="store_true")
    args=p.parse_args()
    for seed in args.seed:
        intervene(seed,args.scaled)
