"""Separate coverage-aware selection experiment. Never reads test outcomes."""
import argparse
from pathlib import Path
import numpy as np
import torch
from market_v7 import SERIES
from run_v12 import ROOT, r, save, evaluate
from probe_v11 import rollout


def rank(m):
    return (m["covered"],m["switched"],m["reward"])


def assess(t,seed):
    prices,demand=SERIES["train"]
    rows=[]
    for i,shift in enumerate((0,-4,4)):
        key="selection_shift"
        assert key not in SERIES
        SERIES[key]=(np.roll(prices,shift),np.roll(demand,shift))
        try:
            m,a=rollout(t.cfg,t.env.data,t.net,seed+3100+100*i,"validation",3,key)
            rows.append(dict(shift=shift,reward=m["reward"],switched=m["switch_months"],
                             covered=sum(len(set(x))==3 for x in a[:,:,1])))
        finally:
            del SERIES[key]
    return dict(covered=sum(v["covered"] for v in rows),switched=sum(v["switched"] for v in rows),
                reward=float(np.mean([v["reward"] for v in rows])),detail=rows)


def rescue(seed,model):
    import json
    from probe_v12 import probe
    from run_v12 import run
    torch.set_num_threads(1)
    previous=ROOT/"coverage"/str(seed)/model
    previous_ck=torch.load(previous/"policy.pt",map_location="cpu",weights_only=True)
    scores=previous_ck["scores"]
    if max(row["covered"] for row in scores.values())>0:
        return
    path=ROOT/str(seed)/model
    log=json.loads((path/"training.json").read_text())
    if not any(min(row.get("validation_counts",[0]))>0 for row in log):
        return
    if not (path/"recovered.pt").exists():
        run(seed,model,recover=True)
    ck=torch.load(path/"recovered.pt",map_location="cpu",weights_only=True)
    cfg=r.Config(**ck["config"])
    t=r.Trainer(r.PaperEnv(cfg,r.CustomerData(cfg,None,seed),seed),cfg,model=="dial",seed)
    t.net.load_state_dict(ck["model"])
    t.net.eval()
    name="epoch"+str(ck["epoch"])
    scores[name]=assess(t,seed)
    print(name,scores[name],flush=True)
    if max(scores,key=lambda k:rank(scores[k]))!=name:
        return
    out=ROOT/"rescue"/str(seed)/model
    out.mkdir(parents=True,exist_ok=True)
    meta=dict(method="Synthetic V12 zero-coverage fallback",seed=seed,communication=t.communication,
              config=vars(cfg),chosen=name,scores=scores)
    torch.save(dict(**meta,model=t.net.state_dict()),out/"policy.pt")
    markets={k:evaluate(t,seed,k,30) for k in ("train","I","II")}
    save(out/"evaluation.json",dict(**meta,markets=markets))
    probe(out,seed,model)


def select(seed,model):
    torch.set_num_threads(1)
    r.seed_all(seed)
    path=ROOT/str(seed)/model
    out=ROOT/"coverage"/str(seed)/model
    out.mkdir(parents=True,exist_ok=True)
    candidates={"v11":Path("outputs/v11_verified")/str(seed)/model/"policy.pt",
                "v12":path/"policy.pt","last":path/"last.pt"}
    scores={}
    best=None
    for name,file in candidates.items():
        ck=torch.load(file,map_location="cpu",weights_only=True)
        cfg=r.Config(**ck["config"])
        t=r.Trainer(r.PaperEnv(cfg,r.CustomerData(cfg,None,seed),seed),cfg,model=="dial",seed)
        t.net.load_state_dict(ck["model"])
        t.net.eval()
        scores[name]=assess(t,seed)
        if best is None or rank(scores[name])>rank(scores[best]):
            best,chosen=name,t
    meta=dict(method="Synthetic V12 coverage-aware validation",seed=seed,communication=chosen.communication,
              config=vars(chosen.cfg),chosen=best,scores=scores)
    torch.save(dict(**meta,model=chosen.net.state_dict()),out/"policy.pt")
    print(seed,model,best,[rank(x) for x in scores.values()],flush=True)
    markets={k:evaluate(chosen,seed,k,30) for k in ("train","I","II")}
    save(out/"evaluation.json",dict(**meta,markets=markets))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--model",choices=("dial","idqn"),required=True)
    ap.add_argument("--rescue",action="store_true")
    args=ap.parse_args()
    (rescue if args.rescue else select)(args.seed,args.model)
