"""Out-of-distribution evaluation only. No fitting on held-out paths."""
import argparse
import numpy as np
import torch
from market_v7 import SERIES
from probe_v11 import rollout
from run_v12 import ROOT, r, save


def same_weights(x,y):
    if isinstance(x,dict):
        return isinstance(y,dict) and x.keys()==y.keys() and all(same_weights(v,y[k]) for k,v in x.items())
    return torch.equal(x,y) if torch.is_tensor(x) else x==y


def curve(index):
    rng=np.random.default_rng(87000+index)
    x=np.linspace(0,1,30)
    kind=("rise","cycles","shock")[index//10]
    if kind=="rise":
        z=2*x-1
    elif kind=="cycles":
        z=np.sin(2*np.pi*rng.uniform(1.5,3)*x+rng.uniform(0,6))
    else:
        z=np.where(np.arange(30)<rng.integers(8,22),1.,-1.)*(-1)**index
    price=4000+z*rng.uniform(500,950)+rng.normal(0,75,30)
    demand=3600-2*(price-4000)+rng.normal(0,350,30)
    return kind,price,np.clip(demand,500,7500)


def probe(root,seed,model,baseline=False):
    source=ROOT.parent/"v11_verified"/str(seed)/model if baseline else root
    ck=torch.load(source/"policy.pt",map_location="cpu",weights_only=True)
    cfg=r.Config(**ck["config"])
    data=r.CustomerData(cfg,None,seed)
    net=r.AgentNetworks(cfg,model=="dial")
    net.load_state_dict(ck["model"])
    net.eval()
    rows=[]
    for i in range(30):
        kind,p,d=curve(i)
        stream=60000+seed*100+i
        _,ref=rollout(cfg,data,net,stream,"reference",1)
        key=f"unseen_{i}"
        assert key not in SERIES
        SERIES[key]=(p,d)
        try:
            m,a=rollout(cfg,data,net,stream,"greedy",1,key)
            fixed=[rollout(cfg,data,net,stream,j,1,key)[0]["reward"] for j in range(3)]
        finally:
            del SERIES[key]
        rows.append(dict(**m,kind=kind,index=i,price=p.tolist(),demand=d.tolist(),
                         stream=stream,actions=a[0].tolist(),fixed=fixed,
                         ref_actions=ref[0].tolist(),
                         changed_days=int((a[:,:,1]!=ref[:,:,1]).sum())))
    save(root/("ood_v11.json" if baseline else "ood.json"),rows)
    print(seed,model,sum(m["switch_months"] for m in rows),
          sum(min(m["counts"])>0 for m in rows),np.mean([m["reward"] for m in rows]),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--model",choices=("dial","idqn"),required=True)
    group=ap.add_mutually_exclusive_group()
    group.add_argument("--baseline",action="store_true")
    group.add_argument("--coverage",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(1)
    path=ROOT/str(args.seed)/args.model
    if args.coverage:
        import json
        out=ROOT/"coverage"/str(args.seed)/args.model
        ck=torch.load(out/"policy.pt",map_location="cpu",weights_only=True)
        for source,file in [(path,"ood.json"),(ROOT.parent/"v11_verified"/str(args.seed)/args.model,"ood_v11.json")]:
            other=torch.load(source/"policy.pt",map_location="cpu",weights_only=True)
            if ck["config"]==other["config"] and same_weights(ck["model"],other["model"]):
                save(out/"ood.json",json.loads((path/file).read_text()))
                break
        else:
            probe(out,args.seed,args.model)
    else:
        probe(path,args.seed,args.model,args.baseline)
