"""Paired tests of communication, order sensitivity and transfer."""
from pathlib import Path
import argparse
import numpy as np
import torch
from run_v14 import rollout, SERIES, r, save

ROOT=Path("outputs/v17")
BASE=ROOT.parent/"v16/1"


def load(folder,seed,model):
    ck=torch.load(folder/str(seed)/model/"policy.pt",map_location="cpu",weights_only=True)
    cfg=r.Config(**ck["config"])
    net=r.AgentNetworks(cfg,model=="dial")
    net.load_state_dict(ck["model"])
    return cfg,r.CustomerData(cfg,None,seed),net.eval()


def diagnostic(folder):
    cfg,data,net=load(folder,13,"dial")
    p,d=SERIES["I"]
    rows=[]
    for key,orders in [("original",d),("flat",np.full_like(d,d.mean())),("reversed",d[::-1])]:
        assert "order_probe" not in SERIES
        SERIES["order_probe"]=(p,orders)
        try:
            for mode in ("normal","zero"):
                m,a=rollout(cfg,data,net,114,mode,5,"order_probe")
                rows.append(dict(m,order=key,mode=mode,actions=a.tolist()))
                print(key,mode,m["counts"],round(m["reward"],2),flush=True)
        finally:
            del SERIES["order_probe"]
    ROOT.mkdir(exist_ok=True,parents=True)
    save(ROOT/("before.json" if folder==BASE else "after.json"),rows)


def heldout(i):
    rng=np.random.default_rng(171000+i)
    x=np.linspace(-1,1,30)
    kind=("trend","cycle","shock")[i//10]
    z={"trend":x,"cycle":np.sin(x*rng.uniform(3,8)+rng.uniform(0,6)),
       "shock":np.where(x<rng.uniform(-.5,.5),-1.,1.)}[kind]*(-1)**i
    p=4000+rng.uniform(400,900)*z+rng.normal(0,85,30)
    d=3400-rng.uniform(.2,2.5)*(p-4000)+rng.normal(0,320,30)
    return kind,p,np.maximum(350,d)


def paired(seed,model):
    out=ROOT/str(seed)/model
    rows=[]
    for name,folder in (("before",BASE),("after",ROOT)):
        cfg,data,net=load(folder,seed,model)
        for i in range(30):
            kind,p,d=heldout(i)
            assert "transfer17" not in SERIES
            SERIES["transfer17"]=(p,d)
            try:
                for mode in (("normal","zero") if model=="dial" else ("normal",)):
                    m,a=rollout(cfg,data,net,190000+seed*100+i,mode,1,"transfer17")
                    rows.append(dict(m,version=name,mode=mode,index=i,kind=kind,actions=a[0].tolist()))
            finally:
                del SERIES["transfer17"]
    save(out/"paired.json",rows)


if __name__=="__main__":
    torch.set_num_threads(1)
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("before","after"))
    diagnostic(BASE if ap.parse_args().stage=="before" else ROOT)
