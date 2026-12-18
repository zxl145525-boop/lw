"""Directional channel interventions, on exactly the paired V17 orders."""
import argparse
import torch
from probe_v17 import ROOT,BASE,load,heldout,rollout,SERIES,save


def directional(seed):
    torch.set_num_threads(1)
    rows=[]
    for version,folder in (("before",BASE),("after",ROOT)):
        cfg,data,net=load(folder,seed,"dial")
        for i in range(30):
            kind,p,d=heldout(i)
            assert "transfer17" not in SERIES
            SERIES["transfer17"]=(p,d)
            try:
                for mode in ("mute_to_production","mute_to_distributor"):
                    m,a=rollout(cfg,data,net,190000+seed*100+i,mode,1,"transfer17")
                    rows.append(dict(m,version=version,mode=mode,index=i,kind=kind,actions=a[0].tolist()))
            finally:
                del SERIES["transfer17"]
    save(ROOT/str(seed)/"dial"/"directional.json",rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,required=True)
    directional(ap.parse_args().seed)
