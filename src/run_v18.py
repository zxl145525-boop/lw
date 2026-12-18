"""Training-only calibration of Lambda-to-Gamma signal strength in shared DIAL."""
from contextlib import contextmanager
import argparse
import shutil
import torch
import numpy as np
from run_v17 import regimes
from probe_v17 import ROOT as SOURCE,heldout,rollout,SERIES,save,r
from run_v11 import evaluate

ROOT=SOURCE.parent/"v18"
GAINS=(1.,.75,.5,.25)


@contextmanager
def receive(net,gain):
    """Scale incoming messages only for production, leaving the sender intact."""
    if not net.shared or gain not in GAINS:
        raise ValueError("Expected shared DIAL and positive calibration gain")
    def scale(module,args):
        obs,msg,prev,role,*rest=args
        return (obs,torch.where((role==0).reshape(-1,1,1),msg*gain,msg),prev,role,*rest)
    handle=net._pick(0).register_forward_pre_hook(scale)
    try:
        yield
    finally:
        handle.remove()


def calibrate(t,seed):
    scores=[]
    for gain in GAINS:
        returns=[]
        with receive(t.net,gain):
            for cycle in (8,9):
                for i in range(5):
                    assert "gain_train" not in SERIES
                    SERIES["gain_train"]=regimes(cycle,i)
                    try:
                        m,_=rollout(t.cfg,t.env.data,t.net,250000+seed*100+cycle*5+i,"normal",1,"gain_train")
                        returns.append(m["reward"])
                    finally:
                        del SERIES["gain_train"]
        scores.append(dict(gain=gain,rewards=returns,mean=float(np.mean(returns))))
    return max(scores,key=lambda x:x["mean"])["gain"],scores


@contextmanager
def load_v18(seed):
    """Load weights and activate the stored receiver gain for inference."""
    ck=torch.load(ROOT/str(seed)/"dial"/"policy.pt",map_location="cpu",weights_only=True)
    assert ck["seed"]==seed and ck["communication"]
    cfg=r.Config(**ck["config"])
    t=r.Trainer(r.PaperEnv(cfg,r.CustomerData(cfg,None,seed),seed),cfg,True,seed)
    t.net.load_state_dict(ck["model"])
    t.net.eval()
    with receive(t.net,ck["gain"]):
        yield t


def run(seed):
    torch.set_num_threads(1)
    r.seed_all(seed)
    source=SOURCE/str(seed)/"dial"
    out=ROOT/str(seed)/"dial"
    out.mkdir(exist_ok=True,parents=True)
    ck=torch.load(source/"policy.pt",map_location="cpu",weights_only=True)
    cfg=r.Config(**ck["config"])
    assert cfg.message_direction=="bidirectional"
    data=r.CustomerData(cfg,None,seed)
    t=r.Trainer(r.PaperEnv(cfg,data,seed),cfg,True,seed)
    t.net.load_state_dict(ck["model"])
    t.net.eval()
    gain,scores=calibrate(t,seed)
    meta={k:v for k,v in ck.items() if k!="model"}
    meta.update(method="V18 synthetic training-return signal calibration",gain=gain,scores=scores)
    torch.save(dict(**meta,model=ck["model"]),out/"policy.pt")
    print(seed,gain,[round(x["mean"],2) for x in scores],flush=True)
    with receive(t.net,gain):
        markets={k:evaluate(t,seed,k,30) for k in ("I","II")}
        save(out/"evaluation.json",dict(**meta,markets=markets))
        rows=[]
        for i in range(30):
            kind,p,d=heldout(i)
            assert "transfer17" not in SERIES
            SERIES["transfer17"]=(p,d)
            try:
                m,a=rollout(cfg,data,t.net,190000+seed*100+i,"normal",1,"transfer17")
                rows.append(dict(m,kind=kind,index=i,actions=a[0].tolist()))
            finally:
                del SERIES["transfer17"]
        save(out/"transfer.json",rows)
    # Reuse the unchanged independent baseline without training or selecting it again.
    baseline=ROOT/str(seed)/"idqn"
    baseline.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(SOURCE/str(seed)/"idqn"/"evaluation.json",baseline/"evaluation.json")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,required=True)
    run(ap.parse_args().seed)
