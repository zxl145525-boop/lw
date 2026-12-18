"""Compare learned Q rankings with one-day branch returns, after training."""
import argparse
import json
import numpy as np
import torch
from run_v11 import branch
from run_v13 import ROOT,r,save


def diagnose(version):
    torch.set_num_threads(1)
    path=ROOT.parent/"v12/coverage/7/idqn" if version=="v12" else ROOT/"7/idqn"
    ck=torch.load(path/"policy.pt",map_location="cpu",weights_only=True)
    cfg=r.Config(**ck["config"])
    data=r.CustomerData(cfg,None,7)
    t=r.Trainer(r.PaperEnv(cfg,data,7),cfg,False,7)
    t.net.load_state_dict(ck["model"])
    t.net.eval()
    reference=json.loads((path/"evaluation.json").read_text())["markets"]
    result={}
    for market in ("train","I","II"):
        env=r.PaperEnv(cfg,data,107 if market=="train" else 108,market)
        t.rng.seed(7)
        q=[]
        handle=t.net._pick(1).q_lambda.register_forward_hook(
            lambda module,args,out:q.append(out.detach().numpy()[0].copy()))
        actions,rewards=[],[]
        for _ in range(5):
            og,ol=r.agent_observations(env,env.reset())
            pg,pl=cfg.initial_actions()
            h1=h2=None
            z=np.zeros(cfg.message_dim,np.float32)
            for day in range(30):
                g,h1,_=t.act(og,z,pg,0,0.,h1)
                l,h2,_=t.act(ol,z,pl,1,0.,h2)
                (og,ol),rs,_=branch(env,g,l)
                actions.append([g,l])
                rewards.append(rs)
                pg,pl=g,l
        handle.remove()
        np.testing.assert_array_equal(actions,np.asarray(reference[market]["actions"][:5]).reshape(-1,2))
        q=np.asarray(q)
        re=np.asarray(rewards)
        assert q.shape==re.shape==(150,3)
        labels=np.asarray(actions)[:,1]
        result[market]=dict(counts=np.bincount(labels,minlength=3).tolist(),
            lpb_strict_best_days=int((re[:,2]>re[:,:2].max(1)).sum()),
            lpb_above_chosen=int((re[:,2]>re[np.arange(150),labels]).sum()),
            median_lpb_q_gap=float(np.median(q.max(1)-q[:,2])),
            actions=actions,q=q.tolist(),rewards=re.tolist())
        print(version,market,list(result[market].values())[:4],flush=True)
    save(ROOT/f"{version}_seed7_diagnostic.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("version",choices=("v12","v13"))
    diagnose(p.parse_args().version)
