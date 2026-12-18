"""V13 final policy plus training-only distributor margin regularization."""
import argparse
from pathlib import Path
import torch
import numpy as np
from run_v13 import ROOT as PREV, r, save, evaluate, SERIES, augmented
from probe_v11 import rollout
from probe_v12 import probe

ROOT=Path("outputs/v14")


def margin_loss(scores,light=False):
    # [month,day,action]. An action is competitive when its score exceeds
    # the best other action. Encourage positive gaps on two distinct days.
    other=torch.maximum(scores.roll(1,-1),scores.roll(-1,-1))
    top=(scores-other).topk(1 if light else 2,dim=1).values
    return ((.01 if light else .04)-top).relu().square().mean()


def features(t,seed,cycle,paths=None):
    net=t.net
    layer=net._pick(1).q_lambda
    samples=[]
    # Both tasks call the shared head in DIAL. Capture only the Lambda call.
    h=layer.register_forward_pre_hook(lambda module,args:samples.append(args[0].detach().clone()))
    try:
        for i in range(5):
            p,d=augmented(0 if not i else 201+cycle*10+2*i)
            if i==1:
                d=np.full_like(d,d.mean())
            if i==2:
                order=np.argsort(-p)
                p,d=p[order],d[order]
            if i==3:
                d=d*1.5
            if paths is not None:
                p,d=paths(cycle,i)
            key="v14_train"
            assert key not in SERIES
            SERIES[key]=(p,d)
            try:
                rollout(t.cfg,t.env.data,net,42000+seed*100+cycle*5+i,"collect",1,key)
            finally:
                del SERIES[key]
    finally:
        h.remove()
    x=torch.cat(samples[1::2] if net.shared else samples)
    assert x.shape==(150,64)
    return x.reshape(5,30,64)


def run(seed,model,light=False,*,strength=None,paths=None):
    if paths is not None and strength!=1:
        raise ValueError("V17 uses fixed strength 1")
    if strength is not None and (not light or strength not in (0,.25,1,4,16)):
        raise ValueError("V16 requires the V15 settings and a declared strength")
    torch.set_num_threads(1)
    r.seed_all(seed)
    file=PREV.parent/"v12"/str(seed)/model/"last.pt" if light else PREV/str(seed)/model/"policy.pt"
    ck=torch.load(file,map_location="cpu",weights_only=True)
    assert ck["epoch"]==100
    cfg=r.Config(**ck["config"])
    t=r.Trainer(r.PaperEnv(cfg,r.CustomerData(cfg,None,seed),seed),cfg,model=="dial",seed)
    t.net.load_state_dict(ck["model"])
    t.net.eval()
    t.net.requires_grad_(False)
    layer=t.net._pick(1).q_lambda
    layer.requires_grad_(True)
    frozen=t.target._pick(1).q_lambda
    frozen.load_state_dict(layer.state_dict())
    frozen.requires_grad_(False)
    opt=torch.optim.Adam(layer.parameters(),lr=.00025 if light else .001)
    history,log=[],[]
    for cycle in range(0 if strength==0 else 8):
        history.append(features(t,seed,cycle,paths))
        x=torch.cat(history)
        original=frozen(x)
        for _ in range(100):
            scores=layer(x)
            gap=margin_loss(scores,light)
            anchor=(scores-original).square().mean()
            loss=(gap if strength is None else strength*gap)+(.75 if light else .15)*anchor
            opt.zero_grad()
            loss.backward()
            opt.step()
        log.append(dict(cycle=cycle+1,margin=gap.item(),anchor=anchor.item()))
    for name,state in t.net.state_dict().items():
        for k,value in state.items():
            if not k.startswith("q_lambda.") or name=="gamma":
                assert torch.equal(value,ck["model"][name][k])
    out=(ROOT.parent/"v15" if light else ROOT)/str(seed)/model
    if strength is not None:
        out=ROOT.parent/"v16"/f"{strength:g}"/str(seed)/model
    if paths is not None:
        out=ROOT.parent/"v17"/str(seed)/model
    out.mkdir(parents=True,exist_ok=True)
    meta=dict(method="V14 synthetic V13 plus output margin regularization",seed=seed,
              communication=t.communication,config=vars(cfg),epoch=100,head_cycles=log)
    if light:
        meta["method"]="V15 synthetic V12 epoch 100 only plus light output margin regularization"
    if strength is not None:
        import hashlib
        meta.update(method="V16 synthetic V12 final head ablation",strength=strength,
                    base_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    if paths is not None:
        meta.update(method="V17 synthetic price and demand regimes",path_generator=paths.__name__)
    torch.save(dict(**meta,model=t.net.state_dict()),out/"policy.pt")
    markets={k:evaluate(t,seed,k,30) for k in (("I","II") if strength is not None else ("train","I","II"))}
    save(out/"evaluation.json",dict(**meta,markets=markets))
    print(seed,model,[(k,v["covered"],v["selection_counts"]) for k,v in markets.items()],flush=True)
    if strength is None:
        probe(out,seed,model)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--model",choices=("idqn","dial"),required=True)
    parser.add_argument("--light",action="store_true")
    run(**vars(parser.parse_args()))
