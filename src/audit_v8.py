"""Assess production/distributor interaction without using validation results."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import numpy as np
from audit_v7 import collect, COSTS, ROOT
from run_v7 import frozen_config


def measure(data, eta, costs):
    score = data[...,0] + eta*data[...,1] - np.array(costs)
    # Ignore action 0. Exclude ties rather than defaulting to the first tier.
    q = score[:,1:,:]
    mask = np.isclose(q, q.max(axis=2,keepdims=True),atol=1e-7,rtol=0)
    sole = mask & (mask.sum(axis=2,keepdims=True)==1)
    switches = sole.any(axis=1).sum(axis=1)>1
    best = score.max(axis=1)
    joint = np.isclose(best,best.max(axis=1,keepdims=True),atol=1e-7,rtol=0)
    wins = joint[joint.sum(axis=1)==1].sum(axis=0)
    fixed = best.mean(axis=0).argmax()
    gain = best.max(axis=1)-best[:,fixed]
    return dict(eta=eta,costs=costs,states=len(score),switches=int(switches.sum()),
                winners_by_production=sole.sum(axis=0).tolist(),joint_winners=wins.tolist(),
                ties=int(len(score)-wins.sum()),best_fixed=int(fixed),
                hindsight_gain=float(gain.mean()))


if __name__=="__main__":
    out = ROOT.with_name("v8")
    out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        data = np.array(list(pool.map(partial(collect,appendix=True),range(41,46)))).reshape(1000,11,3,2)
    np.save(out/"audit_components.npy",data)
    _,_,setting = frozen_config()
    rows = [measure(data,eta,costs) for eta in (-.1,-.05,-.01,-.001,0,.1) for costs in COSTS]
    pair = {name:measure(x,setting["eta"],setting["costs"]) for name,x in
            (("v7",np.load(ROOT/"audit_components.npy")),("v8",data))}
    (out/"interaction.json").write_text(json.dumps(dict(paired=pair,sensitivity=rows),indent=2))
    print(pair)
