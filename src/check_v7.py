"""Can pre-decision inventory and price predict distributor advantage?"""
import json
import numpy as np
from calibrate_v7 import ROOT, config, SERIES
from run_v7 import choose


def main():
    setting = choose(json.loads((ROOT/"audit.json").read_text()))
    transitions = np.load(ROOT/"audit_components.npy")
    scores = transitions[...,0] + setting["eta"]*transitions[...,1] - setting["costs"]
    # Recover the paired state design from audit_v7.collect, not future orders.
    inventory = np.concatenate([np.random.default_rng(s).uniform(0,1,200) for s in range(41,46)])
    price = np.tile(SERIES["train"][0][np.arange(200)%30],5)
    obs = np.column_stack((inventory,price))
    obs = obs/obs[:600].std(axis=0)
    test = scores[600:]
    dist = ((obs[600:,None]-obs[None,:600])**2).sum(axis=2)
    pred = scores[dist.argsort(axis=1)[:,:20]].mean(axis=1)
    production,tier = np.divmod(pred.reshape(len(test),-1).argmax(axis=1),3)
    idx = np.arange(len(test))
    fixed = int(scores[:600].mean(axis=0).max(axis=0).argmax())
    result = dict(method="20-neighbour immediate reward estimate; fixed tier uses same production",
                  calibration_seeds=[41,42,43],diagnostic_seeds=[44,45],
                  caveat="Same design used for cost selection. Exploratory, not independent validation.",
                  choices=np.bincount(tier,minlength=3).tolist(),fixed_tier=fixed,
                  mean_gain=float((test[idx,production,tier]-test[idx,production,fixed]).mean()),
                  inventory_capacity=config().max_inventory)
    (ROOT/"predictability.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
