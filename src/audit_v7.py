"""Paired single-day counterfactuals. Reprice identical transitions."""
import copy
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from calibrate_v7 import ROOT, config, r

COSTS = [(1,2,3),(2,2,2),(3,2,1),(6,4,2),(10,6,2)]


def collect(seed, appendix=False):
    cfg = config(json.loads((ROOT/"calibration.json").read_text())["params"])
    cfg.appendix_routing = appendix
    env = r.PaperEnv(cfg,r.CustomerData(cfg,None,seed),seed)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(200):
        if appendix and i%30 == 0:
            env.reset()
        env.day = i%30
        env.current_price = env._price(env.day)
        env.inventory = float(rng.uniform(0,cfg.max_inventory))
        actions = []
        for prod in range(11):
            for tier in range(3):
                test = copy.deepcopy(env)
                info = test.step(prod,tier)[-1]
                assert abs(env.inventory+info["effective_production"]-info["sold"]-info["ending_inventory"])<1e-6
                actions.append([info["b_gamma"]-info["holding_cost"]+info["alpha"],
                                2*info["price"]*info["V"]])
        rows.append(actions)
        env.step(8,i%3)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=5) as pool:
        data = np.array(list(pool.map(collect,range(41,46)))).reshape(1000,11,3,2)
    np.save(ROOT/"audit_components.npy",data)
    rows = []
    for eta in (-.1,-.05,-.01,-.001,0,.1):
        for costs in COSTS:
            best = (data[...,0]+eta*data[...,1]-np.array(costs)).max(axis=1)
            mask = np.isclose(best,best.max(axis=1,keepdims=True),rtol=0,atol=1e-7)
            unique = mask.sum(axis=1)==1
            wins = mask[unique].sum(axis=0)
            rows.append(dict(eta=eta,costs=costs,wins=wins.tolist(),ties=int(sum(~unique)),
                             passes=bool(wins.min()>=50 and wins.max()<=900)))
    (ROOT/"audit.json").write_text(json.dumps(rows,indent=2))
    print(rows[12],sum(row["passes"] for row in rows))
