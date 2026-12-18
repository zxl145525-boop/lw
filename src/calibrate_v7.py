"""Synthetic input calibration. No validation markets or Table 1 in optimisation."""
import json
from pathlib import Path
import numpy as np
from market_v7 import SERIES, TONS, GRID
from run_v6 import paper_config
import reproduce_deng2025 as r

ROOT = Path("outputs/v7")


def config(params=None):
    c = paper_config()
    c.chart_market = True
    avg = SERIES["train"][1].mean()/TONS
    c.max_production = round(1.2*avg)
    c.max_inventory = round(1.8*avg)
    c.initial_inventory = round(.4*c.max_inventory)
    c.lost_sales_rate = -.01
    c.per_distributor_costs = (3.,1.,1/3)
    for k,v in (params or {}).items():
        setattr(c,k,v)
    return c


def score(tier, params, base=None):
    from copy import deepcopy
    cfg = deepcopy(base) if base is not None else config(params)
    for name, value in params.items():
        setattr(cfg, name, value)
    data = r.CustomerData(cfg, None, 31)
    env = r.PaperEnv(cfg, data, 301)
    rewards, trace = [], []
    for day in (0,3,6,10,13,16,20,23,26,29):
        env.day = day
        env.current_price = env._price(day)
        env.inventory = cfg.initial_inventory
        info = env.step(8,tier)[-1]
        rewards.append(info["global_reward"])
        trace.append([info["sold"],info["route_time"]])
    return float(np.mean(rewards)), trace


def optimise(tier, base=None):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern
    from scipy.special import ndtr
    rng = np.random.default_rng(730+tier)
    search = (dict(ga_pop_size=[20,24,32],ga_generations=[10,12,16],
                   ga_mutation_rate=[.05,.15,.2,.3],ga_elite_size=[2,4,6])
              if tier==0 else dict(aco_alpha=[.5,1.,1.5,2.,3.],aco_beta=[1.,2.,3.,4.,5.]))
    from itertools import product
    grid = np.array(list(product(*search.values())))
    x = (grid-grid.min(0))/np.ptp(grid,axis=0)
    ids, ys, trials = [], [], []
    for i in range(12):
        if i==0:
            idx = int(np.argmin(np.linalg.norm(grid-[getattr(config(),k) for k in search],axis=1)))
        elif i<4:
            idx = int(rng.choice(np.setdiff1d(np.arange(len(x)),ids)))
        else:
            gp = GaussianProcessRegressor(kernel=Matern(.5,nu=2.5),alpha=1e-5,
                                          optimizer=None,normalize_y=True).fit(x[ids],ys)
            mean,sd = gp.predict(x,return_std=True)
            gain = mean-max(ys)
            z = gain/np.maximum(sd,1e-12)
            ei = gain*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
            ei[ids] = -np.inf
            idx = int(ei.argmax())
        p = {k:type(search[k][0])(v) for k,v in zip(search,grid[idx])}
        value,_ = score(tier,p,base)
        ids.append(idx)
        ys.append(value)
        trials.append(dict(params=p,mean_reward=value))
    return trials[int(np.argmax(ys))]["params"],trials


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    assert len(set(GRID)) == len(GRID) == 50
    tables = {m:dict(price_rmb=p.tolist(), demand_tons=q.tolist()) for m,(p,q) in SERIES.items()}
    (ROOT/"chart_inputs.json").write_text(json.dumps(dict(source="Deng 2025 Figs 5,6,12 approximate readings",grid=GRID,markets=tables),indent=2))
    ga,gt = optimise(0)
    aco,at = optimise(1)
    ts = {s:score(2,dict(ts_tabu_size=s)) for s in [3,8,12,20]}
    assert all(row == ts[8] for row in ts.values())
    out = dict(params={**ga,**aco},ga=gt,aco=at,ts=ts,
               ts_note="Visited nodes excluded permanently. Size inactive, keep 8.")
    (ROOT/"calibration.json").write_text(json.dumps(out,indent=2))
    print(out["params"])
