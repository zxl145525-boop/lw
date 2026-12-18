"""Visual check of chart readings and capacity sensitivity on training data."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from calibrate_v7 import ROOT, config, r
from market_v7 import SERIES, GRID, TONS
from run_v7 import choose


def sensitivity():
    params = json.loads((ROOT/"calibration.json").read_text())["params"]
    selected = choose(json.loads((ROOT/"audit.json").read_text()))
    avg = SERIES["train"][1].mean()/TONS
    results = []
    for production,capacity,start in [(1.2,1.8,.4),(.9,1.8,.4),(1.5,1.8,.4),
                                      (1.2,1.2,.4),(1.2,2.5,.4),(1.2,1.8,.2),(1.2,1.8,.6)]:
        cfg = config(params)
        cfg.max_production = round(avg*production)
        cfg.max_inventory = round(avg*capacity)
        cfg.initial_inventory = round(cfg.max_inventory*start)
        cfg.lost_sales_rate = selected["eta"]
        cfg.per_distributor_costs = tuple(v/(i+1) for i,v in enumerate(selected["costs"]))
        data = r.CustomerData(cfg,None,61)
        for tier in range(3):
            env = r.PaperEnv(cfg,data,61)
            logs = [env.step(8,tier)[-1] for _ in range(30)]
            results.append(dict(capacity_ratio=capacity,production_ratio=production,
                                initial_ratio=start,tier=tier,
                                **{k:float(np.mean([d[k] for d in logs])) for k in
                                   ("sold","overflow_production","ending_inventory","global_reward")}))
    (ROOT/"capacity.json").write_text(json.dumps(results,indent=2))


def plot():
    fig,axes = plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for ax,(name,(p,q)) in zip(axes.flat,SERIES.items()):
        x = np.arange(30)
        ax.plot(x,q,color="#c34238")
        ax.set_ylabel("Aggregate demand (t)",color="#c34238")
        second = ax.twinx()
        second.plot(x,p,color="#2565ad")
        second.set_ylabel("Price (RMB)",color="#2565ad")
        ax.set_title("Fig. 5   /   training" if name=="train" else "Fig. 12   /   market "+name)
        ax.set_xlabel("Day")
    ax = axes[1,1]
    ax.scatter(*zip(*GRID),marker="x",color="#01866b")
    ax.scatter(0,0,marker="D",color="#c34238")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_aspect("equal")
    ax.grid(alpha=.25)
    ax.set_title("Fig. 6   /   50 customers and depot")
    fig.suptitle("V7 inputs   /   approximate readings from Deng et al. (2025)")
    fig.savefig(ROOT/"inputs.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    plot()
    sensitivity()
