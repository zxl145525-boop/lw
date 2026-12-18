"""Training-market opportunity audit. Outputs never feed back into training."""
import json
import numpy as np
from run_v19 import ROOT,settings,DATA_SEED,r
from market_v7 import SERIES,TONS


def audit():
    cfg=settings()
    data=r.CustomerData(cfg,None,DATA_SEED)
    # Paired snapshots. Reset inventory and pheromone for every tier and day.
    rows=[]
    for repeat in range(4):
        for day in range(30):
            for fraction in (.1,.5,.9):
                for production in (2,8):
                    scores=[]
                    for tier in range(3):
                        env=r.PaperEnv(cfg,data,300000+repeat*30+day)
                        env.day=day
                        env.current_price=env._price(day)
                        env.inventory=cfg.max_inventory*fraction
                        info=env.step(production,tier)[-1]
                        assert np.isclose(info["sold"]+info["ending_inventory"],
                                          info["inventory_before_production"]+info["effective_production"])
                        # Exclude Eq. 24 so alternative prices can be compared
                        # without altering sales or rerunning stochastic routes.
                        scores.append(info["global_reward"]+info["epsilon"])
                    rows.append([repeat,day,fraction,production,*scores])
    base=np.asarray(rows)[:,4:]
    output={}
    for costs in ((1,2,3),(2,2,2),(3,2,1)):
        rewards=base-np.asarray(costs)
        best=rewards.max(1,keepdims=True)
        top=np.isclose(rewards,best,rtol=0,atol=1e-7)
        unique=top.sum(1)==1
        output[str(costs)]=dict(unique_wins=top[unique].sum(0).tolist(),ties=int((~unique).sum()),
                                mean_reward=rewards.mean(0).tolist(),
                                mean_gap_to_best=(best-rewards).mean(0).tolist())
    ROOT.mkdir(exist_ok=True,parents=True)
    result=dict(snapshots=len(rows),costs=output,train_daily_mean=float(SERIES["train"][1].mean()/TONS),
                capacity=cfg.max_inventory,production=cfg.max_production,initial=cfg.initial_inventory,
                customer_count=int(data.n),data_seed=DATA_SEED)
    np.savetxt(ROOT/"snapshot.csv",rows,delimiter=",",
               header="repeat,day,inventory_fraction,production_action,hpb_before_cost,mpb_before_cost,lpb_before_cost",comments="")
    (ROOT/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)


if __name__=="__main__":
    audit()
