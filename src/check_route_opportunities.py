"""State-controlled lower-layer comparison; independent of learned Q values."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from run_v19 import settings, r


def run(config_path, output):
    cfg = settings()
    for key,value in json.loads(Path(config_path).read_text()).items():
        setattr(cfg,key,value)
    assert cfg.strict_paper
    rows=[]
    for data_seed in (1901,2901):
        data=r.CustomerData(cfg,None,data_seed)
        for market in ('train','I','II'):
            for day in (0,5,10,15,20,25):
                for inventory in (0.,cfg.max_inventory*.3,cfg.max_inventory*.7):
                    for production in (2,5,8):
                        samples=[]
                        for sample in range(3):
                            env=r.PaperEnv(cfg,data,10000+day*10+sample,market)
                            env.day=day
                            env.current_price=env._price(day)
                            env.inventory=inventory
                            samples.append([deepcopy(env).step(production,d)[-1]['global_reward'] for d in range(3)])
                        values=np.mean(samples,axis=0)
                        rows.append(dict(data_seed=data_seed,market=market,day=day,
                                         inventory=inventory,production=production,
                                         mean_returns=values.tolist(),best=int(values.argmax())))
    summary={}
    for market in ('train','I','II'):
        selected=[x for x in rows if x['market']==market]
        means=np.asarray([x['mean_returns'] for x in selected])
        summary[market]=dict(states=len(selected),
            best_counts=np.bincount(means.argmax(1),minlength=3).tolist(),
            within_one_reward_counts=(means>=means.max(1,keepdims=True)-1).sum(0).tolist())
    result=dict(config=config_path,summary=summary,rows=rows,
                limitations='Artificial state grid; immediate global reward with three route/demand realizations. Not optimal long-term action labels; not a deployment-state distribution.')
    dest=Path(output)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,allow_nan=False),encoding='utf-8')
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    run(a.config,a.output)
