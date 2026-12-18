"""Training paths derived only from the synthetic training market."""
import argparse
import numpy as np
from run_v14 import run, SERIES
from probe_v17 import paired


def regimes(cycle,i):
    p,d=SERIES["train"]
    if i==0:
        return p.copy(),d.copy()
    rng=np.random.default_rng(170000+cycle*5+i)
    # Preserve average prices and the monthly volumes of each V16 category.
    x=np.linspace(-1,1,len(p))
    if i==1:
        trend=np.roll(p-p.mean(),int(rng.integers(-8,9)))
        orders=rng.normal(1,.12,len(p))
    elif i==2:
        trend=-x*np.ptp(p)*rng.uniform(.3,.55)
        orders=1+x*rng.uniform(.45,.85)+rng.normal(0,.07,len(p))
    elif i==3:
        trend=x*np.ptp(p)*rng.uniform(.3,.55)
        orders=1-x*rng.uniform(.45,.85)+rng.normal(0,.07,len(p))
    else:
        trend=np.roll(p-p.mean(),int(rng.integers(-8,9)))
        orders=np.roll(d/d.mean(),int(rng.integers(-8,9)))
    trend=trend+rng.normal(0,50,len(p))
    orders=np.maximum(orders,.08)
    return p.mean()+trend-trend.mean(),orders/ orders.sum()*d.sum()*(1.5 if i==3 else 1.)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--model",choices=("idqn","dial"),required=True)
    args=parser.parse_args()
    run(args.seed,args.model,True,strength=1,paths=regimes)
    paired(args.seed,args.model)
