import argparse
from run_v19 import run,SEEDS

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,nargs="+",default=SEEDS)
    p.add_argument("--window",type=int,nargs="+",choices=(2,7),default=[7])
    args=p.parse_args()
    for s in args.seed:
        for w in args.window:
            for m in ("dial","idqn"):
                run(s,m,smooth=True,daily_window=w)
