import argparse
from run_v19 import SEEDS,run

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",nargs="+",type=int,default=SEEDS)
    for seed in p.parse_args().seed:
        for model in ("idqn","dial"):
            run(seed,model,smooth=True)
