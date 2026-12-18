"""Fixed sweep, no paper targets or validation feedback."""
import argparse
from run_v14 import run

STRENGTHS=(0,.25,1,4,16)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--model",choices=("idqn","dial"),required=True)
    args=ap.parse_args()
    for strength in STRENGTHS:
        run(args.seed,args.model,True,strength=strength)
