"""PyCharm entry point. Defaults to rechecking saved runs without retraining."""
import argparse
from run_v19 import run,SEEDS
from intervene_v19 import intervene
from report_v19 import main
from audit_v19 import audit


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--retrain",action="store_true",help="Rerun and overwrite all V19 experiments")
    args=parser.parse_args()
    if args.retrain:
        audit()
        for scaled in (False,True):
            for seed in SEEDS:
                for model in ("idqn","dial"):
                    run(seed,model,scaled)
                intervene(seed,scaled)
    main(True)
    main()
    print("Reports: outputs/v19/report.md and outputs/v19_scaled/report.md")
