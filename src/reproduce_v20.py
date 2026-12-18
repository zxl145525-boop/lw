"""PyCharm entry point. By default re-check saved V20 runs."""
import argparse
from run_v19 import SEEDS,run
from report_v20 import main,comparison
from memory_v20 import main as memory

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--retrain",action="store_true")
    if p.parse_args().retrain:
        for seed in SEEDS:
            for model in ("idqn","dial"):
                run(seed,model,smooth=True)
    main(smooth=True)
    comparison()
    memory()
    print("outputs/v20: report.md, comparison.md, memory.md")
