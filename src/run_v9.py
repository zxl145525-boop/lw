"""V9 paired ablation. Keep the V8 routing, costs and update schedule."""
import argparse
from pathlib import Path
import torch
from run_v7 import frozen_config, r
from channel_v8 import probe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--smooth-demand",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    r.seed_all(args.seed)
    cfg,_,_ = frozen_config()
    cfg.appendix_routing = True
    cfg.recurrent_dial_target = True
    cfg.smooth_demand_input = args.smooth_demand
    root = Path("outputs/v9_smooth" if args.smooth_demand else "outputs/v9")
    out = root / f"{args.seed}_100_30"
    data = r.CustomerData(cfg,None,args.seed)
    result = r.run_full_reproduction(cfg,data,args.seed,100,30,out)
    for name in ("communication_enabled","communication_disabled"):
        print(name,result[name]["mean_global_reward"],result[name]["selection_counts"],flush=True)
    probe(args.seed,root=root)


if __name__=="__main__":
    main()
