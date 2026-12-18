"""V10 early preference experiment on unchanged V8/V9 chart inputs."""
import argparse
from pathlib import Path
import torch
from run_v7 import frozen_config, r
from channel_v8 import probe


def make_config(zero=False):
    cfg,_,_ = frozen_config()
    cfg.appendix_routing = cfg.recurrent_dial_target = True
    cfg.neutral_start = cfg.cycle_months = True
    cfg.zero_q_init = zero
    cfg.replay_warmup = 10
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--zero-heads",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    r.seed_all(args.seed)
    cfg = make_config(args.zero_heads)
    root = Path("outputs/v10_zero" if args.zero_heads else "outputs/v10")
    out = root / f"{args.seed}_100_30"
    result = r.run_full_reproduction(cfg,r.CustomerData(cfg,None,args.seed),args.seed,100,30,out)
    for key in ("communication_enabled","communication_disabled"):
        print(key,result[key]["mean_global_reward"],result[key]["selection_counts"],flush=True)
    probe(args.seed,root=root)


if __name__=="__main__":
    main()
