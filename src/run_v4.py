"""Paired synthetic experiments. Run from the project root."""
import argparse
from pathlib import Path
import torch
import reproduce_deng2025 as r


def synthetic_data(cfg, seed, minutes_per_unit=1):
    if minutes_per_unit != 1:
        # Routing uses one minute per coordinate unit. Convert synthetic
        # locations to travel minutes before any route planner sees them.
        cfg.synthetic_travel_minutes = minutes_per_unit
        cfg.synthetic_customer_cv = .35
    return r.CustomerData(cfg, None, seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["strict", "cost", "scaled", "travel"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=30)
    args = parser.parse_args()
    torch.set_num_threads(1)
    r.seed_all(args.seed)
    cfg = r.Config()
    if args.profile != "strict":
        # Isolate signed loss and equal overhead; retain routing-only sales.
        cfg.run_mode = "calibrated"
        cfg.lost_sales_rate = -0.01
        cfg.per_distributor_costs = (1., .5, 1/3)
    if args.profile in ("scaled", "travel"):
        cfg.reward_scale = .005
        cfg.dial_replay_steps_per_episode = cfg.days
    if args.profile == "travel":
        cfg.lost_sales_rate = -.1
        cfg.per_distributor_costs = None
    out = Path("outputs/v4") / args.profile / f"{args.seed}_{args.episodes}_{args.eval_episodes}"
    data = synthetic_data(cfg, args.seed, 4 if args.profile == "travel" else 1)
    result = r.run_full_reproduction(cfg, data,
                                     args.seed, args.episodes, args.eval_episodes, out)
    for key in ("communication_enabled", "communication_disabled"):
        m = result[key]
        print(key, m["mean_global_reward"], m["selection_counts"],
              sum(row["zero_selection"] for row in m["welfare_scenarios"]))


if __name__ == "__main__":
    main()
