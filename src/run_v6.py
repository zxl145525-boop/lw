"""Deng 2025 model comparison on labelled proxy data, separate from V4/V5."""
import argparse
from pathlib import Path
import torch
import reproduce_deng2025 as r


def paper_config():
    return r.Config(run_mode="calibrated", strict_paper=True, independent_idqn=True,
                    shared_network=True, observe_today_price=True,
                    private_observation=True, private_obs_mode="paper_perspective",
                    synthetic_travel_minutes=4, synthetic_customer_cv=.35,
                    lost_sales_rate=-.1, dial_sequence_len=30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--matched", action="store_true", help="29 replay updates plus one online update per month")
    args = ap.parse_args()
    torch.set_num_threads(1)
    r.seed_all(args.seed)
    cfg = paper_config()
    if args.matched:
        cfg.dial_replay_steps_per_episode = cfg.days - 1
    data = r.CustomerData(cfg, None, args.seed)
    out = Path("outputs/v6_matched" if args.matched else "outputs/v6") / f"{args.seed}_{args.episodes}_{args.eval_episodes}"
    result = r.run_full_reproduction(cfg, data, args.seed, args.episodes, args.eval_episodes, out)
    for key in ("communication_enabled", "communication_disabled"):
        m = result[key]
        print(key, m["mean_global_reward"], m["selection_counts"])


if __name__ == "__main__":
    main()
