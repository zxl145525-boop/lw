"""V5 synthetic training ablations on the frozen V4 travel data."""
import argparse
from pathlib import Path
import torch
import reproduce_deng2025 as r
from run_v4 import synthetic_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["baseline", "reward", "slow", "strata", "double", "combined", "today"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=30)
    a = parser.parse_args()
    torch.set_num_threads(1)
    r.seed_all(a.seed)
    cfg = r.Config(run_mode="calibrated", lost_sales_rate=-.1, reward_scale=.005,
                   scale_reward_only=a.profile != "baseline",
                   slow_epsilon=a.profile in ("slow", "combined"), epsilon_decay_slow=.97,
                   stratified_windows=a.profile in ("strata", "combined"),
                   double_q=a.profile in ("double", "combined"))
    cfg.dial_replay_steps_per_episode = cfg.days
    cfg.observe_today_price = a.profile == "today"
    out = Path("outputs/v5") / a.profile / f"{a.seed}_{a.episodes}_{a.eval_episodes}"
    result = r.run_full_reproduction(cfg, synthetic_data(cfg, a.seed, 4), a.seed,
                                     a.episodes, a.eval_episodes, out)
    for key in ("communication_enabled", "communication_disabled"):
        m = result[key]
        print(key, m["mean_global_reward"], m["selection_counts"])


if __name__ == "__main__":
    main()
