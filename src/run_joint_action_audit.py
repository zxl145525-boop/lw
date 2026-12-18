"""Audit all 11x3 production/distributor joint actions on matched states.

This is a diagnostic experiment on the synthetic proxy environment.  For each
state, every production action and distributor action is evaluated from a deep
copy so all 33 alternatives see identical demand, price, inventory and route
randomness.  It does not modify training checkpoints or strict results.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reproduce_deng2025 as R  # noqa: E402


def run(seed: int, episodes: int, market: str) -> dict:
    cfg = R.Config()
    cfg.run_mode = "diagnostic"
    cfg.strict_paper = True
    cfg.welfare_shaping = 0.0
    data = R.CustomerData(cfg, None, seed)
    env = R.PaperEnv(cfg, data, seed, market)
    rows = []
    for episode in range(episodes):
        env.reset()
        for day in range(cfg.days):
            state_env = copy.deepcopy(env)
            for production_action in range(11):
                for distributor in range(3):
                    candidate = copy.deepcopy(state_env)
                    _next_obs, reward, done, info = candidate.step(production_action, distributor)
                    rows.append({
                        "seed": seed,
                        "market": market,
                        "episode": episode + 1,
                        "day": day + 1,
                        "production_action": production_action,
                        "production_quantity": float(info["produced"]),
                        "distributor": distributor,
                        "global_reward": float(reward.sum()),
                        "r_gamma": float(reward[0]),
                        "r_lambda": float(reward[1]),
                        "sales": float(info["sold"]),
                        "ending_inventory": float(info["ending_inventory"]),
                        "opportunity_cost": float(info["opportunity_cost"]),
                        "route_time": float(info["rho"]),
                        "deployment_cost": float(info["epsilon"]),
                        "overflow_production": float(info.get("overflow_production", 0.0)),
                    })
            # Advance the reference state once using a neutral production action
            # so the audit traverses a realistic 30-day state trajectory.
            env.step(5, 0)

    grouped = {}
    for row in rows:
        key = (row["production_action"], row["distributor"])
        grouped.setdefault(key, []).append(row)
    matrix = []
    for (production_action, distributor), values in sorted(grouped.items()):
        matrix.append({
            "production_action": production_action,
            "production_quantity": production_action * cfg.max_production / 10.0,
            "distributor": distributor,
            "mean_global_reward": float(np.mean([x["global_reward"] for x in values])),
            "std_global_reward": float(np.std([x["global_reward"] for x in values])),
            "mean_sales": float(np.mean([x["sales"] for x in values])),
            "mean_ending_inventory": float(np.mean([x["ending_inventory"] for x in values])),
            "mean_opportunity_cost": float(np.mean([x["opportunity_cost"] for x in values])),
            "mean_route_time": float(np.mean([x["route_time"] for x in values])),
            "mean_deployment_cost": float(np.mean([x["deployment_cost"] for x in values])),
            "mean_overflow_production": float(np.mean([x["overflow_production"] for x in values])),
        })
    return {
        "seed": seed,
        "market": market,
        "episodes": episodes,
        "days": cfg.days,
        "data_provenance": "SYNTHETIC DATA / diagnostic proxy, not a paper result",
        "rows": rows,
        "matrix": matrix,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--market", choices=["I", "II", "both"], default="both")
    parser.add_argument("--output", default="outputs/diagnostic/joint_action_audit.json")
    args = parser.parse_args()
    markets = ["I", "II"] if args.market == "both" else [args.market]
    result = {"experiments": [run(args.seed, args.episodes, market) for market in markets]}
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "markets": markets, "joint_actions": 33}, ensure_ascii=False))


if __name__ == "__main__":
    main()
