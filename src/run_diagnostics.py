#!/usr/bin/env python
"""Diagnostic-mode runner for the Deng2025 reproduction.

Purpose (user priorities 2, 4, 5 and the Market-I/II check):
  * fixed distributor strategies HPB(GA) / MPB(ACO) / LPB(TS) / random
    -> outputs/fixed_strategy_baselines.json
  * Market I vs II price/demand diagnostics
    -> outputs/market_diagnostics.json
  * epsilon-decay ablation (0.990 / 0.995 / 0.998)
    -> outputs/epsilon_ablation.json
  * per-distributor cost/revenue breakdown (folded into the baseline file)

Everything here is explicitly labelled as SYNTHETIC DATA with proxy parameters.
No trained checkpoint is loaded and no paper result is fabricated.  The goal is
to decide whether distributor collapse comes from the environment cost structure
or from the neural policy, exactly as the audit recommended.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import reproduce_deng2025 as R


def _agg(info_list, key):
    vals = [float(x.get(key, 0.0)) for x in info_list]
    return float(np.mean(vals)) if vals else 0.0


def run_fixed_strategy_baselines(cfg, data, seed, episodes, market="train"):
    """Four fixed distributor strategies under an identical maximal-production
    policy.  Isolates the distributor choice from the production controller.
    """
    out = {}
    per_dist = {0: [], 1: [], 2: []}  # collect info rows per distributor tier
    rng_master = np.random.default_rng(seed)
    for name, mode in (("HPB_GA", 0), ("MPB_ACO", 1), ("LPB_TS", 2), ("random", "random")):
        reward_rows, info_rows, counts_per_ep = [], [], []
        counts = np.zeros(3)
        rng = np.random.default_rng(seed + 17)
        for _ in range(episodes):
            env = R.PaperEnv(cfg, data, seed, market)
            env.reset()
            ep_counts = np.zeros(3)
            ep_reward = 0.0
            for _day in range(cfg.days):
                d = int(rng.integers(0, 3)) if mode == "random" else int(mode)
                # maximal production -> identical production across strategies
                o, rewards, done, info = env.step(10, d)
                ep_reward += float(rewards.sum())
                ep_counts[d] += 1
                counts[d] += 1
                reward_rows.append((float(rewards[0]), float(rewards[1]), float(rewards.sum())))
                info_rows.append(info)
                per_dist[d].append(info)
            reward_rows.append((ep_reward, ep_reward, ep_reward))  # per-episode total marker
            counts_per_ep.append(ep_counts)
        # separate per-episode totals from per-step rows
        step_rows = reward_rows[:-episodes] if episodes else reward_rows
        jain_all = float(counts.sum() ** 2 / (3 * np.square(counts).sum())) if np.square(counts).sum() else 0.0
        jain_ep = [float(c.sum() ** 2 / (3 * np.square(c).sum())) if np.square(c).sum() else 0.0 for c in counts_per_ep]
        out[name] = {
            "global_reward": float(np.mean([r[2] for r in step_rows])),
            "gamma_reward": float(np.mean([r[0] for r in step_rows])),
            "lambda_reward": float(np.mean([r[1] for r in step_rows])),
            "production": _agg(info_rows, "produced"),
            "sales": _agg(info_rows, "sold"),
            "ending_inventory": _agg(info_rows, "ending_inventory"),
            "opportunity_cost": _agg(info_rows, "opportunity_cost"),
            "route_length": _agg(info_rows, "route_len"),
            "deployment_cost": _agg(info_rows, "epsilon"),
            "selection_counts": counts.tolist(),
            "jain_fairness": jain_all,
            "jain_fairness_mean": float(np.mean(jain_ep)) if jain_ep else 0.0,
        }
    # per-distributor cost/revenue, aggregated over every occurrence
    names = {0: "HPB", 1: "MPB", 2: "LPB"}
    dist_report = {}
    for tier, rows in per_dist.items():
        if not rows:
            dist_report[names[tier]] = {"n": 0}
            continue
        dist_report[names[tier]] = {
            "n": len(rows),
            "avg_route_length": _agg(rows, "route_len"),
            "avg_served_customers": _agg(rows, "route_len"),  # route_len == visited customers in this env
            "avg_sales": _agg(rows, "sold"),
            "avg_deployment_cost": _agg(rows, "epsilon"),
            "avg_delivery_revenue": _agg(rows, "alpha"),
            "avg_opportunity_cost": _agg(rows, "opportunity_cost"),
            "avg_gamma_reward": _agg(rows, "r_gamma"),
            "avg_lambda_reward": _agg(rows, "r_lambda"),
        }
    return {
        "config_snapshot": {
            "days": cfg.days, "customers": cfg.customers, "market": market,
            "production_action": 10, "strict_paper": cfg.strict_paper,
        },
        "data_provenance": "SYNTHETIC DATA / proxy parameters - not author data",
        "purpose": "detect whether collapse is caused by environment cost asymmetry vs neural policy",
        "strategies": out,
        "per_distributor": dist_report,
    }


def run_market_diagnostics(cfg, data, seed, days):
    rep = {}
    for market in ("I", "II"):
        env = R.PaperEnv(cfg, data, seed, market)
        prices = env.price_series(days)
        rng = np.random.default_rng(20260 + (1 if market == "I" else 2))
        demands = np.array([float(data.sample_demands(float(p), rng).sum()) for p in prices])
        rep[market] = {
            "price_mean": float(np.mean(prices)),
            "price_std": float(np.std(prices)),
            "demand_mean": float(np.mean(demands)),
            "demand_std": float(np.std(demands)),
            "daily_price_series": [round(float(x), 6) for x in prices],
            "daily_demand_series": [round(float(x), 6) for x in demands],
        }
    same_price = bool(np.allclose(rep["I"]["daily_price_series"], rep["II"]["daily_price_series"]))
    rep["price_series_identical"] = same_price
    rep["demand_mean_abs_diff"] = abs(rep["I"]["demand_mean"] - rep["II"]["demand_mean"])
    rep["conclusion"] = (
        "PRICE SERIES IDENTICAL - market mechanism NOT effective; do not interpret welfare."
        if same_price else
        "Price series differ: market variable reaches the environment. "
        "Note demand_mean may be close because both proxy markets share a similar mean price; "
        "this is a proxy-curve limitation, NOT fabricated data."
    )
    rep["data_provenance"] = "SYNTHETIC DATA / proxy market curves (paper Fig.12 qualitative only)"
    return rep


def run_epsilon_ablation(cfg, data, seed, episodes, eval_episodes, decays):
    """Three epsilon-decay schedules; all raw results retained, none selected."""
    results = {}
    for dec in decays:
        c = R.Config(**{**cfg.__dict__, "epsilon_decay": float(dec), "slow_epsilon": False})
        rows = []
        for comm in (True, False):
            env = R.PaperEnv(c, data, seed, "train")
            trainer = R.Trainer(env, c, comm, seed)
            log = trainer.train(episodes)
            met = R.evaluate(R.PaperEnv(c, data, seed + 100, "train"), trainer, episodes=eval_episodes)
            ep_counts = np.asarray(trainer.diag.get("episode_action_counts", []), dtype=float)
            zero = int(np.sum(ep_counts.min(axis=1) == 0)) if ep_counts.size else None
            rows.append({
                "communication": bool(comm),
                "final_reward": float(log[-1]["reward"]) if log else None,
                "reward_curve": [float(x["reward"]) for x in log],
                "eval_global_reward": met["mean_global_reward"],
                "jain_fairness": met["jain_fairness_aggregate"],
                "selection_counts": met["selection_counts"],
                "welfare_zero_selection_episodes": zero,
                "epsilon_final": log[-1]["epsilon"] if log else None,
            })
        results[f"{dec:.3f}"] = rows
    return {
        "data_provenance": "SYNTHETIC DATA / proxy schedule - synthetic calibration, not strict paper",
        "note": "All three schedules retained. Do not cherry-pick the best as the paper result.",
        "decays": [float(x) for x in decays],
        "results": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--market", default="train", choices=["train", "I", "II"])
    ap.add_argument("--epsilon-decays", default="0.990,0.995,0.998")
    ap.add_argument("--skip-ablation", action="store_true", help="skip the slow epsilon sweep")
    args = ap.parse_args()
    R.seed_all(args.seed)
    cfg = R.Config()
    if args.fast:
        cfg.days = 3; cfg.steps_per_day = 60; cfg.customers = 10; cfg.batch_size = 4
    data = R.CustomerData(cfg, None, args.seed)
    # diagnostic-mode results live in their own sub-directory (user priority 3)
    out = Path("outputs") / "diagnostic"; out.mkdir(parents=True, exist_ok=True)

    print("=== fixed strategy baselines ===", flush=True)
    base = run_fixed_strategy_baselines(cfg, data, args.seed, args.episodes, args.market)
    (out / "fixed_strategy_baselines.json").write_text(json.dumps(base, indent=2), encoding="utf-8")
    for k, v in base["strategies"].items():
        print(f"  {k:9s} reward={v['global_reward']:.2f} jain={v['jain_fairness']:.3f} counts={v['selection_counts']}", flush=True)

    print("=== market diagnostics ===", flush=True)
    mkt = run_market_diagnostics(cfg, data, args.seed, cfg.days)
    (out / "market_diagnostics.json").write_text(json.dumps(mkt, indent=2), encoding="utf-8")
    print(f"  I price_std={mkt['I']['price_std']:.4f} II price_std={mkt['II']['price_std']:.4f}", flush=True)
    print(f"  identical={mkt['price_series_identical']} demand_mean_abs_diff={mkt['demand_mean_abs_diff']:.4f}", flush=True)

    if not args.skip_ablation:
        print("=== epsilon ablation ===", flush=True)
        decays = [float(x) for x in args.epsilon_decays.split(",") if x.strip()]
        abl = run_epsilon_ablation(cfg, data, args.seed, args.episodes, args.eval_episodes, decays)
        (out / "epsilon_ablation.json").write_text(json.dumps(abl, indent=2), encoding="utf-8")
        for dec, rows in abl["results"].items():
            print(f"  decay={dec} comm={rows[0]['eval_global_reward']:.1f} nocomm={rows[1]['eval_global_reward']:.1f}", flush=True)
    print("diagnostics complete", flush=True)


if __name__ == "__main__":
    main()
