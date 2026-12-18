"""Matched-update-budget comparison: DIAL vs IDQN.

The revision before this one gave the two branches very different optimiser
budgets:

  * IDQN  : one optimiser step per ENVIRONMENT step  -> ~days steps/episode
  * DIAL  : one end-to-end episode backward + one sequence-replay step
            -> 2 steps/episode

With Adam every optimiser step moves the parameters by roughly `lr`
irrespective of the loss magnitude, so the DIAL network was advancing ~30x
slower and every earlier "DIAL < IDQN" statement was not like-for-like.

This script matches the budget (`dial_replay_steps_per_episode = days`) and
reports the ACTUAL optimiser-step count for both branches, plus the reward,
Jain fairness and Lambda Q margin.

All numbers: SYNTHETIC DATA / PROXY parameters, diagnostic only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import reproduce_deng2025 as R  # noqa: E402

CONDITIONS = [
    ("F_matched_budget", {"td_loss": "mse", "reward_scale": 1.0, "lr": 1e-3}),
    ("G_matched_scaled", {"td_loss": "mse", "reward_scale": 0.005, "lr": 1e-3}),
]


def run(cfg: R.Config, data: R.CustomerData, seed: int, comm: bool,
        episodes: int, eval_episodes: int, per_ep: int) -> dict:
    cfg = R.Config(**{**cfg.__dict__, "dial_replay_steps_per_episode": per_ep})
    cfg.strict_paper = True
    R.seed_all(seed)
    env = R.PaperEnv(cfg, data, seed, "train")
    trainer = R.Trainer(env, cfg, comm, seed)
    trainer.train(episodes)
    met = R.evaluate(R.PaperEnv(cfg, data, seed + 100, "train"), trainer, episodes=eval_episodes)
    d = trainer.diag
    q_n = max(1, int(d.get("_q_n", 0)))
    counts = np.asarray(d.get("episode_action_counts", []), dtype=float)
    total = counts.sum(axis=0) if counts.size else np.zeros(3)
    return {
        "seed": seed, "communication": bool(comm),
        "eval_global_reward": float(met["mean_global_reward"]),
        "eval_reward_std": float(met["std_global_reward"]),
        "eval_jain": float(met["jain_fairness_aggregate"]),
        "eval_selection_counts": met["selection_counts"],
        "train_selection_counts": total.tolist(),
        "optimizer_steps": int(d.get("optimizer_steps", 0)),
        "lambda_margin_mean": float(d.get("_margin_l_sum", 0.0)) / q_n,
        "lambda_near_tie_rate": float(d.get("_near_tie_l", 0)) / q_n,
        "action_entropy_lambda": float(d.get("_entropy_l_sum", 0.0)) / q_n,
        "message_head_gradient_norm": float(d.get("message_head_gradient_norm", 0.0)),
        "message_gamma_to_lambda_norm": float(d.get("message_gamma_to_lambda_norm", 0.0)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--seeds", default="7,11,13")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    out = ROOT / "outputs" / "matched_budget_experiment"
    out.mkdir(parents=True, exist_ok=True)

    base = R.Config()
    base.run_mode = "calibrated"
    base.welfare_shaping = 0.0
    base.slow_epsilon = False

    results: dict = {"budget": {"episodes": args.episodes, "eval_episodes": args.eval_episodes,
                                 "seeds": seeds, "days": base.days}, "runs": [], "aggregate": {}}
    for seed in seeds:
        data = R.CustomerData(base, None, seed)
        for tag, kw in CONDITIONS:
            cfg = R.Config(**{**base.__dict__, **kw})
            for comm in (True, False):
                method = "DIAL" if comm else "IDQN"
                r = run(cfg, data, seed, comm, args.episodes, args.eval_episodes, base.days)
                r["condition"] = tag
                r["method"] = method
                results["runs"].append(r)
                print(f"[{tag} {method} seed={seed}] reward={r['eval_global_reward']:.2f} "
                      f"jain={r['eval_jain']:.3f} opt_steps={r['optimizer_steps']} "
                      f"marginL={r['lambda_margin_mean']:.4f} counts={r['eval_selection_counts']}", flush=True)

    for tag, _kw in CONDITIONS:
        for method in ("DIAL", "IDQN"):
            rs = [r for r in results["runs"] if r["condition"] == tag and r["method"] == method]
            rew = np.array([r["eval_global_reward"] for r in rs])
            jain = np.array([r["eval_jain"] for r in rs])
            steps = np.array([r["optimizer_steps"] for r in rs], dtype=float)
            marg = np.array([r["lambda_margin_mean"] for r in rs])
            results["aggregate"][f"{tag}/{method}"] = {
                "reward_mean": float(rew.mean()), "reward_std": float(rew.std()),
                "reward_per_seed": [float(x) for x in rew],
                "jain_mean": float(jain.mean()), "jain_std": float(jain.std()),
                "jain_per_seed": [float(x) for x in jain],
                "optimizer_steps_mean": float(steps.mean()),
                "lambda_margin_mean": float(marg.mean()),
            }

    concl = []
    for tag, _kw in CONDITIONS:
        d = results["aggregate"][f"{tag}/DIAL"]
        i = results["aggregate"][f"{tag}/IDQN"]
        concl.append(
            f"{tag}: DIAL {d['reward_mean']:.2f}±{d['reward_std']:.2f} "
            f"(opt steps {d['optimizer_steps_mean']:.0f}, margin {d['lambda_margin_mean']:.4f}) vs "
            f"IDQN {i['reward_mean']:.2f}±{i['reward_std']:.2f} "
            f"(opt steps {i['optimizer_steps_mean']:.0f}, margin {i['lambda_margin_mean']:.4f}) "
            f"-> DIAL-IDQN = {d['reward_mean']-i['reward_mean']:+.2f}")
    results["conclusions"] = concl
    results["boundaries"] = [
        "SYNTHETIC DATA / PROXY parameters, 10-episode budget: diagnostic, not a paper result.",
        "lr, reward_scale and the update schedule are unpublished; matching them is a calibration.",
        "Even a matched-budget comparison cannot recreate the author's unpublished data.",
    ]
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 匹配优化器预算后的 DIAL vs IDQN", "",
             "> SYNTHETIC DATA / PROXY PARAMETERS —— 诊断性对照，不是论文结果。", "",
             "## 1. 为什么要匹配预算", "",
             "修正前：IDQN 每个环境步做 1 次优化器更新（≈30 次/回合），"
             "DIAL 每个回合只做 2 次（端到端反向 + 1 次序列 replay）。"
             "Adam 每步的参数位移约等于 `lr`，与损失大小无关，"
             "因此 DIAL 网络实际推进速度慢约 30 倍——此前所有 "
             "\"DIAL < IDQN\" 的结论都不是同量纲比较。", "",
             "## 2. 结果", "",
             "| 条件 | 方法 | 奖励均值±std | Jain | 优化器步数 | Lambda Q margin |",
             "| --- | --- | --- | --- | --- | --- |"]
    for key, v in results["aggregate"].items():
        cond, method = key.split("/")
        lines.append(f"| {cond} | {method} | {v['reward_mean']:.2f}±{v['reward_std']:.2f} | "
                     f"{v['jain_mean']:.3f} | {v['optimizer_steps_mean']:.0f} | "
                     f"{v['lambda_margin_mean']:.4f} |")
    lines += ["", "## 3. 结论", ""] + [f"- {c}" for c in concl] + \
             ["", "## 4. 边界", ""] + [f"- {b}" for b in results["boundaries"]]
    (ROOT / "outputs" / "matched_budget_experiment_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(out / "results.json"), "runs": len(results["runs"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
