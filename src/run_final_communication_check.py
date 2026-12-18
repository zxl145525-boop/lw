"""Final check: once the TD scale and the optimiser budget are corrected,
does the communication channel change anything?

Earlier statements of the form "DIAL < IDQN" were produced by a comparison
that was not like-for-like:

  * the DIAL branch used smooth_l1 (Huber) with a reward of O(150-200) and
    Q outputs of O(0.05), so the TD gradient saturated at +-1 and the
    reward magnitude never reached the optimiser;
  * the DIAL branch performed 2 optimiser steps per episode while IDQN
    performed ~30, and with Adam each step moves the parameters by ~lr.

This script trains with the corrected settings (mse, lr 1e-3, matched
optimiser-step budget) and then, for the SAME trained DIAL model, evaluates
four variants of the channel:

  none    : the trained channel
  zero    : the message is replaced by zeros
  shuffle : the message dimensions are permuted
  detach  : the message is passed but without gradient flow

and compares against the IDQN model trained under the identical settings.

SYNTHETIC DATA / PROXY parameters; diagnostic only.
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

ABLATIONS = ("none", "zero", "shuffle", "detach")


def train(cfg: R.Config, data: R.CustomerData, seed: int, comm: bool, episodes: int,
          capability: bool = False):
    cfg = R.Config(**{**cfg.__dict__, "dial_replay_steps_per_episode": cfg.days})
    # capability=False keeps the strict routing-only comparison; capability=True
    # enables the per-distributor service-rate factors, which makes the
    # distributor choice materially change what can be sold and therefore
    # creates a task that actually needs coordination between the two agents.
    cfg.strict_paper = not capability
    R.seed_all(seed)
    env = R.PaperEnv(cfg, data, seed, "train")
    trainer = R.Trainer(env, cfg, comm, seed)
    trainer.train(episodes)
    return cfg, trainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--seeds", default="7,11,13")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reward-scale", type=float, default=1.0)
    ap.add_argument("--capability", action="store_true",
                    help="enable the per-distributor capability factors so that the "
                         "distributor choice changes what the production agent can "
                         "sell (a task that actually requires coordination)")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    out = ROOT / "outputs" / ("final_communication_check_capability" if args.capability
                              else "final_communication_check")
    out.mkdir(parents=True, exist_ok=True)

    base = R.Config()
    base.run_mode = "calibrated"
    base.welfare_shaping = 0.0
    base.slow_epsilon = False
    base.td_loss = "mse"
    base.lr = args.lr
    base.reward_scale = args.reward_scale

    results: dict = {"config": {"lr": args.lr, "reward_scale": args.reward_scale,
                                 "episodes": args.episodes, "eval_episodes": args.eval_episodes,
                                 "seeds": seeds, "td_loss": "mse",
                                 "matched_optimizer_budget": True,
                                 "capability_factors": bool(args.capability)},
                      "runs": []}

    for seed in seeds:
        data = R.CustomerData(base, None, seed)
        cfg_d, tr_d = train(base, data, seed, True, args.episodes, args.capability)
        variants = {}
        for ab in ABLATIONS:
            cfg_d.message_ablation = ab
            met = R.evaluate(R.PaperEnv(cfg_d, data, seed + 100, "train"), tr_d, episodes=args.eval_episodes)
            variants[ab] = {"reward": float(met["mean_global_reward"]),
                            "std": float(met["std_global_reward"]),
                            "jain": float(met["jain_fairness_aggregate"]),
                            "counts": met["selection_counts"]}
        cfg_d.message_ablation = "none"
        cfg_i, tr_i = train(base, data, seed, False, args.episodes, args.capability)
        met_i = R.evaluate(R.PaperEnv(cfg_i, data, seed + 100, "train"), tr_i, episodes=args.eval_episodes)
        row = {"seed": seed, "dial_variants": variants,
               "idqn": {"reward": float(met_i["mean_global_reward"]),
                        "std": float(met_i["std_global_reward"]),
                        "jain": float(met_i["jain_fairness_aggregate"]),
                        "counts": met_i["selection_counts"]},
               "dial_optimizer_steps": int(tr_d.diag.get("optimizer_steps", 0)),
               "idqn_optimizer_steps": int(tr_i.diag.get("optimizer_steps", 0)),
               "dial_message_grad_norm": float(tr_d.diag.get("message_head_gradient_norm", 0.0)),
               "dial_msg_norm_g2l": float(tr_d.diag.get("message_gamma_to_lambda_norm", 0.0)),
               "dial_msg_norm_l2g": float(tr_d.diag.get("message_lambda_to_gamma_norm", 0.0))}
        results["runs"].append(row)
        print(f"[seed {seed}] DIAL none={variants['none']['reward']:.2f} zero={variants['zero']['reward']:.2f} "
              f"shuffle={variants['shuffle']['reward']:.2f} detach={variants['detach']['reward']:.2f} | "
              f"IDQN={row['idqn']['reward']:.2f} | opt steps DIAL={row['dial_optimizer_steps']} "
              f"IDQN={row['idqn_optimizer_steps']} | msg grad={row['dial_message_grad_norm']:.4f}", flush=True)

    agg: dict = {}
    for ab in ABLATIONS:
        vals = np.array([r["dial_variants"][ab]["reward"] for r in results["runs"]])
        agg[f"dial_{ab}"] = {"mean": float(vals.mean()), "std": float(vals.std()),
                             "per_seed": [float(x) for x in vals]}
    iv = np.array([r["idqn"]["reward"] for r in results["runs"]])
    agg["idqn"] = {"mean": float(iv.mean()), "std": float(iv.std()), "per_seed": [float(x) for x in iv]}
    jn = np.array([r["dial_variants"]["none"]["jain"] for r in results["runs"]])
    ji = np.array([r["idqn"]["jain"] for r in results["runs"]])
    agg["jain"] = {"dial_none_mean": float(jn.mean()), "idqn_mean": float(ji.mean()),
                   "dial_none_per_seed": [float(x) for x in jn], "idqn_per_seed": [float(x) for x in ji]}
    results["aggregate"] = agg

    concl = [
        f"DIAL(normal channel) {agg['dial_none']['mean']:.2f}±{agg['dial_none']['std']:.2f} vs "
        f"IDQN {agg['idqn']['mean']:.2f}±{agg['idqn']['std']:.2f} -> DIAL-IDQN = "
        f"{agg['dial_none']['mean']-agg['idqn']['mean']:+.2f}",
        f"channel ablation on the SAME trained DIAL model: none {agg['dial_none']['mean']:.2f}, "
        f"zero {agg['dial_zero']['mean']:.2f}, shuffle {agg['dial_shuffle']['mean']:.2f}, "
        f"detach {agg['dial_detach']['mean']:.2f} "
        f"(none-zero = {agg['dial_none']['mean']-agg['dial_zero']['mean']:+.2f})",
        f"optimiser steps: DIAL {results['runs'][0]['dial_optimizer_steps']} vs "
        f"IDQN {results['runs'][0]['idqn_optimizer_steps']} (budget matched)",
        f"message-head gradient {results['runs'][0]['dial_message_grad_norm']:.4f}, "
        f"message norms Gamma->Lambda {results['runs'][0]['dial_msg_norm_g2l']:.3f} / "
        f"Lambda->Gamma {results['runs'][0]['dial_msg_norm_l2g']:.3f}",
    ]
    results["conclusions"] = concl
    results["boundaries"] = [
        "SYNTHETIC DATA / PROXY parameters, 10-episode budget: diagnostic, not a paper result.",
        "The trainer still trains the shared network with the SAME global reward for both agents, "
        "so this is a like-for-like test of the CHANNEL, not of the paper's full claim.",
        "A negative result here does not refute the paper: the author's data, private-observation "
        "encoding and full hyper-parameters are unpublished.",
    ]
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 训练修正后的通信有效性最终检验", "",
             "> SYNTHETIC DATA / PROXY PARAMETERS —— 诊断性检验，不是论文结果。", "",
             "## 1. 设置", "",
             f"- TD 损失：`mse`；学习率 {args.lr}；reward_scale {args.reward_scale}",
             f"- **优化器步数匹配**：DIAL {results['runs'][0]['dial_optimizer_steps']} vs "
             f"IDQN {results['runs'][0]['idqn_optimizer_steps']}",
             f"- 回合数 {args.episodes}，评估回合 {args.eval_episodes}，seeds {seeds}",
             "", "## 2. 结果", "",
             "| seed | DIAL 正常信道 | DIAL 消息置零 | DIAL 消息打乱 | DIAL 梯度截断 | IDQN | message head 梯度 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in results["runs"]:
        v = r["dial_variants"]
        lines.append(f"| {r['seed']} | {v['none']['reward']:.2f} | {v['zero']['reward']:.2f} | "
                     f"{v['shuffle']['reward']:.2f} | {v['detach']['reward']:.2f} | "
                     f"{r['idqn']['reward']:.2f} | {r['dial_message_grad_norm']:.4f} |")
    lines += ["", "## 3. 结论", ""] + [f"- {c}" for c in concl] + \
             ["", "## 4. 边界", ""] + [f"- {b}" for b in results["boundaries"]]
    report_name = ("final_communication_check_capability_report.md" if args.capability
                   else "final_communication_check_report.md")
    (ROOT / "outputs" / report_name).write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(out / "results.json"), "runs": len(results["runs"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
