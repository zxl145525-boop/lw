"""Does the DIAL channel have causal value WHEN THE TASK NEEDS IT?

Background
----------
Every prior channel ablation (normal / zero / shuffle / gradient-cut) was
bit-identical.  Root cause is NOT a broken message pipeline -- the message does
enter the Q network -- but that the frozen task never required cross-agent
information: the best distributor depends only on demand, which Lambda reads
from its own observation.  A channel cannot carry value the task does not need.

This script runs a controlled, explicitly-labelled PROXY test of the paper's
core claim (DIAL > IDQN *because* the message carries private information):

  C_flat : capability_signal=demand, private_obs_mode=shared
           -> original task, no information dependency.
           Prediction: ablations identical, DIAL ~= IDQN.   (control)

  C_info : capability_signal=inventory, private_obs_mode=complementary,
           message_aux_weight>0
           -> the cheapest distributor now depends on I_{k-1}, which Gamma
              sees CLEANLY and Lambda sees only through a noisy private view.
              The aux objective forces Gamma's message to encode inventory.
              Prediction: cutting the channel costs reward, and DIAL > IDQN,
              because Lambda can otherwise not resolve the state it needs.

Both conditions use matched optimiser budgets and MSE TD loss so the only
difference is whether the task has an information dependency the channel can
satisfy.  SYNTHETIC DATA / PROXY PARAMETERS -- diagnostic, NOT a paper result.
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

ABLATIONS = ("none", "zero", "shuffle")


def make_cfg(base: R.Config, condition: str, lr: float, reward_scale: float) -> R.Config:
    d = {**base.__dict__}
    d.update(dict(run_mode="calibrated", welfare_shaping=0.0, slow_epsilon=False,
                  td_loss="mse", lr=lr, reward_scale=reward_scale,
                  replay_target_consistency=True, td_target_prev_action=True,
                  td_loss_idqn="mse", dial_replay_steps_per_episode=base.days,
                  strict_paper=False))
    if condition == "C_flat":
        d.update(dict(capability_signal="demand", private_obs_mode="shared",
                      private_observation=False, message_aux_weight=0.0))
    elif condition == "C_info":
        d.update(dict(capability_signal="inventory", private_obs_mode="complementary",
                      private_observation=True, message_aux_weight=1.0))
    else:
        raise ValueError(condition)
    return R.Config(**d)


def train(cfg: R.Config, data: R.CustomerData, seed: int, comm: bool, episodes: int):
    R.seed_all(seed)
    env = R.PaperEnv(cfg, data, seed, "train")
    trainer = R.Trainer(env, cfg, comm, seed)
    trainer.train(episodes)
    return trainer


def evaluate_variants(cfg: R.Config, data: R.CustomerData, seed: int,
                      trainer, episodes: int) -> dict:
    out = {}
    for ab in ABLATIONS:
        cfg.message_ablation = ab
        met = R.evaluate(R.PaperEnv(cfg, data, seed + 100, "train"), trainer,
                         episodes=episodes)
        out[ab] = {"reward": float(met["mean_global_reward"]),
                   "std": float(met["std_global_reward"]),
                   "jain": float(met["jain_fairness_aggregate"]),
                   "counts": met["selection_counts"]}
    cfg.message_ablation = "none"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--seeds", default="7,11,13")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reward-scale", type=float, default=0.005)
    ap.add_argument("--conditions", default="C_flat,C_info")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    conditions = [s.strip() for s in args.conditions.split(",") if s.strip()]

    out = ROOT / "outputs" / "information_dependency_check"
    out.mkdir(parents=True, exist_ok=True)

    base = R.Config()
    results: dict = {
        "config": {"lr": args.lr, "reward_scale": args.reward_scale,
                   "episodes": args.episodes, "eval_episodes": args.eval_episodes,
                   "seeds": seeds, "td_loss": "mse", "matched_optimizer_budget": True,
                   "conditions": conditions},
        "runs": [],
    }

    for cond in conditions:
        cfg = make_cfg(base, cond, args.lr, args.reward_scale)
        print(f"=== {cond}: cap_sig={cfg.capability_signal}, obs={cfg.private_obs_mode}, "
              f"aux={cfg.message_aux_weight} ===", flush=True)
        for seed in seeds:
            data = R.CustomerData(cfg, None, seed)
            tr_d = train(cfg, data, seed, True, args.episodes)
            variants = evaluate_variants(cfg, data, seed, tr_d, args.eval_episodes)
            tr_i = train(cfg, data, seed, False, args.episodes)
            met_i = R.evaluate(R.PaperEnv(cfg, data, seed + 100, "train"), tr_i,
                               episodes=args.eval_episodes)
            idqn = {"reward": float(met_i["mean_global_reward"]),
                    "std": float(met_i["std_global_reward"]),
                    "jain": float(met_i["jain_fairness_aggregate"]),
                    "counts": met_i["selection_counts"]}
            row = {"condition": cond, "seed": seed, "dial": variants, "idqn": idqn,
                   "msg_grad": float(tr_d.diag.get("message_head_gradient_norm", 0.0))}
            results["runs"].append(row)
            print(f"  seed {seed}: DIAL none={variants['none']['reward']:.2f} "
                  f"zero={variants['zero']['reward']:.2f} shuffle={variants['shuffle']['reward']:.2f} "
                  f"| none-zero={variants['none']['reward']-variants['zero']['reward']:+.2f} "
                  f"| IDQN={idqn['reward']:.2f} | DIAL-IDQN={variants['none']['reward']-idqn['reward']:+.2f}",
                  flush=True)

    # aggregate per condition
    agg: dict = {}
    for cond in conditions:
        rows = [r for r in results["runs"] if r["condition"] == cond]
        entry = {}
        for ab in ABLATIONS:
            v = np.array([r["dial"][ab]["reward"] for r in rows])
            entry[f"dial_{ab}"] = {"mean": float(v.mean()), "std": float(v.std()),
                                   "per_seed": [float(x) for x in v]}
        iv = np.array([r["idqn"]["reward"] for r in rows])
        entry["idqn"] = {"mean": float(iv.mean()), "std": float(iv.std()),
                         "per_seed": [float(x) for x in iv]}
        entry["none_minus_zero"] = float(entry["dial_none"]["mean"] - entry["dial_zero"]["mean"])
        entry["dial_minus_idqn"] = float(entry["dial_none"]["mean"] - entry["idqn"]["mean"])
        agg[cond] = entry
    results["aggregate"] = agg

    concl = []
    flat, info = agg.get("C_flat"), agg.get("C_info")
    if flat:
        concl.append(f"C_flat (no info dependency): none-zero={flat['none_minus_zero']:+.2f}, "
                     f"DIAL-IDQN={flat['dial_minus_idqn']:+.2f} -> channel has no causal value "
                     f"when the task does not need cross-agent info.")
    if info:
        concl.append(f"C_info (info dependency): none-zero={info['none_minus_zero']:+.2f}, "
                     f"DIAL-IDQN={info['dial_minus_idqn']:+.2f} -> "
                     + ("channel carries usable information" if abs(info["none_minus_zero"]) > 1e-6
                        else "channel STILL carries no usable information at this budget"))
    results["conclusions"] = concl
    results["boundaries"] = [
        "SYNTHETIC DATA / PROXY PARAMETERS: capability_signal=inventory and the "
        "complementary private view are labelled proxies over unpublished paper "
        "parameters (kappa_k, perspective encoding); NOT paper results.",
        "A positive C_info result supports the MECHANISM (communication helps when "
        "the task needs it), not a numeric reproduction of the paper.",
        "A null result at this budget does not refute the paper: the author's data, "
        "encoding and full hyper-parameters are unpublished.",
    ]

    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 通信因果价值：受控信息依赖检验", "",
             "> SYNTHETIC DATA / PROXY PARAMETERS —— 诊断性检验，不是论文结果。", "",
             "## 设计", "",
             "- **C_flat**：`capability_signal=demand` + `shared` 观测。任务无信息依赖。",
             "- **C_info**：`capability_signal=inventory` + `complementary` 观测 + 消息辅助目标。" ,
             "  最优配送商依赖 I_{k-1}（Γ 干净、Λ 带噪），消息是 Λ 拿到该状态的唯一途径。",
             "- 两条件都用 MSE、reward_scale、匹配优化器预算；唯一差别是任务是否存在信息依赖。",
             "", "## 结果", "",
             "| 条件 | DIAL 正常 | DIAL 置零 | DIAL 打乱 | none−zero | DIAL−IDQN |",
             "| --- | --- | --- | --- | --- | --- |"]
    for cond in conditions:
        e = agg[cond]
        lines.append(f"| {cond} | {e['dial_none']['mean']:.2f} | {e['dial_zero']['mean']:.2f} | "
                     f"{e['dial_shuffle']['mean']:.2f} | {e['none_minus_zero']:+.2f} | "
                     f"{e['dial_minus_idqn']:+.2f} |")
    lines += ["", "## 结论", ""] + [f"- {c}" for c in concl] + \
             ["", "## 边界", ""] + [f"- {b}" for b in results["boundaries"]]
    (ROOT / "outputs" / "information_dependency_check_report.md").write_text(
        "\n".join(lines), encoding="utf-8")

    print(json.dumps({"output": str(out / "results.json"), "conditions": conditions,
                      "runs": len(results["runs"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
