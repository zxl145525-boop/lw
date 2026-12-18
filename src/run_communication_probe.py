#!/usr/bin/env python
"""Post-audit communication probe (synthetic data / proxy parameters only).

Runs the executable subset of the 11-item reviewer suggestion under a small
fixed budget.  Every run is retained; nothing is selected as a paper result.
strict-mode results in outputs/strict/ are never touched.

Outputs:
  outputs/communication_probe/probe_results.json
  outputs/communication_probe_report.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

import reproduce_deng2025 as R


PROVENANCE = ("SYNTHETIC DATA / proxy parameters, small-budget diagnostic probe. "
              "NOT the paper's data, NOT author hyperparameters, NOT a paper result.")


def one_run(base_cfg: R.Config, data: R.CustomerData, seed: int, episodes: int,
            eval_episodes: int, comm: bool, tag: str, **overrides) -> Dict[str, object]:
    cfg = R.Config(**{**base_cfg.__dict__, **overrides})
    R.seed_all(seed)
    env = R.PaperEnv(cfg, data, seed, "train")
    trainer = R.Trainer(env, cfg, comm, seed)
    log = trainer.train(episodes)
    met = R.evaluate(R.PaperEnv(cfg, data, seed + 100, "train"), trainer, episodes=eval_episodes)
    d = dict(trainer.diag)
    counts = d.get("joint_action_count", {}) or {}
    rewards = d.get("joint_action_reward", {}) or {}
    top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:6]
    zero = int(np.sum(np.asarray(d.get("episode_action_counts", []), dtype=float).min(axis=1) == 0)) \
        if d.get("episode_action_counts") else None
    return {
        "tag": tag, "seed": seed, "communication": bool(comm),
        "run_mode": cfg.run_mode, "overrides": overrides,
        "config_snapshot": {k: getattr(cfg, k) for k in (
            "private_observation", "private_obs_noise", "message_ablation", "message_direction",
            "exploration_mode", "shared_network", "difference_reward_weight", "dial_replay_enabled",
            "dial_sequence_len", "target_update", "epsilon", "epsilon_decay", "gradient_clip",
            "use_global_reward", "welfare_shaping", "strict_paper")},
        "eval_global_reward": float(met["mean_global_reward"]),
        "eval_reward_std": float(met["std_global_reward"]),
        "eval_jain": float(met["jain_fairness_aggregate"]),
        "eval_selection_counts": met["selection_counts"],
        "final_train_reward": float(log[-1]["reward"]) if log else None,
        "train_reward_curve": [float(r["reward"]) for r in log],
        "message_gamma_to_lambda_norm": float(d.get("message_gamma_to_lambda_norm", 0.0)),
        "message_lambda_to_gamma_norm": float(d.get("message_lambda_to_gamma_norm", 0.0)),
        "message_head_gradient_norm": float(d.get("message_head_gradient_norm", 0.0)),
        "action_entropy_gamma": d.get("action_entropy_gamma"),
        "action_entropy_lambda": d.get("action_entropy_lambda"),
        "top_joint_actions": [{"action": k, "count": int(v),
                               "mean_reward": float(rewards.get(k, 0.0) / v)} for k, v in top],
        "zero_selection_episodes": zero,
        "replay_sequence_count": int(d.get("replay_sequence_count", 0)),
    }


def aggregate(rows: List[Dict[str, object]]) -> Dict[str, object]:
    vals = np.array([float(r["eval_global_reward"]) for r in rows], dtype=float)
    jain = np.array([float(r["eval_jain"]) for r in rows], dtype=float)
    return {
        "n_seeds": len(rows),
        "seeds": [int(r["seed"]) for r in rows],
        "eval_reward_mean": float(vals.mean()),
        "eval_reward_std": float(vals.std()),
        "eval_reward_values": vals.tolist(),
        "eval_jain_mean": float(jain.mean()),
        "eval_jain_values": jain.tolist(),
    }


def render_markdown(res: Dict[str, object]) -> str:
    lines = [
        "# 通信机制探针报告（synthetic / proxy，不是论文结果）",
        "",
        f"- 数据来源：{PROVENANCE}",
        f"- 预算：episodes={res['budget']['episodes']}, eval_episodes={res['budget']['eval_episodes']}, "
        f"seeds={res['budget']['seeds']}",
        "- strict 正式结果未被覆盖；所有开关均显式传入，默认仍为冻结口径。",
        "",
    ]
    for exp, payload in res["experiments"].items():
        lines += [f"## {exp}", ""]
        for cond, agg in payload["conditions"].items():
            lines.append(f"- **{cond}**：均值奖励 {agg['eval_reward_mean']:.2f} ± "
                         f"{agg['eval_reward_std']:.2f}，Jain {agg['eval_jain_mean']:.4f}，"
                         f"seeds={agg['seeds']}，原始值={[round(x,2) for x in agg['eval_reward_values']]}")
        lines.append("")
    # Data-driven reading; no cherry-picking and no claim of paper fidelity.
    def cmean(exp, cond):
        return res["experiments"][exp]["conditions"][cond]["eval_reward_mean"]

    lines += ["## 数据解读（仅对本次小样本代理运行成立）", ""]
    if "E2_message_ablation" in res["experiments"]:
        base = cmean("E2_message_ablation", "msg_none")
        diffs = {c: abs(base - cmean("E2_message_ablation", c))
                 for c in ("msg_zero", "msg_shuffle", "msg_detach")}
        lines.append(f"- E2：正常消息 {base:.2f}；置零/打乱/梯度截断与它的均值差分别为 "
                     f"{diffs['msg_zero']:.2f}/{diffs['msg_shuffle']:.2f}/{diffs['msg_detach']:.2f}。"
                     + ("差异很小，未观察到消息带来稳定收益。"
                        if max(diffs.values()) < 20 else "存在可观察差异，需扩大预算复核。"))
    all_runs = [r for e in res["experiments"].values() for r in e["runs"]]
    collapsed = sum(1 for r in all_runs if min(r["eval_selection_counts"]) <= 0)
    lines.append(f"- 配送商塌缩：{collapsed}/{len(all_runs)} 次运行至少一类配送商选择为 0；"
                 "上述开关都没有消除该现象。")
    ent_g = [r["action_entropy_gamma"] for r in all_runs if r["action_entropy_gamma"] is not None]
    ent_l = [r["action_entropy_lambda"] for r in all_runs if r["action_entropy_lambda"] is not None]
    if ent_g and ent_l:
        lines.append(f"- 动作熵均值 Γ {float(np.mean(ent_g)):.3f} / Λ {float(np.mean(ent_l)):.3f}；"
                     "理论上界 ln(11)=2.398 / ln(3)=1.099。接近上界表示策略仍接近均匀探索，"
                     "消息难以形成稳定的联合动作收益。")
    lines += ["", "## 边界", "",
              "- 消息范数/梯度非零只证明通道可训练，不证明消息有信息价值。",
              "- 私有观测的噪声尺度、探索 B/C 规则、差分奖励的中性动作均为代理；论文未公开对应数值。",
              "- 本探针不能把通信低于无通信的 strict 结论反转为论文结论；只能定位可能原因。",
              "- 小样本（12 episode）不能排除训练更久后差异才出现的可能；不能据此调参后回写 strict。",
              ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--eval-episodes", type=int, default=6)
    ap.add_argument("--seeds", default="7,11,13")
    ap.add_argument("--skip-diff", action="store_true", help="skip expensive counterfactual reward probe")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    # Resolve outputs relative to the repository, not the caller's cwd.
    root = Path(__file__).resolve().parents[1]
    out = root / "outputs" / "communication_probe"
    out.mkdir(parents=True, exist_ok=True)

    base = R.Config()
    data = R.CustomerData(base, None, seeds[0])
    experiments: Dict[str, dict] = {}

    def run_group(name: str, conditions: Dict[str, dict], seed_list: List[int]):
        rows = []
        for cond, kw in conditions.items():
            for s in seed_list:
                rows.append(one_run(base, data, s, args.episodes, args.eval_episodes, True, cond, **kw))
                print(f"[{name}/{cond} seed={s}] reward={rows[-1]['eval_global_reward']:.2f}", flush=True)
        experiments[name] = {
            "conditions": {cond: aggregate([r for r in rows if r["tag"] == cond]) for cond in conditions},
            "runs": rows,
        }

    # 1. private observation structure (paper-supported; proxy realization)
    run_group("E1_private_observation", {
        "shared_obs": {},
        "private_obs_proxy": {"private_observation": True},
    }, seeds)

    # 2. message information test: normal vs zero vs shuffled vs detached
    run_group("E2_message_ablation", {
        "msg_none": {"private_observation": True},
        "msg_zero": {"private_observation": True, "message_ablation": "zero"},
        "msg_shuffle": {"private_observation": True, "message_ablation": "shuffle"},
        "msg_detach": {"private_observation": True, "message_ablation": "detach"},
    }, seeds)

    # 3-5. single-direction, replay, exploration (seed 7, small budget)
    run_group("E3_direction", {
        "bidirectional": {}, "gamma_to_lambda": {"message_direction": "gamma_to_lambda"},
    }, seeds[:1])
    run_group("E4_replay", {"sequence_replay": {}, "no_replay": {"dial_replay_enabled": False}}, seeds[:1])
    run_group("E5_exploration", {
        "A_independent": {}, "B_joint": {"exploration_mode": "joint"},
        "C_coordinated": {"exploration_mode": "coordinated"},
    }, seeds[:1])

    # 7-8. target period and network sharing
    run_group("E7_target_update", {
        "target_5": {"target_update": 5}, "target_10": {}, "target_20": {"target_update": 20},
    }, seeds[:1])
    run_group("E8_network_sharing", {
        "shared_trunk_paper": {}, "separate_networks": {"shared_network": False},
    }, seeds[:1])

    # 9. calibrated difference reward (counterfactual re-step; proxy neutral action)
    if not args.skip_diff:
        run_group("E9_difference_reward", {
            "global_paper": {},
            "difference_0.5": {"difference_reward_weight": 0.5},
        }, seeds[:1])

    report = {
        "data_provenance": "SYNTHETIC DATA / proxy parameters - NOT paper results",
        "budget": {"episodes": args.episodes, "eval_episodes": args.eval_episodes, "seeds": seeds},
        "config_snapshot": base.__dict__,
        "experiments": experiments,
    }
    (out / "probe_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (root / "outputs" / "communication_probe_report.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"output": str(out / "probe_results.json"),
                      "n_runs": sum(len(e["runs"]) for e in experiments.values())}, indent=2), flush=True)


if __name__ == "__main__":
    main()
