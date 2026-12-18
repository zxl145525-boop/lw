#!/usr/bin/env python
"""DIAL information-value + collapse-diagnosis probe (2026-12-15, round 2).

Purpose
-------
Round-1 probes showed that the DIAL channel is *trainable* (message norms and
message-head gradients are non-zero) but that removing or scrambling the
message does not change the outcome.  That leaves two explanations:

  H1  the channel carries no usable information (implementation / information
      structure problem), or
  H2  the channel carries information but the policy cannot exploit it
      (credit-assignment / exploration problem).

This script separates the two, and additionally diagnoses WHY the distributor
selection collapses, using the mechanisms added in round 2:

  * complementary observations - each agent holds ONE variable cleanly
    (Gamma: inventory, Lambda: price) so the channel is informative by
    construction (labelled PROXY, not a paper claim);
  * message-information objective - a decoder outside self.net must predict
    the sender-private variable from the message (R^2 is reported);
  * message interventions - zero / shuffle / swap_agent / swap_time are
    replayed over the SAME recorded observations, so any change in the greedy
    action is attributable to the message alone;
  * collapse diagnostics - argmax margin, near-tie rate, selection entropy,
    Jensen-Shannon style dominance share.

Everything here runs on SYNTHETIC DATA with proxy parameters and is
explicitly NOT a paper result.  Strict results in outputs/strict/ are never
touched.

Outputs
-------
  outputs/dial_probe/probe_results.json
  outputs/dial_probe_report.md
"""
from __future__ import annotations

import argparse
import json
import math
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

    # ---- collapse diagnostics -------------------------------------------
    counts = np.asarray(d.get("episode_action_counts", []), dtype=float)
    total_counts = counts.sum(axis=0) if counts.size else np.zeros(3)
    q_n = int(d.get("_q_n", 0)) or 1
    margin_l = float(d.get("_margin_l_sum", 0.0)) / q_n
    margin_g = float(d.get("_margin_g_sum", 0.0)) / q_n
    near_tie = int(d.get("_near_tie_l", 0))
    collapse = R.collapse_report(total_counts, margins=margin_l, near_tie=near_tie, steps=q_n)

    # ---- message information diagnostics --------------------------------
    aux = {}
    for tagname, label in (("g", "gamma"), ("l", "lambda")):
        n = float(d.get(f"_aux_{tagname}_n", 0.0))
        sse = float(d.get(f"_aux_{tagname}_sse", 0.0))
        st = float(d.get(f"_aux_{tagname}_st", 0.0))
        st2 = float(d.get(f"_aux_{tagname}_st2", 0.0))
        if n > 0:
            var = max(st2 / n - (st / n) ** 2, 1e-12)
            aux[f"message_private_r2_{label}"] = float(1.0 - (sse / n) / var)
            aux[f"message_private_mse_{label}"] = float(sse / n)
        else:
            aux[f"message_private_r2_{label}"] = None
            aux[f"message_private_mse_{label}"] = None

    # ---- causal intervention on the channel -----------------------------
    interventions = {}
    try:
        interventions = R.message_intervention_probe(
            R.PaperEnv(cfg, data, seed + 200, "train"), trainer, episodes=min(2, max(1, eval_episodes)))
    except Exception as exc:  # diagnostics must never abort the probe
        interventions = {"error": repr(exc)}

    top = sorted((d.get("joint_action_count", {}) or {}).items(), key=lambda kv: kv[1], reverse=True)[:6]
    rewards = d.get("joint_action_reward", {}) or {}
    return {
        "tag": tag, "seed": seed, "communication": bool(comm),
        "run_mode": cfg.run_mode, "overrides": overrides,
        "config_snapshot": {k: getattr(cfg, k) for k in (
            "private_observation", "private_obs_mode", "private_obs_noise", "message_ablation",
            "message_direction", "message_aux_weight", "message_intervention",
            "exploration_mode", "exploration_temperature", "selection_entropy_bonus",
            "shared_network", "difference_reward_weight", "dial_replay_enabled",
            "dial_sequence_len", "target_update", "epsilon", "epsilon_decay", "gradient_clip",
            "use_global_reward", "welfare_shaping", "strict_paper")},
        "eval_global_reward": float(met["mean_global_reward"]),
        "eval_reward_std": float(met["std_global_reward"]),
        "eval_jain": float(met["jain_fairness_aggregate"]),
        "eval_selection_counts": met["selection_counts"],
        "train_selection_counts": total_counts.tolist(),
        "zero_selection_episodes": int(np.sum(counts.min(axis=1) == 0)) if counts.size else None,
        "final_train_reward": float(log[-1]["reward"]) if log else None,
        "train_reward_curve": [float(r["reward"]) for r in log],
        "message_gamma_to_lambda_norm": float(d.get("message_gamma_to_lambda_norm", 0.0)),
        "message_lambda_to_gamma_norm": float(d.get("message_lambda_to_gamma_norm", 0.0)),
        "message_head_gradient_norm": float(d.get("message_head_gradient_norm", 0.0)),
        "action_entropy_gamma": d.get("action_entropy_gamma"),
        "action_entropy_lambda": d.get("action_entropy_lambda"),
        "argmax_margin_gamma": margin_g,
        "argmax_margin_lambda": margin_l,
        "lambda_near_tie_rate": float(near_tie) / q_n,
        "collapse": collapse,
        "message_intervention": interventions,
        "top_joint_actions": [{"action": k, "count": int(v),
                               "mean_reward": float(rewards.get(k, 0.0) / v)} for k, v in top],
        "replay_sequence_count": int(d.get("replay_sequence_count", 0)),
        **aux,
    }


def aggregate(rows: List[Dict[str, object]]) -> Dict[str, object]:
    vals = np.array([float(r["eval_global_reward"]) for r in rows], dtype=float)
    jain = np.array([float(r["eval_jain"]) for r in rows], dtype=float)
    ent = np.array([float(r["collapse"]["selection_entropy"]) for r in rows], dtype=float)
    r2 = [float(r["message_private_r2_gamma"]) for r in rows if r.get("message_private_r2_gamma") is not None]
    flip = []
    for r in rows:
        iv = r.get("message_intervention") or {}
        for mode in ("zero", "shuffle", "swap_agent", "swap_time"):
            if mode in iv and isinstance(iv[mode], dict):
                flip.append(float(iv[mode].get("argmax_flip_rate_lambda", 0.0)))
    return {
        "n_seeds": len(rows),
        "seeds": [int(r["seed"]) for r in rows],
        "eval_reward_mean": float(vals.mean()),
        "eval_reward_std": float(vals.std()),
        "eval_reward_values": vals.tolist(),
        "eval_jain_mean": float(jain.mean()),
        "eval_jain_values": jain.tolist(),
        "selection_entropy_mean": float(ent.mean()),
        "selection_entropy_values": ent.tolist(),
        "message_private_r2_gamma_mean": float(np.mean(r2)) if r else None,
        "intervention_flip_rate_max": float(max(flip)) if flip else None,
    }


def render_markdown(res: Dict[str, object]) -> str:
    lines = [
        "# DIAL 信息价值与塌缩诊断报告（synthetic / proxy，不是论文结果）",
        "",
        f"- 数据来源：{PROVENANCE}",
        f"- 预算：episodes={res['budget']['episodes']}, eval_episodes={res['budget']['eval_episodes']}, "
        f"seeds={res['budget']['seeds']}",
        "- strict 正式结果未被覆盖；新增机制在 strict 模式下强制关闭。",
        "",
    ]
    for exp, payload in res["experiments"].items():
        lines += [f"## {exp}", ""]
        for cond, agg in payload["conditions"].items():
            lines.append(
                f"- **{cond}**：均值奖励 {agg['eval_reward_mean']:.2f} ± {agg['eval_reward_std']:.2f}，"
                f"Jain {agg['eval_jain_mean']:.4f}，选择熵 {agg['selection_entropy_mean']:.4f}"
                f"（上界 {math.log(3):.4f}），"
                f"seeds={agg['seeds']}，原始值={[round(x, 2) for x in agg['eval_reward_values']]}")
            if agg.get("message_private_r2_gamma_mean") is not None:
                lines.append(f"  - 消息私有信息 R²(Gamma) 均值 {agg['message_private_r2_gamma_mean']:.4f}")
            if agg.get("intervention_flip_rate_max") is not None:
                lines.append(f"  - 干预后 Λ argmax 最大翻转率 {agg['intervention_flip_rate_max']:.4f}")
        lines.append("")

    lines += ["## 数据解读（仅对本次小样本代理运行成立）", ""]

    def runs(exp):
        return res["experiments"][exp]["runs"]

    def cmean(exp, cond):
        return res["experiments"][exp]["conditions"][cond]["eval_reward_mean"]

    # --- E1: complementary observations ---------------------------------
    if "E1_complementary_observation" in res["experiments"]:
        base = cmean("E1_complementary_observation", "shared_obs")
        comp = cmean("E1_complementary_observation", "complementary")
        lines.append(f"- E1（互补观测）：共享观测 {base:.2f}，互补观测 {comp:.2f}，差 {comp - base:+.2f}。"
                     "互补观测只保证信息结构成立，不保证策略会利用它。")
        for r in runs("E1_complementary_observation"):
            r2 = r.get("message_private_r2_gamma")
            if r2 is not None:
                lines.append(f"  - seed {r['seed']}：消息私有信息 R²(Gamma)={r2:.4f}，"
                             f"R²(Lambda)={r.get('message_private_r2_lambda'):.4f}")

    # --- E2: message interventions --------------------------------------
    if "E2_message_intervention" in res["experiments"]:
        lines.append("- E2（消息干预因果检验）：对同一批记录观测分别重放正常/置零/打乱/交换智能体/时间错位消息，"
                     "比较贪心动作是否改变。若翻转率≈0，说明消息没有进入决策。")
        for r in runs("E2_message_intervention"):
            iv = r.get("message_intervention") or {}
            if "zero" not in iv:
                continue
            parts = []
            for mode in ("zero", "shuffle", "swap_agent", "swap_time"):
                m = iv.get(mode) or {}
                parts.append(f"{mode}:flipΛ={m.get('argmax_flip_rate_lambda', 0):.3f}/"
                             f"ΔQΛ={m.get('q_delta_lambda', 0):.4g}")
            lines.append(f"  - seed {r['seed']}：" + "，".join(parts))

    # --- E3: collapse diagnosis -----------------------------------------
    if "E3_collapse_diagnosis" in res["experiments"]:
        lines.append("- E3（塌缩归因）：若 argmax margin 很小且 near-tie 率高，塌缩是 Q 值平坦导致的取整假象；"
                     "若 margin 明显，则说明策略确实学到了单边偏好，属于真实结果层差异。")
        for r in runs("E3_collapse_diagnosis"):
            c = r["collapse"]
            lines.append(f"  - seed {r['seed']}：margin(Λ)={r['argmax_margin_lambda']:.4g}，"
                         f"near-tie 率={r['lambda_near_tie_rate']:.3f}，"
                         f"选择熵={c['selection_entropy']:.4f}，Jain={c['jain']:.3f}，"
                         f"零选择={c['zero_selection']}")

    # --- E4: collapse mitigation ----------------------------------------
    if "E4_collapse_mitigation" in res["experiments"]:
        lines.append("- E4（塌缩缓解对照）：温度采样 / 联合探索 / 选择熵正则，均为 calibrated 代理开关，"
                     "不进入 strict 正式结果。")
        for cond, agg in res["experiments"]["E4_collapse_mitigation"]["conditions"].items():
            lines.append(f"  - **{cond}**：奖励 {agg['eval_reward_mean']:.2f}，"
                         f"Jain {agg['eval_jain_mean']:.4f}，选择熵 {agg['selection_entropy_mean']:.4f}")

    all_runs = [r for e in res["experiments"].values() for r in e["runs"]]
    collapsed = sum(1 for r in all_runs if r["collapse"]["zero_selection"])
    lines += [
        "",
        "## 边界",
        "",
        "- 消息私有信息 R² 只说明消息可被解码，不说明接收方用它提升了决策。",
        "- 干预翻转率是因果检验的最低门槛；若仍≈0，消息未进入决策路径。",
        "- 互补观测、温度采样、选择熵正则、差分奖励均为代理设定，论文未公开对应内容。",
        "- 本报告不能把 strict 结论反转为论文结论，只能定位原因。",
        f"- 塌缩统计：{collapsed}/{len(all_runs)} 次运行出现至少一类配送商零选择。",
        "",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--seeds", default="7,11,13")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    root = Path(__file__).resolve().parents[1]
    out = root / "outputs" / "dial_probe"
    out.mkdir(parents=True, exist_ok=True)

    base = R.Config()
    data = R.CustomerData(base, None, seeds[0])
    experiments: Dict[str, dict] = {}

    def run_group(name: str, conditions: Dict[str, dict], seed_list: List[int]):
        rows = []
        for cond, kw in conditions.items():
            for s in seed_list:
                rows.append(one_run(base, data, s, args.episodes, args.eval_episodes, True, cond, **kw))
                print(f"[{name}/{cond} seed={s}] reward={rows[-1]['eval_global_reward']:.2f} "
                      f"jain={rows[-1]['eval_jain']:.3f} ent={rows[-1]['collapse']['selection_entropy']:.3f}",
                      flush=True)
        experiments[name] = {
            "conditions": {cond: aggregate([r for r in rows if r["tag"] == cond]) for cond in conditions},
            "runs": rows,
        }

    # 1. complementary observation: does an information gap exist and does the
    #    message carry it?
    run_group("E1_complementary_observation", {
        "shared_obs": {},
        "complementary": {"private_obs_mode": "complementary"},
        "complementary_aux": {"private_obs_mode": "complementary", "message_aux_weight": 0.5},
    }, seeds)

    # 2. causal interventions on the channel (seed 7 first, small budget)
    run_group("E2_message_intervention", {
        "complementary_aux": {"private_obs_mode": "complementary", "message_aux_weight": 0.5},
        "shared_aux": {"message_aux_weight": 0.5},
    }, seeds[:1])

    # 3. collapse diagnosis under the plain configuration
    run_group("E3_collapse_diagnosis", {
        "plain": {},
        "complementary": {"private_obs_mode": "complementary"},
    }, seeds)

    # 4. collapse mitigation (calibrated proxies only)
    run_group("E4_collapse_mitigation", {
        "A_independent": {},
        "B_joint": {"exploration_mode": "joint"},
        "C_coordinated": {"exploration_mode": "coordinated"},
        "D_temperature_0.5": {"exploration_temperature": 0.5},
        "E_joint_temperature_0.3": {"exploration_mode": "joint", "exploration_temperature": 0.3},
        "F_entropy_bonus_0.1": {"selection_entropy_bonus": 0.1},
    }, seeds[:1])

    report = {
        "data_provenance": "SYNTHETIC DATA / proxy parameters - NOT paper results",
        "budget": {"episodes": args.episodes, "eval_episodes": args.eval_episodes, "seeds": seeds},
        "config_snapshot": base.__dict__,
        "experiments": experiments,
    }
    (out / "probe_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (root / "outputs" / "dial_probe_report.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"output": str(out / "probe_results.json"),
                      "n_runs": sum(len(e["runs"]) for e in experiments.values())}, indent=2), flush=True)


if __name__ == "__main__":
    main()
