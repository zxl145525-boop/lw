"""Distributor-selection collapse: layered intervention matrix.

The round-2 audit showed that the "collapse" onto a single lower-level
distributor is reproducible but its CAUSE was still unresolved.  This script
isolates the three candidate layers by switching exactly one mechanism at a
time on top of a common base configuration:

  L0 (code)    : the DIAL sequence-replay loss is made consistent with the
                 online loss (same TD functional form, same reward scale)
                 and the IDQN target network gets the correct next-state
                 previous-action input.
  L1 (reward)  : the agents are trained on their OWN local rewards of
                 Eq.(5)/Eq.(6) instead of the summed global reward of
                 sec.5.3, and/or the three distributors are made comparable
                 (`distributor_parity`).
  L2 (coupling) : measured separately by the capability probe; not changed
                 here.

Every number is SYNTHETIC DATA / PROXY PARAMETERS and is diagnostic only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import reproduce_deng2025 as R  # noqa: E402


# Every condition shares the same base: MSE TD loss, a reward scale that puts
# the target in the quadratic regime, and a MATCHED optimiser budget.
BASE = dict(td_loss="mse", reward_scale=0.005, lr=1e-3)

CONDITIONS = [
    # C0: state of the code before the round-3 fixes (= G_matched_scaled).
    ("C0_legacy", dict(replay_target_consistency=False, td_target_prev_action=False)),
    # C1: L0 only - the replay loss optimises the same objective as the
    #     online loss.
    ("C1_replay_fix", dict(replay_target_consistency=True, td_target_prev_action=False)),
    # C2: L0 complete (replay + target-network convention).
    ("C2_target_fix", dict(replay_target_consistency=True, td_target_prev_action=True)),
    # C3: L1 - Eq.(5)/Eq.(6) local rewards (the paper's own reward
    #     definitions) instead of the summed global reward of sec.5.3.
    ("C3_local_reward", dict(replay_target_consistency=True, td_target_prev_action=True,
                             use_global_reward=False)),
    # C4: L1 - comparable distributors (equal deployment overhead, opportunity
    #     cost from unmet demand instead of route completion time).
    ("C4_parity", dict(replay_target_consistency=True, td_target_prev_action=True,
                       distributor_parity="parity")),
    # C5: L0 + L1 together.
    ("C5_fix_plus_local", dict(replay_target_consistency=True, td_target_prev_action=True,
                                use_global_reward=False, distributor_parity="parity")),
    # C6/C7: the state-dependent capability factors.  The paper describes
    # HPB/MPB/LPB as DIFFERENT operational philosophies without publishing
    # any number, so the factors below are an explicit PROXY calibration:
    # HPB is stronger in high-demand periods, LPB in quiet periods.  This is
    # the only regime in which a MIXED distributor allocation can be optimal,
    # because the optimal distributor then depends on the state.
    ("C6_capability_local", dict(replay_target_consistency=True, td_target_prev_action=True,
                                 use_global_reward=False, strict_paper=False)),
    ("C7_capability_global", dict(replay_target_consistency=True, td_target_prev_action=True,
                                  strict_paper=False)),
]


def evaluate_detailed(env: R.PaperEnv, trainer: R.Trainer, episodes: int) -> dict:
    """Greedy evaluation that also attributes reward to each distributor.

    The per-distributor attribution is the decisive measurement for the
    collapse question: it shows whether the single distributor the policy
    converges to is the GENUINELY best one (a rational collapse) or an
    arbitrary one (a learning artefact).
    """
    rewards, counts = [], np.zeros(3)
    per_dist_reward = np.zeros(3)
    per_dist_calls = np.zeros(3)
    per_dist_sold = np.zeros(3)
    for _ in range(episodes):
        obs = env.reset()
        obs_g, obs_l = R.agent_observations(env, obs)
        msg_to_g = np.zeros(env.cfg.message_dim, np.float32)
        msg_to_l = np.zeros(env.cfg.message_dim, np.float32)
        prev = np.array([0, 2]); hidden_g = hidden_l = None; total = 0.0
        for _ in range(env.cfg.days):
            a_g, h1, m1 = trainer.act(obs_g, msg_to_g, int(prev[0]), 0, 0.0, hidden_g)
            a_l, h2, m2 = trainer.act(obs_l, msg_to_l, int(prev[1]), 1, 0.0, hidden_l)
            obs, r, done, info = env.step(a_g, a_l % 3)
            total += float(r.sum())
            d = int(info["distributor"])
            counts[d] += 1
            per_dist_reward[d] += float(r[1])
            per_dist_calls[d] += 1
            per_dist_sold[d] += float(info["sold"])
            msg_to_g, msg_to_l = R.route_messages(m1, m2, env.cfg, trainer.communication)
            obs_g, obs_l = R.agent_observations(env, obs)
            prev = np.array([a_g, a_l]); hidden_g, hidden_l = h1, h2
        rewards.append(total)
    used = per_dist_calls > 0
    mean_r = np.zeros(3)
    mean_r[used] = per_dist_reward[used] / np.maximum(per_dist_calls[used], 1)
    spread = 0.0
    if used.sum() > 1:
        vals = mean_r[used]
        spread = float((vals.max() - vals.min()) / max(abs(vals).max(), 1e-9))
    best = int(np.argmax(mean_r)) if used.any() else -1
    return {
        "mean_global_reward": float(np.mean(rewards)),
        "std_global_reward": float(np.std(rewards)),
        "jain": float(R.fairness(counts)),
        "selection_counts": counts.tolist(),
        "distinct_distributors": int((counts > 0).sum()),
        "per_distributor_mean_lambda_reward": [round(float(x), 4) for x in mean_r],
        "per_distributor_calls": per_dist_calls.tolist(),
        "per_distributor_sales": [round(float(x), 2) for x in per_dist_sold],
        "reward_spread_of_used": round(spread, 5),
        "argmax_distributor_under_policy": best,
    }


def run(cfg: R.Config, data: R.CustomerData, seed: int, comm: bool,
        episodes: int, eval_episodes: int, per_ep: int) -> dict:
    cfg = R.Config(**{**cfg.__dict__, "dial_replay_steps_per_episode": per_ep})
    R.seed_all(seed)
    env = R.PaperEnv(cfg, data, seed, "train")
    trainer = R.Trainer(env, cfg, comm, seed)
    trainer.train(episodes)
    ev = R.PaperEnv(cfg, data, seed + 100, "train")
    met = evaluate_detailed(ev, trainer, eval_episodes)
    d = trainer.diag
    q_n = max(1, int(d.get("_q_n", 0)))
    counts = np.asarray(d.get("episode_action_counts", []), dtype=float)
    total = counts.sum(axis=0) if counts.size else np.zeros(3)
    met.update({
        "seed": seed,
        "method": "DIAL" if comm else "IDQN",
        "train_selection_counts": total.tolist(),
        "train_distinct_distributors": int((total > 0).sum()),
        "optimizer_steps": int(d.get("optimizer_steps", 0)),
        "lambda_margin_mean": float(d.get("_margin_l_sum", 0.0)) / q_n,
        "lambda_near_tie_rate": float(d.get("_near_tie_l", 0)) / q_n,
        "action_entropy_lambda": float(d.get("_entropy_l_sum", 0.0)) / q_n,
        "message_head_gradient_norm": float(d.get("message_head_gradient_norm", 0.0)),
    })
    return met


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--eval-episodes", type=int, default=4)
    ap.add_argument("--seeds", default="7,11,13")
    ap.add_argument("--conditions", default="",
                    help="comma separated subset of condition tags to run (default: all)")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    wanted = [t.strip() for t in args.conditions.split(",") if t.strip()]
    conditions = [(t, kw) for t, kw in CONDITIONS if (not wanted or t in wanted)]

    tag_suffix = ("_" + "_".join(wanted)) if wanted else ""
    out = ROOT / "outputs" / ("collapse_intervention_matrix" if not wanted
                              else f"collapse_intervention_matrix{tag_suffix}")
    out.mkdir(parents=True, exist_ok=True)

    base = R.Config()
    base.run_mode = "calibrated"
    base.welfare_shaping = 0.0
    base.slow_epsilon = False

    results = {"budget": {"episodes": args.episodes, "eval_episodes": args.eval_episodes,
                           "seeds": seeds, "days": base.days, "base": BASE},
                "runs": [], "aggregate": {}}
    t0 = time.time()
    for seed in seeds:
        data = R.CustomerData(base, None, seed)
        for tag, kw in conditions:
            cfg = R.Config(**{**base.__dict__, **BASE, **kw})
            for comm in (True, False):
                r = run(cfg, data, seed, comm, args.episodes, args.eval_episodes, base.days)
                r["condition"] = tag
                results["runs"].append(r)
                print(f"[{tag} {r['method']} seed={seed}] reward={r['mean_global_reward']:.2f} "
                      f"jain={r['jain']:.3f} distinct={r['distinct_distributors']} "
                      f"marginL={r['lambda_margin_mean']:.4f} counts={r['selection_counts']} "
                      f"argmaxDist={r['argmax_distributor_under_policy']} "
                      f"spread={r['reward_spread_of_used']}", flush=True)

    for tag, _kw in conditions:
        for method in ("DIAL", "IDQN"):
            rs = [r for r in results["runs"] if r["condition"] == tag and r["method"] == method]
            if not rs:
                continue
            rew = np.array([r["mean_global_reward"] for r in rs])
            jain = np.array([r["jain"] for r in rs])
            dist = np.array([r["distinct_distributors"] for r in rs])
            marg = np.array([r["lambda_margin_mean"] for r in rs])
            results["aggregate"][f"{tag}/{method}"] = {
                "reward_mean": float(rew.mean()), "reward_std": float(rew.std()),
                "reward_per_seed": [round(float(x), 2) for x in rew],
                "jain_mean": float(jain.mean()), "jain_std": float(jain.std()),
                "jain_per_seed": [round(float(x), 3) for x in jain],
                "distinct_mean": float(dist.mean()),
                "lambda_margin_mean": float(marg.mean()),
            }

    lines = ["# 配送商塌缩分层干预矩阵", "",
             "> SYNTHETIC DATA / PROXY PARAMETERS —— 诊断性对照，不是论文结果。", "",
             "## 1. 分层假设", "",
             "| 层 | 机制 | 对应条件 |",
             "| --- | --- | --- |",
             "| L0 代码层 | DIAL 序列 replay 的 TD 目标与在线损失不一致；IDQN 目标网络的 prev_action 错位 | C1, C2 |",
             "| L1 奖励层 | 用 Eq.(5)/(6) 的本地奖励替代 sec.5.3 的全局奖励；三家配送商可比化 | C3, C4, C5 |",
             "| L2 耦合层 | 双方决策是否真正互相影响（通信是否有因果作用） | 由 capability 探针单独测量 |", "",
             f"公共设置：TD loss=MSE，reward_scale=0.005，lr=1e-3，优化器预算匹配（每回合 {base.days} 次），"
             f"回合数 {args.episodes}，评估 {args.eval_episodes}，seeds {seeds}。", "",
             "## 2. 结果（逐 seed）", "",
             "| 条件 | 方法 | seed | 奖励 | Jain | 用到的配送商家数 | Lambda margin | 选择次数 | 策略 argmax 配送商 | 已用配送商奖励极差 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results["runs"]:
        lines.append(f"| {r['condition']} | {r['method']} | {r['seed']} | {r['mean_global_reward']:.2f} | "
                     f"{r['jain']:.3f} | {r['distinct_distributors']} | {r['lambda_margin_mean']:.4f} | "
                     f"{r['selection_counts']} | {r['argmax_distributor_under_policy']} | "
                     f"{r['reward_spread_of_used']:.4f} |")
    lines += ["", "## 3. 汇总", "",
              "| 条件 | 方法 | 奖励均值±std | Jain均值 | 用到的配送商家数 | Lambda margin |",
              "| --- | --- | --- | --- | --- | --- |"]
    for key, v in results["aggregate"].items():
        cond, method = key.split("/")
        lines.append(f"| {cond} | {method} | {v['reward_mean']:.2f}±{v['reward_std']:.2f} | "
                     f"{v['jain_mean']:.3f} | {v['distinct_mean']:.2f} | {v['lambda_margin_mean']:.4f} |")
    lines += ["", "## 4. 边界", "",
              "- SYNTHETIC DATA / PROXY parameters：全部为诊断量，不能当作论文结果。",
              "- 回合数与评估回合数较小，种子数有限，结论只用于定位根因，不用于宣称复现精度。",
              "- lr / reward_scale / 更新调度均未由作者公布，属于标定参数。"]
    (ROOT / "outputs" / f"collapse_intervention_matrix_report{tag_suffix}.md").write_text(
        "\n".join(lines), encoding="utf-8")
    results["wall_clock_seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out / "results.json"), "runs": len(results["runs"]),
                      "seconds": results["wall_clock_seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
