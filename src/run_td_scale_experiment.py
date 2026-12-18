"""Does the distributor collapse survive a magnitude-preserving TD update?

The revision before this one trained the DIAL branch with smooth_l1 (Huber)
while the IDQN branch used MSE.  Huber saturates its gradient at +-1 once
|Q - y| > 1, and the daily global reward is O(150-200) against Q outputs of
O(0.05): the TD error always sat in the saturated region, so the reward
MAGNITUDE was thrown away.  Proof: two runs whose rewards differ by ~25%
(5566 vs 4522) produced bit-identical parameters (abs-sum 5647.115837) and
therefore bit-identical policies and selection counts.

This script measures whether restoring the magnitude information changes the
two outcomes that matter:

  * the distributor selection pattern (Jain fairness / zero-selection),
  * DIAL vs IDQN under the same protocol.

Conditions (all SYNTHETIC DATA / PROXY parameters, never strict outputs):
  A  smooth_l1, reward_scale 1.0, lr 1e-4   <- the frozen behaviour
  B  mse,        reward_scale 1.0, lr 1e-3   <- magnitude-preserving loss
  C  mse,        reward_scale 0.005, lr 1e-3 <- Huber-friendly scale
  D  mse,        reward_scale 1.0, lr 1e-3, distributor_parity='parity'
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
from run_dial_probe import one_run  # noqa: E402

CONDITIONS = [
    ("A_base_huber", {"td_loss": "smooth_l1", "reward_scale": 1.0, "lr": 1e-4}),
    ("B_mse_fast", {"td_loss": "mse", "reward_scale": 1.0, "lr": 1e-3}),
    ("C_mse_scaled", {"td_loss": "mse", "reward_scale": 0.005, "lr": 1e-3}),
    ("D_mse_fast_parity", {"td_loss": "mse", "reward_scale": 1.0, "lr": 1e-3,
                           "distributor_parity": "parity"}),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--seeds", default="7,11,13")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    out = ROOT / "outputs" / "td_scale_experiment"
    out.mkdir(parents=True, exist_ok=True)

    base = R.Config()
    base.strict_paper = True
    base.run_mode = "calibrated"
    base.welfare_shaping = 0.0
    base.slow_epsilon = False

    results: dict = {"budget": {"episodes": args.episodes, "eval_episodes": args.eval_episodes,
                                 "seeds": seeds}, "runs": [], "conditions": {}}
    for seed in seeds:
        data = R.CustomerData(base, None, seed)
        for tag, kw in CONDITIONS:
            for comm in (True, False):
                method = "DIAL" if comm else "IDQN"
                r = one_run(base, data, seed, args.episodes, args.eval_episodes, comm,
                            f"{tag}/{method}", **kw)
                r["condition"] = tag
                r["method"] = method
                results["runs"].append(r)
                print(f"[{tag} {method} seed={seed}] reward={r['eval_global_reward']:.2f} "
                      f"jain={r['eval_jain']:.3f} marginL={r.get('argmax_margin_lambda'):.4f} "
                      f"counts={r['eval_selection_counts']}", flush=True)

    agg = {}
    for tag, _kw in CONDITIONS:
        for method in ("DIAL", "IDQN"):
            rs = [r for r in results["runs"] if r["condition"] == tag and r["method"] == method]
            rew = np.array([r["eval_global_reward"] for r in rs])
            jain = np.array([r["eval_jain"] for r in rs])
            marg = np.array([float(r.get("argmax_margin_lambda") or 0.0) for r in rs])
            tie = np.array([float(r.get("lambda_near_tie_rate") or 0.0) for r in rs])
            zeros = np.array([float(r.get("zero_selection_episodes") or 0) for r in rs])
            ent = np.array([float(r["collapse"]["selection_entropy"]) for r in rs])
            agg[f"{tag}/{method}"] = {
                "reward_mean": float(rew.mean()), "reward_std": float(rew.std()),
                "reward_per_seed": [float(x) for x in rew],
                "jain_mean": float(jain.mean()), "jain_std": float(jain.std()),
                "jain_per_seed": [float(x) for x in jain],
                "lambda_margin_mean": float(marg.mean()),
                "lambda_near_tie_rate": float(tie.mean()),
                "selection_entropy_mean": float(ent.mean()),
                "zero_selection_episodes": [int(x) for x in zeros],
            }
    results["aggregate"] = agg

    concl = []
    for tag, _kw in CONDITIONS:
        d = agg[f"{tag}/DIAL"]; i = agg[f"{tag}/IDQN"]
        concl.append(
            f"{tag}: DIAL reward {d['reward_mean']:.2f}±{d['reward_std']:.2f} / Jain {d['jain_mean']:.3f} "
            f"| IDQN reward {i['reward_mean']:.2f}±{i['reward_std']:.2f} / Jain {i['jain_mean']:.3f} "
            f"| DIAL-IDQN = {d['reward_mean']-i['reward_mean']:+.2f} "
            f"| Lambda margin {d['lambda_margin_mean']:.4f}, near-tie {d['lambda_near_tie_rate']:.3f}")
    best = max((k for k in agg if k.endswith("/DIAL")), key=lambda k: agg[k]["reward_mean"])
    concl.append(f"Best DIAL condition: {best} ({agg[best]['reward_mean']:.2f}).")
    concl.append(
        "Lambda Q margin is the direct measure of whether the distributor choice "
        "is resolvable at all: near 0 means the three actions are indistinguishable "
        "and any selection pattern is an artefact of tie-breaking.")
    results["conclusions"] = concl
    results["boundaries"] = [
        "All numbers are SYNTHETIC DATA / PROXY parameters on a 10-episode budget; "
        "they are diagnostic comparisons, not paper results.",
        "lr and reward_scale are unpublished hyper-parameters: changing them is a "
        "calibration, and the frozen strict results are left untouched.",
        "A condition only proves that the reward magnitude must reach the optimiser; "
        "it does not establish the paper's reported numbers.",
    ]

    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# TD 尺度与损失函数对塌缩 / DIAL-vs-IDQN 的影响", "",
             "> SYNTHETIC DATA / PROXY PARAMETERS —— 诊断性对照，不是论文结果。", "",
             "## 1. 为什么必须查这一项", "",
             "修改前 DIAL 分支用 smooth_l1（Huber），IDQN 分支用 MSE。Huber 在 "
             "|Q−y|>1 时梯度饱和为 ±1，而日全局奖励是 O(150–200)、Q 输出是 O(0.05)，"
             "因此 TD 误差恒在饱和区，**奖励幅值被完全丢弃**。证据：奖励相差 ~25% 的两次运行"
             "（5566 vs 4522）产生了逐位相同的参数（abs-sum 5647.115837）与逐位相同的选择次数。",
             "", "## 2. 对照结果", "",
             "| 条件 | 方法 | 奖励均值±std | Jain | Lambda Q margin | near-tie 率 | 选择熵 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for key, v in agg.items():
        cond, method = key.split("/")
        lines.append(
            f"| {cond} | {method} | {v['reward_mean']:.2f}±{v['reward_std']:.2f} | "
            f"{v['jain_mean']:.3f} | {v['lambda_margin_mean']:.4f} | "
            f"{v['lambda_near_tie_rate']:.3f} | {v['selection_entropy_mean']:.3f} |")
    lines += ["", "## 3. 结论", ""] + [f"- {c}" for c in concl] + \
             ["", "## 4. 边界", ""] + [f"- {b}" for b in results["boundaries"]]
    (ROOT / "outputs" / "td_scale_experiment_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(out / "results.json"), "runs": len(results["runs"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
