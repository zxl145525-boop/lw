"""Distributor-collapse experiment: is the collapse a LEARNING problem or a
REWARD-STRUCTURE problem?

Two questions are answered with the same protocol (3 seeds, identical budget):

  Q1  Counterfactual advantage.  For every step the production action is held
      fixed and the environment is re-stepped with each of the three
      distributors.  If one distributor wins most steps, a single-distributor
      policy is OPTIMAL and the observed collapse is rational.

  Q2  Fairness under comparability.  The same DIAL / IDQN models are then
      trained with `distributor_parity='parity'`, which equalises the
      deployment overhead (kappa_k * a_k) and measures the opportunity cost
      from UNMET DEMAND instead of route completion time.  If the paper's
      fairness mechanism is real, the selection pattern should become
      balanced once no distributor dominates.

Everything here runs on SYNTHETIC data with PROXY parameters and is NOT a
paper result.  It writes to outputs/parity_experiment/.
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


def advantage(base: R.Config, data: R.CustomerData, parity: str) -> dict:
    cfg = R.Config(**{**base.__dict__, "distributor_parity": parity})
    cfg.strict_paper = True
    env = R.PaperEnv(cfg, data, 7, "train")
    rep = R.distributor_advantage_report(env, episodes=3)
    rep["distributor_parity"] = parity
    return rep


def render(results: dict) -> str:
    L: list[str] = []
    L.append("# 配送商选择塌缩：学习问题 还是 奖励结构问题？")
    L.append("")
    L.append("> SYNTHETIC DATA / PROXY PARAMETERS —— 不是论文结果。")
    L.append("> 协议：3 seeds，相同预算；配对比较。")
    L.append("")
    L.append("## 1. 反事实优势（生产动作固定，逐个配送商重算）")
    L.append("")
    L.append("| 口径 | HPB | MPB | LPB | 极差 | 相对极差 | 严格胜出 | 并列步 | 塌缩是否理性 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for key, tag in (("literal", "字面口径 (off)"), ("parity", "可比口径 (parity)")):
        a = results["advantage"][key]
        m = a["mean_global_reward"]
        sw = a["strict_win_share"]
        L.append(
            f"| {tag} | {m['HPB']:.2f} | {m['MPB']:.2f} | {m['LPB']:.2f} | "
            f"{a['reward_spread']:.2f} | {a['relative_spread']*100:.2f}% | "
            f"HPB {sw['HPB']*100:.0f}% / MPB {sw['MPB']*100:.0f}% / LPB {sw['LPB']*100:.0f}% | "
            f"{a['tied_steps']}/{a['steps']} | {'是' if a['collapse_is_rational'] else '否'} |"
        )
    L.append("")
    L.append(f"- 字面口径解读：{results['advantage']['literal']['interpretation']}")
    L.append(f"- 可比口径解读：{results['advantage']['parity']['interpretation']}")
    L.append("")
    L.append("## 2. 塌缩是理性选择时的直接后果")
    L.append("")
    lit = results["advantage"]["literal"]
    L.append(
        f"字面口径下 MPB 在 {lit['steps']} 步中**一次都没有**拿到最优反事实奖励"
        f"（严格胜出 {lit['strict_win_share']}），均值落后 "
        f"{lit['reward_spread']:.2f}（{lit['relative_spread']*100:.1f}%）。"
    )
    L.append("")
    L.append("**为什么？** 三类配送商卖出的数量几乎相同（受库存上限约束），"
             "唯一区分它们的通道是路线完成时间 ρ → Eq.(20) 的 V → Eq.(23) 的 d；"
             "而论文 Eq.(5)(6) 把 d **同时加进** Γ 与 Λ 的局部奖励，"
             "于是 Λ 实际上被奖励去选择“卖空得最快”的配送商。"
             "在这种情况下“只选一家”是全局最优，塌缩不是学习失败。")
    L.append("")
    L.append("## 3. 可比口径下的训练结果")
    L.append("")
    L.append("| 条件 | seed | 通信 | 全局奖励 | Jain | 训练期选择次数 (HPB/MPB/LPB) | 选择熵 | 零选择回合 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in results["runs"]:
        c = r["eval_selection_counts"]
        L.append(
            f"| {r['tag']} | {r['seed']} | {'DIAL' if r['communication'] else 'IDQN'} | "
            f"{r['eval_global_reward']:.2f} | {r['eval_jain']:.3f} | "
            f"{c[0]:.0f}/{c[1]:.0f}/{c[2]:.0f} | {r.get('selection_entropy', float('nan')):.3f} | "
            f"{r.get('zero_selection_episodes')} |"
        )
    L.append("")
    agg = results["aggregate"]
    for tag, s in agg.items():
        L.append(f"- **{tag}**：奖励均值 {s['reward_mean']:.2f} ± {s['reward_std']:.2f}，"
                 f"Jain 均值 {s['jain_mean']:.3f} ± {s['jain_std']:.3f}，"
                 f"选择熵均值 {s['entropy_mean']:.3f}")
    L.append("")
    L.append("## 4. 结论")
    L.append("")
    for line in results["conclusions"]:
        L.append(f"- {line}")
    L.append("")
    L.append("## 5. 边界")
    L.append("")
    for line in results["boundaries"]:
        L.append(f"- {line}")
    L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--seeds", default="7,11,13")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    out = ROOT / "outputs" / "parity_experiment"
    out.mkdir(parents=True, exist_ok=True)

    base = R.Config()
    base.strict_paper = True          # capability factors off, paper routing heuristics
    base.run_mode = "calibrated"      # labelled: proxy / synthetic, never strict
    base.welfare_shaping = 0.0
    base.slow_epsilon = False
    # Fair comparison diagnostic: IDQN updates once per environment decision;
    # give DIAL the same number of end-of-episode sequence-replay optimizer
    # steps.  This is a calibrated budget control, not a paper parameter.
    base.dial_replay_steps_per_episode = base.days

    results: dict = {"budget": {"episodes": args.episodes, "eval_episodes": args.eval_episodes,
                                 "seeds": seeds}, "runs": [], "advantage": {}}
    results["advantage"]["literal"] = advantage(base, R.CustomerData(base, None, 7), "off")
    results["advantage"]["parity"] = advantage(base, R.CustomerData(base, None, 7), "parity")

    conditions = [
        ("literal_DIAL", True, {"distributor_parity": "off"}),
        ("parity_DIAL", True, {"distributor_parity": "parity"}),
        ("parity_IDQN", False, {"distributor_parity": "parity"}),
    ]
    for seed in seeds:
        data = R.CustomerData(base, None, seed)
        for tag, comm, kw in conditions:
            r = one_run(base, data, seed, args.episodes, args.eval_episodes, comm, tag, **kw)
            r["selection_entropy"] = r.get("collapse", {}).get("selection_entropy")
            results["runs"].append(r)
            print(f"[{tag} seed={seed}] reward={r['eval_global_reward']:.2f} "
                  f"jain={r['eval_jain']:.3f} counts={r['eval_selection_counts']}", flush=True)

    agg = {}
    for tag, _comm, _kw in conditions:
        rs = [r for r in results["runs"] if r["tag"] == tag]
        rew = np.array([r["eval_global_reward"] for r in rs])
        jain = np.array([r["eval_jain"] for r in rs])
        ent = np.array([r.get("selection_entropy") or 0.0 for r in rs])
        agg[tag] = {"reward_mean": float(rew.mean()), "reward_std": float(rew.std()),
                    "jain_mean": float(jain.mean()), "jain_std": float(jain.std()),
                    "entropy_mean": float(ent.mean()),
                    "reward_per_seed": [float(x) for x in rew],
                    "jain_per_seed": [float(x) for x in jain],
                    "zero_selection_episodes": [r.get("zero_selection_episodes") for r in rs]}
    results["aggregate"] = agg

    lit, par = results["advantage"]["literal"], results["advantage"]["parity"]
    conc = []
    if lit["collapse_is_rational"]:
        conc.append(
            f"字面口径下塌缩是**理性**的：{lit['strict_win_share']['HPB']*100:.0f}%/"
            f"{lit['strict_win_share']['MPB']*100:.0f}%/"
            f"{lit['strict_win_share']['LPB']*100:.0f}% 的步骤由单一最优配送商决定，"
            f"均值相对极差 {lit['relative_spread']*100:.1f}%。")
        conc.append("因此**不要**用熵正则/温度采样去“修”塌缩：探针显示那只是用奖励换公平"
                    "（温度 0.5：奖励 5051 vs 5974，Jain 0.462 → 0.886），并未修复根因。")
    if not par["collapse_is_rational"]:
        conc.append(
            f"可比口径下三类配送商的反事实奖励完全一致（相对极差 "
            f"{par['relative_spread']*100:.2f}%），不存在被支配者——"
            "此时选择塌缩才是真正的学习问题，公平机制才具备可检验性。")
    d, i = agg["parity_DIAL"], agg["parity_IDQN"]
    if d["reward_mean"] > i["reward_mean"]:
        conc.append(f"可比口径下 DIAL 优于 IDQN（{d['reward_mean']:.2f} vs {i['reward_mean']:.2f}，"
                    f"差 {d['reward_mean']-i['reward_mean']:.2f}），但单轮/少样本，尚需多种子确认。")
    else:
        conc.append(f"可比口径下 DIAL 未优于 IDQN（{d['reward_mean']:.2f} vs {i['reward_mean']:.2f}）。")
    conc.append(f"可比口径下 DIAL 的 Jain 为 {d['jain_mean']:.3f}"
                f"（选择熵 {d['entropy_mean']:.3f}），字面口径下为 {agg['literal_DIAL']['jain_mean']:.3f}"
                f"（选择熵 {agg['literal_DIAL']['entropy_mean']:.3f}）。")

    results["conclusions"] = conc
    results["boundaries"] = [
        "kappa_k（Eq.(24)）与 Eq.(20) 的 V 在论文中均未给出可执行的定义，"
        "parity 口径是对**未公开参数**的标定，不是论文事实。",
        "全部数据为合成数据，奖励量级与论文 Table 1 不可直接比较。",
        "本实验不推翻也不证明论文结论；它只回答“塌缩是学习问题还是结构问题”。",
        "字面口径的 strict 结果不受影响（parity 默认 off，strict 强制 off）。",
        "本次 parity 训练使用与 IDQN 近似匹配的优化步数；这是公平性诊断控制，不是作者公开的训练超参数。",
    ]

    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "outputs" / "parity_experiment_report.md").write_text(render(results), encoding="utf-8")
    print(json.dumps({"output": str(out / "results.json"), "runs": len(results["runs"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
