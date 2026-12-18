"""Paper Table 1 is read only at report time, never for training or selection."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev

REF = {
    "I": [(.419,.562),(.424,.616),(.396,.533),(.467,.475),(.444,.533),(.450,.616),(.444,.475)],
    "II": [(.548,.714),(.418,.775),(.580,.676),(.754,.692),(.545,.755),(.407,.819),(.791,.655)]
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matched", action="store_true")
    ap.add_argument("--v7", action="store_true")
    ap.add_argument("--v8", action="store_true")
    ap.add_argument("--v9", choices=["history","smooth"])
    ap.add_argument("--v10",choices=["warm","zero"])
    ap.add_argument("--single-kappa",action="store_true")
    args = ap.parse_args()
    if args.single_kappa and not args.v8:
        ap.error("--single-kappa requires --v8")
    root = Path("outputs/v7" if args.v7 else "outputs/v6_matched" if args.matched else "outputs/v6")
    if args.v8:
        root = Path("outputs/v8_single" if args.single_kappa else "outputs/v8")
    if args.v9:
        root = Path("outputs/v9" if args.v9=="history" else "outputs/v9_smooth")
    if args.v10:
        root = Path("outputs/v10" if args.v10=="warm" else "outputs/v10_zero")
    lines = ["# V6 合成数据复现实验", "",
             "每个种子从头训练 100 轮，每个市场评估 30 个月。选择顺序为 HPB、MPB、LPB。覆盖月要求当月三家均被选过。", "",
             "|种子|模型|前20轮|后20轮|评估月奖励|选择次数|Jain|市场 I 覆盖月|市场 II 覆盖月|",
             "|---|---|---|---|---|---|---|---|---|"]
    models = ("communication_disabled", "communication_enabled")
    scores = {(m,i,k): [] for m in REF for i in range(7) for k in models}
    rewards = {k: [] for k in models}
    for seed in (7,11,13):
        path = root / f"{seed}_100_30"
        results = json.loads((path / "full_reproduction_results.json").read_text())
        diag = json.loads((path / "diagnostics.json").read_text())
        assert results["seed"] == seed and results["config"]["independent_idqn"]
        for key, name in zip(models, ("IDQN", "DIAL")):
            x = results[key]
            assert sum(diag[key]["training_counts"]) == 3000
            log = [t["reward"] for t in x["training_log"]]
            assert len(log) == 100 and all(map(math.isfinite, log))
            rewards[key].append(x["mean_global_reward"])
            counts = list(map(int, x["selection_counts"]))
            assert sum(counts) == 900
            coverage = []
            for market in REF:
                rows = [row for row in x["welfare_scenarios"] if row["market"] == market]
                months = rows[0]["monthly_selection_counts"]
                assert len(months) == 30 and all(sum(c) == 30 for c in months)
                coverage.append(sum(min(c) > 0 for c in months))
                assert [row["scenario"] for row in rows] == list(range(1,8))
                for i, row in enumerate(rows):
                    assert row["monthly_selection_counts"] == months
                    scores[market,i,key].append(row["monthly_welfare_mean"])
            lines.append(f'|{seed}|{name}|{mean(log[:20]):.2f}|{mean(log[-20:]):.2f}|'
                         f'{x["mean_global_reward"]:.2f}|{counts}|{x["jain_fairness_aggregate"]:.4f}|'
                         f'{coverage[0]}/30|{coverage[1]}/30|')
    for key, name in zip(models, ("IDQN", "DIAL")):
        a = rewards[key]
        lines.extend(["", f"{name} 三种子平均月奖励 {mean(a):.2f}，种子间总体标准差 {pstdev(a):.2f}。"])
    lines.extend(["", "## Table 1 逐月福利比对照", "",
                  "每月按 30/3 为均衡工作日数，正权重零选择取零，保留旧版上限 1。先按月平均，再按种子平均。作者归一化细节仍有不确定性。", "",
                  "|市场|场景|原文无通信|V6 无通信|原文通信|V6 通信|方向一致|",
                  "|---|---|---|---|---|---|---|"])
    errors, matches = [], 0
    for m in REF:
        for i, (a,b) in enumerate(REF[m]):
            x, y = [mean(scores[m,i,k]) for k in models]
            ok = (b-a)*(y-x) > 0
            matches += ok
            errors.extend([abs(a-x),abs(b-y)])
            lines.append(f'|{m}|{i+1}|{a:.3f}|{x:.4f}|{b:.3f}|{y:.4f}|{"是" if ok else "否"}|')
    lines.extend(["", f"方向一致 {matches}/14。代理口径 28 个值的平均绝对误差 {mean(errors):.4f}。"])
    if args.v7 or args.v8 or args.v9 or args.v10:
        version = "V10" if args.v10 else "V9" if args.v9 else "V8" if args.v8 else "V7"
        lines = [line.replace("V6",version) for line in lines]
    if args.v8 or args.v9 or args.v10:
        if args.v10:
            lines[0] += "（延迟回放）" if args.v10=="warm" else "（延迟回放及零初始化）"
        elif args.v9:
            lines[0] += "（目标网络保留历史）" if args.v9=="history" else "（目标网络保留历史及需求平滑归一化）"
        else:
            lines[0] += "（统一系数成本对照）" if args.single_kappa else "（保留 V7 成本）"
        lines.extend(["", "## 冻结 DIAL 后干预通信", "",
                      "每个种子各模式共用 30 个评估月，重置环境和动作随机流。打乱指每步随机置换消息的维度。动作差异按 900 个决策日计，包括早期动作改变引起的后续轨迹差异。", "",
                      "|种子|干预|月奖励|生产动作变化天数|选商变化天数|",
                      "|---|---|---|---|---|"])
        for seed in (7,11,13):
            path = root / f"{seed}_100_30"
            channel = json.loads((path/"channel.json").read_text())
            expected = json.loads((path/"full_reproduction_results.json").read_text())[models[1]]
            assert math.isclose(channel["none"]["reward"],expected["mean_global_reward"])
            assert channel["none"]["counts"] == expected["selection_counts"]
            for key, label in (("none","正常"),("zero","置零"),("shuffle","打乱")):
                item = channel[key]
                g,l = item["changes"]
                lines.append(f'|{seed}|{label}|{item["reward"]:.2f}|{g}|{l}|')
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[6:16] + lines[-1:]))


if __name__ == "__main__":
    main()
