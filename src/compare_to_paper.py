"""Compare local full-run results with the paper's reported Table 1 values.

Reads outputs/full_reproduction_results.json (produced by --mode full) and
emits outputs/paper_comparison.md. No training is performed here.

The paper's Table 1 welfare ratios are transcribed from work/pdf_extract/
paper.txt lines 799-810. They are the AUTHORS' reported values, not targets.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "outputs" / "full_reproduction_results.json"
OUT = ROOT / "outputs" / "paper_comparison.md"

# (market, scenario): (weights, disabled, enabled, paper_delta_string)
PAPER = {
    ("I", 1): ((1/3, 1/3, 1/3), 0.419, 0.562, "+27.17%"),
    ("I", 2): ((1/6, 1/3, 1/2), 0.424, 0.616, "+45.50%"),
    ("I", 3): ((1/6, 1/2, 1/3), 0.396, 0.533, "+34.52%"),
    ("I", 4): ((1/2, 1/3, 1/6), 0.467, 0.475, "+1.65%"),
    ("I", 5): ((1/2, 1/6, 1/3), 0.444, 0.533, "+20.21%"),
    ("I", 6): ((1/3, 1/6, 1/2), 0.450, 0.616, "+30.07%"),
    ("I", 7): ((1/3, 1/2, 1/6), 0.444, 0.475, "+7.20%"),
    ("II", 1): ((1/3, 1/3, 1/3), 0.548, 0.714, "+27.04%"),
    ("II", 2): ((1/6, 1/3, 1/2), 0.418, 0.775, "+85.18%"),
    ("II", 3): ((1/6, 1/2, 1/3), 0.580, 0.676, "+16.41%"),
    ("II", 4): ((1/2, 1/3, 1/6), 0.754, 0.692, "-9.34%"),
    ("II", 5): ((1/2, 1/6, 1/3), 0.545, 0.755, "+38.34%"),
    ("II", 6): ((1/3, 1/6, 1/2), 0.407, 0.819, "+100.91%"),
    ("II", 7): ((1/3, 1/2, 1/6), 0.791, 0.655, "-17.20%"),
}


def collapse_tag(row):
    """Flag a selection-collapse case: any distributor chosen zero times."""
    if row.get("selection_collapse", row.get("zero_selection")):
        return " [塌缩]"
    c = row.get("selection_counts") or [0, 0, 0]
    return " [塌缩]" if min(c) == 0 else ""


def main():
    if not RES.exists():
        raise SystemExit(f"missing {RES}; run --mode full first")
    d = json.loads(RES.read_text(encoding="utf-8"))
    en = d.get("communication_enabled", {})
    dis = d.get("communication_disabled", {})
    welfare = {}
    for group in (en, dis):
        for r in group.get("welfare_scenarios", []):
            welfare[(r["market"], r["scenario"], "comm" if group is en else "nocomm")] = r

    lines = [
        "# 复现结果与论文原文对照",
        "",
        f"- 数据来源：`outputs/full_reproduction_results.json`（seed={d.get('seed')}, episodes={d.get('episodes')}, eval={d.get('eval_episodes')}）",
        "- 论文数值：Deng et al. (2025) Table 1，作者报告值，转录自 `work/pdf_extract/paper.txt` 799–810 行。",
        "- 说明：本脚本只做数值对照，不修改任何结果。福利比口径为代码 `weighted_welfare_ratio`（ρ̂=total/3，加权几何积，裁剪到 [0,1]）；论文未公开 ρ̂ 构造，口径未必相同。",
        "",
        "## 1. 总体奖励与公平性",
        "",
        "| 指标 | 无通信 | 通信 | 差值 |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (
        ("mean_global_reward", "平均全局奖励"),
        ("jain_fairness_aggregate", "Jain 公平（聚合）"),
        ("jain_fairness_mean", "Jain 公平（均值）"),
        ("mean_production", "平均产量"),
        ("mean_sales", "平均销量"),
        ("mean_inventory", "平均库存"),
        ("mean_opportunity_cost", "平均机会成本"),
    ):
        a, b = dis.get(key), en.get(key)
        if a is None or b is None:
            continue
        try:
            diff = f"{b-a:+.4f}"
        except TypeError:
            diff = "n/a"
        lines.append(f"| {label} | {a:.4f} | {b:.4f} | {diff} |")

    lines += [
        "",
        "## 2. Table 1：七场景福利比（市场 I / II × 通信开 / 关）",
        "",
        "| 市场 | 场景 | 权重 (u,v,w) | 论文无通信 | 本文无通信 | 论文通信 | 本文通信 | 作者报告增益 |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for market in ("I", "II"):
        for s in range(1, 8):
            weights, p_dis, p_en, delta = PAPER[(market, s)]
            r_dis = welfare.get((market, s, "nocomm"), {})
            r_en = welfare.get((market, s, "comm"), {})
            v_dis = r_dis.get("welfare_ratio")
            v_en = r_en.get("welfare_ratio")
            sd = f"{v_dis:.4f}" if v_dis is not None else "n/a"
            se = f"{v_en:.4f}" if v_en is not None else "n/a"
            sd += collapse_tag(r_dis)
            se += collapse_tag(r_en)
            wtxt = "/".join(f"{x:.2f}" for x in weights)
            lines.append(f"| {market} | {s} | {wtxt} | {p_dis:.3f} | {sd} | {p_en:.3f} | {se} | {delta} |")

    lines += [
        "",
        "## 3. 福利统计审计（原始字段，未在论文 Table 1 中公开）",
        "",
        "| 市场 | 场景 | 模型 | 选择次数 | rho_hat | raw Ψ | normalized Ψ | zero_selection |",
        "|---|---:|---|---|---:|---:|---:|---|",
    ]
    for market in ("I", "II"):
        for s in range(1, 8):
            for grp, tag in (("nocomm", "无通信"), ("comm", "通信")):
                r = welfare.get((market, s, grp), {})
                if not r:
                    continue
                c = r.get("selection_counts", [])
                lines.append(
                    f"| {market} | {s} | {tag} | {c} | {r.get('rho_hat', 0):.2f} | "
                    f"{r.get('raw_welfare_ratio', 0):.6f} | {r.get('normalized_welfare_ratio', 0):.6f} | "
                    f"{r.get('zero_selection', r.get('selection_collapse', False))} |"
                )

    lines += [
        "",
        "## 4. 解读规则",
        "",
        "- `[塌缩]` 表示该场景至少一个配送商选择次数为 0，加权几何积因 `log(1e-12)` 被压到接近 0；这类数值不能解释为“福利低”，而是选择塌缩的数学后果。",
        "- 本文与论文福利比口径未必相同（ρ̂ 构造未公开），绝对数值不在同一标尺上；可比的是**趋势**：通信是否带来增益、哪些场景增益最大。",
        "- 论文作者报告：市场 I 七场景通信均不低于无通信；市场 II 场景 4/7 通信反而下降。请对照上表判断本文是否复现了这一模式。",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "welfare_rows": len(welfare)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
