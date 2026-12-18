"""Validate paired welfare trajectories and report collapse separately by market."""
import json
import math
from pathlib import Path


def summarize(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    n = result["eval_episodes"]
    days = result["config"]["days"]
    for name, key in (("DIAL", "communication_enabled"), ("IDQN", "communication_disabled")):
        metrics = result[key]
        assert len(metrics["training_log"]) == result["episodes"]
        assert sum(metrics["selection_counts"]) == n * days
        assert math.isfinite(metrics["mean_global_reward"])
        counts = [int(x) for x in metrics["selection_counts"]]
        fields = [path.parents[1].name, str(result["seed"]), name,
                  f'{metrics["mean_global_reward"]:.2f}', str(counts),
                  f'{metrics["jain_fairness_aggregate"]:.4f}']
        for market in ("I", "II"):
            rows = [x for x in metrics["welfare_scenarios"] if x["market"] == market]
            assert len(rows) == 7
            months = rows[0]["monthly_selection_counts"]
            assert len(months) == n and all(sum(m) == days for m in months)
            assert all(row["monthly_selection_counts"] == months for row in rows)
            fields.extend([str([int(x) for x in rows[0]["selection_counts"]]),
                           f'{sum(min(m) == 0 for m in months)}/{n}'])
        yield "| " + " | ".join(fields) + " |"


if __name__ == "__main__":
    root = Path("outputs/v4")
    lines = ["# V4 合成数据实验", "",
             "选择次数按 HPB、MPB、LPB 排列。缺选月指至少一家配送商当月从未被选中。奖励和 Jain 来自训练市场的独立评估。", "",
             "| 组别 | 种子 | 模型 | 月奖励 | 选择次数 | Jain | 市场 I | 缺选月 | 市场 II | 缺选月 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for path in sorted(root.glob("*/*_100_30/full_reproduction_results.json")):
        lines.extend(summarize(path))
    print("\n".join(lines[6:]))
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
