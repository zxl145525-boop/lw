"""Summarise complete synthetic V5 pairs, including monthly coverage."""
import json
from pathlib import Path
from statistics import mean
from summarize_v4 import summarize


root = Path("outputs/v5")
lines = ["# V5 合成数据对照", "",
         "次数顺序为 HPB、MPB、LPB。回放数只计参与 TD 损失的配送决策。缺选月按同一市场同一月份去重。", "",
         "| 组别 | 种子 | 模型 | 月奖励 | 选择次数 | Jain | 市场 I | 缺选月 | 市场 II | 缺选月 | 训练次数 | 回放次数 | 前20轮均值 | 后20轮均值 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for path in sorted(root.glob("*/*_100_30/full_reproduction_results.json")):
    results = json.loads(path.read_text(encoding="utf-8"))
    diagnostics = json.loads((path.parent / "diagnostics.json").read_text(encoding="utf-8"))
    for line, key in zip(summarize(path), ("communication_enabled", "communication_disabled")):
        d = diagnostics[key]
        assert sum(d["training_counts"]) == 3000
        if key == "communication_enabled":
            assert sum(d["replay_counts"]) == 12000
        log = [x["reward"] for x in results[key]["training_log"]]
        lines.append(f'{line} {d["training_counts"]} | {d["replay_counts"]} | '
                     f'{mean(log[:20]):.2f} | {mean(log[-20:]):.2f} |')
print("\n".join(lines[6:]))
(root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
