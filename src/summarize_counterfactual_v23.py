"""Summarize frozen-policy multi-step action counterfactuals."""
import json
from pathlib import Path
import numpy as np


def main(paths=None):
    paths = paths or [
        'outputs/v23/refresh_seed7_counterfactual.json',
        'outputs/v23/refresh_seed13_idqn_counterfactual.json',
        'outputs/v23/refresh_seed13_counterfactual.json',
    ]
    lines = ['# V23 反事实动作价值诊断', '',
             '每个状态保留实际策略轨迹，并用相同初始状态比较三家配送商的五日折扣收益。',
             '这是冻结策略下的已实现轨迹比较，不是全局最优值。', '',
             '|检查点|实际选择|样本收益最高动作|样本差额超过阈值比例|平均样本差额|',
             '|---|---|---|---:|---:|']
    for path in paths:
        file = Path(path)
        if not file.exists():
            continue
        data = json.loads(file.read_text(encoding='utf-8'))
        rows = data['rows']
        actual = np.bincount([row['chosen'] for row in rows], minlength=3)
        best = np.bincount([row['best'] for row in rows], minlength=3)
        lines.append(f"|{file.stem}|{actual.tolist()}|{best.tolist()}|{data['material_miss_rate']:.3f}|{data['mean_sampled_advantage']:.3f}|")
    destination = Path('outputs/v23/counterfactual_summary.md')
    destination.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    main()
