# 生产与分销的双向通信实验

此目录是独立可复跑的第二版。第一版和数据在[上级目录](../REPORT.md)。请从本目录执行命令。环境仅需 Python 3.10+、NumPy、PyTorch、Matplotlib，使用 CPU。
 
- [实验设计与判据](DESIGN.md)列出了论文公式、设定和补充实验的动机。
- [实验报告](REPORT.md)和[结果图](results_comparison.png)同时展示原方案及月度补充实验。
- 运行脚本后得到的初始结果在 [results](results/)，按月继续训练的结果在 [results/monthly](results/monthly/)。同名实验将覆盖本目录对应文件。

## 使用已有权重核验

```powershell
python check_env.py
python check_grad.py
python check_train.py
python check_train.py --monthly
python probe.py
python probe.py --monthly
python compare.py
python compare.py --monthly
python plot.py
```

已有逐月评估和消息干预记录时，只需最后三行即可重建统计结果与图。中文图推荐使用微软雅黑或思源黑体。

## 重新训练

在前两项检查通过后，按顺序执行以下两条命令，再从上面的 `check_train.py` 开始复核。每条命令默认串行，分别训练 44 个模型。可用 `--scene Fluctuating --seeds 42 43` 分批运行，各批次的种子和场景组合应互不重叠。

```powershell
python train.py
python train.py --monthly
```

第一阶段为 10 天回合。第二阶段载入第一阶段的最终权重，按 30 天回合再训练。两阶段的模型分别在未用于训练的新市场月份上测试。`--monthly` 固定从本目录的 `results` 载入原模型。快速试跑可以单独运行 `python train.py --scene Fluctuating --seeds 42 --root scratch`，不改正式输出。

## 文件与指标

- `none` 关闭消息，`p2d` 仅生产发给分销，`d2p` 仅分销发给生产，`both` 双向。两种单向网络从第一步起按各自掩码训练。
- 每个模型保存训练日志 CSV、最终权重 PT 和训练及评估数组 NPZ。动作数组按日期、测试月、角色排列，分销商内部索引从 0 开始。
- `ledger.csv` 是独立重算的收支表，`decisions.csv` 是各对照相对双向模型的动作变化次数。`*_windows.csv` 同时列出独立 10 天测试和连续月内三个时段的收益。
- `comparison.csv` 汇总均值与样本标准差，`paired.csv` 给出双向减各对照的配对差和精确双侧 p 值。另列探索性的 `net_interaction`，即双向 − 两个单向之和 + 无通信。`*_by_seed.csv` 保留逐种子指标，`large_high` 和 `large_low` 表示波动场景中从第 2 天起，高、低需求日分别派出大运力分销商的比例。
- `*_probes.csv` 是每次打乱消息的记录，`*_interventions.csv` 为种子内平均。`all` 覆盖第 2–30 天，`sender_informed` 仅在发送端上一日获得新报价的样本内打乱。`changed` 衡量固定历史后接收端的即时动作变化率，`drop` 是无干预减全程干预的月净收益。
- 只做部分模型的审计会重新写入对应阶段的 `ledger.csv` 和 `decisions.csv`，再次无筛选执行审计可恢复完整汇总。
