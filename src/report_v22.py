"""Matched daily replay, with the V20 two-step results as a locked reference."""
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_v21 import summarize,read,ROOT as PRIOR,SEEDS,MODELS,TARGET,paired

ROOT=PRIOR.parent/"v22"
BASE=PRIOR.parent/"v20"


def check_reference():
    # Recheck both policies for one seed, not a second independent trial.
    for model in MODELS:
        folder=ROOT/"2"/"7"/model
        old=BASE/"7"/model
        rerun=read(folder/"evaluation.json")
        assert rerun["updates"]==3000 and rerun["window"]==2
        assert read(folder/"training.json")==read(old/"training.json")
        assert rerun["markets"]==read(old/"evaluation.json")["markets"]
        if model=="dial":
            assert read(folder/"muted.json")==read(old/"muted.json")


def chart(data):
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),sharey=True,layout="constrained")
    for ax,(w,d) in zip(axes,data.items()):
        for model,color in zip(MODELS,("#b45620","#106382")):
            vals=np.asarray(d["training"][model])
            y,sd=vals.mean(0),vals.std(0,ddof=1)
            ax.plot(np.arange(1,101),y,color=color,label=model.upper(),lw=1.5)
            ax.fill_between(np.arange(1,101),y-sd,y+sd,alpha=.15,color=color)
        ax.set(title=f"{w}-day sliding window",xlabel="Episode",xlim=(1,100))
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Monthly reward")
    axes[0].legend(frameon=False)
    fig.suptitle("Daily updates   /   10 paired seeds   /   mean and one SD   /   synthetic")
    fig.savefig(ROOT/"learning.png",dpi=155)
    plt.close(fig)


def ci(x):
    return f'{x["delta"]:+.2f} [{x["ci"][0]:.2f}, {x["ci"][1]:.2f}]'


def main():
    check_reference()
    data,details={},[]
    for w in (2,7):
        d,rows=summarize(0 if w==2 else 7,daily=True)
        data[w]=d
        details.extend([[w]+row[1:] for row in rows])
    chart(data)
    lines=["# V22 每日更新的滑动回放对照","",
        "两步组为 V20 原始记录，另从头复跑种子 7，核对训练日志、逐日评估和置零结果。七步组从头训练。每组 10 个种子、每个模型 100 轮、3000 次优化。每市场每种子评估 30 个月。","",
        "![奖励曲线](learning.png)","","## 冻结网络的通信收益","",
        "正常 DIAL 减相同权重下双向消息置零的奖励。每种子先求月均值，区间为 10 个种子的配对 t 区间（95%）。胜负不含平局。","",
        "|窗口|市场|DIAL 月均奖励|正常减置零 [区间]|胜 / 负|DIAL 减 IDQN [区间]|","|---|---|---|---|---|---|"]
    cov=["","## 选商与公平性","","换商月为至少选过两家，覆盖月为三家均有选择。每行 300 个月。","",
         "|窗口|市场|模型|奖励|月均 Jain|换商月|覆盖月|","|---|---|---|---|---|---|---|"]
    table=["","## Table 1 对照","","月均衡天数 10，缺选计零。主口径逐月上限 1，另列不截断的误差。","",
        "|窗口|全表 MAE|不截断 MAE|IDQN MAE|DIAL MAE|增益方向一致|市场 II 场景 4 / 7 差值|通过项|","|---|---|---|---|---|---|---|---|"]
    for w,d in data.items():
        for k,m in d["markets"].items():
            z=m["vs_zero"]
            lines.append(f'|{w}|{k}|{np.mean(m["dial"]["reward"]):.2f}|{ci(z)}|{z["wins"]} / {z["losses"]}|{ci(m["vs_idqn"])}|')
            for model in MODELS:
                x=m[model]
                cov.append(f'|{w}|{k}|{model}|{np.mean(x["reward"]):.2f}|{x["jain"]:.4f}|{x["switched"]}|{x["covered"]}|')
        a=d["legacy"]
        table.append(f'|{w}|{a["mae"]:.4f}|{d["raw"]["mae"]:.4f}|{a["idqn"]:.4f}|{a["dial"]:.4f}|{a["matches"]}/14|{a["s4"]:+.4f} / {a["s7"]:+.4f}|{sum(a["checks"])}/4|')
    lines+=["","## 七步减两步","","通信收益变化以同一训练种子配对。双侧符号翻转检验假定零假设下差值对称，未校正多重比较。","",
        "|市场|DIAL 奖励变化 [区间]|通信收益变化 [区间]|通信变化 p|","|---|---|---|---|"]
    for k,m in data[7]["markets"].items():
        b=data[2]["markets"][k]
        reward=paired(np.subtract(m["dial"]["reward"],b["dial"]["reward"]))
        signal=paired(np.subtract(m["vs_zero"]["seed_differences"],b["vs_zero"]["seed_differences"]))
        m["vs_two"]=dict(reward=reward,signal=signal)
        lines.append(f'|{k}|{ci(reward)}|{ci(signal)}|{signal["p"]:.4f}|')
    table+=["","每格为 IDQN / DIAL。","","|市场|场景|论文|两步|七步|","|---|---|---|---|---|"]
    for i,t in enumerate(TARGET):
        vals=[t]+[data[w]["legacy"]["predictions"][i] for w in (2,7)]
        table.append(f'|{"I" if i<7 else "II"}|{i%7+1}|'+''.join(f"{a:.4f} / {b:.4f}|" for a,b in vals))
    (ROOT/"report.md").write_text("\n".join(lines+cov+table)+"\n",encoding="utf-8")
    (ROOT/"metrics.json").write_text(json.dumps(data,allow_nan=False))
    with (ROOT/"seeds.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(["window","seed","market","model","reward","jain","HPB","MPB","LPB","switched","covered"])
        writer.writerows(details)


if __name__=="__main__":
    main()
