"""V11 reporting uses only reruns made after the batch-independence fix."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_v6 import REF

ROOT=Path("outputs/v11_verified")
SEEDS=(7,11,13)
MODELS=("dial","idqn")
MARKETS=("train","I","II")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    lines=["# V11 合成数据训练扩展","",
           "每组 3 个种子，每个种子训练 100 轮。各市场分别评估 30 个月。换商月指月内至少切换一次，覆盖月指当月三家都被选过。次数按 HPB、MPB、LPB 排列。", "",
           "|模型|种子|市场|选择次数|换商月|覆盖月|平均每月切换次数|月均 Jain|月均奖励|",
           "|---|---|---|---|---|---|---|---|---|"]
    results={}
    fig,axes=plt.subplots(len(SEEDS),len(MARKETS),figsize=(11,8),layout="constrained")
    for j,model in enumerate(MODELS):
        series=[]
        for i,seed in enumerate(SEEDS):
            path=ROOT/str(seed)/model
            result=read(path/"evaluation.json")
            assert result["seed"]==seed and result["communication"]==(model=="dial")
            log=read(path/"training.json")
            assert len(log)==100 and all(np.isfinite(x["loss"]) for x in log)
            series.append([x["reward"] for x in log])
            for market in MARKETS:
                m=result["markets"][market]
                results[model,seed,market]=m
                a=np.array(m["actions"])[:,:,1]
                assert a.shape==(30,30) and np.bincount(a.ravel(),minlength=3).tolist()==m["selection_counts"]
                assert sum(len(set(x))==3 for x in a)==m["covered"]
                assert sum(len(set(x))>1 for x in a)==m["switched"]
                assert np.count_nonzero(np.diff(a,axis=1))==m["changes"]
                assert np.isfinite(m["mean_global_reward"])
                lines.append(f'|{model}|{seed}|{market}|{list(map(int,m["selection_counts"]))}|'
                             f'{m["switched"]}/30|{m["covered"]}/30|{m["changes"]/30:.2f}|'
                             f'{m["jain_fairness_mean"]:.4f}|{m["mean_global_reward"]:.2f}|')
                if model=="dial":
                    panel=axes[i,MARKETS.index(market)]
                    panel.imshow(a,aspect="auto",interpolation="nearest",vmin=0,vmax=2,
                                 cmap=matplotlib.colors.ListedColormap(["#00796b","#e39828","#4d61b1"]))
                    panel.set(xticks=[0,9,19,29],xticklabels=[1,10,20,30],
                              yticks=[0,14,29],yticklabels=[1,15,30],title=f"Market {market}   /   seed {seed}")
                    if i==2: panel.set_xlabel("Day")
                    if market==MARKETS[0]: panel.set_ylabel("Evaluation month")
        print(model,"first and last 20",np.mean(np.array(series)[:,:20]),np.mean(np.array(series)[:,-20:]))
        for market in MARKETS:
            vals=[results[model,s,market] for s in SEEDS]
            print(model,market,sum(v["switched"] for v in vals),sum(v["covered"] for v in vals),
                  np.mean([v["mean_global_reward"] for v in vals]),np.mean([v["jain_fairness_mean"] for v in vals]))
    fig.suptitle("V11 synthetic extension   /   communication enabled")
    fig.legend([matplotlib.patches.Patch(color=c) for c in ["#00796b","#e39828","#4d61b1"]],
               ["HPB","MPB","LPB"],loc="outside lower center",ncol=3)
    fig.savefig(ROOT/"switches.png",dpi=140)
    plt.close(fig)
    summary=["本实验使用额外的模拟分支训练，详见 [V11 说明](../../V11.md)。同一市场各月共享价格背景，覆盖率不能直接推广到新市场。","",
             "|市场|DIAL 三家覆盖月|IDQN 三家覆盖月|DIAL 月均奖励|IDQN 月均奖励|相对增益|","|---|---|---|---|---|---|"]
    for market in MARKETS:
        groups=[[results[m,s,market] for s in SEEDS] for m in MODELS]
        d,i=[np.mean([v["mean_global_reward"] for v in g]) for g in groups]
        dc,ic=[sum(v["covered"] for v in g) for g in groups]
        summary.append(f"|{market}|{dc}/90|{ic}/90|{d:.2f}|{i:.2f}|{d/i-1:+.2%}|")
    lines[4:4]=summary+["","## 分种子结果",""]
    lines.extend(["","## Table 1 代理口径","",
                  "沿用逐月加权几何积、均衡工作日 10、上限 1，缺选取零。按种子平均后比较。","",
                  "|市场|场景|原文无通信|扩展无通信|原文通信|扩展通信|","|---|---|---|---|---|---|"])
    err=[]
    matches=0
    for market in ("I","II"):
        for k,(x,y) in enumerate(REF[market]):
            a,b=[np.mean([results[m,s,market]["welfare"][k] for s in SEEDS]) for m in ("idqn","dial")]
            err.extend([abs(x-a),abs(y-b)])
            matches+=int((y-x)*(b-a)>0)
            lines.append(f"|{market}|{k+1}|{x:.3f}|{a:.4f}|{y:.3f}|{b:.4f}|")
    print("Table 1",matches,np.mean(err))
    lines.extend(["",f"增益方向一致 {matches}/14，平均绝对误差 {np.mean(err):.4f}。","",
                  "## 新订单复核","",
                  "同一训练市场总量，种子加 5000，每个模型 5 个月。确定性选最大值，固定商对照中生产策略继续响应库存。库存敏感天数仅改变当前可见库存从 0.1 到 0.9，历史保持不变。","",
                  "|种子|换商月|库存敏感天数|置零改变选商天数|正常奖励|置零奖励|固定 HPB|固定 MPB|固定 LPB|",
                  "|---|---|---|---|---|---|---|---|---|"])
    for seed in SEEDS:
        d=read(ROOT/str(seed)/"dial"/"heldout.json")
        m=d["greedy"]
        lines.append(f'|{seed}|{m["switch_months"]}/5|{m["stock_flips"]}/150|{d["zero"]["changes_vs_greedy"][1]}/150|'
                     +"|".join(f'{d[k]["reward"]:.2f}' for k in ("greedy","zero","0","1","2"))+"|")
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
