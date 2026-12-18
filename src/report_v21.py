"""Seed-level inference, with explicit paired muted and two-step controls."""
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_v19 import verify,read,paired,MODELS,TARGET,welfare,measure
from run_v21 import ROOT,WINDOWS,SEEDS,DATA_SEED


def summarize(window,*,daily=False):
    folder=ROOT.parent/"v20" if window==0 else ROOT/str(window)
    if daily and window:
        folder=ROOT.parent/"v22"/str(window)
    groups={}
    seeds=[]
    training={}
    values=np.empty((2,2,len(SEEDS),30,7))
    coverage=[]
    for model in MODELS:
        logs=[]
        for seed in SEEDS:
            p=folder/str(seed)/model
            log=read(p/"training.json")
            assert len(log)==100 and all(np.isfinite(x["loss"]) and sum(x["counts"])==30 for x in log)
            assert (max(x["message_grad"] for x in log)>0)==(model=="dial")
            logs.append([x["reward"] for x in log])
            d=read(p/"evaluation.json")
            assert d["epoch"]==100 and d["seed"]==seed and d["data_seed"]==DATA_SEED
            assert d["communication"]==(model=="dial")
            if window:
                assert d["window"]==window
                assert d["config"]==read(ROOT.parent/"v20"/str(seed)/model/"evaluation.json")["config"]
                if daily:
                    assert d["updates"]==3000
                else:
                    assert log[0]["reward"]==read(ROOT/"2"/str(seed)/model/"training.json")[0]["reward"]
            groups[model,seed]=d["markets"]
            if model=="dial":
                groups["zero",seed]=read(p/"muted.json")
        training[model]=logs
    markets={}
    for i,k in enumerate(("I","II")):
        row={}
        for j,m in enumerate((*MODELS,"zero")):
            xs=[groups[m,s][k] for s in SEEDS]
            for n,(seed,x) in enumerate(zip(SEEDS,xs)):
                verify(x)
                a=np.asarray(x["actions"])
                if j<2:
                    values[i,j,n]=welfare(np.array([np.bincount(month[:,1],minlength=3) for month in a]))
                seeds.append([window or "V20",seed,k,m,x["mean_global_reward"],x["jain_fairness_mean"],
                              *map(int,x["selection_counts"]),x["switched"],x["covered"]])
            row[m]=dict(reward=[x["mean_global_reward"] for x in xs],
                        covered=sum(x["covered"] for x in xs),switched=sum(x["switched"] for x in xs),
                        jain=float(np.mean([x["jain_fairness_mean"] for x in xs])))
            if j<2:
                coverage.append(row[m]["covered"])
        for m in ("idqn","zero"):
            row["vs_"+m]=paired(np.subtract(row["dial"]["reward"],row[m]["reward"]))
        markets[k]=row
    result=dict(markets=markets,training=training)
    for name,x in (("raw",values),("legacy",values.clip(max=1))):
        p=x.mean((2,3)).transpose(0,2,1).reshape(14,2)
        result[name]=measure(p,coverage)
        result[name]["checks"][1]=min(coverage)>=285
        result[name]["passed"]=all(result[name]["checks"])
    return result,seeds


def figure(data):
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True,layout="constrained")
    for ax,w in zip(axes,WINDOWS):
        for model,color in zip(MODELS,("#be5a20","#076679")):
            a=np.asarray(data[w]["training"][model])
            mu,sd=a.mean(0),a.std(0,ddof=1)
            ax.plot(range(1,101),mu,color=color,label=model.upper())
            ax.fill_between(range(1,101),mu-sd,mu+sd,color=color,alpha=.13)
        ax.set(title=f"{w}-day gradient segments",xlabel="Episode",xlim=(1,100))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Monthly global reward")
    axes[0].legend(frameon=False)
    fig.suptitle("V21 synthetic data   /   10 seeds, mean and one SD   /   one update per episode")
    fig.savefig(ROOT/"curves.png",dpi=150)
    plt.close(fig)


def main():
    data={}
    details=[]
    for w in (0,*WINDOWS):
        data[w],rows=summarize(w)
        details.extend(rows)
    figure(data)
    lines=["# V21 时序回传对照","",
           "V21 每月一次更新。窗口长度包括当前决策，前向状态整月保留，仅在固定边界截断梯度。V20 为每日更新的独立历史参考。所有模型用相同的 10 个种子，从头训练 100 轮，末轮每市场评估 30 个月。","",
           "![训练曲线](curves.png)","","## 主要结果","","差值为正常 DIAL 减对照。闭区间为跨种子配对 t 检验的 95% 置信区间。每个种子先汇总 30 个月。置零使用相同权重和订单流，包含后续轨迹改变。","",
           "|版本|市场|DIAL 奖励|减消息置零 [95% 区间]|正常胜 / 负|减 IDQN [95% 区间]|","|---|---|---|---|---|---|"]
    cov=["","## 月内切换和公平性","","换商月指选过至少两家，覆盖月指三家都选过，每组共 300 个月。","",
         "|版本|市场|模型|换商月|覆盖月|Jain|","|---|---|---|---|---|---|"]
    table=["","## Table 1 误差","","均衡天数取 10，按月计算，主口径上限 1。另列不截断的整体 MAE。","",
           "|版本|MAE|不截断 MAE|DIAL MAE|方向一致|II 场景 4|II 场景 7|","|---|---|---|---|---|---|---|"]
    diffs=["","## 相对两步组的配对变化","","每项为对应窗口减两步。通信贡献指正常 DIAL 相对消息置零的月均奖励差。双侧符号翻转检验假定零假设下差值对称，未校正多重比较，仅作探索。","",
           "|窗口|市场|DIAL 奖励差 [95% 区间]|通信贡献变化 [95% 区间]|通信变化 p|","|---|---|---|---|---|"]
    def fmt(x):
        return f'{x["delta"]:+.2f} [{x["ci"][0]:.2f}, {x["ci"][1]:.2f}]'
    for w,d in data.items():
        name=f"{w} 步" if w else "V20"
        for k,m in d["markets"].items():
            z=m["vs_zero"]
            lines.append(f'|{name}|{k}|{np.mean(m["dial"]["reward"]):.2f}|{fmt(z)}|{z["wins"]} / {z["losses"]}|{fmt(m["vs_idqn"])}|')
            for key in MODELS:
                x=m[key]
                cov.append(f'|{name}|{k}|{key}|{x["switched"]}|{x["covered"]}|{x["jain"]:.4f}|')
            if w in (7,30):
                base=data[2]["markets"][k]
                a=paired(np.subtract(m["dial"]["reward"],base["dial"]["reward"]))
                b=paired(np.subtract(z["seed_differences"],base["vs_zero"]["seed_differences"]))
                m["vs_two"]=dict(reward=a,communication=b)
                diffs.append(f'|{name}|{k}|{fmt(a)}|{fmt(b)}|{b["p"]:.4f}|')
        x=d["legacy"]
        table.append(f'|{name}|{x["mae"]:.4f}|{d["raw"]["mae"]:.4f}|{x["dial"]:.4f}|{x["matches"]}/14|{x["s4"]:+.4f}|{x["s7"]:+.4f}|')
    table+=["","各格按 IDQN / DIAL 排列。","","|市场|场景|论文|2 步|7 步|30 步|","|---|---|---|---|---|---|"]
    for i,t in enumerate(TARGET):
        pairs=[t]+[data[w]["legacy"]["predictions"][i] for w in WINDOWS]
        table.append(f'|{"I" if i<7 else "II"}|{i%7+1}|'+''.join(f"{a:.4f} / {b:.4f}|" for a,b in pairs))
    (ROOT/"report.md").write_text("\n".join(lines+diffs+cov+table)+"\n",encoding="utf-8")
    (ROOT/"metrics.json").write_text(json.dumps(data,allow_nan=False))
    with (ROOT/"seeds.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(["window","seed","market","model","reward","Jain","HPB","MPB","LPB","switched","covered"])
        writer.writerows(details)


if __name__=="__main__":
    main()
