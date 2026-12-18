"""Seed-level inference. Reads the reference table only after training."""
import itertools
import json
import numpy as np
from scipy.stats import t as student
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_v19 import ROOT,SEEDS,DATA_SEED,settings,r
from report_v12 import verify,read,MODELS
from report_v16 import welfare,measure,TARGET


def paired(d):
    x=np.asarray(d,dtype=float)
    n=len(x)
    half=float(student.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n))
    signs=np.array(list(itertools.product((-1,1),repeat=n)))
    p=float(np.mean(np.abs(signs@x)>=abs(x.sum())-1e-10))
    return dict(delta=float(x.mean()),ci=[float(x.mean()-half),float(x.mean()+half)],
                wins=int((x>0).sum()),losses=int((x<0).sum()),p=p,seed_differences=x.tolist())


def plots(logs,jains,root,scaled):
    fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout="constrained",width_ratios=[1.65,1])
    colors=["#bb501c","#126683"]
    for j,m in enumerate(MODELS):
        x=np.arange(1,101)
        y=logs[j]
        avg=y.mean(0)
        std=y.std(axis=0,ddof=1)
        ax[0].plot(x,avg,color=colors[j],label=m.upper(),lw=1.5)
        ax[0].fill_between(x,avg-std,avg+std,color=colors[j],alpha=.13)
    ax[0].legend(frameon=False,ncol=2)
    ax[0].set(title="Training reward | mean and one SD",xlabel="Episode",ylabel="Global reward",xlim=(1,100))
    for j,(label,values) in enumerate(jains.items()):
        ax[1].scatter(j+np.linspace(-.13,.13,len(values)),values,s=23,color=["#707780","#9277a6",*colors][j])
        ax[1].hlines(np.mean(values),j-.25,j+.25,color="#172635",lw=2)
    ax[1].set(xticks=range(4),xticklabels=list(jains),ylim=(.28,1.04),
              title="Training market | 30 evaluation months",ylabel="Mean monthly Jain index")
    for a in ax:
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",alpha=.18)
    label="V20 smooth demand" if root.name=="v20" else ("V19 training reward x 0.001" if scaled else "V19")
    fig.suptitle(label+"   /   synthetic inputs   /   10 paired training seeds",fontsize=14)
    fig.savefig(root/"learning.png",dpi=160)
    plt.close(fig)


def main(scaled=False,smooth=False):
    if smooth:
        scaled=True
    root=ROOT.parent/"v19_scaled" if scaled else ROOT
    cfg=settings()
    if smooth:
        root=ROOT.parent/"v20"
        cfg.smooth_demand_input=True
    if scaled:
        cfg.reward_scale=.001
        cfg.scale_reward_only=True
    n=len(SEEDS)
    logs=np.empty((2,n,100))
    data={}
    for j,m in enumerate(MODELS):
        for i,s in enumerate(SEEDS):
            folder=root/str(s)/m
            d=read(folder/"evaluation.json")
            assert d["seed"]==s and d["data_seed"]==DATA_SEED and d["communication"]==(m=="dial")
            assert d["config"]==json.loads(json.dumps(vars(cfg)))
            log=read(folder/"training.json")
            assert len(log)==100 and all(np.isfinite(row["loss"]) and sum(row["counts"])==30 for row in log)
            assert (max(z["message_grad"] for z in log)>0)==(m=="dial")
            logs[j,i]=[z["reward"] for z in log]
            for market,metrics in d["markets"].items():
                verify(metrics)
                assert np.isfinite(metrics["mean_global_reward"])
                data[m,s,market]=metrics
    jains={"Static":[1/3]*n,"Random":[]}
    for s in SEEDS:
        counts=np.random.default_rng(9000+s).multinomial(30,[1/3]*3,size=30)
        jains["Random"].append(float(np.mean([r.fairness(c) for c in counts])))
    for m in MODELS:
        jains[m.upper()]=[data[m,s,"train"]["jain_fairness_mean"] for s in SEEDS]
    plots(logs,jains,root,scaled)
    out=dict(seeds=SEEDS,jain=jains,markets={},training={},training_scale=cfg.reward_scale)
    lines=["# V19 公开训练设置下的合成数据对照","",
           "每个模型从头训练 10 个种子，每次 100 轮，每轮 30 天。末轮权重在三个市场各评估 30 个月。未用覆盖率选模，未加公平性奖励。","",
           "![训练奖励与公平性](learning.png)","","## 训练过程","",
           "|模型|前 20 轮平均|后 20 轮平均|变化|后段更高的种子|","|---|---|---|---|---|"]
    for m,y in zip(MODELS,logs):
        a,b=y[:,:20].mean(1),y[:,-20:].mean(1)
        out["training"][m]=paired(b-a)
        lines.append(f"|{m}|{a.mean():.2f}|{b.mean():.2f}|{(b-a).mean():+.2f}|{sum(b>a)}/{n}|")
    lines+=["","## 末轮评估","","每个市场的 300 个月来自 10 次独立训练，按种子先求均值。换商月指选过至少两家，覆盖月指三家均选过。","",
            "|市场|模型|奖励均值 ± 种子标准差|Jain 月均|换商月|覆盖月|","|---|---|---|---|---|---|"]
    comparisons=["","## 配对差值","","DIAL 减 IDQN。按种子计算配对 t 区间，p 来自全部 1024 个符号翻转的双侧检验，依赖零假设下的对称性。多项比较未校正，作探索性分析。","",
                 "|市场|指标|均值差|95% 区间|胜 / 负|p|","|---|---|---|---|---|---|"]
    raw=np.empty((2,2,n,30,7))
    coverage=[]
    decisions=["seed,market,model,reward,jain,HPB,MPB,LPB,switched,covered"]
    for k,market in enumerate(("I","II","train")):
        metrics={}
        for j,m in enumerate(MODELS):
            rows=[data[m,s,market] for s in SEEDS]
            for i,(s,v) in enumerate(zip(SEEDS,rows)):
                decisions.append(",".join(map(str,[s,market,m,v["mean_global_reward"],v["jain_fairness_mean"],
                                                  *map(int,v["selection_counts"]),v["switched"],v["covered"]])))
                if k<2:
                    counts=np.array([np.bincount(x[:,1],minlength=3) for x in np.asarray(v["actions"])])
                    raw[k,j,i]=welfare(counts)
            rw=np.array([v["mean_global_reward"] for v in rows])
            jf=np.array([v["jain_fairness_mean"] for v in rows])
            switched=sum(v["switched"] for v in rows)
            covered=sum(v["covered"] for v in rows)
            if k<2:
                coverage.append(covered)
            metrics[m]=dict(reward=rw.tolist(),jain=jf.tolist(),switched=switched,covered=covered)
            lines.append(f"|{market}|{m}|{rw.mean():.2f} ± {rw.std(ddof=1):.2f}|{jf.mean():.4f}|{switched}/300|{covered}/300|")
        for key,label in (("reward","奖励"),("jain","Jain")):
            c=paired(np.subtract(metrics["dial"][key],metrics["idqn"][key]))
            metrics[key+"_difference"]=c
            comparisons.append(f'|{market}|{label}|{c["delta"]:+.4f}|[{c["ci"][0]:.4f}, {c["ci"][1]:.4f}]|{c["wins"]} / {c["losses"]}|{c["p"]:.4f}|')
        out["markets"][market]=metrics
    (root/"seeds.csv").write_text("\n".join(decisions)+"\n")
    if scaled:
        lines[0]="# V19 训练奖励尺度消融（仅训练即时奖励乘 0.001，所有报告值采用环境原单位）"
    lines+=comparisons+["","## 公平性与 Table 1","",
          "训练市场的静态、均匀随机、IDQN、DIAL 月均 Jain 依次为 "+"、".join(f"{np.mean(z):.4f}" for z in jains.values())+"。前两项仅模拟选择次数，不估计收益。","",
          "均衡天数用 10，缺选为零。按月计算后取平均。四项验收分别为整体 MAE < 0.10、每组覆盖 ≥ 285/300、方向一致 ≥ 12/14、DIAL MAE < 0.08。",""]
    for key,scores,label in (("legacy",raw.clip(max=1),"上限 1"),("raw",raw,"不截断")):
        pred=scores.mean((2,3)).transpose(0,2,1).reshape(14,2)
        result=measure(pred,coverage)
        result["checks"][1]=min(coverage)>=285
        result["passed"]=all(result["checks"])
        out[key]=result
        lines.append(f'- {label}，整体 MAE {result["mae"]:.4f}，DIAL MAE {result["dial"]:.4f}，方向一致 {result["matches"]}/14，通过 {sum(result["checks"])}/4。')
    lines+=["","|市场|场景|原文 IDQN|V19 IDQN|原文 DIAL|V19 DIAL|","|---|---|---|---|---|---|"]
    for i,((x,y),(a,b)) in enumerate(zip(TARGET,out["legacy"]["predictions"])):
        lines.append(f'|{"I" if i<7 else "II"}|{i%7+1}|{x:.3f}|{a:.4f}|{y:.3f}|{b:.4f}|')
    audit=read(ROOT/"audit.json")
    lines+=["","## 部署成本敏感性","","训练市场 720 个配对状态，固定当天需求、库存、生产和随机流。每个状态独立重置信息素。只比较即时奖励，不代表长期策略。","",
            "|实际成本 HPB / MPB / LPB|各自唯一最优天数|平局|","|---|---|---|"]
    for k,x in audit["costs"].items():
        lines.append(f'|{k}|{x["unique_wins"]}|{x["ties"]}|')
    lines+=["","## 通信干预","","保持已训练 DIAL 网络、订单和随机种子不变，比较正常通信与双向消息置零。每市场共 9000 个决策日。","",
            "|市场|生产动作变化天数|选商变化天数|正常减置零的月均奖励|","|---|---|---|---|"]
    out["muted"]={}
    for market in ("I","II"):
        flips=np.zeros(2,int)
        delta=[]
        for s in SEEDS:
            base=data["dial",s,market]
            other=read(root/str(s)/"dial"/"muted.json")[market]
            verify(other)
            flips+=(np.asarray(base["actions"])!=np.asarray(other["actions"])).sum((0,1))
            delta.append(base["mean_global_reward"]-other["mean_global_reward"])
        out["muted"][market]=dict(changes=flips.tolist(),reward_delta=delta)
        lines.append(f"|{market}|{flips[0]}|{flips[1]}|{np.mean(delta):+.3f}|")
    if not scaled:
        scale_comparison(lines,out,data)
    if smooth:
        lines=[line.replace("V19","V20") for line in lines]
        lines[0]="# V20 连续需求输入，训练即时奖励乘 0.001"
        lines.insert(1,"\n[与 V19 缩放组的配对比较](comparison.md)")
    (root/"metrics.json").write_text(json.dumps(out,allow_nan=False,indent=2))
    (root/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def scale_comparison(lines,out,data):
    out["scaled"]={}
    lines+=["","## 训练奖励尺度对照","","前三个种子试验后扩至全部 10 个种子。训练用即时奖励乘 0.001，评估仍用环境原值。详见[尺度实验报告](../v19_scaled/report.md)。","",
            "|市场|模型|原始奖励组月均|缩放组月均|缩放减原始 95% 区间|缩放组换商月|缩放组三家覆盖月|","|---|---|---|---|---|---|---|"]
    for k in ("I","II"):
        for m in MODELS:
            subset=SEEDS
            original=[data[m,s,k]["mean_global_reward"] for s in subset]
            comparisons=[]
            for s in subset:
                path=ROOT.parent/"v19_scaled"/str(s)/m
                alt=read(path/"evaluation.json")
                assert alt["config"]["reward_scale"]==.001
                assert len(read(path/"training.json"))==100
                old=read(ROOT/str(s)/m/"evaluation.json")
                for name,v in old["config"].items():
                    if name not in ("reward_scale","scale_reward_only"):
                        assert v==alt["config"][name]
                verify(alt["markets"][k])
                comparisons.append(alt["markets"][k])
            rw=[x["mean_global_reward"] for x in comparisons]
            switched=sum(x["switched"] for x in comparisons)
            covered=sum(x["covered"] for x in comparisons)
            stats=paired(np.subtract(rw,original))
            out["scaled"][k+"_"+m]=dict(original=original,scaled=rw,switched=switched,covered=covered,stats=stats)
            a,b=stats["ci"]
            lines.append(f"|{k}|{m}|{np.mean(original):.2f}|{np.mean(rw):.2f}|[{a:.2f}, {b:.2f}]|{switched}/300|{covered}/300|")


if __name__=="__main__":
    main(True)
    main()
