"""Post-training comparisons from raw monthly decisions, including failed runs."""
from pathlib import Path
import numpy as np
from report_v12 import read,verify,REF,MODELS,SEEDS
from run_v13 import ROOT,save


def gather(version):
    prior=read(ROOT.parent/"v12/selected.json") if version=="V12" else []
    all_rows={}
    unseen={}
    for model in MODELS:
        for s in SEEDS:
            p=ROOT/str(s)/model
            if version=="V12":
                p=Path(next(x["evaluation"] for x in prior if x["seed"]==s and x["model"]==model)).parent
            elif version=="V11":
                p=ROOT.parent/"v11_verified"/str(s)/model
            else:
                p=ROOT.parent/version.lower()/str(s)/model
                source=ROOT.parent/"v12" if version=="V15" else ROOT
                log=read(source/str(s)/model/"training.json")
                assert len(log)==100
                if version!="V15":
                    assert sum(x["augmented"] for x in log)==50
                assert all(np.isfinite(x["loss"]) for x in log)
            obj=read(p/"evaluation.json")
            assert obj["seed"]==s and obj["communication"]==(model=="dial")
            if version in ("V13","V14","V15"):
                assert obj["epoch"]==100
            for k,m in obj["markets"].items():
                verify(m)
                all_rows[model,s,k]=m
            test=read(ROOT.parent/"v12"/str(s)/model/"ood_v11.json" if version=="V11" else p/"ood.json")
            assert len(test)==30
            for i,row in enumerate(test):
                a=np.array(row["actions"])[:,1]
                assert row["index"]==i and len(a)==30
                assert np.bincount(a,minlength=3).tolist()==row["counts"]
                assert int(len(set(a))>1)==row["switch_months"]
            unseen[model,s]=test
    return all_rows,unseen


def main(latest="V13"):
    output=ROOT.parent/latest.lower()
    ref=np.vstack([REF[k] for k in ("I","II")])
    results={}
    summary=["# V13 合成数据扩展对照","",
        "V12 为含补救的历史方案。V13 从头训练，仅取第 100 轮。代理福利比按月计算，等分基准 10 天，截断到 1，缺选为零。所有误差对照原文报告值。","",
        "|版本|IDQN MAE|DIAL MAE|全表 MAE|增益方向一致|","|---|---|---|---|---|"]
    markets=["","## 各市场每模型 90 个月","",
        "|版本|模型|市场|发生换商|三家覆盖|Jain|月均奖励|","|---|---|---|---|---|---|---|"]
    details=["","## V13 各种子的市场选择次数","",
        "|模型|种子|市场|HPB / MPB / LPB|三家覆盖月|","|---|---|---|---|---|"]
    general=["","## 额外合成市场","",
        "共 30 条曲线，每个种子各跑一次。固定收益取三种固定策略中跨月平均收益最高者。","",
        "|版本|模型|换商月|覆盖月|动态奖励|最佳固定奖励|","|---|---|---|---|---|---|"]
    versions=["V11","V12","V13"]
    if latest in ("V14","V15"):
        versions.append("V14")
    if latest=="V15":
        versions.append("V15")
    for version in versions:
        rows,ood=gather(version)
        pred=np.empty((14,2))
        for col,model in enumerate(MODELS):
            for j,k in enumerate(("I","II","train")):
                ms=[rows[model,s,k] for s in SEEDS]
                if j<2:
                    pred[j*7:j*7+7,col]=np.mean([m["welfare"] for m in ms],axis=0)
                markets.append(f'|{version}|{model}|{k}|{sum(m["switched"] for m in ms)}|{sum(m["covered"] for m in ms)}|'
                               f'{np.mean([m["jain_fairness_mean"] for m in ms]):.4f}|{np.mean([m["mean_global_reward"] for m in ms]):.2f}|')
                if version==latest:
                    for s,m in zip(SEEDS,ms):
                        counts=" / ".join(str(int(x)) for x in m["selection_counts"])
                        details.append(f'|{model}|{s}|{k}|{counts}|{m["covered"]}/30|')
            tests=[x for s in SEEDS for x in ood[model,s]]
            general.append(f'|{version}|{model}|{sum(x["switch_months"] for x in tests)}/90|{sum(min(x["counts"])>0 for x in tests)}/90|'
                           f'{np.mean([x["reward"] for x in tests]):.2f}|{np.mean([x["fixed"] for x in tests],axis=0).max():.2f}|')
        err=abs(pred-ref)
        n=int((np.diff(pred,axis=1)*np.diff(ref,axis=1)>0).sum())
        summary.append(f"|{version}|{err[:,0].mean():.4f}|{err[:,1].mean():.4f}|{err.mean():.4f}|{n}/14|")
        results[version]=dict(prediction=pred.tolist(),mae=float(err.mean()),matches=n)
    table=["","## Table 1 逐场景","",
           "|市场|场景|原文 IDQN|V13 IDQN|原文 DIAL|V13 DIAL|原文差值|V13 差值|","|---|---|---|---|---|---|---|---|"]
    for i,((x,y),(a,b)) in enumerate(zip(ref,pred)):
        table.append(f'|{"I" if i<7 else "II"}|{i%7+1}|{x:.3f}|{a:.4f}|{y:.3f}|{b:.4f}|{y-x:+.3f}|{b-a:+.4f}|')
    if latest in ("V14","V15"):
        summary[0]=f"# {latest} 合成数据扩展对照"
        summary[2]+=" V14 固定使用 V13 末轮，额外微调配送商输出层 8 轮。训练阶段鼓励每类选商在不同日期具备竞争力，测试不执行配额。"
        if latest=="V15":
            summary[2]+=" V15 直接使用 V12 末轮，采用较轻的微调。两个版本同时改变了基础模型和微调参数，无法归因于单个因素。"
        table[2]=table[2].replace("V13",latest)
        details[1]=details[1].replace("V13",latest)
    save(output/"comparison.json",results)
    (output/"report.md").write_text("\n".join(summary+markets+general+table+details)+"\n",encoding="utf-8")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--latest",choices=("V13","V14","V15"),default="V13")
    main(p.parse_args().latest)
