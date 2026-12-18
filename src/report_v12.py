"""Test-only reporting. Recompute monthly selections independently of evaluation."""
import json
from pathlib import Path
import numpy as np
from report_v6 import REF
from run_v12 import ROOT, r

SEEDS=(7,11,13)
MODELS=("idqn","dial")
VERSIONS={"V11":Path("outputs/v11_verified"),"V12":ROOT,"覆盖验证":ROOT/"coverage","补救":ROOT/"rescue"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(m):
    a=np.asarray(m["actions"])[:,:,1]
    assert a.shape==(30,30)
    c=np.array([np.bincount(row,minlength=3) for row in a])
    assert c.sum(0).tolist()==m["selection_counts"]
    assert (c.min(1)>0).sum()==m["covered"]
    assert (c.max(1)<30).sum()==m["switched"]
    w=[np.mean([r.weighted_welfare_ratio(x,v) for x in c]) for v in r.SCENARIO_WEIGHTS]
    np.testing.assert_allclose(w,m["welfare"])


def main():
    lines=["# V12 合成市场训练扩展","",
           "每种模型 3 个种子。每种市场每个种子评估 30 个月。换商指月内至少换过一次，覆盖指当月三家都选过。V12 以独立订单验证奖励选轮次。覆盖验证另在 V11 末轮、V12 奖励最优轮和末轮之间按训练曲线及其平移版本的三家覆盖月数、换商月数、奖励依次选择。","",
           "补救实验沿用覆盖验证，仅当全部候选在验证中均为零覆盖时，再考察训练日志中五个月合计选过三家且验证奖励最高的轮次。若验证排名提高则替换。所有版本均未用论文目标值选模型。","",
           "|版本|模型|市场|换商月 / 90|覆盖月 / 90|月均 Jain|月均奖励|","|---|---|---|---|---|---|---|"]
    table=["","## Table 1 代理福利比","",
           "按月计算，均衡天数 10，截断上限 1，缺选为零。按种子平均后与作者报告值比较。方向按通信减无通信的符号计算。","",
           "|版本|IDQN MAE|DIAL MAE|整体 MAE|方向一致|","|---|---|---|---|---|"]
    details=["","|市场|场景|论文 IDQN / DIAL|V11|V12|覆盖验证|补救|","|---|---|---|---|---|---|---|"]
    byseed=["","## 分种子检查","",
            "|模型|种子|V12 轮次|补救后来源|V12 市场 I 次数|V12 市场 II 次数|补救后市场 I 次数|补救后市场 II 次数|","|---|---|---|---|---|---|---|---|"]
    ood=["","## 未见合成曲线","",
         "每个种子使用相同的 30 条新曲线，三类各 10 条。确定性最大值决策。变化天数比较同随机流下的新曲线与训练曲线。固定基准取组内三种固定策略中平均奖励最高的一种。","",
         "|版本|模型|曲线|换商月|覆盖月|变化天数|平均奖励|最佳固定|","|---|---|---|---|---|---|---|---|"]
    data={}
    estimates={}
    selected=[]
    for ver,root in VERSIONS.items():
        for model in MODELS:
            tests=[]
            for s in SEEDS:
                path=root/str(s)/model
                if ver=="补救" and not (path/"evaluation.json").exists():
                    path=ROOT/"coverage"/str(s)/model
                d=data[ver,model,s]=read(path/"evaluation.json")
                if ver=="补救":
                    selected.append(dict(seed=s,model=model,source=d["chosen"],
                                         policy=(path/"policy.pt").as_posix(),
                                         evaluation=(path/"evaluation.json").as_posix(),
                                         unseen=(path/"ood.json").as_posix()))
                    assert (path/"policy.pt").is_file()
                assert d["seed"]==s and d["communication"]==(model=="dial")
                if ver=="V12":
                    log=read(path/"training.json")
                    assert len(log)==100 and all(np.isfinite(x["loss"]) for x in log)
                    assert d["selected_epoch"]==max(log,key=lambda x:x.get("validation_reward",-np.inf))["episode"]
                for m in d["markets"].values():
                    verify(m)
                rows=read(ROOT/str(s)/model/"ood_v11.json" if ver=="V11" else path/"ood.json")
                assert [x["index"] for x in rows]==list(range(30))
                for x in rows:
                    acts=np.array(x["actions"])[:,1]
                    assert np.bincount(acts,minlength=3).tolist()==x["counts"]
                    assert int(len(set(acts))>1)==x["switch_months"]
                    assert (acts!=np.array(x["ref_actions"])[:,1]).sum()==x["changed_days"]
                tests.extend(rows)
            for k in ("train","I","II"):
                ms=[data[ver,model,s]["markets"][k] for s in SEEDS]
                estimates[ver,model,k]=np.mean([x["welfare"] for x in ms],0)
                lines.append(f'|{ver}|{model}|{k}|{sum(x["switched"] for x in ms)}|{sum(x["covered"] for x in ms)}|'
                             f'{np.mean([x["jain_fairness_mean"] for x in ms]):.4f}|{np.mean([x["mean_global_reward"] for x in ms]):.2f}|')
            for k in ("rise","cycles","shock","全部"):
                xs=[x for x in tests if k=="全部" or x["kind"]==k]
                n=len(xs)
                ood.append(f'|{ver}|{model}|{k}|{sum(x["switch_months"] for x in xs)}/{n}|{sum(min(x["counts"])>0 for x in xs)}/{n}|'
                           f'{sum(x["changed_days"] for x in xs)}/{30*n}|{np.mean([x["reward"] for x in xs]):.2f}|{np.mean([x["fixed"] for x in xs],0).max():.2f}|')
        pred=np.vstack([np.column_stack([estimates[ver,m,k] for m in MODELS]) for k in ("I","II")])
        ref=np.vstack([REF[k] for k in ("I","II")])
        err=np.abs(pred-ref)
        matches=int((np.diff(pred,axis=1)*np.diff(ref,axis=1)>0).sum())
        table.append(f'|{ver}|{err[:,0].mean():.4f}|{err[:,1].mean():.4f}|{err.mean():.4f}|{matches}/14|')
    for k in ("I","II"):
        for j,(a,b) in enumerate(REF[k]):
            cells=[" / ".join(f"{estimates[v,m,k][j]:.4f}" for m in MODELS) for v in VERSIONS]
            details.append(f"|{k}|{j+1}|{a} / {b}|"+'|'.join(cells)+"|")
    for model in MODELS:
        for s in SEEDS:
            a,b=data["V12",model,s],data["补救",model,s]
            counts=[str(list(map(int,d["markets"][k]["selection_counts"]))) for d in (a,b) for k in ("I","II")]
            byseed.append(f'|{model}|{s}|{a["selected_epoch"]}|{b["chosen"]}|'+ '|'.join(counts)+"|")
    report=lines+table+details+byseed+ood
    (ROOT/"selected.json").write_text(json.dumps(selected,indent=2),encoding="utf-8")
    (ROOT/"report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print("\n".join(lines[8:]+table[-4:]+byseed[-6:]+[x for x in ood if "全部|" in x]))


if __name__=="__main__":
    main()
