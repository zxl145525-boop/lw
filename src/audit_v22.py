"""Read-only audit of V22 runs. Writes only a separate assessment."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
from report_v6 import REF

root=Path("outputs/v22")
seeds=[7,11,13,17,19,23,29,31,37,41]
weights=np.array([[2,2,2],[1,2,3],[1,3,2],[3,2,1],[3,1,2],[2,1,3],[2,3,1]])/6
target=np.array([REF["I"],REF["II"]])


def read(file):
    return file.read_text(encoding="utf-8")


def interval(x):
    mu=np.mean(x)
    h=t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x))
    return f"{mu:+.4f} [{mu-h:.4f}, {mu+h:.4f}]"


def main():
    lines=["# V22 结果复核","","独立按每日动作重算。以训练种子配对，区间为双侧 95% 配对 t 区间，未作多重比较校正。","",
           "|市场|指标|IDQN|DIAL|DIAL 减 IDQN [区间]|","|---|---|---|---|---|"]
    w=np.zeros((10,2,7,2))
    missing=[]
    for k,market in enumerate(("I","II","train")):
        groups=[]
        for j,m in enumerate(("idqn","dial")):
            rows=[]
            for i,s in enumerate(seeds):
                path=root/"7"/str(s)/m
                result=json.loads(read(path/"evaluation.json"))
                assert result["seed"]==s and result["updates"]==3000
                v=result["markets"][market]
                a=np.asarray(v["actions"])[:,:,1]
                assert a.shape==(30,30)
                c=np.array([np.bincount(day,minlength=3) for day in a])
                coverage=(c.min(1)>0).mean()
                assert np.isclose(coverage*30,v["covered"])
                jain=(900/(3*(c*c).sum(1))).mean()
                assert np.isclose(jain,v["jain_fairness_mean"])
                rew=np.asarray(v["daily_metrics"]["reward"]).reshape(30,30).sum(1).mean()
                assert np.isclose(rew,v["mean_global_reward"])
                rows.append([rew,jain,coverage,(c.max(1)<30).mean()])
                if k<2:
                    w[i,k,:,j]=np.minimum(1,((c[:,None,:]/10)**weights).prod(2)).mean(0)
                    np.testing.assert_allclose(w[i,k,:,j],v["welfare"])
                    if coverage==0:
                        missing.append(f"{market} {m} seed={s}，次数 {c.sum(0).tolist()}")
            groups.append(np.asarray(rows))
        for name,x,y in zip(("月均奖励","月均 Jain","三家覆盖率","换商率"),groups[0].T,groups[1].T):
            lines.append(f"|{market}|{name}|{x.mean():.4f}|{y.mean():.4f}|{interval(y-x)}|")
    pred=w.mean(0)
    err=pred-target
    np.testing.assert_allclose(pred.reshape(14,2),json.loads(read(root/"metrics.json"))["7"]["legacy"]["predictions"])
    lines+=["","## Table 1 误差","","|市场|MAE|RMSE|平均有符号误差|最大绝对误差|","|---|---|---|---|---|"]
    for label,e in zip(["I","II","合计"],[err[0],err[1],err]):
        lines.append(f"|{label}|{abs(e).mean():.4f}|{np.sqrt(np.mean(e**2)):.4f}|{e.mean():+.4f}|{abs(e).max():.4f}|")
    lines+=["","## 方向与配对差值","","|市场|场景|原文差值|复现差值 [区间]|","|---|---|---|---|"]
    for k,m in enumerate(("I","II")):
        for i in range(7):
            lines.append(f"|{m}|{i+1}|{target[k,i,1]-target[k,i,0]:+.3f}|{interval(w[:,k,i,1]-w[:,k,i,0])}|")
    lines+=["","## 30 个月均未实现三家覆盖的组合","","按 HPB、MPB、LPB 排列。"]+["- "+x for x in missing]
    lines+=["","## 训练奖励","","|模型|前 20 轮|后 20 轮|末轮|后段改善种子数|","|---|---|---|---|---|"]
    for m in ("idqn","dial"):
        y=np.array([[row["reward"] for row in json.loads(read(root/"7"/str(s)/m/"training.json"))] for s in seeds])
        a,b=y[:,:20].mean(1),y[:,-20:].mean(1)
        lines.append(f"|{m}|{a.mean():.2f}|{b.mean():.2f}|{y[:,-1].mean():.2f}|{sum(b>a)}/10|")
    (root/"assessment.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
