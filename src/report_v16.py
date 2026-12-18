"""Post-training only. Derive both Eq. 14 variants from saved daily choices."""
import csv
import hashlib
from pathlib import Path
import numpy as np
from report_v12 import read,verify,REF,MODELS,SEEDS
from run_v16 import STRENGTHS
from run_v13 import r,save

ROOT=Path("outputs/v16")
TARGET=np.vstack([REF[k] for k in ("I","II")])
WEIGHTS=np.asarray(r.SCENARIO_WEIGHTS)


def welfare(counts):
    c=np.asarray(counts)
    if c.ndim!=2 or c.shape[1]!=3 or np.any(c<0) or not np.all(c.sum(1)==30):
        raise ValueError("Expected three nonnegative counts summing to 30")
    return np.prod((c[:,None,:]/10.)**WEIGHTS[None,:,:],axis=2)


def audit_pairs():
    # Opposite exponent perturbations about equal weights.
    failed=[]
    for a,b in ((2,4),(3,5),(6,7)):
        np.testing.assert_allclose(WEIGHTS[a-1]+WEIGHTS[b-1],2*WEIGHTS[0])
        for k,table in REF.items():
            for col,model in enumerate(MODELS):
                base,x,y=[table[i-1][col] for i in (1,a,b)]
                if (x+.0005)*(y+.0005)<(base-.0005)**2:
                    failed.append([k,model,a,b])
    return failed


def measure(pred,coverage):
    err=np.abs(pred-TARGET)
    delta=pred[:,1]-pred[:,0]
    matches=int(np.sum(delta*(TARGET[:,1]-TARGET[:,0])>0))
    checks=[bool(err.mean()<.1),bool(min(coverage)>=86),matches>=12,bool(err[:,1].mean()<.08)]
    return dict(mae=float(err.mean()),idqn=float(err[:,0].mean()),dial=float(err[:,1].mean()),
                matches=matches,checks=checks,passed=all(checks),s4=float(delta[10]),s7=float(delta[13]),
                predictions=pred.tolist())


def record(strength,*,experiment=None):
    root=ROOT/f"{strength:g}" if experiment is None else experiment
    raw=np.empty((2,2,3,30,7))
    cover=np.zeros((2,2),int)
    rewards=np.zeros((2,2))
    seeds=[]
    for i,k in enumerate(("I","II")):
        for j,model in enumerate(MODELS):
            for a,s in enumerate(SEEDS):
                path=root/str(s)/model
                d=read(path/"evaluation.json")
                base=ROOT.parent/"v12"/str(s)/model/"last.pt"
                assert d["base_sha256"]==hashlib.sha256(base.read_bytes()).hexdigest()
                assert d["seed"]==s and d["communication"]==(model=="dial")
                assert d["strength"]==strength and d["epoch"]==100
                assert len(d["head_cycles"])==(0 if strength==0 else 8)
                m=d["markets"][k]
                verify(m)
                if strength==1 and experiment is None:
                    old=read(ROOT.parent/"v15"/str(s)/model/"evaluation.json")["markets"][k]
                    assert old["actions"]==m["actions"]
                    np.testing.assert_allclose(old["mean_global_reward"],m["mean_global_reward"])
                counts=np.array([np.bincount(np.asarray(x)[:,1],minlength=3) for x in m["actions"]])
                raw[i,j,a]=welfare(counts)
                np.testing.assert_allclose(raw[i,j,a].clip(max=1).mean(0),m["welfare"])
                cover[i,j]+=m["covered"]
                rewards[i,j]+=m["mean_global_reward"]/3
                seeds.append([strength,k,model,s,*counts.sum(0).tolist(),m["covered"],m["switched"],m["mean_global_reward"]])
    coverage=cover.ravel().tolist()
    result=dict(strength=strength,coverage=coverage,rewards=rewards.tolist(),above_one=int((raw>1+1e-12).sum()))
    for name,scores in (("legacy",raw.clip(max=1)),("raw",raw)):
        pred=scores.mean((2,3)).transpose(0,2,1).reshape(14,2)
        result[name]=measure(pred,coverage)
    return result,seeds


def main():
    rows,seeds=[],[]
    for s in STRENGTHS:
        result,details=record(s)
        rows.append(result)
        seeds.extend(details)
    failed=audit_pairs()
    save(ROOT/"metrics.json",dict(rows=rows,pair_violations=failed))
    with (ROOT/"decisions.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["strength","market","model","seed","HPB","MPB","LPB","covered","switched","reward"])
        w.writerows(seeds)
    lines=["# V16 同一基础模型的微调强度对照","",
           "六个 V12 第 100 轮模型，种子 7、11、13。每个市场每种子 30 个月。强度为 0 时不微调，其余仅改动配送商输出层损失中领先幅度项的系数。强度 1 与 V15 两市场的逐日动作和平均奖励已核对一致。","",
           "验收采用全表 MAE < 0.10，四组覆盖均达到 95%（每组至少 86/90），方向一致至少 12/14，DIAL MAE < 0.08。每个场景先跨月和种子求均值，再算绝对误差。","",
           "|强度|I 无通信覆盖|I 通信覆盖|II 无通信覆盖|II 通信覆盖|I 奖励差|II 奖励差|原始值超 1 次数 / 2520|",
           "|---|---|---|---|---|---|---|---|"]
    for v in rows:
        gains=np.diff(v["rewards"],axis=1).ravel()
        lines.append(f'|{v["strength"]}|'+''.join(f"{x}/90|" for x in v["coverage"])+f'{gains[0]:+.2f}|{gains[1]:+.2f}|{v["above_one"]}|')
    for key,title in (("legacy","沿用 V15，逐月上限 1"),("raw","公式（14）不截断敏感性检查")):
        lines+=["","## "+title,"","|强度|IDQN MAE|DIAL MAE|全表 MAE|方向一致|II 场景 4 差值|II 场景 7 差值|通过项数|",
                "|---|---|---|---|---|---|---|---|"]
        for v in rows:
            m=v[key]
            lines.append(f'|{v["strength"]}|{m["idqn"]:.4f}|{m["dial"]:.4f}|{m["mae"]:.4f}|{m["matches"]}/14|{m["s4"]:+.4f}|{m["s7"]:+.4f}|{sum(m["checks"])}/4|')
    lines+=["","## 公式核查","",
            "依据本地论文提取文本 326–341、756–767、799–810 行。均衡基准按 30/3 = 10 天理解，正权重下缺选得零。公式未列出上限。非等权时积可能超过 1，例如次数 5、10、15 与场景 2。保留两套结果，不用表现选择口径。","",
            "若同一批月份只改变指数且不截断，场景 2 和 4、3 和 5、6 和 7 各对指数的平均均为场景 1。逐月两值的几何平均等于场景 1，故由柯西不等式，两场景均值之积至少为场景 1 均值的平方。即使各允许 0.0005 的舍入误差，原表仍有以下组合不满足该条件。不同批次模拟、场景特定策略或其他处理都可能导致差异，不能据此断定原文有误。",""]
    lines+= [f"- 市场 {k}，{m.upper()}，场景 {a} 与 {b}" for k,m,a,b in failed]
    lines+=["","## Table 1 逐项对照（沿用 V15）","","各格为 IDQN / DIAL。","",
            "|市场|场景|作者报告|"+''.join(f"强度 {v['strength']}|" for v in rows),"|---"* (3+len(rows))+"|"]
    for i,p in enumerate(TARGET):
        vals=[p]+[v["legacy"]["predictions"][i] for v in rows]
        lines.append(f'|{"I" if i<7 else "II"}|{i%7+1}|'+''.join(f"{x:.4f} / {y:.4f}|" for x,y in vals))
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
