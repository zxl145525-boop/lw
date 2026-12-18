import numpy as np
from run_v18 import ROOT,SOURCE,save
from report_v16 import record,read,SEEDS,TARGET


def main():
    summary={}
    lines=["# V18 双向通信强度校准","","仅调整选商发给生产的信号。每个种子在 10 个独立合成训练月上，按平均全局奖励选择正系数。固定使用 V17 的 IDQN。","",
           "|版本|口径|全表 MAE|IDQN MAE|DIAL MAE|方向一致|市场 II 场景 4 / 7 差值|通过项|","|---|---|---|---|---|---|---|---|"]
    daily=["","## 论文市场","","|版本|市场|IDQN 奖励|DIAL 奖励|IDQN 三家覆盖|DIAL 三家覆盖|","|---|---|---|---|---|---|"]
    for name,path in (("V16 强度 1",None),("V17",SOURCE),("V18",ROOT)):
        d,details=record(1,experiment=path)
        summary[name]=dict(metrics=d,details=details)
        for key in ("legacy","raw"):
            m=d[key]
            lines.append(f'|{name}|{"上限 1" if key=="legacy" else "不截断"}|{m["mae"]:.4f}|{m["idqn"]:.4f}|{m["dial"]:.4f}|{m["matches"]}/14|{m["s4"]:+.4f} / {m["s7"]:+.4f}|{sum(m["checks"])}/4|')
        for i,k in enumerate(("I","II")):
            x,y=d["rewards"][i]
            a,b=d["coverage"][2*i:2*i+2]
            daily.append(f"|{name}|{k}|{x:.2f}|{y:.2f}|{a}/90|{b}/90|")
    lines+=daily+["","## 额外合成曲线上的 DIAL 对照","","每种子复用同样 30 条曲线和订单。V18 针对 V17 的诊断结果开发，因此这组对照属于探索性分析。","",
                  "|种子|系数|V17 奖励|V18 奖励|V17 三家覆盖|V18 三家覆盖|","|---|---|---|---|---|---|"]
    prior,after=[],[]
    for seed in SEEDS:
        path=ROOT/str(seed)/"dial"
        ev=read(path/"evaluation.json")
        gain=ev["gain"]
        assert gain==max(ev["scores"],key=lambda x:x["mean"])["gain"]
        old=[x for x in read(SOURCE/str(seed)/"dial"/"paired.json") if x["mode"]=="normal" and x["version"]=="after"]
        new=read(path/"transfer.json")
        assert len(old)==len(new)==30
        for i,(a,b) in enumerate(zip(old,new)):
            assert a["index"]==b["index"]==i and a["actions"][0]==b["actions"][0]
            if gain==1:
                assert a["actions"]==b["actions"]
            assert np.bincount(np.array(b["actions"])[:,1],minlength=3).tolist()==b["counts"]
        prior+=old
        after+=new
        def row(s,g,p,q):
            return f'|{s}|{g}|{np.mean([x["reward"] for x in p]):.2f}|{np.mean([x["reward"] for x in q]):.2f}|{sum(min(x["counts"])>0 for x in p)}/{len(p)}|{sum(min(x["counts"])>0 for x in q)}/{len(q)}|'
        lines.append(row(seed,gain,old,new))
    lines.append(row("全部","—",prior,after))
    lines+=["","## Table 1（逐月上限 1）","","|市场|场景|原文 IDQN|V18 IDQN|原文 DIAL|V18 DIAL|","|---|---|---|---|---|---|"]
    for i,((x,y),(a,b)) in enumerate(zip(TARGET,summary["V18"]["metrics"]["legacy"]["predictions"])):
        lines.append(f'|{"I" if i<7 else "II"}|{i%7+1}|{x:.3f}|{a:.4f}|{y:.3f}|{b:.4f}|')
    save(ROOT/"metrics.json",summary)
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
