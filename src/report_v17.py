"""Compare V16 strength one and V17 only after all paired evaluations."""
import numpy as np
from probe_v17 import ROOT,save
from report_v16 import record,read,MODELS,SEEDS,TARGET


def transfer():
    summaries=[]
    for model in MODELS:
        records={}
        modes=["normal","mute_to_production","mute_to_distributor","zero"] if model=="dial" else ["normal"]
        for seed in SEEDS:
            rows=read(ROOT/str(seed)/model/"paired.json")
            if model=="dial":
                rows+=read(ROOT/str(seed)/model/"directional.json")
            assert len(rows)==60*len(modes)
            for x in rows:
                actions=np.asarray(x["actions"])[:,1]
                assert len(actions)==30
                assert np.bincount(actions,minlength=3).tolist()==x["counts"]
                assert np.isfinite(x["reward"])
                records[seed,x["index"],x["version"],x["mode"]]=x
        for version in ("before","after"):
            for mode in modes:
                xs=[records[s,i,version,mode] for s in SEEDS for i in range(30)]
                ref=[records[s,i,version,"normal"] for s in SEEDS for i in range(30)]
                changed=sum(int((np.asarray(x["actions"])[:,1]!=np.asarray(y["actions"])[:,1]).sum()) for x,y in zip(xs,ref))
                prod=sum(int((np.asarray(x["actions"])[:,0]!=np.asarray(y["actions"])[:,0]).sum()) for x,y in zip(xs,ref))
                advantage=np.array([y["reward"]-x["reward"] for x,y in zip(xs,ref)])
                assert all(x["actions"][0]==y["actions"][0] for x,y in zip(xs,ref))
                summaries.append(dict(model=model,version=version,mode=mode,changed=changed,
                    production_changes=prod,normal_advantage=advantage.reshape(3,30).mean(1).tolist(),
                    normal_wins=int((advantage>0).sum()),normal_losses=int((advantage<0).sum()),
                    covered=sum(min(x["counts"])>0 for x in xs),switched=sum(x["switch_months"] for x in xs),
                    reward=float(np.mean([x["reward"] for x in xs]))))
    return summaries


def main():
    data={}
    lines=["# V17 订单变化与通信效果","",
           "V16 取强度 1。两个版本从相同的 V12 末轮权重微调，V17 只更换微调时的合成价格、订单路径。各市场每种子评估 30 个月。全表 MAE 按 28 个数计算。差值为通信减无通信。","",
           "|版本|口径|全表 MAE|IDQN MAE|DIAL MAE|方向一致|II 差值 4|II 差值 7|通过项|","|---|---|---|---|---|---|---|---|---|"]
    counts=["","## 每月三家均被选择的月份数与奖励","","|版本|市场|IDQN 覆盖|DIAL 覆盖|IDQN 奖励|DIAL 奖励|","|---|---|---|---|---|---|"]
    for label,path in (("V16",None),("V17",ROOT)):
        d,details=record(1,experiment=path)
        data[label]=dict(metrics=d,details=details)
        for k,title in (("legacy","逐月上限 1"),("raw","不截断")):
            m=d[k]
            lines.append(f'|{label}|{title}|{m["mae"]:.4f}|{m["idqn"]:.4f}|{m["dial"]:.4f}|{m["matches"]}/14|{m["s4"]:+.4f}|{m["s7"]:+.4f}|{sum(m["checks"])}/4|')
        for i,market in enumerate(("I","II")):
            a,b=d["coverage"][2*i:2*i+2]
            x,y=d["rewards"][i]
            counts.append(f"|{label}|{market}|{a}/90|{b}/90|{x:.2f}|{y:.2f}|")
    lines+=counts+["","## 30 条新曲线的独立评估","",
        "三种子共 90 个月。固定取最大 Q 值。干预时保留共享网络，变化天数对比同一模型正常通信，包含后续库存和轨迹变化。胜负以正常通信的月奖励为准，平局未计入。","",
        "|版本|模型|关闭的消息方向|换商月|覆盖月|月均奖励|产量动作变化天数|选商变化天数|正常通信胜 / 负|","|---|---|---|---|---|---|---|---|---|"]
    data["transfer"]=transfer()
    for m in data["transfer"]:
        label="V16" if m["version"]=="before" else "V17"
        mode={"zero":"双向","normal":"无" if m["model"]=="dial" else "不适用",
              "mute_to_production":"选商 → 生产","mute_to_distributor":"生产 → 选商"}[m["mode"]]
        stats="—|—|—" if m["mode"]=="normal" else f'{m["production_changes"]}/2700|{m["changed"]}/2700|{m["normal_wins"]} / {m["normal_losses"]}'
        lines.append(f'|{label}|{m["model"]}|{mode}|{m["switched"]}/90|{m["covered"]}/90|{m["reward"]:.2f}|{stats}|')
    lines+=["","## DIAL 种子 13 市场 I 订单干预","",
            "固定价格与订单随机流，仅用 5 个月诊断。下表的选择次数顺序为 HPB、MPB、LPB。","",
            "|版本|订单|通信|选择次数|月均奖励|","|---|---|---|---|---|"]
    for version,file in (("V16","before"),("V17","after")):
        for x in read(ROOT/f"{file}.json"):
            lines.append(f'|{version}|{x["order"]}|{x["mode"]}|{x["counts"]}|{x["reward"]:.2f}|')
    lines+=["","## Table 1 逐项比较（上限 1）","","每格依次为 IDQN 和 DIAL。","",
            "|市场|场景|论文|V16|V17|","|---|---|---|---|---|"]
    for i,t in enumerate(TARGET):
        vals=[t]+[data[v]["metrics"]["legacy"]["predictions"][i] for v in ("V16","V17")]
        lines.append(f'|{"I" if i<7 else "II"}|{i%7+1}|'+''.join(f"{a:.4f} / {b:.4f}|" for a,b in vals))
    save(ROOT/"metrics.json",data)
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
