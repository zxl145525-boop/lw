"""Paired demand-input comparison. Reuses the frozen V19 scaled baseline."""
import json
import numpy as np
from report_v19 import ROOT,SEEDS,MODELS,paired,read,main
from market_v7 import SERIES

BASE=ROOT.parent/"v19_scaled"
NEW=ROOT.parent/"v20"


def comparison():
    before,after=[read(p/"metrics.json") for p in (BASE,NEW)]
    assert before["seeds"]==after["seeds"]==list(SEEDS)
    lines=["# V20 与 V19 奖励缩放组对照","",
           "两个版本都使用合成客户，10 个训练种子，末轮评估。唯一改动是上日需求与训练均值之比 x 的编码由 min(x,1) 改为 x/(1+x)。不使用当日或未来需求。旧输入达到上限的天数按各市场前 29 天的总需求计算，首日无历史。","",
           "|市场|旧输入达到上限|","|---|---|"]
    for k,(_,d) in SERIES.items():
        lines.append(f'|{k}|{(d[:-1]>=SERIES["train"][1].mean()).sum()}/29|')
    lines+=["","## 末轮对照","","每种子先对 30 个月取均值，再对 10 个配对差值计算 t 区间。覆盖按每月三家均出现统计。","",
            "|市场|模型|V19 奖励|V20 奖励|差值及 95% 区间|V19 覆盖|V20 覆盖|","|---|---|---|---|---|---|---|"]
    stats={}
    for k in ("I","II","train"):
        stats[k]={}
        for m in MODELS:
            a,b=[x["markets"][k][m] for x in (before,after)]
            c=paired(np.subtract(b["reward"],a["reward"]))
            stats[k][m]=c
            lo,hi=c["ci"]
            lines.append(f'|{k}|{m}|{np.mean(a["reward"]):.2f}|{np.mean(b["reward"]):.2f}|{c["delta"]:+.2f} [{lo:.2f}, {hi:.2f}]|{a["covered"]}/300|{b["covered"]}/300|')
    lines+=["","## Table 1 与通信干预","","逐月上限 1。差值均为 DIAL 减 IDQN，置零比较为正常 DIAL 减两向消息同时置零的同一模型。","",
            "|版本|MAE|方向一致|II 场景 4|II 场景 7|市场 I 置零比较|市场 II 置零比较|","|---|---|---|---|---|---|---|"]
    for name,x in zip(("V19 缩放","V20"),(before,after)):
        a=x["legacy"]
        u,v=[np.mean(x["muted"][k]["reward_delta"]) for k in ("I","II")]
        lines.append(f'|{name}|{a["mae"]:.4f}|{a["matches"]}/14|{a["s4"]:+.4f}|{a["s7"]:+.4f}|{u:+.2f}|{v:+.2f}|')
    for seed in SEEDS:
        for model in MODELS:
            old,new=[read(p/str(seed)/model/"evaluation.json") for p in (BASE,NEW)]
            assert old["data_seed"]==new["data_seed"]
            assert old["config"]["smooth_demand_input"] is False
            assert dict(old["config"],smooth_demand_input=True)==new["config"]
    (NEW/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (NEW/"paired.json").write_text(json.dumps(stats,allow_nan=False,indent=2))


if __name__=="__main__":
    main(smooth=True)
    comparison()
