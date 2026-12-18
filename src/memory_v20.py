"""One-day message removal on fixed histories. No policy updates."""
import json
import torch
import numpy as np
from run_v19 import SEEDS,DATA_SEED,init_state,forward,r
from report_v20 import BASE,NEW,read

LAGS=(0,1,3,7)


@torch.no_grad()
def trace(folder,seed,market):
    path=folder/str(seed)/"dial"
    ck=torch.load(path/"policy.pt",map_location="cpu",weights_only=True)
    cfg=r.Config(**ck["config"])
    net=r.AgentNetworks(cfg,True)
    net.load_state_dict(ck["model"])
    net.eval()
    env=r.PaperEnv(cfg,r.CustomerData(cfg,None,DATA_SEED),seed+101,market)
    ref=read(path/"evaluation.json")["markets"][market]
    # The first evaluation month, with the exact stored actions as history.
    obs=r.agent_observations(env,env.reset())
    prev=cfg.initial_actions()
    size=1+2*(cfg.days-1)
    state=init_state(cfg).repeat(size,1,1)
    records=[]
    for day,actions in enumerate(ref["actions"][0]):
        if day:
            # Two new trajectories, each removing just one incoming message.
            for role in range(2):
                state[2*day-1+role,role,192:]=0
        x=torch.from_numpy(np.stack(obs))[None].expand(size,-1,-1)
        a=torch.tensor(prev)[None].expand(size,-1)
        qs,state=forward(net,state,x,a)
        for role,q in enumerate(qs):
            assert torch.isclose(q[0,actions[role]],q[0].max(),atol=2e-6,rtol=2e-5)
            for lag in LAGS:
                start=day-lag
                if start<1:
                    continue
                row=2*start-1+role
                records.append([role,lag,int(q[row].argmax()!=q[0].argmax()),
                                float((q[row]-q[0]).abs().max())])
        x,_,_,info=env.step(*actions)
        np.testing.assert_allclose(info["global_reward"],ref["daily_metrics"]["reward"][day])
        obs=r.agent_observations(env,x)
        prev=actions
    return records


def main():
    torch.set_num_threads(1)
    lines=["# 单日消息干预","",
           "每市场每种子只使用第一个评估月，按保存的动作复核每日奖励。移除某一天接收的一条消息，保留后续反馈消息，但固定实际观测和动作历史。统计接收方最高 Q 值对应的动作是否改变，不估算反事实收益。表中为改变次数 / 可干预次数。","",
           "|版本|市场|接收方|当天|次日|3 天后|7 天后|","|---|---|---|---|---|---|---|"]
    stats=[]
    for label,folder in (("V19 缩放",BASE),("V20",NEW)):
        for k in ("I","II"):
            rows=np.asarray([row for s in SEEDS for row in trace(folder,s,k)])
            for role,name in enumerate(("生产","选商")):
                cells=[]
                for lag in LAGS:
                    group=rows[(rows[:,0]==role)&(rows[:,1]==lag)]
                    assert len(group)==len(SEEDS)*(29-lag)
                    flips=int(group[:,2].sum())
                    stats.append(dict(version=label,market=k,receiver=name,lag=lag,
                                      flips=flips,n=len(group),mean_max_q_delta=float(group[:,3].mean())))
                    cells.append(f"{flips}/{len(group)}")
                lines.append(f"|{label}|{k}|{name}|"+'|'.join(cells)+"|")
    (NEW/"memory.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (NEW/"memory.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
