"""Frozen V20: examine how far the TD signal reaches the message head."""
import json
import numpy as np
import torch
from run_v21 import r,ROOT,SEEDS,DATA_SEED,WINDOWS,replay


def diagnose(seed):
    folder=ROOT.parent/"v20"/str(seed)/"dial"
    ck=torch.load(folder/"policy.pt",map_location="cpu",weights_only=True)
    ref=json.loads((folder/"evaluation.json").read_text())["markets"]["train"]
    cfg=r.Config(**ck["config"])
    data=r.CustomerData(cfg,None,DATA_SEED)
    env=r.PaperEnv(cfg,data,seed+100,"train")
    net=r.AgentNetworks(cfg,True)
    net.load_state_dict(ck["model"])
    net.eval()
    state=r.agent_observations(env,env.reset())
    prev=cfg.initial_actions()
    records=[]
    for day,actions in enumerate(ref["actions"][0]):
        x,_,_,info=env.step(*actions)
        np.testing.assert_allclose(info["global_reward"],ref["daily_metrics"]["reward"][day])
        records.append((np.stack(state),prev,actions,info["global_reward"]))
        prev=actions
        state=r.agent_observations(env,x)
    obs,prev,chosen,reward=[torch.tensor(np.asarray(x))[None] for x in zip(*records)]
    grads=[]
    with torch.no_grad():
        gold=replay(net,obs,prev,30)
        target=[reward.float()*cfg.reward_scale+cfg.gamma*torch.nn.functional.pad(
            q[:,1:].amax(-1),(0,1)) for q in gold]
    for w in WINDOWS:
        q=replay(net,obs,prev,w)
        for i in range(2):
            torch.testing.assert_close(q[i],gold[i],rtol=0,atol=0)
            v=q[i].gather(-1,chosen[:,:,i:i+1]).squeeze(-1)
            assert torch.isclose(v,q[i].amax(-1),atol=2e-6,rtol=2e-5).all()
        loss=sum((q[i].gather(-1,chosen[:,:,i:i+1]).squeeze(-1)-target[i]).square().mean()
                 for i in range(2))/2
        grad=torch.autograd.grad(loss,net.msg_head.weight)[0].flatten().double()
        grads.append(grad)
    return [dict(seed=seed,window=w,norm=float(g.norm()),
                 cosine=float(torch.nn.functional.cosine_similarity(g,grads[-1],dim=0)),
                 relative_error=float((g-grads[-1]).norm()/grads[-1].norm()))
            for w,g in zip(WINDOWS,grads)]


if __name__=="__main__":
    torch.set_num_threads(1)
    rows=[x for s in SEEDS for x in diagnose(s)]
    (ROOT/"gradient.json").write_text(json.dumps(rows,allow_nan=False))
    lines=["# 固定 V20 权重的梯度诊断","",
           "每个种子取训练市场第一个评估月，固定观测、历史动作和下一步目标。用末轮网络估计下一步价值并停止目标梯度。逐日核对环境奖励和动作后，只改变反传边界。参照为同一月份的整月回传。相对误差为两梯度差的二范数除以整月梯度范数。各列取 10 个种子的中位数。","",
           "|窗口|消息输出层权重梯度范数|与整月梯度的余弦相似度|相对误差|","|---|---|---|---|"]
    for w in WINDOWS:
        values=[np.median([x[k] for x in rows if x["window"]==w]) for k in ("norm","cosine","relative_error")]
        lines.append(f"|{w}|{values[0]:.6g}|{values[1]:.4f}|{values[2]:.4f}|")
    lines+=["","这是冻结策略上的局部诊断，不能推断哪种窗口训练后的奖励更高。"]
    (ROOT/"gradient.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(lines[-5:-2])
