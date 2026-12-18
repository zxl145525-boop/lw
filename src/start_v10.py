"""Compare initial action encodings with fixed weights, inputs and later actions."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import torch
from run_v10 import make_config, r


@torch.no_grad()
def rankings(net, episode, first):
    hg = hl = None
    mg = ml = torch.zeros(1,1,16)
    values = []
    for i,(og,ol,pg,pl,*_) in enumerate(episode):
        if not i:
            pg,pl = first
        _,hg,new_g = net(torch.tensor(og).view(1,1,3),ml,torch.tensor([pg]),torch.tensor([0]),hg)
        (_,q),hl,new_l = net(torch.tensor(ol).view(1,1,3),mg,torch.tensor([pl]),torch.tensor([1]),hl)
        mg,ml = new_g.unsqueeze(1),new_l.unsqueeze(1)
        values.append(q[0].numpy())
    return np.array(values)


def compare(seed):
    r.seed_all(seed)
    cfg = make_config()
    cfg.neutral_start = False
    env = r.PaperEnv(cfg,r.CustomerData(cfg,None,seed),seed)
    t = r.Trainer(env,cfg,True,seed)
    net = deepcopy(t.net)
    t.train(1)
    month = t.seq_buffer[0]
    baseline = rankings(net,month,(0,2))
    saved = json.loads((Path("outputs/v9")/f"{seed}_100_30"/"diagnostics.json").read_text())
    np.testing.assert_allclose(baseline,[x["q"] for x in saved["communication_enabled"]["dial_trace"][0]],atol=1e-6)
    results = {}
    for key,first in (("legacy",(0,2)),("HPB",(0,0)),("MPB",(0,1)),
                      ("neutral_lambda",(0,-1)),("both_neutral",(-1,-1))):
        q = rankings(net,month,first)
        results[key] = dict(counts=np.bincount(q.argmax(1),minlength=3).tolist(),
                            changed_days=(np.flatnonzero(q.argmax(1)!=baseline.argmax(1))+1).tolist(),
                            max_abs_q_diff=float(np.abs(q-baseline).max()))
    print(seed,results["neutral_lambda"],results["both_neutral"])
    return results


if __name__=="__main__":
    torch.set_num_threads(1)
    out = Path("outputs/v10")
    out.mkdir(parents=True,exist_ok=True)
    results = {s:compare(s) for s in (7,11,13)}
    (out/"start_probe.json").write_text(json.dumps(results,indent=2))
