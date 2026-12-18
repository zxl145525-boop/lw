"""Measure Lambda Q rankings on the same recorded month at different replay counts."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from run_v7 import frozen_config, r

ROOT = Path("outputs/v9")


def stats(q):
    ordered = np.sort(q,axis=1)
    gap = ordered[:,-1]-ordered[:,-2]
    unique = ~np.isclose(ordered[:,-1],ordered[:,-2],rtol=1e-5,atol=1e-6)
    return dict(days=np.bincount(q[unique].argmax(1),minlength=3).tolist(),
                ties=int((~unique).sum()),gap=float(gap.mean()))


@torch.no_grad()
def score(t, trajectory):
    hg = hl = None
    g = l = torch.zeros(1,1,t.cfg.message_dim)
    values = []
    for og,ol,pg,pl,*_ in trajectory:
        _,hg,mg = t.net(torch.as_tensor(og).view(1,1,-1),g,torch.tensor([pg]),torch.tensor([0]),hg)
        (_,q),hl,ml = t.net(torch.as_tensor(ol).view(1,1,-1),l,torch.tensor([pl]),torch.tensor([1]),hl)
        g,l = ml.unsqueeze(1),mg.unsqueeze(1)
        values.append(q[0].numpy())
    return stats(np.array(values))


def probe(seed):
    r.seed_all(seed)
    cfg,_,_ = frozen_config()
    cfg.appendix_routing = cfg.recurrent_dial_target = True
    env = r.PaperEnv(cfg,r.CustomerData(cfg,None,seed),seed)
    t = r.Trainer(env,cfg,True,seed)
    with patch.object(t,"_replay",return_value=0.):
        t.train(1)
    month = t.seq_buffer[0]
    q = np.array([x["q"] for x in t.diag["dial_trace"][0]])
    saved = json.loads((ROOT/f"{seed}_100_30"/"diagnostics.json").read_text())
    np.testing.assert_allclose(q,[x["q"] for x in saved["communication_enabled"]["dial_trace"][0]],atol=1e-6)
    results = {"before":stats(q),"online_only":score(t,month)}
    for count in range(1,30):
        t._replay()
        if count in (1,5,10,29):
            results[str(count)] = score(t,month)
    # Change weights only; use recorded actions even when greedy decisions would differ.
    init = []
    for other in range(20,40):
        torch.manual_seed(other)
        t.net = r.AgentNetworks(cfg,True)
        init.append(score(t,month))
    print(seed,[(k,v["days"],round(v["gap"],4)) for k,v in results.items()],
          np.sum([x["days"] for x in init],axis=0))
    return dict(replay=results,initializations_20_to_39=init)


if __name__=="__main__":
    torch.set_num_threads(1)
    rows = {s:probe(s) for s in (7,11,13)}
    (ROOT/"first_month.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
