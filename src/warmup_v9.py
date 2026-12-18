"""Paired ten-episode diagnostic. No change to the formal V9 training runs."""
import json
import numpy as np
import torch
from first_month_v9 import ROOT, stats
from run_v7 import frozen_config, r


def probe(seed):
    r.seed_all(seed)
    cfg,_,_ = frozen_config()
    cfg.appendix_routing = cfg.recurrent_dial_target = True
    cfg.dial_replay_enabled = False
    env = r.PaperEnv(cfg,r.CustomerData(cfg,None,seed),seed)
    t = r.Trainer(env,cfg,True,seed)
    t.train(10)
    ref = json.loads((ROOT/f"{seed}_100_30"/"diagnostics.json").read_text())
    traces = [ref["communication_enabled"]["dial_trace"][:10],t.diag["dial_trace"]]
    assert traces[0][0] == traces[1][0]
    rows = [[stats(np.array([d["q"] for d in month])) for month in series] for series in traces]
    print(seed,[r[-1] for r in rows])
    return dict(v9=rows[0],online_only=rows[1])


if __name__=="__main__":
    torch.set_num_threads(1)
    rows = {s:probe(s) for s in (7,11,13)}
    (ROOT/"warmup.json").write_text(json.dumps(rows,indent=2))
