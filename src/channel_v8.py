"""Paired message interventions on the same trained DIAL checkpoint."""
import argparse
import json
from pathlib import Path
import torch
import numpy as np
import reproduce_deng2025 as r


def probe(seed, single=False, root=None):
    root = root or Path("outputs/v8_single" if single else "outputs/v8")
    out = root / f"{seed}_100_30"
    ck = torch.load(out/"c_rnn_full.pt",map_location="cpu")
    rows = {}
    for mode in ("none","zero","shuffle"):
        cfg = r.Config(**ck["config"])
        cfg.message_ablation = mode
        data = r.CustomerData(cfg,None,seed)
        env = r.PaperEnv(cfg,data,seed+100)
        trainer = r.Trainer(env,cfg,True,seed)
        trainer.net.load_state_dict(ck["model"])
        actions = []
        original = env.step
        def recording(production, tier):
            actions.append((production,tier))
            return original(production,tier)
        env.step = recording
        metrics = r.evaluate(env,trainer,episodes=30)
        a = np.asarray(actions)
        if mode == "none":
            reference = a
        rows[mode] = dict(reward=metrics["mean_global_reward"],counts=metrics["selection_counts"],
                          changes=(a!=reference).sum(axis=0).tolist())
    (out/"channel.json").write_text(json.dumps(rows,indent=2))
    print(seed,rows)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--single-kappa",action="store_true")
    torch.set_num_threads(1)
    args = ap.parse_args()
    probe(args.seed,args.single_kappa)
