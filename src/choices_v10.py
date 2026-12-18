"""One-day matched alternatives, conditioning on the learned production action."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import torch
import reproduce_deng2025 as r


class PairedEnvironment(r.PaperEnv):
    def step(self,production_action,distributor):
        alternatives = [r.PaperEnv.step(deepcopy(self),production_action,d)[-1]["global_reward"]
                        for d in range(3)]
        outcome = super().step(production_action,distributor)
        assert np.isclose(alternatives[distributor],outcome[-1]["global_reward"])
        self.records.append((distributor,alternatives))
        return outcome


def compare(path,seed):
    ck = torch.load(path/"c_rnn_full.pt",map_location="cpu")
    c = r.Config(**ck["config"])
    env = PairedEnvironment(c,r.CustomerData(c,None,seed),seed+100)
    env.records = []
    agent = r.Trainer(env,c,True,seed)
    agent.net.load_state_dict(ck["model"])
    m = r.evaluate(env,agent,episodes=3)
    chosen,y = zip(*env.records)
    y = np.array(y)
    gain = y.max(1)-y[np.arange(len(y)),chosen]
    wins = np.isclose(y,y.max(1,keepdims=True),atol=1e-6,rtol=0)
    unique = wins.sum(axis=1)==1
    return dict(seed=seed,chosen=m["selection_counts"],unique_wins=wins[unique].sum(0).tolist(),
                ties=int(sum(~unique)),days_below_best=int(sum(gain>1e-6)),mean_gap=float(gain.mean()))


if __name__=="__main__":
    torch.set_num_threads(1)
    for folder in ("v10","v10_zero"):
        root = Path("outputs")/folder
        results = [compare(root/f"{s}_100_30",s) for s in (7,11,13)]
        print(folder,results)
        (root/"choices.json").write_text(json.dumps(results,indent=2))
