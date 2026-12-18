"""V7 training uses only the frozen calibration and training-market audit."""
import argparse
import json
import torch
from calibrate_v7 import ROOT, config, r


def choose(rows):
    # Prefer the predeclared cost setting. If it fails coverage, use the
    # closest feasible high-to-low cost hypothesis, never validation scores.
    eligible = [x for x in rows if x["passes"] and x["eta"]<0
                and x["costs"][0]>x["costs"][1]>x["costs"][2]]
    def distance(x):
        return abs(x["eta"]+.01)/.01 + sum(abs(v-b) for v,b in zip(x["costs"],(3,2,1)))
    return min(eligible,key=distance) if eligible else next(
        x for x in rows if x["eta"]==-.01 and x["costs"]==[3,2,1])


def frozen_config():
    params = json.loads((ROOT/"calibration.json").read_text())["params"]
    setting = choose(json.loads((ROOT/"audit.json").read_text()))
    cfg = config(params)
    cfg.lost_sales_rate = setting["eta"]
    cfg.per_distributor_costs = tuple(c/(i+1) for i,c in enumerate(setting["costs"]))
    cfg.dial_replay_steps_per_episode = cfg.days-1
    return cfg, params, setting


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--v8", action="store_true", help="Appendix routing on frozen V7 data and costs")
    ap.add_argument("--single-kappa",action="store_true",help="V8 sensitivity only, deployment costs 1/2/3")
    args = ap.parse_args()
    if args.single_kappa and not args.v8:
        ap.error("--single-kappa requires --v8")
    torch.set_num_threads(1)
    r.seed_all(args.seed)
    cfg, params, setting = frozen_config()
    cfg.appendix_routing = args.v8
    data = r.CustomerData(cfg,None,args.seed)
    out = (ROOT.with_name("v8") if args.v8 else ROOT) / f"{args.seed}_100_30"
    if args.single_kappa:
        cfg.per_distributor_costs = None
        cfg.deployment_unit_cost = 1.
        out = ROOT.with_name("v8_single") / out.name
        setting = dict(eta=cfg.lost_sales_rate,costs=[1,2,3],source="single kappa sensitivity")
    out.mkdir(exist_ok=True,parents=True)
    (out/"inputs.json").write_text(json.dumps(dict(setting=setting,params=params,appendix_routing=cfg.appendix_routing,
        provenance="Chart estimates and synthetic customer allocations",
        base_mean=data.mean.tolist(),group=data.group.tolist(),elasticity=data.elasticity.tolist()),indent=2))
    result = r.run_full_reproduction(cfg,data,args.seed,100,30,out)
    for model in ("communication_enabled","communication_disabled"):
        m = result[model]
        print(model,m["mean_global_reward"],m["selection_counts"])


if __name__ == "__main__":
    main()
