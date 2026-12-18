# -*- coding: utf-8 -*-
"""Item 6: multi-seed repeated experiments for the Deng2025 reproduction.

For each seed, trains communication-enabled and communication-disabled agents
and records reward / Jain fairness / welfare / operational metrics.  Aggregates
mean and std across seeds so the paper's "multiple rounds of simulation" claim
(Eq.14 validation) can be checked for stability.

Small-sample by default via --fast + --episodes; use full settings for real runs.
Writes outputs/multiseed_results.json.
"""
from __future__ import annotations

import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent / "reproduce_deng2025.py"
OUT = ROOT / "outputs"


def run_one(py, seed, comm, fast, episodes, eval_episodes, run_mode):
    tag = "c" if comm else "i"
    mode_dir = OUT / run_mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    ck = mode_dir / f"ms_s{seed}_{tag}.pt"
    cmd = [str(py), str(SRC), "--mode", "train",
           "--episodes", str(episodes), "--eval-episodes", str(eval_episodes),
           "--seed", str(seed), "--output-checkpoint", str(ck),
           "--run-mode", run_mode,
           "--communication" if comm else "--no-communication"]
    if fast:
        cmd.append("--fast")
    print("[run] " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:], file=sys.stderr)
        return None
    # evaluate this checkpoint into a seed-specific json
    ec = [str(py), str(SRC), "--mode", "evaluate", "--checkpoint", str(ck),
          "--seed", str(seed), "--eval-episodes", str(eval_episodes),
          "--run-mode", run_mode]
    if fast:
        ec.append("--fast")
    r2 = subprocess.run(ec, cwd=str(ROOT), capture_output=True, text=True)
    if r2.returncode != 0:
        print(r2.stdout[-1500:], r2.stderr[-1500:], file=sys.stderr)
        return None
    # evaluation_results.json was overwritten by this seed; snapshot it
    ev = json.loads((mode_dir / "evaluation_results.json").read_text(encoding="utf-8"))
    log = []
    lp = ck.with_name(ck.stem + "_training_log.json")
    if lp.exists():
        log = json.loads(lp.read_text(encoding="utf-8"))
    return {"evaluation": ev, "training_log": log}


def aggregate(rows, key):
    vals = [r[key] for r in rows if key in r and isinstance(r[key], (int, float))]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    return {"mean": m, "std": var ** 0.5, "n": len(vals), "values": vals}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="7,11")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--eval-episodes", type=int, default=3)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--run-mode", choices=["strict", "calibrated"], default="strict",
                    help="propagated to every train/evaluate subprocess; results kept per-mode")
    ap.add_argument("--python", default=None, help="path to python executable")
    args = ap.parse_args()
    py = args.python or (ROOT.parent / "Deng2025复现_整合改良版" / ".venv" / "Scripts" / "python.exe")
    if not Path(py).exists():
        py = sys.executable
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    OUT.mkdir(exist_ok=True)

    results = {"seeds": seeds, "fast": args.fast, "run_mode": args.run_mode,
               "data_provenance": ("strict paper structure on SYNTHETIC DATA / proxy parameters"
                                   if args.run_mode == "strict" else
                                   "CALIBRATED mode on SYNTHETIC DATA - NOT paper results"),
               "episodes": args.episodes, "eval_episodes": args.eval_episodes,
               "settings": {}}
    for comm, label in ((True, "communication_enabled"), (False, "communication_disabled")):
        per_seed = []
        for s in seeds:
            got = run_one(py, s, comm, args.fast, args.episodes, args.eval_episodes, args.run_mode)
            if got is None:
                continue
            ev = got["evaluation"]
            per_seed.append({
                "seed": s,
                "mean_global_reward": ev.get("mean_global_reward"),
                "jain_aggregate": ev.get("jain_fairness_aggregate"),
                "jain_mean": ev.get("jain_fairness_mean"),
                "mean_production": ev.get("mean_production"),
                "mean_sales": ev.get("mean_sales"),
                "mean_inventory": ev.get("mean_inventory"),
                "mean_opportunity_cost": ev.get("mean_opportunity_cost"),
                "n_train_episodes": len(got["training_log"]),
            })
        results["settings"][label] = {
            "per_seed": per_seed,
            "summary": {
                k: aggregate(per_seed, k) for k in
                ("mean_global_reward", "jain_aggregate", "jain_mean",
                 "mean_production", "mean_sales", "mean_inventory", "mean_opportunity_cost")
            },
        }
    mode_dir = OUT / args.run_mode; mode_dir.mkdir(parents=True, exist_ok=True)
    p = mode_dir / "multiseed_results.json"
    p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.run_mode == "strict":
        import shutil as _sh
        _sh.copy2(p, OUT / "multiseed_results.json")  # backward compat
    print(json.dumps({"output": str(p),
                      "enabled_reward": results["settings"]["communication_enabled"]["summary"]["mean_global_reward"],
                      "disabled_reward": results["settings"]["communication_disabled"]["summary"]["mean_global_reward"]},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
