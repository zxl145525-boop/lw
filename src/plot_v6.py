"""Plot observed V6 series without smoothing or dropping seeds."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from report_v6 import REF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matched", action="store_true")
    ap.add_argument("--v7", action="store_true")
    ap.add_argument("--v8", action="store_true")
    ap.add_argument("--v9", choices=["history","smooth"])
    ap.add_argument("--v10",choices=["warm","zero"])
    ap.add_argument("--single-kappa",action="store_true")
    args = ap.parse_args()
    if args.single_kappa and not args.v8:
        ap.error("--single-kappa requires --v8")
    matched = args.matched or args.v7
    version = "V7" if args.v7 else "V6"
    root = Path("outputs/v7" if args.v7 else "outputs/v6_matched" if matched else "outputs/v6")
    if args.v8:
        version, root, matched = "V8", Path("outputs/v8"), True
        if args.single_kappa:
            version, root = "V8 single kappa", Path("outputs/v8_single")
    if args.v9:
        version, matched = "V9 " + args.v9, True
        root = Path("outputs/v9" if args.v9=="history" else "outputs/v9_smooth")
    if args.v10:
        version, matched = "V10 " + args.v10, True
        root = Path("outputs/v10" if args.v10=="warm" else "outputs/v10_zero")
    runs = [json.loads((root / f"{seed}_100_30/full_reproduction_results.json").read_text())
            for seed in (7, 11, 13)]
    models = ["communication_disabled", "communication_enabled"]
    colors = ["#236398", "#be4939"]
    names = ["IDQN", "DIAL"]
    fig, grid = plt.subplots(4, 2, figsize=(12, 14), layout="constrained")
    ax = grid.ravel()
    fig.suptitle(f"Deng 2025   /   {version} synthetic replication   /   " +
                 ("matched update counts" if matched else "baseline"), fontsize=16)
    daily = ["production", "sales", "inventory", "opportunity_cost"]
    for j, key in enumerate(models):
        series = np.array([[item["reward"] for item in d[key]["training_log"]] for d in runs])
        x = np.arange(1, 101)
        avg, std = series.mean(0), series.std(0)
        ax[0].plot(x, avg, label=names[j], color=colors[j], lw=1.5)
        ax[0].fill_between(x, avg-std, avg+std, color=colors[j], alpha=.13)
        for k, field in enumerate(daily, 2):
            data = np.array([d[key]["daily_metrics"][field] for d in runs]).reshape(-1,30)
            if field == "opportunity_cost":
                data = np.abs(data)
            ax[k].plot(range(1,31), data.mean(0), color=colors[j], label=names[j])
        for k, market in enumerate(REF, 6):
            y = np.mean([[row["monthly_welfare_mean"] for row in d[key]["welfare_scenarios"]
                          if row["market"] == market] for d in runs], axis=0)
            x = np.arange(1,8)
            ax[k].plot(x, np.array(REF[market])[:,j], "--", color=colors[j], label=names[j]+" paper")
            ax[k].plot(x + (j-.5)*.09, y, "o", color=colors[j], label=names[j]+" "+version)
            ax[k].set_ylim(-.05, 1.05)
            ax[k].set_title("Table 1   /   Market "+market+"   /   monthly welfare proxy")
            ax[k].set_xlabel("Scenario")
            ax[k].legend(ncol=2, fontsize=8)
    ax[0].set_title("Training reward   /   mean and SD across 3 seeds")
    ax[0].set_xlabel("Episode")
    ax[0].legend()
    samples = [np.concatenate([d["baselines"][name]["values"] for d in runs])
               for name in ("static","random")]
    samples += [np.concatenate([d[key]["episode_fairness"] for d in runs]) for key in models]
    ax[1].boxplot(samples)
    ax[1].set_xticks([1,2,3,4], ["Static","Random",*names])
    ax[1].set_ylim(.28,1.05)
    ax[1].set_title("Jain index   /   90 evaluation months")
    for i, name in enumerate(["Requested production", "Sales", "Closing inventory",
                              "Opportunity cost magnitude"], 2):
        ax[i].set_title(name+"   /   daily mean")
        ax[i].set_xlabel("Day")
    for panel in ax:
        panel.grid(axis="y", alpha=.18)
        panel.spines[["top","right"]].set_visible(False)
    fig.savefig(root / "comparison.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
