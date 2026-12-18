"""Paired LPB counterfactuals with a fixed two-day continuation."""
import copy
import json
from pathlib import Path
import numpy as np
import reproduce_deng2025 as r
from run_v4 import synthetic_data


def probe(seed):
    cfg = r.Config(run_mode="calibrated", lost_sales_rate=-.1)
    data = synthetic_data(cfg, seed, 4)
    env = r.PaperEnv(cfg, data, seed + 6000, "train")
    features, returns = [], []
    for month in range(12):
        obs = env.reset()
        for day in range(cfg.days - 2):
            features.append([*obs, min(1., env.current_price / 2)])
            row = []
            for tier in range(3):
                branch = copy.deepcopy(env)
                rewards = [branch.step(9, action)[-1]["global_reward"]
                           for action in (tier, 1, 1)]
                row.append([rewards[0], np.dot(rewards, [1., cfg.gamma, cfg.gamma**2])])
            returns.append(row)
            obs = env.step(9, (day + month) % 3)[0]
    x = np.array(features)
    split = 8 * (cfg.days - 2)
    result = {}
    for index, name in enumerate(("one_day", "three_day")):
        y = np.array(returns)[:, :, index]
        train, test = y[:split], y[split:]
        fixed = train.mean(axis=0).argmax()
        best = test.argmax(axis=1)
        report = {"best_fixed": int(fixed), "test_mean_by_tier": test.mean(axis=0).tolist(),
                  "hindsight_wins": np.bincount(best, minlength=3).tolist()}
        for mode, cols in (("previous", [0, 1, 2]), ("today", [0, 3, 2])):
            z = x[:, cols] / np.maximum(x[:split, cols].std(axis=0), 1e-6)
            distances = ((z[split:, None] - z[None, :split]) ** 2).sum(axis=2)
            neighbors = distances.argsort(axis=1)[:, :15]
            choices = train[neighbors].mean(axis=1).argmax(axis=1)
            report[mode] = {"counts": np.bincount(choices, minlength=3).tolist(),
                            "gain_over_fixed": float((test[np.arange(len(test)), choices] - test[:, fixed]).mean())}
        result[name] = report
    return result


if __name__ == "__main__":
    out = Path("outputs/v5")
    out.mkdir(parents=True, exist_ok=True)
    results = {seed: probe(seed) for seed in (7, 11, 13)}
    (out / "observation_probe.json").write_text(json.dumps(results, indent=2))
    print(results)
