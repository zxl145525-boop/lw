"""One-step, paired action audit. Cost coefficients do not affect transitions."""
import copy
import json
from pathlib import Path
import numpy as np
import reproduce_deng2025 as r
from run_v4 import synthetic_data


def audit(market, seed=7, minutes=1):
    cfg = r.Config()
    env = r.PaperEnv(cfg, synthetic_data(cfg, seed, minutes), seed, market)
    env.reset()
    states = []
    for day in range(cfg.days):
        actions = []
        for production in range(11):
            choices = []
            for tier in range(3):
                info = copy.deepcopy(env).step(production, tier)[-1]
                assert np.isclose(info["inventory_before_production"] +
                                  info["effective_production"], info["sold"] + info["ending_inventory"])
                choices.append([info["b_gamma"] - info["holding_cost"] + info["alpha"],
                                2 * info["price"] * info["V"], info["epsilon"]])
            actions.append(choices)
        states.append(actions)
        env.step(9, day % 3)
    base, lost, costs = np.moveaxis(np.array(states), -1, 0)
    rows = []
    for eta in (.1, 0., -.01, -.05, -.1):
        for equal in (False, True):
            scores = base + eta * lost - (1. if equal else costs)
            # Maximise over production separately for each distributor.
            best = scores.max(axis=1)
            winners = np.isclose(best, best.max(axis=1, keepdims=True), atol=1e-7, rtol=0)
            unique = winners.sum(axis=1) == 1
            fixed = scores[:, 9, :]
            mask = np.isclose(fixed, fixed.max(axis=1, keepdims=True), atol=1e-7, rtol=0)
            single = mask.sum(axis=1) == 1
            rows.append(dict(market=market, eta=eta, equal_cost=equal,
                             fixed90_wins=mask[single].sum(axis=0).tolist(),
                             fixed90_ties=int((~single).sum()),
                             unique_wins=winners[unique].sum(axis=0).tolist(),
                             ties=int((~unique).sum()), days=cfg.days))
    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=int, default=1)
    minutes = parser.parse_args().minutes
    output = Path("outputs/v4") / ("action_audit.json" if minutes == 1 else f"travel_{minutes}.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    rows = audit("I", minutes=minutes) + audit("II", minutes=minutes)
    output.write_text(json.dumps(dict(seed=7, synthetic=True, minutes=minutes, rows=rows), indent=2))
    for row in rows:
        print(*row.values())
