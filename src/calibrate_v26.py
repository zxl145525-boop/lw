"""Repeat Algorithm 2 on the environment actually used by the V23 trainer."""
import json
from pathlib import Path
from calibrate_v7 import optimise, score
from run_v19 import settings


def main():
    cfg = settings()
    old = {}
    params = {}
    trials = {}
    for tier, name in enumerate(('GA', 'ACO')):
        old[name] = score(tier, {}, cfg)[0]
        best, history = optimise(tier, cfg)
        trials[name] = history
        params.update(best)
    tabu = {size: score(2, {'ts_tabu_size': size}, cfg)[0] for size in (3, 8, 12, 20)}
    report = dict(params=params, baseline=old, trials=trials, tabu_scores=tabu,
                  market='synthetic train', calibration_customer_seed=31,
                  route_seed=301, production_action=8, initial_inventory=cfg.initial_inventory)
    path = Path('outputs/v26/route_calibration.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(old, {name:max(row['mean_reward'] for row in rows) for name,rows in trials.items()}, tabu, params)


if __name__ == '__main__':
    main()
