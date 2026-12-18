"""Evaluate whether each candidate environment gives all distributors a real state advantage."""
import argparse
import json
from pathlib import Path
import numpy as np
from run_v19 import settings, r, DATA_SEED


def load_config(path):
    cfg = settings()
    values = json.loads(Path(path).read_text(encoding='utf-8'))
    for key, value in values.items():
        if hasattr(cfg, key) or key in ('environment_mode', 'service_noise', 'distributor_kappa'):
            setattr(cfg, key, tuple(value) if key in ('distributor_kappa', 'private_obs_noise') else value)
    cfg.chart_market = True
    cfg.strict_paper = True
    return cfg


def evaluate(config_path, output):
    cfg = load_config(config_path)
    rows = []
    for market in ('train', 'I', 'II'):
        data = r.CustomerData(cfg, None, DATA_SEED)
        for state_id, (inventory_fraction, production, day) in enumerate(
                ((0.1, 3, 5), (0.5, 5, 10), (0.9, 8, 20))):
            values = []
            for distributor in range(3):
                rewards = []
                for repeat in range(100):
                    env = r.PaperEnv(cfg, data, 70000 + state_id * 1000 + repeat, market)
                    env.day = day
                    env.current_price = env._price(day)
                    env.inventory = cfg.max_inventory * inventory_fraction
                    _, _, _, info = env.step(production, distributor)
                    rewards.append(float(info['global_reward']))
                values.append(rewards)
            means = np.asarray([np.mean(x) for x in values])
            rows.append(dict(market=market, state_id=state_id,
                             inventory_fraction=inventory_fraction, production=production,
                             day=day, mean_reward=means.tolist(),
                             std_reward=[float(np.std(x, ddof=1)) for x in values],
                             best=int(np.argmax(means)),
                             best_gap=float(np.max(means)-np.partition(means, -2)[-2])))
    result = dict(config=config_path, environment_mode=cfg.environment_mode, rows=rows)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    evaluate(args.config, args.output)
