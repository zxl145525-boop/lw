"""Evaluate V23 checkpoints on identical fixed market streams.

The training seed selects the checkpoint. The evaluation seed selects the
external price and demand stream. This keeps DIAL and IDQN paired.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from run_v23 import settings, r, DATA_SEED, welfare_audit
from run_v11 import evaluate


def load_checkpoint(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    cfg = settings()
    for key, value in saved['config'].items():
        if hasattr(cfg, key):
            if key == 'per_distributor_costs' and isinstance(value, list):
                value = tuple(value)
            setattr(cfg, key, value)
    data = r.CustomerData(cfg, None, saved.get('data_seed', DATA_SEED))
    trainer = r.Trainer(r.PaperEnv(cfg, data, saved['seed'] + 50000), cfg,
                        saved['communication'], saved['seed'])
    trainer.net.load_state_dict(saved['model'])
    trainer.net.eval()
    return saved, trainer


def run(root, variants, checkpoints, eval_seeds, episodes):
    root = Path(root)
    result = {'eval_seeds': eval_seeds, 'episodes': episodes, 'variants': {}}
    for variant in variants:
        result['variants'][variant] = {}
        for seed in checkpoints:
            result['variants'][variant][str(seed)] = {}
            for model in ('idqn', 'dial'):
                ck = root / variant / str(seed) / model / 'policy.pt'
                saved, trainer = load_checkpoint(ck)
                by_market = {}
                for market in ('train', 'I', 'II'):
                    runs = []
                    for eval_seed in eval_seeds:
                        metrics = evaluate(trainer, eval_seed, market, episodes)
                        runs.append(welfare_audit(metrics))
                    by_market[market] = {
                        'rewards': [x['mean_global_reward'] for x in runs],
                        'reward_mean': float(np.mean([x['mean_global_reward'] for x in runs])),
                        'welfare_mean': np.mean([x['welfare_audit']['legacy_clipped'] for x in runs], axis=0).tolist(),
                        'welfare_unbounded_mean': np.mean([x['welfare_audit']['unbounded'] for x in runs], axis=0).tolist(),
                        'coverage_fraction': float(np.mean([x['covered'] / episodes for x in runs])),
                        'selection_counts': [x['selection_counts'] for x in runs],
                        'episode_counts': [x['welfare_audit']['episode_counts'] for x in runs],
                    }
                result['variants'][variant][str(seed)][model] = by_market
    destination = root / 'fixed_eval_v23.json'
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='outputs/v23')
    parser.add_argument('--variant', nargs='+', default=['replay', 'refresh'])
    parser.add_argument('--seed', nargs='+', type=int, default=[7, 13])
    parser.add_argument('--eval-seed', nargs='+', type=int, default=[101, 103, 107])
    parser.add_argument('--episodes', type=int, default=30)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('episodes must be positive')
    run(args.root, args.variant, args.seed, args.eval_seed, args.episodes)
