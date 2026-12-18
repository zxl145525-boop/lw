"""Run the paired V25 collapse matrix with identical budgets and seeds."""
import argparse
from pathlib import Path
from run_v23 import run


SEEDS = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--evaluations', type=int, default=30)
    parser.add_argument('--threshold', nargs='+', type=float, default=[0.0, 0.1])
    parser.add_argument('--output', default='outputs/v25_matrix')
    args = parser.parse_args()
    if args.episodes < 1 or args.evaluations < 1:
        parser.error('episodes and evaluations must be positive')
    root = Path(args.output)
    for threshold in args.threshold:
        label = f'threshold_{threshold:g}'
        for seed in args.seed:
            for model in ('idqn', 'dial'):
                run(seed=seed, model=model, episodes=args.episodes,
                    evaluations=args.evaluations, window=7, refresh=True,
                    q_tie_threshold=threshold, output=str(root/label))


if __name__ == '__main__':
    main()
