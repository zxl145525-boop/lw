"""Run paired CPU jobs, saving per-episode training metrics and greedy evaluation."""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch

import config as c
from algo import Learner, rollout


def save_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def train(scene, seed, comm, root):
    start = time.perf_counter()
    training_seed = seed + c.TRAIN_OFFSET
    random.seed(training_seed)
    np.random.seed(training_seed)
    torch.manual_seed(training_seed)
    torch.set_num_threads(c.THREADS)
    torch.use_deterministic_algorithms(True)
    market, policy, replay = map(np.random.default_rng, np.random.SeedSequence(training_seed).spawn(3))
    learner = Learner(comm)
    name = f"{scene}_{seed}_{comm}"
    if c.TRAIN_OFFSET:
        original = c.ROOT.parent / f"{name}.pt"
        if original.resolve() == (root / f"{name}.pt").resolve():
            raise ValueError("monthly results must not overwrite the original checkpoints")
        learner.net.load_state_dict(torch.load(original, weights_only=True))
        learner.target.load_state_dict(learner.net.state_dict())
    rows, metrics = [], []
    for step in range(1, c.UPDATES + 1):
        frac = min(1., (step - 1) / (c.UPDATES * c.DECAY_FRACTION))
        epsilon = c.EPS_START + frac * (c.EPS_END - c.EPS_START)
        batch, data = rollout(learner.net, scene, c.BATCH, market, policy, epsilon)
        diagnostics = learner.update(batch, replay, step)
        metrics.append(data)
        rows.append(dict(step=step, episodes=step*c.BATCH, epsilon=epsilon,
                         **{k: v.mean() for k, v in data.items()}, **diagnostics))
        if step % 150 == 0 or step == c.UPDATES:
            print(name, step, "net %.2f loss %.4f grad %.5f %.5f" %
                  tuple(rows[-1][k] for k in ("net", "loss", "grad_prod", "grad_select")), flush=True)
    net = learner.net.eval()
    trajectory, test = rollout(net, scene, c.EVAL_EPISODES, np.random.default_rng(seed + c.TEST_OFFSET),
                               days=c.MONTH)
    save_table(root / f"{name}.csv", rows)
    np.savez_compressed(root / f"{name}.npz", **{"train_"+k: np.stack([d[k] for d in metrics])
                        for k in ("net", "reward", "inventory", "fill", "psi")},
                        actions=trajectory[2].numpy().astype(np.int8), **test)
    torch.save(net.state_dict(), root / f"{name}.pt")
    print(name, "eval", {k: round(float(v.mean()), 3) for k, v in test.items()},
          "seconds", round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=c.SCENARIOS)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--methods", choices=c.CHANNELS, nargs="+")
    parser.add_argument("--monthly", action="store_true", help="continue 10-day models on 30-day episodes")
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.monthly:
        c.monthly_phase()
    args.root = args.root or c.ROOT
    args.root.mkdir(parents=True, exist_ok=True)
    for scene in ([args.scene] if args.scene else c.SCENARIOS):
        for seed in args.seeds or c.SCENE_SEEDS[scene]:
            for comm in args.methods or c.METHODS[scene]:
                train(scene, seed, comm, args.root)
