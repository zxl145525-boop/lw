"""Out-of-sample 10-day check, 30-day drift and controlled message interventions."""
import argparse

import numpy as np
import torch

import config as c
from algo import rollout
from env import Market
from model import CRNN
from train import save_table


def evaluate(model, scene, seed, days, offset, **kw):
    rng = np.random.default_rng(seed + offset)
    return rollout(model, scene, c.EVAL_EPISODES, rng, days=days, **kw)


def windows(scene, seed, method, model, actions):
    # Split the *same* test month, including carried stock and recurrent states.
    market = Market(scene, c.EVAL_EPISODES, np.random.default_rng(seed+c.TEST_OFFSET), c.MONTH)
    profit = np.stack([market.step(a)[1]["net"] for a in actions])
    blocks = profit.reshape(3, 10, -1).sum(1).mean(1)
    _, short = evaluate(model, scene, seed, 10, c.SHORT_OFFSET)
    return dict(scene=scene, seed=seed, method=method, independent10=short["net"].mean(),
                first=blocks[0], middle=blocks[1], last=blocks[2])


def intervene(scene, seed, method, model, saved):
    # Recipients are indexed in (production, selection) order. Pair intervention
    # and clean-market randomness; do not mix up the two realizations of state.
    z = Market(scene, c.EVAL_EPISODES, np.random.default_rng(seed+c.TEST_OFFSET), c.MONTH)
    for recipient, direction in enumerate(("d2p", "p2d")):
        eligible = (z.quotes[:-1, :, recipient] == .5).mean()
        repeats = c.SHUFFLES if method == "both" else 1
        for conditional in (False, True):
            for trial in range(repeats):
                def run(direct):
                    prng = np.random.default_rng([seed, trial, recipient, 12345])
                    return evaluate(model, scene, seed, c.MONTH, c.TEST_OFFSET, recipient=recipient,
                                    shuffle_rng=prng, direct=direct, conditional=conditional)

                fixed, f = run(True)
                perturbed, p = run(False)
                np.testing.assert_array_equal(fixed[2].numpy(), saved["actions"])
                np.testing.assert_allclose(f["net"], saved["net"])
                if method == "none":
                    np.testing.assert_array_equal(perturbed[2].numpy(), saved["actions"])
                    assert f["changed"].sum() == 0
                rate = f["changed"].mean() / (eligible if conditional else 1.)
                assert 0 <= rate <= 1 and np.isfinite(p["net"]).all()
                yield dict(scene=scene, seed=seed, method=method, direction=direction,
                           scope="sender_informed" if conditional else "all", trial=trial,
                           changed=rate, clean=f["net"].mean(), shuffled=p["net"].mean(),
                           drop=(f["net"]-p["net"]).mean(), fill=p["fill"].mean(),
                           psi=p["psi"].mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monthly", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--scene", choices=c.SCENARIOS)
    args = parser.parse_args()
    if args.monthly:
        c.monthly_phase()
    torch.set_num_threads(c.THREADS)
    torch.use_deterministic_algorithms(True)
    for scene in ([args.scene] if args.scene else c.SCENARIOS):
        for seed in args.seeds or c.SCENE_SEEDS[scene]:
            rows, probes = [], []
            for method in c.METHODS[scene]:
                name = c.ROOT / f"{scene}_{seed}_{method}"
                model = CRNN(method).eval()
                model.load_state_dict(torch.load(name.with_suffix(".pt"), weights_only=True))
                with np.load(name.with_suffix(".npz")) as saved:
                    row = windows(scene, seed, method, model, saved["actions"])
                    np.testing.assert_allclose(sum(row[k] for k in ("first","middle","last")),
                                               saved["net"].mean())
                    rows.append(row)
                    if method in ("both", "none"):
                        probes.extend(intervene(scene, seed, method, model, saved))
            save_table(c.ROOT / f"{scene}_{seed}_windows.csv", rows)
            save_table(c.ROOT / f"{scene}_{seed}_probes.csv", probes)
            print(scene, seed, "checked window totals and", len(probes), "interventions", flush=True)


if __name__ == "__main__":
    main()
