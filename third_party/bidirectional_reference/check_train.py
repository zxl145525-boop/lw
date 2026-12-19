"""Replay each saved policy on paired 30-day markets and audit the accounts."""
import argparse
import csv

import numpy as np
import torch

import config as c
from algo import rollout
from env import Market
from model import CRNN

equal = np.testing.assert_array_equal
close = np.testing.assert_allclose


def audit_model(path, method, seed, rows):
    # Recreate the original initialization and check sender vs receiver conventions.
    torch.manual_seed(seed)
    net = CRNN(method).eval()
    expected = (method in ("both", "d2p"), method in ("both", "p2d"))
    equal(net.channel.flatten().numpy(), expected)
    if c.TRAIN_OFFSET:
        net.load_state_dict(torch.load(c.ROOT.parent / path.name, weights_only=True))
    before = [head.weight.detach().clone() for head in net.sender]
    net.load_state_dict(torch.load(path, weights_only=True))
    equal(net.channel.flatten().numpy(), expected)
    for i, key in enumerate(("grad_prod", "grad_select")):
        enabled = expected[1-i]
        assert (rows[key] > 0).all() if enabled else (rows[key] == 0).all()
        assert (not torch.equal(before[i], net.sender[i].weight)) == enabled
    return net


def audit_month(market, actions, test):
    """Recompute sales, Eq. 20 depletion time and all four costs without Market.step."""
    m, d = actions.transpose(2, 0, 1)
    equal(m[0], 0)
    assert np.all((m >= 0) & (m <= c.MAX_PROD)) and np.all((d >= 0) & (d < 2))
    sold = np.empty_like(m)
    stock = np.empty_like(m)
    available = c.INITIAL
    for t in range(c.MONTH):
        available = available + m[t]
        assert np.all(available <= c.STORAGE)
        sold[t] = np.minimum(np.minimum(available, market.orders[t]), np.asarray(c.CAPACITY)[d[t]])
        available = stock[t] = available - sold[t]
    # Sort requested slots. The last delivery occurs at the sold-th request.
    when = np.sort(np.where(market.customers, np.arange(1, c.SLOTS+1), c.SLOTS+1))
    last = np.take_along_axis(when, (sold-1)[..., None], axis=-1)[..., 0]
    idle = (stock == 0) * (c.SLOTS - np.where(sold > 0, last, 0))
    revenue = (market.price * sold).sum(0)
    costs = dict(production=(market.price * m * c.PROD_RATE).sum(0),
                 dispatch=c.DISPATCH * (d+1).sum(0),
                 lost=(market.price * idle * c.LOST).sum(0),
                 holding=(c.HOLD * np.exp(stock - c.THRESHOLD * c.STORAGE)).sum(0))
    net = revenue - sum(costs.values())
    close(net, test["net"], atol=1e-9)
    close(net + revenue, test["reward"], atol=1e-9)
    close(costs["holding"], test["holding"])
    equal(idle.sum(0), test["idle"])
    equal(sold.sum(0), test["sold"])
    equal(market.orders.sum(0), test["orders"])
    close(market.price.mean(0), test["price"])
    close(stock.mean(0), test["inventory"])
    equal(test["orders"] - test["sold"], test["shortage"])
    close(test["sold"] / test["orders"], test["fill"])
    n1, n2 = (d == 0).sum(0), (d == 1).sum(0)
    equal(n1, test["days1"])
    equal(n2, test["days2"])
    equal(n1+n2, c.MONTH)
    for key, (a, b) in c.WEIGHTS.items():
        close(n1**a * n2**b / (c.MONTH/2)**(a+b), test[key])
    return dict(revenue=revenue.mean(), **{k: v.mean() for k, v in costs.items()}, net=net.mean())


def audit(scene, seed, methods):
    test_seed = seed + c.TEST_OFFSET
    market = Market(scene, c.EVAL_EPISODES, np.random.default_rng(test_seed), c.MONTH)
    ledger, differences, policies = [], [], {}
    for method in methods:
        prefix = c.ROOT / f"{scene}_{seed}_{method}"
        rows = np.genfromtxt(prefix.with_suffix(".csv"), delimiter=",", names=True)
        equal(rows["step"], np.arange(1, c.UPDATES+1))
        equal(rows["episodes"], c.BATCH * rows["step"])
        for key in rows.dtype.names:
            assert np.isfinite(rows[key]).all(), (prefix, key)
        frac = np.minimum(1., (rows["step"]-1) / (c.UPDATES*c.DECAY_FRACTION))
        close(rows["epsilon"], c.EPS_START + frac*(c.EPS_END-c.EPS_START))
        close(rows["days1"] + rows["days2"], c.DAYS)
        close(rows["orders"] - rows["sold"], rows["shortage"], atol=1e-10)
        if policies:
            for key in ("orders", "price", "epsilon"):
                equal(reference[key], rows[key])
        else:
            reference = rows
        net = audit_model(prefix.with_suffix(".pt"), method, seed, rows)
        trajectory, test = rollout(net, scene, c.EVAL_EPISODES, np.random.default_rng(test_seed),
                                   days=c.MONTH)
        actions = policies[method] = trajectory[2].numpy()
        with np.load(prefix.with_suffix(".npz")) as saved:
            equal(actions, saved["actions"])
            for key, values in test.items():
                assert values.shape == (c.EVAL_EPISODES,) and np.isfinite(values).all()
                close(values, saved[key])
            for key in ("net", "reward", "inventory", "fill", "psi"):
                train = saved["train_" + key]
                assert train.shape == (c.UPDATES, c.BATCH)
                close(train.mean(1), rows[key])
        ledger.append(dict(scene=scene, seed=seed, method=method,
                           **audit_month(market, actions, test)))
        print(prefix.name, "net %.3f psi %.4f max_grad %.3f" %
              (test["net"].mean(), test["psi"].mean(), rows["grad_total"].max()))
    if "both" in policies:
        for method, acts in policies.items():
            if method != "both":
                p, d = (acts != policies["both"]).sum(axis=(0, 1))
                differences.append(dict(scene=scene, seed=seed, method=method,
                                        production=p, selection=d, total=c.MONTH*c.EVAL_EPISODES))
    return ledger, differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=c.SCENARIOS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+", choices=c.CHANNELS)
    parser.add_argument("--monthly", action="store_true")
    args = parser.parse_args()
    if args.monthly:
        c.monthly_phase()
    torch.set_num_threads(c.THREADS)
    torch.use_deterministic_algorithms(True)
    ledger, decisions = [], []
    for scene in ([args.scene] if args.scene else c.SCENARIOS):
        for seed in args.seeds or c.SCENE_SEEDS[scene]:
            costs, diffs = audit(scene, seed, args.methods or c.METHODS[scene])
            ledger.extend(costs)
            decisions.extend(diffs)
    for name, rows in (("ledger", ledger), ("decisions", decisions)):
        if rows:
            with (c.ROOT / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    print(f"Gate 4 passed for {len(ledger)} checkpoints and {len(decisions)} paired comparisons")


if __name__ == "__main__":
    main()
