"""Use independent training seeds as the statistical units, never months or shuffles."""
import argparse
import csv
from itertools import product

import numpy as np

import config as c


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (c.ROOT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def exact_p(d):
    signs = np.array(list(product((-1, 1), repeat=len(d))))
    return (np.abs(signs @ d) >= abs(d.sum()) - 1e-9).mean()


def seed_results(scene, seed):
    base = c.ROOT / f"{scene}_{seed}"
    windows = {r["method"]: r for r in read(f"{base}_windows.csv")}
    rows = []
    for method in c.METHODS[scene]:
        with np.load(f"{base}_{method}.npz") as a:
            stats = {k: a[k].mean() for k in a.files if k != "actions" and not k.startswith("train_")}
            stats["excluded"] = (a["psi"] == 0).mean()
            stats["imbalance"] = np.abs(a["days1"]-a["days2"]).mean()
            # Does large capacity tend to be deployed on high-demand days?
            # Day 0 has no prior message. Demand is discrete with disjoint ranges.
            if scene == "Fluctuating":
                from env import Market
                e = Market(scene, c.EVAL_EPISODES, np.random.default_rng(seed+c.TEST_OFFSET), c.MONTH)
                large = a["actions"][1:,:,1]
                high = e.orders[1:] > c.BASE_DEMAND
                stats.update(large_high=large[high].mean(), large_low=large[~high].mean())
            for key in ("independent10", "first", "middle", "last"):
                stats[key] = float(windows[method][key])
            np.testing.assert_allclose(stats["net"], sum(stats[k] for k in ("first","middle","last")))
            rows.append(dict(scene=scene, seed=seed, method=method, **stats))
    return rows


def probes(scene, seed):
    raw = read(c.ROOT / f"{scene}_{seed}_probes.csv")
    for scope, direction in product(("all", "sender_informed"), ("p2d", "d2p")):
        subset = [r for r in raw if r["scope"] == scope and r["direction"] == direction]
        ctrl = [r for r in subset if r["method"] == "none"]
        assert len(ctrl) == 1 and all(float(ctrl[0][k]) == 0 for k in ("changed","drop"))
        treated = [r for r in subset if r["method"] == "both"]
        assert len(treated) == c.SHUFFLES
        yield dict(scene=scene, seed=seed, scope=scope, direction=direction,
                   **{k: np.mean([float(r[k]) for r in treated])
                      for k in ("changed", "clean", "shuffled", "drop", "fill", "psi")})


def summarize(scene):
    runs, manip = [], []
    for seed in c.SCENE_SEEDS[scene]:
        runs.extend(seed_results(scene, seed))
        manip.extend(probes(scene, seed))
    save(f"{scene}_by_seed.csv", runs)
    save(f"{scene}_interventions.csv", manip)
    values = {m: {k: np.array([r[k] for r in runs if r["method"] == m])
                  for k in list(runs[0])[3:]} for m in c.METHODS[scene]}
    print(f"\n{scene}  held-out monthly means")
    print("method       net      SD  shortage   holding    stock    fill   days1   days2      psi   10d test")
    scores, tests = [], []
    for m, data in values.items():
        print(f"{m:6s} {data['net'].mean():9.2f} {data['net'].std(ddof=1):7.2f} " +
              " ".join(f"{data[k].mean():8.4f}" for k in
                       ("shortage","holding","inventory","fill","days1","days2","psi","independent10")))
        for key, v in data.items():
            scores.append(dict(scene=scene, method=m, metric=key, mean=v.mean(), sd=v.std(ddof=1)))
            if m != "both" and key in ("net", "independent10", "psi", "psi21", "psi12", "fill"):
                d = values["both"][key] - v
                tests.append(dict(scene=scene, reference=m, metric=key, delta=d.mean(),
                                  sd=d.std(ddof=1), wins=(d>0).sum(), n=len(d), paired_p=exact_p(d)))
    for k in ("net", "independent10", "psi"):
        rows = [r for r in tests if r["metric"] == k]
        print(k, "both minus", "  ".join(f"{r['reference']} {r['delta']:+.4f} "
              f"({r['wins']}/{r['n']} p={r['paired_p']:.5f})" for r in rows))
        if k == "net" and scene == "Fluctuating":
            print("Joint monthly net criterion", all(r["delta"] > 0 and r["paired_p"] < .05
                                                      for r in rows))
    for scope, direction in product(("all", "sender_informed"), ("p2d", "d2p")):
        sub = [r for r in manip if r["scope"] == scope and r["direction"] == direction]
        print(scope, direction, "direct change %.2f%%, profit loss %.2f" %
              (100*np.mean([r["changed"] for r in sub]), np.mean([r["drop"] for r in sub])))
    if scene == "Fluctuating":
        # Additional factorial contrast, not used to define the main criterion.
        d = values["both"]["net"] - values["p2d"]["net"] - values["d2p"]["net"] + values["none"]["net"]
        tests.append(dict(scene=scene, reference="p2d + d2p - none", metric="net_interaction",
                          delta=d.mean(), sd=d.std(ddof=1), wins=(d>0).sum(), n=len(d), paired_p=exact_p(d)))
        print("Exploratory net interaction %.3f, p=%.5f" % (d.mean(), exact_p(d)))
    return scores, tests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monthly", action="store_true")
    if parser.parse_args().monthly:
        c.monthly_phase()
    scores, tests = [], []
    for scene in c.SCENARIOS:
        table, paired = summarize(scene)
        scores.extend(table)
        tests.extend(paired)
    save("comparison.csv", scores)
    save("paired.csv", tests)
