"""Independent scalar inventory and accounting checks against the batch simulator."""
import numpy as np
import config as c
from env import Market, welfare

rng = np.random.default_rng(c.SEEDS[0])
for ep in range(10):
    scene = ("Stable", "Fluctuating")[ep % 2]
    env = Market(scene, 1, rng)
    stock = c.INITIAL
    print(f"Episode {ep + 1} {scene}")
    for day in range(c.DAYS):
        obs, limit = env.observe()
        assert obs.shape == (1, 2, 6) and np.all((obs >= 0) & (obs <= 1))
        m = int(rng.integers(limit[0] + 1))
        d = int(rng.integers(len(c.CAPACITY)))
        reward, info = env.step(np.array([[m, d]]))
        row = {key: value.item() for key, value in info.items()}
        assert np.isfinite(list(row.values())).all()
        w, p = row["orders"], row["price"]
        assert w == sum(env.customers[day, 0])
        opening = stock + m
        allocation = [0] * len(c.CAPACITY)
        stock = opening
        idle = c.SLOTS if not stock else 0
        for t, request in enumerate(env.customers[day, 0], 1):
            if stock and request and allocation[d] < c.CAPACITY[d]:
                stock -= 1
                allocation[d] += 1
                if not stock:
                    idle = c.SLOTS - t
        sold = sum(allocation)
        assert row["sold"] == sold == min(opening, w, c.CAPACITY[d])
        assert 0 <= row["inventory"] == stock == opening - sold <= c.STORAGE
        assert idle == row["idle"] and w == sold + row["shortage"]
        cost = c.HOLD * np.exp(stock - c.THRESHOLD * c.STORAGE)
        r1 = p * (sold - c.PROD_RATE * m - c.LOST * idle) - cost
        r2 = p * sold - c.DISPATCH * (d + 1)
        np.testing.assert_allclose(reward[0], [r1, r2])
        np.testing.assert_allclose(row["net"], r1 + r2 - p * sold)
        print(f" k={day} I={opening-m}+{m}->{stock} orders={w} y={d+1} "
              f"allocation={allocation} reward=({r1:.3f},{r2:.3f}) net={row['net']:.3f}")
np.testing.assert_allclose(welfare([[0, 30], [15, 15], [20, 10]]), [0, 1, 8/9])
np.testing.assert_allclose(welfare([20, 10], (2, 1)), 32/27)
assert welfare([[0, 30], [30, 0]]).mean() == 0
for scene, amplitude in c.SCENARIOS.items():
    env = Market(scene, 512, rng, days=c.MONTH)
    news = env.quotes * 2 - 1
    assert (np.abs(news).sum(axis=2) == 1).all()
    np.testing.assert_allclose(env.price[1:], c.BASE_PRICE + amplitude * news[:-1].sum(2))
    for i in (0, 1):
        unknown = news[:-1, :, i] == 0
        assert .47 < unknown.mean() < .53
        assert .47 < (env.price[1:][unknown] > c.BASE_PRICE).mean() < .53
    for k in range(c.MONTH):
        obs, _ = env.observe()
        np.testing.assert_allclose(obs[:, :, 1], env.quotes[k])
        if k:
            np.testing.assert_allclose(obs[:, 0, 4], (env.price[k-1] > c.BASE_PRICE), atol=1e-6)
        env.step(np.zeros((512, 2), dtype=int))
print("Gate 2 passed: 10 episodes, both information directions, monthly timing, Eq. 14")
