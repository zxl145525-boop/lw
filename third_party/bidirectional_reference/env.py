"""Batched daily simulator. All exogenous draws precede the first decision."""
import numpy as np
import config as c


def welfare(counts, weights=(1, 1)):
    """Eq. 14 on each validation window independently. Last axis is distributor."""
    counts = np.asarray(counts)
    equilibrium = counts.sum(axis=-1, keepdims=True) / counts.shape[-1]
    return np.prod((counts / equilibrium) ** np.asarray(weights), axis=-1)


class Market:
    def __init__(self, scenario, n, rng, days=c.DAYS):
        self.days = days
        self.day = 0
        # Optional per-day realised capacities, hidden from the observation.
        self.capacities = np.broadcast_to(c.CAPACITY, (days, n, len(c.CAPACITY)))
        self.stock = np.full(n, c.INITIAL)
        self.history = np.zeros((n, 3))
        shape = (days, n)
        amplitude = c.SCENARIOS[scenario]
        # Today's local quote change clears tomorrow. Only the originating side sees it.
        origin = rng.integers(2, size=shape)
        change = rng.choice([-1, 1], size=(days + 1, n))
        local = change[1:, :, None] * (origin[:, :, None] == np.arange(2))
        self.quotes = (1 + local) / 2
        self.price = c.BASE_PRICE + amplitude * change[:-1]
        mean = c.BASE_DEMAND * (c.BASE_PRICE / self.price) ** c.ELASTICITY
        noise = rng.choice([-1, 0, 1], size=shape, p=[c.JITTER, 1-2*c.JITTER, c.JITTER])
        self.orders = np.clip(np.rint(mean).astype(int) + noise, 1, c.SLOTS)
        ranks = rng.random((*shape, c.SLOTS)).argsort(axis=-1)
        self.customers = ranks < self.orders[..., None]
        self.amplitude = amplitude

    def observe(self):
        z = np.empty((len(self.stock), 2, 6), dtype=np.float32)
        z[:, :, 0] = self.stock[:, None] / c.STORAGE
        z[:, :, 1] = self.quotes[self.day]
        z[:, :, 2] = self.history[:, 2, None]
        z[:, :, 3:] = self.history[:, None, :]
        limit = c.STORAGE - self.stock if self.day else np.zeros_like(self.stock)
        return z, limit

    def step(self, actions):
        """Indices are zero based. One unit per production increment (M_max=10)."""
        k = self.day
        if k >= self.days:
            raise RuntimeError("episode ended")
        if actions.shape != (len(self.stock), 2) or actions.dtype.kind not in "iu":
            raise ValueError("expected two integer indices per market")
        m, distributor = actions.T
        opening = self.stock + m
        if (np.any(actions < 0) or np.any(distributor >= len(c.CAPACITY))
                or np.any(m > c.MAX_PROD) or np.any(opening > c.STORAGE)
                or (k == 0 and np.any(m))):
            raise ValueError("infeasible action")
        demand, price = self.orders[k], self.price[k]
        volume = np.minimum(opening, self.capacities[k, np.arange(len(opening)), distributor])
        requests = self.customers[k]
        visits = requests & (requests.cumsum(axis=1) <= volume[:, None])
        sold = visits.sum(axis=1)
        closing = opening - sold
        last = (visits * np.arange(1, c.SLOTS + 1)).max(axis=1)
        idle = np.where(closing == 0, c.SLOTS - last, 0)
        holding = c.HOLD * np.exp(closing - c.THRESHOLD * c.STORAGE)
        revenue = price * sold
        prod = revenue - c.PROD_RATE * price * m - holding - c.LOST * price * idle
        select = revenue - c.DISPATCH * (distributor + 1)
        reward = np.stack([prod, select], axis=1)
        info = dict(net=prod + select - revenue, reward=prod + select,
                    shortage=demand - sold, holding=holding, inventory=closing,
                    orders=demand, sold=sold, idle=idle, price=price)
        self.history[:, 0] = self.stock / c.STORAGE
        self.history[:, 1] = np.clip(((price - c.BASE_PRICE) / self.amplitude + 1) / 2, 0, 1)
        self.history[:, 2] = demand / c.SLOTS
        self.stock = closing
        self.day += 1
        return reward, info
