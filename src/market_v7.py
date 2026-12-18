"""Deng 2025, pp. 10 and 14. Approximate pixel readings, not transaction data."""
import numpy as np

# Red and blue line heights (y downward) at 30 daily ticks, images scaled
# to width 650 px. Axis calibration uses separate left and right tick marks.
def axis(points, y0, v0, y1, v1):
    return np.round(v0 + (np.array(points)-y0)*(v1-v0)/(y1-y0))


TRAIN_PRICE = axis([214,214,214,145,139,96,90,78,66,50,56,58,12,29,26,16,51,31,39,43,52,40,94,102,122,155,176,174,219,219],202,3000,26,5000)
SERIES = {
    "train": (TRAIN_PRICE, axis([38,16,38,61,93,105,130,152,172,170,194,193,209,218,219,216,211,217,219,206,184,193,190,181,151,119,98,83,63,12],206,1000,16,7000)),
    "I": (axis([23,27,22,27,29,38,46,49,57,64,78,87,97,106,116,129,135,153,158,167,176,187,193,201,202,216,215,222,221,220],221,3200,19,4800),
          axis([222,214,214,208,202,203,196,185,184,177,174,156,146,137,133,114,105,88,87,80,61,64,48,51,44,38,37,34,26,22],222,1000,22,8000)),
    "II": (axis([217,217,217,151,145,103,97,85,74,59,65,67,22,39,36,26,60,40,48,52,61,49,102,109,128,160,181,179,222,222],205,3000,36,5000),
           axis([100,140,165,96,24,103,183,39,136,22,105,65,86,134,101,83,106,95,60,143,144,153,91,98,112,140,158,170,74,222],210,2800,39,3000))
}
GRID = [(x,y) for y, row in enumerate(("1345678","024578","012389","0158","0368",
                                      "0167","016789","13479","5","0245689")) for x in map(int,row)]
TONS = 40.
RMB = 4000.


def profile(seed):
    rng = np.random.default_rng(seed)
    coords = np.asarray(GRID, dtype=float)
    volume = rng.lognormal(0, .45, len(coords))
    rank = np.argsort(volume / (1 + np.linalg.norm(coords,axis=1)/10))
    group = np.zeros(len(coords), int)
    group[rank[20:40]] = 1
    group[rank[40:]] = 2
    base = rng.uniform(np.choose(group,[.2,2.,4.]), np.choose(group,[2.,4.,8.]))
    mean = base / base.sum() * SERIES["train"][1].mean() / TONS
    return coords, mean, group, rng.uniform(.2, 1.1, len(coords))


def allocate(data, price, rng, market, day):
    # The public chart constrains total demand. Only the environment sees
    # this total, after actions. Agents see current price and previous sales demand.
    region = data.region
    weights = data.mean * np.exp(-data.elasticity * (price-1) +
                                 rng.normal(0.,.15,4)[region] +
                                 rng.normal(0.,data.std / data.mean))
    weights[rng.random(data.n) < data.zero_rate] = 0.
    if not weights.any():
        weights = data.mean
    total = SERIES[market][1][day] / TONS
    if market == "II" and bool(getattr(getattr(data, "cfg", None), "market_ii_smooth", False)):
        amplitude = float(getattr(data.cfg, "market_ii_amplitude", 0.12))
        cycle = (1.0 + amplitude * np.sin(2*np.pi*day/7.0)
                 + 0.67 * amplitude * np.sin(2*np.pi*day/13.0))
        total *= cycle
    return weights / weights.sum() * total
