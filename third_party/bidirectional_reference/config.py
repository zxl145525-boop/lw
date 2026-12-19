"""All numeric assumptions and training settings for the CPU experiment."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
TRAIN_OFFSET = 0
SCENARIOS = {"Fluctuating": 2.0, "Stable": 0.3}
DAYS, SLOTS = 10, 10
INITIAL, STORAGE, MAX_PROD = 5, 10, 10
CAPACITY = (3, 10)
BASE_PRICE = 10.
BASE_DEMAND, ELASTICITY, JITTER = 5., 3., 0.2
PROD_RATE, HOLD, THRESHOLD, LOST, DISPATCH = 0.45, 1., 0.65, 0.3, 15.

SEEDS = tuple(range(42, 50))
SCENE_SEEDS = {"Fluctuating": SEEDS, "Stable": SEEDS[:6]}
# Incoming mask in receiver order (production, selection).
CHANNELS = {"none": (0, 0), "p2d": (0, 1), "d2p": (1, 0), "both": (1, 1)}
METHODS = {"Fluctuating": tuple(CHANNELS), "Stable": ("none", "both")}
MONTH, TEST_OFFSET, SHORT_OFFSET, SHUFFLES = 30, 200000, 300000, 5
WEIGHTS = {"psi": (1, 1), "psi21": (2, 1), "psi12": (1, 2)}
HIDDEN, MESSAGE, NOISE = 32, 4, 0.1
BATCH, REPLAY_BATCHES, UPDATES, EVAL_EPISODES = 96, 12, 900, 512
LR, GAMMA, REWARD_SCALE, CLIP = 0.003, 0.75, 50., 5.
TARGET_INTERVAL = 25
EPS_START, EPS_END, DECAY_FRACTION = 1., 0.06, 0.75
THREADS, SMOOTH = 1, 25


def monthly_phase():
    """Configure one CLI process for the supplementary full-month phase."""
    global DAYS, BATCH, UPDATES, LR, EPS_START, TRAIN_OFFSET, TEST_OFFSET, ROOT
    DAYS, BATCH, UPDATES = MONTH, 64, 180
    LR, EPS_START = 0.0015, 0.20
    TRAIN_OFFSET, TEST_OFFSET = 400000, 500000
    ROOT = Path(__file__).resolve().parent / "results" / "monthly"
