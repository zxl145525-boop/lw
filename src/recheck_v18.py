"""Replay both reference markets with the saved calibrated policy."""
import json
import numpy as np
import torch
from run_v18 import ROOT,load_v18,evaluate


if __name__=="__main__":
    torch.set_num_threads(1)
    for seed in (7,11,13):
        ref=json.loads((ROOT/str(seed)/"dial"/"evaluation.json").read_text(encoding="utf-8"))
        with load_v18(seed) as t:
            for market in ("I","II"):
                actual=evaluate(t,seed,market,30)
                expected=ref["markets"][market]
                np.testing.assert_array_equal(actual["actions"],expected["actions"])
                np.testing.assert_allclose(actual["daily_metrics"]["reward"],expected["daily_metrics"]["reward"])
                print(seed,market,ref["gain"],actual["selection_counts"],actual["covered"],flush=True)
