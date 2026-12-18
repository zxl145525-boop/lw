"""Compare fixed production and joint optimisation on identical states."""
import json
from pathlib import Path
from audit_v4 import audit

if __name__ == "__main__":
    rows = {}
    for seed in (7, 11, 13):
        rows[seed] = next(row for row in audit("train", seed, 4)
                          if row["eta"] == -.1 and not row["equal_cost"])
    out = Path("outputs/v5")
    out.mkdir(parents=True, exist_ok=True)
    (out / "joint.json").write_text(json.dumps(rows, indent=2))
    print(rows)
