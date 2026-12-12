"""Clean the 324k Boyd et al. (2019) library and draw the fixed 5,000-MOF pool."""
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load(open(ROOT / "config.yaml"))
d = cfg["data"]

raw = pd.read_csv(ROOT / d["raw_csv"])
print(f"raw rows: {len(raw):,}")

cols = cfg["features"] + [cfg["target"]["column"], cfg["constraint"]["column"]]
clean = raw.dropna(subset=cols)
print(f"after dropping NaN in features/target/constraint: {len(clean):,}")
clean = clean[(clean[cfg["features"]] >= 0).all(axis=1)]       # -1 = failed geometry calc
print(f"after dropping failed geometry (-1): {len(clean):,}")

pool = clean.sample(d["pool_size"], random_state=d["pool_seed"]).reset_index(drop=True)
pool = pool[["MOFname"] + cols + ["topology", "metal_linker"]]
out = ROOT / d["pool_csv"]
out.parent.mkdir(parents=True, exist_ok=True)
pool.to_csv(out, index=False)

# sanity check
assert len(pool) == d["pool_size"] and pool["MOFname"].is_unique
feas = pool[cfg["constraint"]["column"]] <= cfg["constraint"]["max_value"]
print(f"pool rows: {len(pool):,} | feasible: {feas.mean():.1%} | saved {out.relative_to(ROOT)}")
sys.exit(0)
