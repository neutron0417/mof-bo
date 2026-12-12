"""Run every (method, seed) campaign; one result file each, so reruns resume."""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.bo import run_campaign  # noqa: E402
from src.oracle import Oracle  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "config.yaml"))
pool = pd.read_csv(ROOT / cfg["data"]["pool_csv"])
X = pool[cfg["features"]].to_numpy(float)
X = (X - X.mean(0)) / X.std(0)          # inputs only; labels never used here
OUT = ROOT / "results" / "runs"
OUT.mkdir(parents=True, exist_ok=True)
C = cfg["campaign"]


def job(args):
    method, seed = args
    f = OUT / f"{method}_seed{seed:02d}.npz"
    if f.exists():
        return f.name, "skip"
    t = time.time()
    oracle = Oracle(pool[cfg["target"]["column"]], pool[cfg["constraint"]["column"]],
                    cfg["constraint"]["max_value"])
    q, y, c, feas = run_campaign(X, oracle, method, C["budget"], C["n_start"], seed,
                                 C["gp_restarts"])
    assert len(q) == C["budget"] and len(set(q)) == C["budget"]
    np.savez(f, idx=q, y=y, c=c, feas=feas)
    return f.name, f"{time.time() - t:.0f}s"


if __name__ == "__main__":
    jobs = [(m, s) for s in C["seeds"] for m in C["methods"]]
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    with Pool(workers) as p:
        for name, msg in p.imap_unordered(job, jobs):
            print(name, msg, flush=True)
    print(f"done: {len(list(OUT.glob('*.npz')))} / {len(jobs)} runs")
