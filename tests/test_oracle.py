"""Checks: pool size, and no label is read before it is queried. Run: python tests/test_oracle.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.bo import run_campaign  # noqa: E402
from src.oracle import Oracle  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "config.yaml"))


def test_pool_size():
    pool = pd.read_csv(ROOT / cfg["data"]["pool_csv"])
    assert len(pool) == cfg["data"]["pool_size"]
    assert pool["MOFname"].is_unique


class SpyOracle(Oracle):
    """Fails if anything outside query() touches the hidden labels during a campaign."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._lock = True

    def __getattribute__(self, name):
        if name in ("_y", "_c") and object.__getattribute__(self, "_lock"):
            import inspect
            caller = inspect.stack()[1].function
            if caller != "query":
                raise AssertionError(f"label '{name}' read outside query() by {caller}")
        return object.__getattribute__(self, name)


def test_no_peeking():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y, c = rng.normal(size=200), rng.normal(size=200)
    for method in ["random", "ei", "ei_pof"]:
        o = SpyOracle(y, c, 0.0)
        o._lock = False; o._c_max = 0.0; o._lock = True
        q, *_ = run_campaign(X, o, method, budget=20, n_start=5, seed=0, restarts=0)
        assert len(q) == 20 and len(set(q)) == 20


if __name__ == "__main__":
    test_pool_size(); print("pool size: OK")
    test_no_peeking(); print("no peeking: OK")
