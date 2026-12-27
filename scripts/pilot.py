"""Five checks that decide whether the study goes ahead. Writes results/pilot.json."""

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from shelflife.data import OPEN, UNIT, load
from shelflife.recover import METHODS, recover, sellout_mask
from shelflife.world import World, calibrate, retailer_replay

SEED = 101
TUNING_SEED, N = 33, 2000            # the series used while writing the recovery code
B1_FULL_DAYS, B2_FULL_DAYS = 0.7, 0.4
OUT = Path(__file__).resolve().parents[1] / "results" / "pilot.json"


def share_whole_units():
    import os
    path = Path(os.environ["SHELFLIFE_DATA"]) / "train.parquet"
    x = pl.read_parquet(path, columns=["hours_sale"])["hours_sale"].explode().to_numpy()
    x = x[x > 0] / UNIT
    return float((np.abs(x - np.rint(x)) < 1e-3).mean())


def describe(sales, out):
    y = sales.sum(2)
    return {"mean": y.mean(), "variance": y.var(1).mean(), "zero_days": (y == 0).mean(),
            "stockout_hours": out.mean(), "days_with_stockout": out.any(2).mean()}


def main():
    p = load("train")
    empty = p.out
    sold = p.sales.sum()
    full = ~empty.any(2)
    share_full = full.mean(1)
    result = {"opening_hour": OPEN}

    result["gate1"] = {"sales_share_in_flagged_hours": float(p.sales[empty].sum() / sold),
                       "limit": 0.02}
    counts = {str(c): int((share_full >= c).sum()) for c in (0.6, 0.7, 0.8, 0.9)}
    result["gate2"] = {"series_by_share_of_full_days": counts, "planned_cut": 0.8,
                       "needed": 2000, "cut_used": B1_FULL_DAYS}
    result["gate3"] = {"share_whole_units": share_whole_units(), "limit": 0.99}

    rng = np.random.default_rng(SEED)
    used = np.random.default_rng(TUNING_SEED).choice(len(share_full), N, replace=False)
    fresh = np.setdiff1d(np.arange(len(share_full)), used)
    q = p.take(np.sort(rng.choice(fresh, N, replace=False)))
    ok = ~q.out.any(2)
    m, truth = sellout_mask(q, rng, share=float(1 - ok.mean()), only_full=True)
    scores = {}
    for k in METHODS:
        start = time.perf_counter()
        error = recover(m, k).demand - truth
        by_store = np.unique(q.store, return_inverse=True)[1]
        e, t = np.where(ok, error, 0).sum(1), np.where(ok, truth, 0).sum(1)
        es, ts = np.bincount(by_store, e), np.bincount(by_store, t)
        draws = rng.integers(0, len(es), (1000, len(es)))
        boot = es[draws].sum(1) / ts[draws].sum(1)
        scores[k] = {"bias": float(e.sum() / t.sum()),
                     "bias_95": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
                     "wape": float(np.abs(error[ok]).sum() / truth[ok].sum()),
                     "seconds": round(time.perf_counter() - start, 2)}
    result["gate4"] = scores

    worlds = {}
    groups = {"B1": np.flatnonzero(share_full >= B1_FULL_DAYS),
              "B2": np.flatnonzero(share_full <= B2_FULL_DAYS)}
    for name, pool in groups.items():
        g = p.take(np.sort(rng.choice(pool, 1000, replace=False)))
        start = time.perf_counter()
        t = calibrate(g)
        fit_seconds = time.perf_counter() - start
        r = retailer_replay(t, g, seed=SEED)
        real, simulated = describe(g.sales, g.out), describe(r.sales, r.out)
        start = time.perf_counter()
        w = World(t, SEED, life=2)
        for d in range(90):
            w.step(t.mean[:, d])
        worlds[name] = {
            "series_available": len(pool), "real": {k: float(v) for k, v in real.items()},
            "simulated": {k: float(v) for k, v in simulated.items()},
            "gap": {k: float(simulated[k] / real[k] - 1) for k in real},
            "store_shock_variance": t.store_variance,
            "median_own_shock_variance": float(np.median(t.own_variance)),
            "seconds_calibrate_1000": round(fit_seconds, 2),
            "seconds_world_1000x90": round(time.perf_counter() - start, 2)}
    result["gate5"] = {"limit": 0.10, "worlds": worlds}
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
