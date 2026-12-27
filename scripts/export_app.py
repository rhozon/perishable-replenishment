"""Compact file for the page: study costs and twelve anonymous products. Writes app/data.json.

FreshRetailNet-50K is CC BY 4.0. The excerpt has no store, city or product identifier.
"""

import json
from pathlib import Path

import numpy as np

from shelflife.data import load
from shelflife.recover import exposure, fit_censored

ROOT = Path(__file__).resolve().parents[1]
DAYS = 28


def products(panel, count=12, sample=4000, seed=5):
    """Products spread over the range of stockout frequency, with the model's estimate."""
    rng = np.random.default_rng(seed)
    g = panel.take(np.sort(rng.choice(len(panel.store), sample, replace=False)))
    fit, y, a, _ = fit_censored(g)
    pace = (fit.size[:, None] + y) / (fit.size[:, None] + fit.mean * a)
    rate = (fit.shape[fit.category][:, g.holiday.astype(int)] * (fit.mean * pace)[:, :, None])
    hourly = np.where(g.out, np.maximum(rate, g.sales), g.sales + rate * (1 - exposure(g)))
    recent = slice(-DAYS, None)
    empty = g.out[:, recent].mean((1, 2))
    sold = g.sales[:, recent].sum(2)
    good = (sold.mean(1) > 5) & ~g.out[:, recent].all(2).any(1) & (empty > 0.03) & (empty < 0.6)
    out = []
    for low, high in zip(*(lambda e: (e[:-1], e[1:]))(np.linspace(0.03, 0.6, count + 1))):
        ids = np.flatnonzero(good & (empty >= low) & (empty < high))
        if len(ids):
            i = int(rng.choice(ids))
            h = hourly[i, recent]
            out.append({"out": round(float(empty[i]), 3), "sales": g.sales[i, recent].tolist(),
                        "empty": g.out[i, recent].astype(int).tolist(),
                        "hourly": h.round(1).tolist(), "demand": h.sum(1).round(1).tolist()})
    first = int(g.dates[recent][0].astype("datetime64[D]").astype(int))
    return first, out


def main():
    study = json.loads((ROOT / "results" / "study.json").read_text())
    costs = {}
    for name, row in study["scenarios"].items():
        world, kind, ratio, life = name.split("|")
        if kind in ("main", "secondary"):
            costs[f"{world}|{ratio}|{life}"] = {k: round(v[0], 1) for k, v in row["cost"].items()}
    first, chosen = products(load("train"))
    data = {"first_day": first, "products": chosen, "costs": costs,
            "where": study["where_it_pays"]}
    (ROOT / "app" / "data.json").write_text(json.dumps(data, separators=(",", ":")),
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
