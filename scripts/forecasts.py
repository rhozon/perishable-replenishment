"""Forecasts on the real data. Writes results/forecasts.json.

    python scripts/forecasts.py origins   four weekly origins inside the training period
    python scripts/forecasts.py final     the last week, opened once
    python scripts/forecasts.py hidden    share of demand the records miss, by model

True demand is only recorded on days without a stockout, so errors are measured on them.
Those days are calmer than the rest, which favours lower forecasts. For all days the script
also gives the range in which coverage must lie: a sold-out day whose sales are above the
quantile is certainly not covered, and one below it may or may not be.
"""

import json
import sys
from pathlib import Path

import numpy as np

from shelflife.data import load
from shelflife.forecast import day_type, flag_forecast, model_forecast, quantile
from shelflife.recover import recover

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "forecasts.json"
QUANTILES = (0.1, 0.5, 0.75, 0.9)
SERIES, SEED, WINDOW = 10_000, 7, 56
ORIGINS = (62, 69, 76, 83)           # 29 May, 5, 12 and 19 June


def features(demand, panel, origin, days):
    """What is known at the origin, plus calendar and planned discount of the days ahead."""
    n = len(demand)
    past = demand[:, :origin]
    kind = day_type(panel.dates, panel.holiday)
    _, category = np.unique(panel.cat1, return_inverse=True)
    level = past[:, -28:].mean(1)
    rows = []
    for t in days:
        same = [d for d in range(t % 7, origin, 7)][-4:]
        rows.append(np.stack([past[:, -7:].mean(1), past[:, -14:].mean(1), level,
                              past[:, -28:].std(1), past[:, same].mean(1),
                              np.full(n, kind[t]), panel.discount[:, t],
                              panel.discount[:, origin - 28:origin].mean(1), category,
                              np.full(n, t - origin)], 1))
    return np.stack(rows, 1)          # (series, day, feature)


def boosted(history, panel, origin):
    """LightGBM quantiles on demand recovered by R2, corrected on the last week before."""
    import lightgbm as lgb

    demand = recover(history, "R2").demand
    start = origin - history.sales.shape[1]
    full = np.concatenate([np.zeros((len(demand), start)), demand], 1)
    train = [origin - 7 * k for k in (2, 3, 4)]
    x = np.concatenate([features(full, panel, o, range(o, o + 7)).reshape(-1, 10) for o in train])
    y = np.concatenate([full[:, o:o + 7].ravel() for o in train])
    held = features(full, panel, origin - 7, range(origin - 7, origin)).reshape(-1, 10)
    held_y = full[:, origin - 7:origin].ravel()
    ahead = features(full, panel, origin, range(origin, origin + 7)).reshape(-1, 10)
    scale, held_scale, ahead_scale = (v[:, 2] + 1.0 for v in (x, held, ahead))
    out = []
    for q in QUANTILES:
        params = dict(objective="quantile", alpha=q, learning_rate=0.05, num_leaves=31,
                      min_data_in_leaf=200, verbose=-1, num_threads=2, seed=0,
                      deterministic=True)
        model = lgb.train(params, lgb.Dataset(x, y / scale, categorical_feature=[5, 8]), 200)
        shift = np.quantile(held_y / held_scale - model.predict(held, num_threads=2), q)
        out.append((model.predict(ahead, num_threads=2) + shift) * ahead_scale)
    return np.maximum(np.sort(np.stack(out), 0), 0).reshape(len(QUANTILES), -1, 7)


def moving_average(history, panel, days):
    """Average of the last four sales on the same weekday, with the errors of past weeks."""
    y = history.sales.sum(2).astype(float)
    t = y.shape[1]
    level = np.stack([y[:, [t + h - 7 * k for k in range(1, 5)]].mean(1) for h in range(7)], 1)
    past = np.stack([y[:, [d - 7 * k for k in range(1, 5)]].mean(1)
                     for d in range(t - 28, t)], 1)
    error = (y[:, -28:] - past) / (past + 1.0)
    return np.stack([np.maximum(level + np.quantile(error, q) * (level + 1.0), 0)
                     for q in QUANTILES])


def predict(panel, origin):
    history = panel.days(origin - WINDOW, origin)
    days = slice(origin, origin + 7)
    calendar = panel.dates[days], panel.holiday[days], panel.discount[:, days]
    out = {"moving_average": moving_average(history, panel, days)}
    for name, flag in (("model_ignoring_stockouts", False), ("censored_model", True)):
        f = model_forecast(history, *calendar, use_flag=flag)
        out[name] = np.stack([quantile(f, q) for q in QUANTILES])
    w = slice(WINDOW - 28, WINDOW)
    f = flag_forecast(history.sales[:, w].sum(2), history.out[:, w, -1],
                      day_type(history.dates[w], history.holiday[w]), day_type(*calendar[:2]))
    out["daily_flag"] = np.stack([quantile(f, q) for q in QUANTILES])
    out["boosted"] = boosted(history, panel, origin)
    return out


def score(predictions, sold, short, store):
    """Pinball loss per 100 units sold, bias and coverage."""
    full = ~short
    y = sold[full]
    _, shop = np.unique(store, return_inverse=True)
    shop = np.broadcast_to(shop[:, None], sold.shape)[full]
    units = np.bincount(shop, y)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(units), (500, len(units)))
    out = {}
    for name, p in predictions.items():
        loss = np.mean([np.maximum(q * (y - f[full]), (q - 1) * (y - f[full]))
                        for q, f in zip(QUANTILES, p)], 0) * 2
        by_shop = np.bincount(shop, loss, minlength=len(units))
        boot = 100 * by_shop[draws].sum(1) / units[draws].sum(1)
        out[name] = {
            "pinball": round(float(100 * loss.sum() / y.sum()), 3),
            "pinball_95": [round(float(v), 3) for v in np.quantile(boot, [0.025, 0.975])],
            "coverage_full_days": [round(float((y <= f[full]).mean()), 4) for f in p],
            "coverage_all_days": [[round(float(((sold <= f) & full).mean()), 4),
                                   round(float((sold <= f).mean()), 4)] for f in p]}
    return out


def sample(panel):
    used = json.loads((HERE / "series_seen.json").read_text())
    fresh = np.setdiff1d(np.arange(len(panel.store)), used)
    return np.sort(np.random.default_rng(SEED).choice(fresh, SERIES, replace=False))


def join(a, b):
    from dataclasses import replace
    parts = {k: np.concatenate([getattr(a, k), getattr(b, k)], 1)
             for k in ("sales", "out", "discount", "discount_missing")}
    return replace(a, **parts, holiday=np.concatenate([a.holiday, b.holiday]),
                   dates=np.concatenate([a.dates, b.dates]))


def evaluate(panel, origins):
    kept, sold, short = {}, [], []
    for o in origins:
        for name, p in predict(panel, o).items():
            kept.setdefault(name, []).append(p)
        sold.append(panel.sales[:, o:o + 7].sum(2))
        short.append(panel.out[:, o:o + 7].any(2))
    sold, short = np.concatenate(sold, 1), np.concatenate(short, 1)
    return {"share_of_days_without_stockout": round(float((~short).mean()), 4),
            "models": score({k: np.concatenate(v, 2) for k, v in kept.items()}, sold, short,
                            panel.store)}


def hidden(panel):
    """Demand missing from the records, for all 50,000 series."""
    total = {k: 0.0 for k in ("R0", "R1", "R2")}
    for part in np.array_split(np.random.default_rng(SEED).permutation(len(panel.store)), 10):
        g = panel.take(np.sort(part))
        some = ~g.out.all(2)                 # days with no stock at all say nothing
        for k in total:
            total[k] += float((recover(g, k).demand * some).sum())
    return {k: round(100 * (1 - total["R0"] / v), 2) for k, v in total.items() if k != "R0"}


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    saved = json.loads(OUT.read_text()) if OUT.exists() else {}
    train = load("train")
    if action == "origins":
        saved["origins"] = evaluate(train.take(sample(train)), ORIGINS)
    elif action == "final":
        if "final" in saved:
            sys.exit("The last week was already opened.")
        ids = sample(train)
        saved["final"] = evaluate(join(train.take(ids), load("eval").take(ids)), (90,))
    elif action == "hidden":
        saved["hidden_percent_of_demand"] = hidden(train)
    else:
        sys.exit(__doc__)
    saved["quantiles"] = QUANTILES
    OUT.write_text(json.dumps(saved, indent=1) + "\n")
