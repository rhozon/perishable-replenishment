"""Closed-loop study. Writes results/study.json.

    python scripts/study.py margins     hand rule tuned on the development series only
    python scripts/study.py run [n]     every scenario, n processes; finished ones are kept
    python scripts/study.py collect     summary of the finished scenarios

Every seed draws its own 1,000 series among those never used in development, so the spread
between seeds covers both the products and the luck of the days.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

from shelflife.data import load
from shelflife.judge import by_series, cost, rank, recorded_margin, regret, summary
from shelflife.loop import calibrated, record, run_loop, stable
from shelflife.world import calibrate

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
CACHE = Path(os.environ.get("SHELFLIFE_DATA", ".")) / "runs"
SERIES = 1000
CUTS = {"B1": (0.7, 1.01), "B2": (0.0, 0.4)}       # share of days without a stockout
RATIOS, LIVES, MAIN = (1.0, 3.0, 9.0), (1, 2, 4), (3.0, 2)
GRID = (0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6)
STABLE_DAYS = 28 + 180

_panel = None


def pool(world, seen):
    global _panel
    if _panel is None:
        _panel = load("train")
    full = (~_panel.out.any(2)).mean(1)
    low, high = CUTS[world]
    group = np.flatnonzero((full >= low) & (full <= high))
    used = json.loads((HERE / "series_seen.json").read_text())
    return np.intersect1d(group, used) if seen else np.setdiff1d(group, used)


def draw(world, seed, seen=False):
    ids = np.random.default_rng(seed).choice(pool(world, seen), SERIES, replace=False)
    panel = _panel.take(np.sort(ids))
    return calibrate(panel), panel


def margins():
    out = {}
    for world in CUTS:
        truth, panel = draw(world, 1, seen=True)
        setting = calibrated(truth, panel)
        log = record(setting, 1)
        for ratio in RATIOS:
            for life in LIVES:
                scores = {m: cost(run_loop(setting, "H", 1, ratio, life, log=log, margin=m), ratio)
                          for m in GRID}
                out[f"{world}|{ratio:g}|{life}"] = min(scores, key=scores.get)
    (RESULTS / "margins.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)


def scenarios():
    every = ("T", "P0", "P1", "P2", "P3", "P4", "H", "S")
    some = ("T", "P0", "P1", "P2", "P4", "H", "S")
    tasks = []
    for world in CUTS:
        tasks += [(world, "main", *MAIN, s, every) for s in range(1000, 1020)]
        tasks += [(world, "secondary", r, life, s, some) for r in RATIOS for life in LIVES
                  if (r, life) != MAIN for s in range(1000, 1005)]
        tasks += [(world, kind, *MAIN, s, some) for kind in ("peaks", "newest")
                  for s in range(1000, 1005)]
        tasks += [(world, "stable", r, life, s, some[:-1]) for r, life in
                  ((1.0, 1), (3.0, 1), (1.0, 2), (3.0, 2), (9.0, 2)) for s in range(1000, 1005)]
    return tasks


def key(task):
    world, kind, ratio, life, seed, _ = task
    return f"{world}-{kind}-{ratio:g}-{life}-{seed}"


def play(task):
    world, kind, ratio, life, seed, names = task
    path = CACHE / f"{key(task)}.json"
    if path.exists():
        return
    start = time.perf_counter()
    truth, panel = draw(world, seed)
    if kind == "peaks":
        truth = replace(truth, peaks=True)
    setting = stable(truth, panel, STABLE_DAYS) if kind == "stable" else calibrated(truth, panel)
    margin = json.loads((RESULTS / "margins.json").read_text())[f"{world}|{ratio:g}|{life}"]
    log = record(setting, seed)
    out = {"policies": {}, "log_out": float(log[1].mean())}
    best = None
    for name in names:
        given = dict(ratio=ratio, life=life, log=log, margin=margin if name == "H" else 0.1,
                     newest_first=kind == "newest")
        r = run_loop(setting, name, seed, **given)
        best = r if name == "T" else best
        row = summary(r, ratio)
        row["margin"] = recorded_margin(r, ratio)
        weeks = r.target.shape[1] // 7
        by_week = [x[:, :7 * weeks].reshape(len(x), weeks, 7).sum((0, 2))
                   for x in (r.target, best.target, r.sales, r.demand)]
        row["target_vs_best"] = (by_week[0] / by_week[1]).round(4).tolist()
        row["service_by_week"] = (by_week[2] / by_week[3]).round(4).tolist()
        if kind == "main":
            row["by_series"] = by_series(r, ratio).round(1).tolist()
        if kind in ("main", "secondary") and name != "T":
            b = run_loop(setting, name, seed, backtest=True, **given)
            row["backtest"] = cost(b, ratio)
            row["backtest_full_days"] = cost(b, ratio, ~b.logged_short)
        out["policies"][name] = row
    if kind == "main":
        out["demand"] = best.demand.sum(1).tolist()
        out["log_out_by_series"] = log[1].mean((1, 2)).round(4).tolist()
    out["seconds"] = round(time.perf_counter() - start, 1)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(out))
    partial.replace(path)


def run(processes):
    CACHE.mkdir(exist_ok=True)
    tasks = [t for t in scenarios() if not (CACHE / f"{key(t)}.json").exists()]
    print(len(tasks), "scenarios to run", flush=True)
    with ProcessPoolExecutor(processes) as pool_:
        for i, _ in enumerate(pool_.map(play, tasks), 1):
            if i % 10 == 0:
                print(i, "done", flush=True)


def spread(values):
    """Mean and 95% interval over seeds (Student t)."""
    from scipy.stats import t
    v = np.asarray(values, float)
    half = t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [round(float(x), 3) for x in (v.mean(), v.mean() - half, v.mean() + half)]


def collect():
    groups = {}
    for task in scenarios():
        data = json.loads((CACHE / f"{key(task)}.json").read_text())
        groups.setdefault("|".join(map(str, (task[0], task[1], f"{task[2]:g}", task[3]))),
                          []).append(data)
    out = {"margins": json.loads((RESULTS / "margins.json").read_text()), "scenarios": {}}
    volume = {}
    for name, runs in groups.items():
        policies = list(runs[0]["policies"])
        table = lambda field: {p: [r["policies"][p][field] for r in runs] for p in policies
                               if field in runs[0]["policies"][p]}
        costs = table("cost")
        row = {"seeds": len(runs),
               "log_out": round(float(np.mean([r["log_out"] for r in runs])), 4),
               **{f: {p: spread(v) for p, v in table(f).items()}
                  for f in ("cost", "lost", "waste", "days_short")},
               "change_vs": {f"{a} vs {b}": spread([100 * (x / y - 1) for x, y in
                                                    zip(costs[a], costs[b])])
                             for a, b in (("P2", "P1"), ("P2", "H"), ("P1", "H"), ("S", "H"),
                                          ("S", "P1"), ("P3", "P2"), ("P2", "T"))
                             if a in costs and b in costs},
               **{f: {p: np.mean(v, 0).round(4).tolist() for p, v in table(f).items()}
                  for f in ("target_vs_best", "service_by_week")}}
        if "backtest" in runs[0]["policies"]["P1"]:
            # P3 differs from P2 by less than 1%, so which of the two wins says nothing.
            judged = [p for p in policies if p not in ("T", "P3")]
            row["judges"] = {}
            for judge in ("backtest", "backtest_full_days"):
                scores = table(judge)
                pairs = [({p: scores[p][i] for p in judged}, {p: costs[p][i] for p in judged})
                         for i in range(len(runs))]
                average = {p: float(np.mean(scores[p])) for p in judged}
                row["judges"][judge] = {
                    "score": {p: round(v, 2) for p, v in average.items()},
                    "order": rank(average),
                    "true_order": rank({p: float(np.mean(costs[p])) for p in judged}),
                    "wrong_choice": sum(rank(a)[0] != rank(b)[0] for a, b in pairs),
                    "regret": spread([regret(a, b) for a, b in pairs])}
        out["scenarios"][name] = row
        if "|main|" in name:
            volume[name.split("|")[0]] = where_it_pays(runs)
    out["where_it_pays"] = volume
    (RESULTS / "study.json").write_text(json.dumps(out, indent=1) + "\n")


def where_it_pays(runs):
    """Cost of P2 and S against the hand rule by sales volume and stockout frequency."""
    demand = np.concatenate([r["demand"] for r in runs]) / 62.0
    short = np.concatenate([r["log_out_by_series"] for r in runs])
    costs = {p: np.concatenate([r["policies"][p]["by_series"] for r in runs])
             for p in ("P1", "P2", "H", "S")}
    rows = []
    for a, b in ((0, 5), (5, 10), (10, 20), (20, np.inf)):
        for c, d in ((0, 0.1), (0.1, 0.2), (0.2, 0.35), (0.35, 1.01)):
            k = (demand >= a) & (demand < b) & (short >= c) & (short < d)
            if k.sum() >= 100:
                rows.append({"volume": [a, None if b == np.inf else b], "stockout": [c, min(d, 1)],
                             "series": int(k.sum()),
                             **{p: round(float(100 * v[k].sum() / demand[k].sum() / 62), 2)
                                for p, v in costs.items()}})
    return rows


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action == "margins":
        margins()
    elif action == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif action == "collect":
        collect()
    else:
        sys.exit(__doc__)
