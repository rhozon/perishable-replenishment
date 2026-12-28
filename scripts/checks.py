"""Two checks added after the main study, both asked for by its review.

    python scripts/checks.py tune [n]     a multiplier for each model rule, development series
    python scripts/checks.py run [n]      the tuned rules on the study's own draws, and a store
                                          whose demand the model was not built for
    python scripts/checks.py collect      results/checks.json

In the study only the hand rule has a margin tuned with true cost. Here the model rules get
the same favour, so that what is left is the value of accounting for stockouts.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import study
import numpy as np

from shelflife.judge import cost
from shelflife.loop import calibrated, record, run_loop

GRID = (0.8, 0.9, 1, 1.1, 1.2, 1.35, 1.5, 1.75, 2, 2.5, 3, 4)
CACHE = study.CACHE.parent / "checks"
SETTINGS = [(r, life) for r in study.RATIOS for life in study.LIVES]


def names(setting):
    return ("T", "P1", "P2", "S") if setting == study.MAIN else ("P1", "P2")


def tune_one(task):
    world, ratio, life = task
    path = CACHE / f"tune-{world}-{ratio:g}-{life}.json"
    if path.exists():
        return
    truth, panel = study.draw(world, 1, seen=True)
    setting = calibrated(truth, panel)
    log = record(setting, 1)
    out = {}
    for name in names((ratio, life)):
        scores = [cost(run_loop(setting, name, 1, ratio, life, log=log, scale=g), ratio)
                  for g in GRID]
        out[name] = GRID[int(np.argmin(scores))]
    path.write_text(json.dumps(out))


def unfamiliar(truth, seed):
    """Every product gets weekdays of its own and a level that wanders from day to day.

    The model shares weekdays within a category and expects a smooth level.
    """
    rng = np.random.default_rng(seed + 20_000)
    n, days = truth.mean.shape
    weekday = np.exp(0.25 * rng.standard_normal((n, 7)))[:, np.arange(days) % 7]
    level = np.exp(np.cumsum(0.04 * rng.standard_normal((n, days)), 1))
    mean = truth.mean * weekday * level
    return replace(truth, mean=mean * (truth.mean.sum(1) / mean.sum(1))[:, None])


def play(task):
    kind, world, ratio, life, seed = task
    path = CACHE / f"{kind}-{world}-{ratio:g}-{life}-{seed}.json"
    if path.exists():
        return
    truth, panel = study.draw(world, seed)
    if kind == "unfamiliar":
        truth = unfamiliar(truth, seed)
        rules = dict.fromkeys(("T", "P0", "P1", "P2", "P4", "H", "S"), 1)
    else:
        rules = json.loads((CACHE / f"tune-{world}-{ratio:g}-{life}.json").read_text())
    margins = json.loads((study.RESULTS / "margins.json").read_text())
    margin = margins[f"{world}|{ratio:g}|{life}"]
    setting = calibrated(truth, panel)
    log = record(setting, seed)
    out = {k: cost(run_loop(setting, k, seed, ratio, life, log=log, scale=g,
                            margin=margin if k == "H" else 0.1), ratio)
           for k, g in rules.items()}
    path.write_text(json.dumps(out))


def seeds(setting):
    return range(1000, 1020 if setting == study.MAIN else 1005)


def tasks():
    return ([("tuned", w, *s, seed) for w in study.CUTS for s in SETTINGS for seed in seeds(s)]
            + [("unfamiliar", w, *study.MAIN, seed) for w in study.CUTS
               for seed in range(1000, 1005)])


def change(a, b):
    return study.spread([100 * (x / y - 1) for x, y in zip(a, b)])


def collect():
    out = {"multipliers": {}, "tuned": {}, "unfamiliar": {}}
    for w in study.CUTS:
        for s in SETTINGS:
            key, stem = f"{w}|{s[0]:g}|{s[1]}", f"{w}-{s[0]:g}-{s[1]}"
            out["multipliers"][key] = json.loads((CACHE / f"tune-{stem}.json").read_text())
            new = [json.loads((CACHE / f"tuned-{stem}-{i}.json").read_text()) for i in seeds(s)]
            kind = "main" if s == study.MAIN else "secondary"
            old = [json.loads((study.CACHE / f"{w}-{kind}-{s[0]:g}-{s[1]}-{i}.json").read_text())
                   ["policies"] for i in seeds(s)]
            hand = [x["H"]["cost"] for x in old]
            costs = {k: [x[k] for x in new] for k in new[0]}
            row = {"cost": {k: study.spread(v) for k, v in costs.items()},
                   "P2 vs P1": change(costs["P2"], costs["P1"]),
                   "P2 vs H": change(costs["P2"], hand), "P1 vs H": change(costs["P1"], hand)}
            if "S" in costs:
                row["S vs H"] = change(costs["S"], hand)
                row["P2 vs T"] = change(costs["P2"], costs["T"])
            out["tuned"][key] = row
        runs = [json.loads((CACHE / f"unfamiliar-{w}-3-2-{i}.json").read_text())
                for i in range(1000, 1005)]
        costs = {k: [x[k] for x in runs] for k in runs[0]}
        out["unfamiliar"][w] = {"cost": {k: study.spread(v) for k, v in costs.items()},
                                "P2 vs P1": change(costs["P2"], costs["P1"]),
                                "P2 vs H": change(costs["P2"], costs["H"]),
                                "S vs H": change(costs["S"], costs["H"])}
    (study.RESULTS / "checks.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    CACHE.mkdir(exist_ok=True)
    if action == "collect":
        collect()
    elif action in ("tune", "run"):
        items = [(w, *s) for w in study.CUTS for s in SETTINGS] if action == "tune" else tasks()
        with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool:
            list(pool.map(tune_one if action == "tune" else play, items))
    else:
        sys.exit(__doc__)
