# Perishable replenishment

How much should a store order when yesterday's sales were cut short by an empty shelf?

Recorded sales are not demand. A rule that learns from them can order too little, sell out again and
confirm its own mistake. This repository measures that loop: it recovers hidden demand on real sales,
simulates a store where true demand is known, and compares ordering rules inside the loop.

## Main results

Simulated store, 1,000 products per draw, 20 draws, a lost sale costs 3 wasted units, two-day product.
Cost per 100 units of demand, with one wasted unit worth 1:

| Rule | Almost always in stock | Often out of stock |
|---|---|---|
| Average of the last 4 same weekdays, +10% | 94.8 | 133.6 |
| The same, +20% after a stockout | 79.5 | 103.2 |
| Hand rule with its best margin | 44.6 | 34.1 |
| Sales and a daily "ran out" flag only | 38.9 | 20.3 |
| Model ignoring stockouts | 32.5 | 65.0 |
| Model accounting for stockouts | 25.5 | 13.2 |
| Knows true demand, same way of ordering | 17.6 | 5.7 |

- Only the hand rule has a tuned margin above. With the best margin for each model too, accounting for
  stockouts costs 6% less (almost always in stock) and 54% less (often out of stock) than ignoring them,
  instead of 22% and 79% (`results/checks.json`).
- With constant demand, orders spiral down in one of the five settings tested (a lost sale costs as much
  as a wasted unit, one-day product): 47% of the ideal order after 25 weeks.
- A backtest that takes recorded sales as demand picks the wrong rule in most draws in 9 of 18 settings.
  Leaving out days with a stockout reduces that to 1.
  The rule that orders more to learn is not judged: it is almost tied with the model it varies
  (with it, 10 and 2). That exclusion was made after the run, in `collect`.
- Ordering more on purpose once every two weeks, to learn demand, brings no visible gain.

The gains are simulated. The data have no stock, waste, price or cost.

## Data

FreshRetailNet-50K, Dingdong-Inc, CC BY 4.0
(https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K). The raw files are not
redistributed here. Put `train.parquet` and `eval.parquet` in a folder and point the
environment variable `SHELFLIFE_DATA` to it. `app/data.json` holds 28 days of twelve products
without any identifier, under the same licence, with estimated demand added.

## Run

Python 3.12 or later; Node 18 or later for the tests of the page.

```bash
pip install -e ".[dev]"
pytest -v
python scripts/pilot.py              # checks on the data and on the simulated store
python scripts/study.py margins      # hand rule tuned on development series
python scripts/study.py run 5        # 190 scenarios, about an hour; can be resumed
python scripts/study.py collect      # results/study.json
python scripts/checks.py tune 5       # then run 5, and collect: margins for the model rules
python scripts/forecasts.py origins  # then hidden, and final (runs only once)
python scripts/export_app.py         # app/data.json
```

The study ran on the code tagged `study-v1`.

## Layout

| Path | Content |
|---|---|
| `shelflife/data.py`, `recover.py` | loading and checks; four ways to recover hidden demand |
| `shelflife/world.py` | the simulated store, calibrated on real series |
| `shelflife/forecast.py`, `policy.py` | count forecasts and ordering rules |
| `shelflife/loop.py`, `judge.py` | the closed loop and how rules are scored |
| `app/` | browser app: `core.js` repeats the Python arithmetic, `sim.js` is the interface |
| `results/` | the numbers quoted on the page |

The simulated store failed its own checks twice before passing; `results/pilot.json` holds the round
that passed, on series never used in development.

Code under the MIT licence.
