"""Closed loop: today's order shapes today's sales, which train tomorrow's order."""

from dataclasses import dataclass, replace

import numpy as np

from .forecast import day_type
from .policy import Policy
from .world import World, draw_demand, retailer_replay, sell

WARM = 28          # days recorded before the policy takes over
WINDOW = 56        # days of history a policy learns from


@dataclass(frozen=True)
class Setting:
    truth: object
    panel: object            # calendar, discounts and identifiers; sales are never used here
    replay: bool             # the log imitates the real store; otherwise a steady store


@dataclass(frozen=True)
class Run:
    target: np.ndarray         # (series, day) stock wanted at opening
    order: np.ndarray
    sales: np.ndarray
    waste: np.ndarray
    out: np.ndarray            # share of hours without stock
    demand: np.ndarray         # true daily demand, for scoring
    logged_short: np.ndarray   # True when the store's log itself had a stockout


def calibrated(truth, panel):
    return Setting(truth, panel, True)


def stable(truth, panel, days):
    """The same products with demand that never drifts: only weekdays and daily chance."""
    no_holiday = np.zeros(len(panel.dates), bool)
    kind = day_type(panel.dates, no_holiday)
    total = truth.mean.sum(0)
    effect = np.array([total[kind == w].mean() for w in range(7)]) / total.mean()
    dates = panel.dates[0] + np.arange(days)
    kind = day_type(dates, np.zeros(days, bool))
    example = [np.flatnonzero(panel.holiday == (w > 4))[0] for w in range(7)]
    new = replace(truth, mean=truth.mean.mean(1, keepdims=True) * effect[kind],
                  shape=truth.shape[:, [example[w] for w in kind]])
    n, h = truth.n, truth.shape.shape[2]
    rate = np.broadcast_to(panel.out.mean((1, 2))[:, None, None], (n, days, h))
    blank = replace(panel, sales=np.zeros((n, days, h), np.int32), out=rate,
                    discount=np.ones((n, days)), discount_missing=np.zeros((n, days), bool),
                    holiday=kind > 4, dates=dates)
    return Setting(new, blank, False)


def record(setting, seed, spread=0.4):
    """Sales and empty hours of the store before any policy, for the whole period."""
    if setting.replay:
        r = retailer_replay(setting.truth, setting.panel, seed)
        return r.sales, r.out
    demand, target = draw_demand(setting.truth, seed), setting.panel.out.mean((1, 2))
    z = np.random.default_rng(seed + 10_000).standard_normal(demand.shape[:2])
    low, high = np.full(len(z), -5.0), np.full(len(z), 5.0)
    for _ in range(14):
        shift = (low + high) / 2
        stock = np.ceil(setting.truth.mean * np.exp(spread * z + shift[:, None]))
        sales, out = sell(demand, stock.astype(np.int64))
        empty = out.mean((1, 2)) > target
        low, high = np.where(empty, shift, low), np.where(empty, high, shift)
    return sales, out


def run_loop(setting, name, seed, ratio=3.0, life=2, retrain_every=7, newest_first=False,
             backtest=False, log=None, demand=None, margin=0.1, scale=1.0):
    """Play one policy from day WARM to the end.

    With backtest True the policy learns from the store's log instead of its own results and
    is played against logged sales as if they were demand: the usual offline comparison.
    """
    truth, panel = setting.truth, setting.panel
    n, days, h = truth.shape.shape
    log_sales, log_out = record(setting, seed) if log is None else log
    if backtest:
        sales, out, demand = log_sales, log_out, log_sales
    else:
        sales, out = np.zeros((n, days, h), np.int32), np.zeros((n, days, h), bool)
        sales[:, :WARM], out[:, :WARM] = log_sales[:, :WARM], log_out[:, :WARM]
    world = World(truth, seed, life=life, newest_first=newest_first, demand=demand)
    world.day = WARM
    policy = Policy(name, ratio, life, truth, margin, scale)
    kept = {k: np.zeros((n, days - WARM)) for k in ("target", "order", "sales", "waste", "out")}
    known_days = np.minimum(np.arange(days + retrain_every + life), days - 1)

    for t in range(WARM, days):
        seen = slice(max(0, t - WINDOW), t)
        history = replace(panel, sales=sales[:, seen], out=out[:, seen],
                          discount=panel.discount[:, seen],
                          discount_missing=panel.discount_missing[:, seen],
                          holiday=panel.holiday[seen], dates=panel.dates[seen])
        ahead = (t - WARM) % retrain_every
        if ahead == 0:
            policy.retrain(history, known_days[t:t + retrain_every + life - 1], panel)
        target = policy.target(ahead, history)
        order = np.maximum(target - world.stock.sum(1), 0)
        today = world.step(order)
        if not backtest:
            sales[:, t], out[:, t] = today.sales, today.out
        for k, v in (("target", target), ("order", order), ("sales", today.sales.sum(1)),
                     ("waste", today.waste), ("out", today.out.mean(1))):
            kept[k][:, t - WARM] = v
    return Run(demand=world.demand[:, WARM:].sum(2),
               logged_short=log_out[:, WARM:].any(2), **kept)
