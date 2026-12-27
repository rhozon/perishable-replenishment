"""A store where true demand is known, calibrated on the real series.

Shelves empty because of what was ordered and what customers wanted, never by a separate
draw. A policy only receives what a store would see: hourly sales, hours without stock,
expired units and what is left. True demand is kept by the world for the final scoring.
"""

from dataclasses import dataclass

import numpy as np

from .recover import fit_censored


@dataclass(frozen=True)
class Truth:
    mean: np.ndarray           # (series, day) expected demand
    shape: np.ndarray          # (series, day, hour) share of the day
    store: np.ndarray          # (series,) store index
    store_variance: float      # variance of the shock shared by the store
    own_variance: np.ndarray   # (series,) variance of the shock of each series

    @property
    def n(self):
        return self.mean.shape[0]


@dataclass(frozen=True)
class Seen:
    sales: np.ndarray    # (series, hour)
    out: np.ndarray      # (series, hour) True when the shelf was empty at the start of the hour
    waste: np.ndarray    # (series,) units expired at closing time


def calibrate(panel):
    fit, y, a, _ = fit_censored(panel)
    _, store = np.unique(panel.store, return_inverse=True)
    expected = fit.mean * a
    usable = a > 0.5
    residual = np.where(usable, (y - expected) / np.maximum(expected, 1e-9), 0.0)
    # Products of the same store on the same day: average cross product of their residuals.
    k = store.max() + 1
    total, square, count = (np.zeros((k, y.shape[1])) for _ in range(3))
    np.add.at(total, store, residual)
    np.add.at(square, store, residual**2)
    np.add.at(count, store, usable.astype(float))
    pairs = (count * (count - 1)).sum()
    shared = max((total**2 - square).sum() / pairs, 0.0) if pairs else 0.0
    whole = 1.0 / fit.size[fit.category]
    shared = min(shared, 0.9 * whole.min())
    return Truth(mean=fit.mean, shape=fit.shape[fit.category][:, panel.holiday.astype(int)],
                 store=store, store_variance=shared, own_variance=whole - shared)


def _gamma(rng, variance, size):
    variance = np.maximum(variance, 1e-6)
    return rng.gamma(1.0 / variance, variance, size)


def draw_demand(truth, seed):
    """Hourly demand for every series and day, fixed by the seed."""
    rng = np.random.default_rng(seed)
    n, t = truth.mean.shape
    common = _gamma(rng, truth.store_variance, (truth.store.max() + 1, t))[truth.store]
    own = _gamma(rng, truth.own_variance[:, None], (n, t))
    return rng.poisson((truth.mean * common * own)[:, :, None] * truth.shape)


def sell(demand, stock):
    """Hourly sales and empty-shelf hours for demand (.., hour) and stock (..)."""
    after = np.minimum(np.cumsum(demand, -1), stock[..., None])
    sales = np.diff(after, axis=-1, prepend=0)
    start = np.concatenate([np.zeros_like(after[..., :1]), after[..., :-1]], -1)
    return sales, start >= stock[..., None]


class World:
    def __init__(self, truth, seed, life=1, newest_first=False):
        self.n, self.day, self.life = truth.n, 0, life
        self.newest_first = newest_first
        self.stock = np.zeros((truth.n, life), np.int64)   # column 0 expires first
        self._demand = draw_demand(truth, seed)

    def step(self, order):
        self.stock[:, -1] += np.maximum(np.rint(order), 0).astype(np.int64)
        sales, out = sell(self._demand[:, self.day], self.stock.sum(1))
        left = sales.sum(1)
        columns = range(self.life)
        for c in (reversed(columns) if self.newest_first else columns):
            taken = np.minimum(self.stock[:, c], left)
            self.stock[:, c] -= taken
            left = left - taken
        waste = self.stock[:, 0].copy()
        self.stock[:, :-1] = self.stock[:, 1:]
        self.stock[:, -1] = 0
        self.day += 1
        return Seen(sales, out, waste)

    def true_demand(self):
        """Daily demand of the days already played. For scoring only, never for policies."""
        return self._demand[:, :self.day].sum(2)


@dataclass(frozen=True)
class Replay:
    sales: np.ndarray    # (series, day, hour)
    out: np.ndarray


def retailer_replay(truth, panel, seed, spreads=(0.2, 0.4, 0.6, 0.8, 1.0)):
    """Sales a store like the real one would have recorded.

    The real orders are unknown. Daily stock is expected demand times a factor with one
    level per series, chosen to give that series its own stockout rate, and a spread shared
    by all, chosen to give the share of days with any stockout. Days with no stock at all
    are drawn at the real rate.
    """
    rng = np.random.default_rng(seed + 10_000)
    demand = draw_demand(truth, seed)
    n, t, _ = demand.shape
    target = panel.out.mean((1, 2))
    empty = rng.random((n, t)) < panel.out.all(2).mean(1, keepdims=True)
    z = rng.standard_normal((n, t))
    best = None
    for spread in spreads:
        low, high = np.full(n, -5.0), np.full(n, 5.0)
        for _ in range(14):
            mid = (low + high) / 2
            stock = np.where(empty, 0, np.ceil(truth.mean * np.exp(mid[:, None] + spread * z)))
            sales, out = sell(demand, stock.astype(np.int64))
            too_empty = out.mean((1, 2)) > target
            low, high = np.where(too_empty, mid, low), np.where(too_empty, high, mid)
        gap = abs(out.any(2).mean() - panel.out.any(2).mean())
        if best is None or gap < best[0]:
            best = (gap, sales, out)
    return Replay(best[1], best[2])
