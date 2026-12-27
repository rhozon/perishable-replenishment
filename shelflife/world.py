"""A store where true demand is known, calibrated on the real series.

Shelves empty because of what was ordered and what customers wanted, never by a separate
draw. A policy only receives what a store would see: hourly sales, hours without stock,
expired units and what is left. True demand is kept by the world for the final scoring.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr

from .recover import fit_censored


@dataclass(frozen=True)
class Truth:
    mean: np.ndarray           # (series, day) expected demand
    shape: np.ndarray          # (series, day, hour) share of the day
    store: np.ndarray          # (series,) store index
    store_variance: float      # variance of the shock shared by the store
    own_variance: np.ndarray   # (series,) variance of the shock of each series
    peaks: bool = False        # own shocks as rare busy days instead of gamma
    idle: float = 0.0          # chance of a day without any buyer, beyond what the shocks give

    @property
    def n(self):
        return self.mean.shape[0]

    @property
    def variance(self):
        """Squared coefficient of variation of daily demand beyond Poisson."""
        shocks = (1 + self.store_variance) * (1 + self.own_variance)
        return shocks / (1 - self.idle) - 1.0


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
    own = np.maximum(1.0 / fit.size - shared, 0.0)
    r = fit.size[:, None]
    no_sale = (r / (r + expected)) ** r
    idle = max(((y == 0) - no_sale)[usable].mean(), 0.0)
    return Truth(mean=fit.mean, shape=fit.shape[fit.category][:, panel.holiday.astype(int)],
                 store=store, store_variance=shared, own_variance=own, idle=float(idle))


def _gamma(rng, variance, size):
    variance = np.maximum(variance, 1e-6)
    return rng.gamma(1.0 / variance, variance, size)


def draw_demand(truth, seed):
    """Hourly demand for every series and day, fixed by the seed."""
    rng = np.random.default_rng(seed)
    n, t = truth.mean.shape
    common = _gamma(rng, truth.store_variance, (truth.store.max() + 1, t))[truth.store]
    if truth.peaks:            # one day in ten is busy; same mean and variance as the gamma
        lift = np.minimum(np.sqrt(9.0 * truth.own_variance[:, None]), 9.0)
        own = np.where(rng.random((n, t)) < 0.1, 1.0 + lift, 1.0 - lift / 9.0)
    else:
        own = _gamma(rng, truth.own_variance[:, None], (n, t))
    active = rng.random((n, t)) >= truth.idle
    rate = truth.mean * common * own * active / (1.0 - truth.idle)
    return rng.poisson(rate[:, :, None] * truth.shape)


def sell(demand, stock):
    """Hourly sales and empty-shelf hours for demand (.., hour) and stock (..)."""
    after = np.minimum(np.cumsum(demand, -1), stock[..., None])
    sales = np.diff(after, axis=-1, prepend=0)
    start = np.concatenate([np.zeros_like(after[..., :1]), after[..., :-1]], -1)
    return sales, start >= stock[..., None]


class World:
    def __init__(self, truth, seed, life=1, newest_first=False, demand=None):
        self.n, self.day, self.life = truth.n, 0, life
        self.newest_first = newest_first
        self.stock = np.zeros((truth.n, life), np.int64)   # column 0 expires first
        self._demand = draw_demand(truth, seed) if demand is None else demand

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

    @property
    def demand(self):
        """Hourly demand of every day. For scoring only, never for policies."""
        return self._demand

    def true_demand(self):
        """Daily demand of the days already played. For scoring only, never for policies."""
        return self._demand[:, :self.day].sum(2)


@dataclass(frozen=True)
class Replay:
    sales: np.ndarray    # (series, day, hour)
    out: np.ndarray


def stock_factor(truth, panel, width=3.0, prior_days=0.3, spread_days=10.0, iterations=40):
    """Stock over expected demand as the real store ran it: its slow path and daily spread.

    When the shelf is empty at closing time the day's sales are the day's stock. On other
    days the stock was at least what was sold. Both kinds of day enter a censored normal
    model of the log factor whose mean moves over about ten days. Each series has its own
    spread, with all series together counting as spread_days days of evidence.
    """
    sold = panel.sales.sum(2)
    known = panel.out[:, :, -1] & ~panel.out.all(2)
    used = ~panel.out.all(2)
    q = np.log(np.maximum(sold, 0.5) / np.maximum(truth.mean, 1e-6))
    day = np.arange(q.shape[1])
    kernel = np.exp(-0.5 * ((day[:, None] - day) / width) ** 2)
    path, spread = np.zeros_like(q), np.full((len(q), 1), 0.5)
    days = used.sum(1, keepdims=True)
    for _ in range(iterations):
        z = (q - path) / spread
        hazard = np.exp(-0.5 * z**2 - log_ndtr(-z)) / np.sqrt(2 * np.pi)
        value = np.where(known, q, path + spread * hazard)
        square = np.where(known, z**2, 1.0 + z * hazard)
        variance = spread**2 * np.where(used, square, 0.0)
        pooled = variance.sum() / days.sum()
        spread = np.sqrt((variance.sum(1, keepdims=True) + spread_days * pooled)
                         / (days + spread_days))
        average = (value * used).sum(1, keepdims=True) / np.maximum(days, 1)
        path = (((value * used) @ kernel + prior_days * average)
                / (used.astype(float) @ kernel + prior_days))
    return path, spread


def retailer_replay(truth, panel, seed):
    """Sales a store like the real one would have recorded.

    Daily stock is expected demand times the factor of stock_factor, shifted by one constant
    per series to give that series its own stockout rate. Days flagged empty from opening to
    closing, often weeks before a product launch, get only the few units they sold.
    """
    rng = np.random.default_rng(seed + 10_000)
    demand = draw_demand(truth, seed)
    n, t, _ = demand.shape
    target, empty, sold = panel.out.mean((1, 2)), panel.out.all(2), panel.sales.sum(2)
    path, spread = stock_factor(truth, panel)
    factor = path + spread * rng.standard_normal((n, t))
    low, high = np.full(n, -5.0), np.full(n, 5.0)
    for _ in range(14):
        shift = (low + high) / 2
        stock = np.where(empty, sold, np.ceil(truth.mean * np.exp(factor + shift[:, None])))
        sales, out = sell(demand, stock.astype(np.int64))
        too_empty = out.mean((1, 2)) > target
        low, high = np.where(too_empty, shift, low), np.where(too_empty, high, shift)
    return Replay(sales, out)
