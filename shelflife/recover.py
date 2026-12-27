"""Estimate the demand that an empty shelf hid.

R0  recorded sales, untouched
R1  sales divided by the share of the usual day that had stock
R2  censored gamma-Poisson model: level and slow drift per series, day and discount effects
    per category
R3  R2 corrected hour by hour with gradient boosting

In R2 the day has a gamma shock G and hourly demand is Poisson(rate x G). Whether the shelf
empties depends on sales up to that moment and on nothing after it, so the likelihood of a
day cut short is the same as that of a day observed for a fixed time. That is what lets the
model use sold-out days without knowing how much stock there was.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import gammaln

METHODS = ("R0", "R1", "R2", "R3")
LAST_HOUR = 0.5      # exposure of the hour in which the shelf empties
MAX_DISCOUNT = 0.5   # deeper discounts are 1% of days; the exponential effect stops here
MIN_SHARE = 0.25     # below this share of the day, R1 falls back to the series average


@dataclass(frozen=True)
class Recovery:
    demand: np.ndarray          # (series, day)
    no_information: np.ndarray  # (series, day) True when the shelf was empty all day


@dataclass(frozen=True)
class Censored:
    level: np.ndarray       # (series,) units on a neutral day
    day: np.ndarray         # (category, day)
    slope: np.ndarray       # (category,) log effect of a discount of 100%
    drift: np.ndarray       # (series, day) slow change of the level
    size: np.ndarray        # (series,) gamma shape of the day shock
    shape: np.ndarray       # (category, holiday, hour) share of the day's demand
    category: np.ndarray    # (series,) index into the arrays above
    mean: np.ndarray        # (series, day) expected demand


def day_shape(panel, category, k, prior=2000.0):
    """Share of demand per hour, from days without stockouts, shrunk to the overall shape."""
    full = ~panel.out.any(2)
    raw = np.zeros((k, 2, panel.sales.shape[2]))
    for h in (0, 1):
        days = panel.holiday == bool(h)
        by_series = (panel.sales[:, days] * full[:, days, None]).sum(1)
        np.add.at(raw[:, h], category, by_series)
    total = raw.sum((0, 1)) + 1.0
    raw += prior * total / total.sum()
    return raw / raw.sum(2, keepdims=True)


def exposure(panel):
    """Fraction of each hour with stock on the shelf."""
    e = (~panel.out).astype(float)
    before = np.zeros_like(panel.out)
    before[:, :, :-1] = panel.out[:, :, 1:] & ~panel.out[:, :, :-1]
    e[before & (panel.sales > 0)] = LAST_HOUR
    return e


SIZES = np.geomspace(0.5, 100.0, 24)


def _size_by_likelihood(y, m, category, k, prior_days=30.0):
    """Shape of the day shock, by likelihood: moments are biased when busy days are cut.

    Each series has its own, with the category counting as prior_days days of evidence.
    """
    used = m > 0
    log_m = np.log(np.maximum(m, 1e-9))
    own = np.empty((len(SIZES), len(y)))
    for i, r in enumerate(SIZES):
        ll = gammaln(r + y) - gammaln(r) + r * np.log(r) + y * log_m - (r + y) * np.log(r + m)
        own[i] = np.where(used, ll, 0.0).sum(1)
    days = np.maximum(_by_category(used.sum(1).astype(float), category, k), 1.0)
    group = np.stack([_by_category(s, category, k) for s in own]) / days
    return SIZES[(own + prior_days * group[:, category]).argmax(0)]


def _smooth_ratio(ratio, weight, width=5.0, prior_days=2.0):
    """Local average of ratio over about two weeks, pulled to one when there is little data."""
    t = np.arange(ratio.shape[1])
    kernel = np.exp(-0.5 * ((t[:, None] - t) / width) ** 2)
    typical = weight.sum(1, keepdims=True) / np.maximum((weight > 0).sum(1, keepdims=True), 1)
    prior = prior_days * typical + 1e-6
    return ((ratio * weight) @ kernel + prior) / (weight @ kernel + prior)


def _by_category(values, category, k):
    out = np.zeros((k,) + values.shape[1:])
    np.add.at(out, category, values)
    return out


def fit_censored(panel, iterations=12):
    _, category = np.unique(panel.cat1, return_inverse=True)
    k = category.max() + 1
    shape = day_shape(panel, category, k)
    e = exposure(panel)
    a = (shape[category][:, panel.holiday.astype(int)] * e).sum(2)
    y = np.where(panel.out, 0, panel.sales).sum(2).astype(float)
    x = np.minimum(1.0 - panel.discount, MAX_DISCOUNT)

    level = (y.sum(1) + 1.0) / (a.sum(1) + 1.0)
    day, drift = np.ones((k, y.shape[1])), np.ones_like(y)
    slope, size = np.zeros(k), np.full(len(y), 4.0)

    def expected(level, drift, day, slope):
        return level[:, None] * drift * day[category] * np.exp(slope[category][:, None] * x)

    def compare(mean):
        """Sales over expectation, and how much each day says about it."""
        m = mean * a
        return (np.where(m > 0, y / np.maximum(m, 1e-9), 1.0), m / (1.0 + m / size[:, None]))

    # Each effect is re-estimated from scratch given the others, so its pull towards one
    # is applied once and does not fade as the loop goes on.
    for _ in range(iterations):
        ratio, w = compare(expected(level, drift, np.ones_like(day), slope))
        day = (_by_category(ratio * w, category, k) + 20.0) / (_by_category(w, category, k) + 20.0)
        scale = day.mean(1)
        day, level = day / scale[:, None], level * scale[category]

        ratio, w = compare(expected(level, drift, day, slope))
        center = _by_category((w * x).sum(1), category, k) / np.maximum(
            _by_category(w.sum(1), category, k), 1e-9)
        xc = x - center[category][:, None]
        grad = _by_category((w * (ratio - 1.0) * xc).sum(1), category, k)
        hess = _by_category((w * xc * xc).sum(1), category, k) + 1.0
        slope = np.clip(slope + np.clip(grad / hess, -1, 1), 0.0, 6.0)

        ratio, w = compare(expected(level, drift, day, slope))
        level = level * ((ratio * w).sum(1) + 1e-6) / (w.sum(1) + 1e-6)

        ratio, w = compare(expected(level, np.ones_like(drift), day, slope))
        drift = _smooth_ratio(ratio, w)

        size = _size_by_likelihood(y, expected(level, drift, day, slope) * a, category, k)
    mean = expected(level, drift, day, slope)
    return Censored(level, day, slope, drift, size, shape, category, mean), y, a, e


def _boosted_rate(panel, fit, y, a, e, seed=0, max_rows=1_500_000):
    import lightgbm as lgb

    n, t, h = panel.sales.shape
    hourly = fit.shape[fit.category][:, panel.holiday.astype(int)] * fit.mean[:, :, None]
    r = fit.size[:, None, None]
    # Only hours before the current one: later hours would reveal that the shelf is about to
    # empty, and the hours just before that happens are the busiest of the day.
    sold, due = np.where(panel.out, 0, panel.sales), hourly * e
    seen = np.cumsum(sold, 2) - sold
    expected = np.cumsum(due, 2) - due
    pace = (r + seen) / (r + expected)
    base = hourly * pace
    weekday = (panel.dates.astype(int) + 3) % 7
    shape = (n, t, h)
    columns = [np.log(pace), np.broadcast_to(np.log(fit.level)[:, None, None], shape),
               np.broadcast_to(np.arange(h), shape), np.broadcast_to(weekday[None, :, None], shape),
               np.broadcast_to(panel.discount[:, :, None], shape),
               np.broadcast_to(fit.category[:, None, None], shape),
               np.log1p(expected)]
    x = np.stack([np.asarray(c, np.float32).ravel() for c in columns], 1)
    ok = np.flatnonzero((e > 0).ravel())
    rng = np.random.default_rng(seed)
    if len(ok) > max_rows:
        ok = rng.choice(ok, max_rows, replace=False)
    offset = np.log(np.maximum(base, 1e-9)).ravel()
    data = lgb.Dataset(x[ok], panel.sales.ravel()[ok], init_score=offset[ok])
    params = dict(objective="poisson", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500,
                  verbose=-1, num_threads=4, seed=seed, deterministic=True)
    booster = lgb.train(params, data, num_boost_round=80)
    return base * np.exp(booster.predict(x, raw_score=True, num_threads=4)).reshape(shape)


def recover(panel, method):
    sold = panel.sales.sum(2).astype(float)
    blind = panel.out.all(2)
    if method == "R0":
        return Recovery(sold, blind)
    if method == "R1":
        _, category = np.unique(panel.cat1, return_inverse=True)
        shape = day_shape(panel, category, category.max() + 1)
        share = (shape[category][:, panel.holiday.astype(int)] * ~panel.out).sum(2)
        usable = share >= MIN_SHARE
        scaled = np.where(usable, sold / np.where(usable, share, 1.0), 0.0)
        average = (scaled.sum(1) + 1.0) / (usable.sum(1) + 1.0)
        return Recovery(np.maximum(np.where(usable, scaled, average[:, None]), sold), blind)

    fit, y, a, e = fit_censored(panel)
    if method == "R2":
        hourly = fit.shape[fit.category][:, panel.holiday.astype(int)] * fit.mean[:, :, None]
        r = fit.size[:, None]
        hourly = hourly * ((r + y) / (r + fit.mean * a))[:, :, None]
    elif method == "R3":
        hourly = _boosted_rate(panel, fit, y, a, e)
    else:
        raise ValueError(method)
    lost = np.where(panel.out, np.maximum(hourly - panel.sales, 0), hourly * (1 - e)).sum(2)
    return Recovery(sold + lost, blind)


def sellout_mask(panel, rng, share=0.45, spread=0.5, only_full=False):
    """Empty the shelf on days that had stock all day, and keep the true demand.

    The stock of each day is drawn without looking at that day's demand, so busy days are the
    ones that run out. Days with real stockouts stay as they are, or lose all their
    information with only_full: those days are busier than the others, and leaving them in
    would pull the estimates of the tested days up.
    """
    truth = panel.sales.sum(2)
    full = ~panel.out.any(2)
    average = np.maximum((truth * full).sum(1) / np.maximum(full.sum(1), 1), 0.5)
    z = np.exp(spread * rng.standard_normal(truth.shape)) * average[:, None]
    low, high = 0.05, 20.0
    for _ in range(40):
        mid = np.sqrt(low * high)
        cut = (np.ceil(z * mid) < truth)[full].mean()
        low, high = (mid, high) if cut > share else (low, mid)
    stock = np.where(full, np.ceil(z * mid), np.inf)[:, :, None]
    after = np.minimum(np.cumsum(panel.sales, 2), stock)
    sales = np.diff(after, axis=2, prepend=0).astype(panel.sales.dtype)
    short = truth[:, :, None] > stock
    empty = np.zeros_like(panel.out)
    empty[:, :, 1:] = (after >= stock)[:, :, :-1]
    out = panel.out | (empty & short)
    if only_full:
        out[~full] = True
        sales[~full] = 0
    return replace(panel, sales=sales, out=out), truth
