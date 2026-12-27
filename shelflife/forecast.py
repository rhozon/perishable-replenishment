"""Distribution of daily demand for the days ahead, using only what a store has recorded.

The only things taken from the days ahead are the calendar and the planned discount.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import betainc

from .recover import MAX_DISCOUNT, fit_censored

EDGE_DAYS = 8.0      # days of evidence behind the level at the end of the history


@dataclass(frozen=True)
class Forecast:
    mean: np.ndarray       # (series, day ahead)
    variance: np.ndarray   # (series, day ahead) squared coefficient of variation beyond Poisson


def nb_cdf(k, mean, variance):
    """P(D <= k) for a count with this mean and variance mean + variance * mean**2."""
    return _nb_cdf(k, np.maximum(mean, 1e-9), 1.0 / np.maximum(variance, 1e-6), 0)


def _nb_cdf(k, mean, r, extra):
    """The same with shape r + extra and the success probability of shape r."""
    k = np.asarray(k, float)
    return np.where(k < 0, 0.0, betainc(r + extra, np.maximum(k, 0) + 1.0, r / (r + mean)))


def smallest(condition, start):
    """Smallest count where condition is true, for a condition that stays true from there."""
    high = np.maximum(np.ceil(start), 1.0)
    ok = condition(high)
    while not ok.all():
        high = np.where(ok, high, 2 * high)
        ok = condition(high)
    low = np.full_like(high, -1.0)
    while (high - low > 1).any():
        middle = np.floor((low + high) / 2)
        ok = condition(middle) | (high - low <= 1)
        low, high = np.where(ok, low, middle), np.where(ok & (high - low > 1), middle, high)
    return high


def quantile(forecast, q):
    m, v = forecast.mean, forecast.variance
    return smallest(lambda k: nb_cdf(k, m, v) >= q, m)


def day_type(dates, holiday):
    """0 to 6 from Monday to Sunday, with a public holiday on a weekday counted as Sunday."""
    weekday = (dates.astype("datetime64[D]").astype(int) + 3) % 7
    return np.where(holiday & (weekday < 5), 6, weekday)


def model_forecast(history, dates, holiday, discount, use_flag=True):
    """Censored gamma-Poisson model carried forward.

    With use_flag False the hours without stock are ignored and sales pass for demand.
    """
    if not use_flag:
        history = replace(history, out=np.zeros_like(history.out))
    fit, *_ = fit_censored(history)
    past, ahead = day_type(history.dates, history.holiday), day_type(dates, holiday)
    effect = np.ones((fit.day.shape[0], 7))
    for w in range(7):
        if (past == w).any():
            effect[:, w] = fit.day[:, past == w].mean(1)
    surprise = ((fit.day - effect[:, past]) ** 2).mean(1)[fit.category]
    x = np.minimum(1.0 - discount, MAX_DISCOUNT)
    mean = ((fit.level * fit.drift[:, -1])[:, None] * effect[fit.category][:, ahead]
            * np.exp(fit.slope[fit.category][:, None] * x))
    own = (1.0 / fit.size + surprise)[:, None]
    level_error = (own + 1.0 / np.maximum(mean, 0.1)) / EDGE_DAYS
    return Forecast(mean, own + level_error)


def flag_forecast(sold, short, past, ahead, iterations=30):
    """Forecast from daily sales and a yes or no for running out, one series per row.

    A day that ran out counts as "at least this much": its demand is replaced by what the
    current estimate expects above the units sold. This is the method behind the page's tool.
    """
    sold, short = sold.astype(float), short.astype(bool)
    n, t = sold.shape
    demand, square = sold.copy(), sold**2
    ceiling = 3.0 * np.maximum(sold.max(1, keepdims=True), 1.0)
    for _ in range(iterations):
        average = np.maximum(demand.mean(1), 0.05)
        effect = np.ones((n, 7))
        for w in range(7):
            days = past == w
            effect[:, w] = (demand[:, days].sum(1) + 2 * average) / (days.sum() + 2) / average
        level = np.maximum((demand / effect[:, past]).mean(1), 0.05)
        mean = level[:, None] * effect[:, past]
        excess = (square - 2 * mean * demand + mean**2 - mean).sum(1) / (mean**2).sum(1)
        variance = np.clip(excess * t / (t - 1.0), 0.02, 4.0)[:, None]
        # Moments of a count from s up: x P(x; r) = mean P(x - 1; r + 1) at the same p.
        r = 1.0 / variance
        above = 1.0 - _nb_cdf(sold - 1, mean, r, 0)
        usable = short & (above > 1e-6)
        above = np.where(usable, above, 1.0)
        first = mean * (1.0 - _nb_cdf(sold - 2, mean, r, 1)) / above
        second = mean**2 * (1 + variance) * (1.0 - _nb_cdf(sold - 3, mean, r, 2)) / above
        demand = np.where(usable, np.clip(first, sold, ceiling), sold)
        square = np.where(usable, np.clip(second + first, demand**2, 2 * ceiling**2), sold**2)
    v = variance + (variance + 1.0 / level[:, None]) / t
    return Forecast(level[:, None] * effect[:, ahead], np.broadcast_to(v, (n, len(ahead))))
