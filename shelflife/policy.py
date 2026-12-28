"""Ordering rules. Each one sees only recorded sales, hours without stock and the calendar.

Orders are placed at night and arrive before opening. Costs are in units of one wasted item;
`ratio` is the cost of one lost sale in that unit.
"""

import numpy as np

from .forecast import Forecast, day_type, flag_forecast, model_forecast, nb_cdf, smallest

NAMES = {
    "P0": "average of the last four sales on the same weekday, plus 10%",
    "P1": "best quantile, taking recorded sales as demand",
    "P2": "best quantile, with the censored demand model",
    "P3": "P2, with a larger order once every two weeks to learn",
    "P4": "P0, plus 20% after a day that ran out",
    "H": "P4 with the margin that suits it best instead of 10%",
    "S": "best quantile from daily sales and a yes or no for running out",
    "T": "best quantile, knowing the true distribution",
}
PROBE_EVERY = 14
FLAG_DAYS = 28       # history used by S
RULES = ("P0", "P4", "H")


def stock_target(forecast, day, life, ratio):
    """Stock to have at opening.

    One more unit avoids a lost sale if today's demand exceeds the stock, and is wasted if
    demand until it expires does not reach it. The target is where both costs meet. Later
    orders do not enter: they arrive before opening and leave the shelf after older units.
    For a one-day product this is the ratio / (ratio + 1) quantile. For longer lives it is an
    approximation that stocks a little too little: units already on the shelf expire sooner,
    so part of the waste it counts would have been sold. `scale` in Policy corrects for that.
    """
    m, v = forecast.mean[:, day], forecast.variance[:, day]
    mean, variance = (x[:, day:day + life] for x in (forecast.mean, forecast.variance))
    total = mean.sum(1)
    spread = (variance * mean**2).sum(1) / np.maximum(total, 1e-9) ** 2
    return smallest(
        lambda y: nb_cdf(y, total, spread) >= ratio * (1.0 - nb_cdf(y, m, v)), m)


class Policy:
    def __init__(self, name, ratio, life, truth=None, margin=0.1, scale=1.0):
        if name not in NAMES:
            raise ValueError(name)
        self.name, self.ratio, self.life, self.truth = name, ratio, life, truth
        self.margin, self.scale, self.forecast = margin, scale, None

    def retrain(self, history, days, calendar):
        """Learn from the days in history and look at the calendar of the days ahead."""
        dates, holiday = calendar.dates[days], calendar.holiday[days]
        if self.name in ("P1", "P2", "P3"):
            self.forecast = model_forecast(history, dates, holiday, calendar.discount[:, days],
                                           use_flag=self.name != "P1")
        elif self.name == "S":
            past = day_type(history.dates, history.holiday)
            self.forecast = flag_forecast(history.sales.sum(2)[:, -FLAG_DAYS:],
                                          history.out[:, -FLAG_DAYS:, -1], past[-FLAG_DAYS:],
                                          day_type(dates, holiday))
        elif self.name == "T":
            mean = self.truth.mean[:, days]
            self.forecast = Forecast(mean, np.broadcast_to(self.truth.variance[:, None],
                                                           mean.shape))

    def target(self, ahead, history):
        """Stock to have at opening, `ahead` days after the last training."""
        t = history.sales.shape[1]
        if self.name in RULES:
            same_weekday = [t - 7 * k for k in range(1, 5)]
            level = (1 + self.margin) * history.sales[:, same_weekday].sum(2).mean(1)
            if self.name != "P0":
                level = np.where(history.out[:, -1, -1], 1.2 * level, level)
            return np.ceil(level)
        y = stock_target(self.forecast, ahead, self.life, self.ratio)
        if self.name == "P3":
            day = int(history.dates[-1].astype("datetime64[D]").astype(int)) + 1
            probing = (np.arange(len(y)) + day) % PROBE_EVERY == 0
            more = stock_target(self.forecast, ahead, self.life, 4 * self.ratio)
            y = np.where(probing, more, y)
        return y if self.scale == 1 else np.ceil(self.scale * y - 1e-9)
