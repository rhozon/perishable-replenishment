from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import nbinom

from shelflife.forecast import (Forecast, day_type, flag_forecast, model_forecast, nb_cdf,
                                quantile)
from shelflife.judge import cost, rank, recorded_margin, regret
from shelflife.loop import WARM, calibrated, run_loop, stable
from shelflife.policy import NAMES, Policy, stock_target
from shelflife.recover import sellout_mask
from shelflife.world import calibrate, draw_demand
from scripts.forecasts import predict
from tests.test_recover import panel


@pytest.fixture(scope="module")
def setting():
    m, _ = sellout_mask(panel(n=80, days=56), np.random.default_rng(1), share=0.4)
    return calibrated(calibrate(m), m)


def coming(p, days):
    return p.dates[days], p.holiday[days], p.discount[:, days]


def test_nb_cdf_matches_scipy():
    k, m, v = np.arange(0, 60), 12.0, 0.3
    assert np.allclose(nb_cdf(k, m, v), nbinom.cdf(k, 1 / v, 1 / (1 + v * m)))


def test_quantiles_do_not_cross():
    f = Forecast(np.array([[0.2, 3.0, 80.0]]), np.array([[1.5, 0.3, 0.05]]))
    q = np.stack([quantile(f, x) for x in (0.05, 0.25, 0.5, 0.75, 0.9, 0.99)])
    assert (np.diff(q, axis=0) >= 0).all()
    assert q[2].tolist() == [[nbinom.ppf(0.5, 1 / v, 1 / (1 + v * m))
                              for m, v in ((0.2, 1.5), (3.0, 0.3), (80.0, 0.05))]]


def test_study_forecasts_do_not_see_the_future():
    """The whole panel is handed over, as in the study; later sales and stockouts change."""
    p = panel(n=80, days=70)
    changed = replace(p, sales=p.sales.copy(), out=p.out.copy())
    changed.sales[:, 63:] = 999
    changed.out[:, 63:] = True
    a, b = (predict(x, 63) for x in (p, changed))
    assert set(a) >= {"censored_model", "model_ignoring_stockouts", "daily_flag", "boosted"}
    assert all((a[k] == b[k]).all() for k in a)


def test_the_flag_changes_nothing_when_nothing_ran_out():
    p = panel()
    a, b = (model_forecast(p.days(0, 50), *coming(p, slice(50, 57)), use_flag=x)
            for x in (True, False))
    assert (a.mean == b.mean).all()


def test_the_flag_removes_most_of_the_bias():
    p = panel(n=300, days=56)
    m, truth = sellout_mask(p, np.random.default_rng(1), share=0.4)
    kind = day_type(p.dates, np.zeros(56, bool))
    raw = m.sales.sum(2).mean() / truth.mean() - 1
    assert raw < -0.1
    daily = flag_forecast(m.sales.sum(2), m.out[:, :, -1], kind, kind[:7])
    hourly = model_forecast(m, *coming(p, slice(0, 7)))
    for f in (daily, hourly):
        assert abs(f.mean.mean() / truth.mean() - 1) < abs(raw) / 3


def test_flag_forecast_without_stockouts_is_the_average():
    p = panel(n=20, days=56)
    kind = day_type(p.dates, np.zeros(56, bool))
    y = p.sales.sum(2)
    f = flag_forecast(y, np.zeros(y.shape, bool), kind, kind[:7])
    assert np.allclose(f.mean.mean(1), y.mean(1), rtol=0.03)


def test_one_day_target_is_the_exact_quantile():
    f = Forecast(np.array([[4.0], [20.0]]), np.array([[0.5], [0.1]]))
    exact = [nbinom.ppf(0.75, 1 / v, 1 / (1 + v * m)) for m, v in ((4.0, 0.5), (20.0, 0.1))]
    assert stock_target(f, 0, 1, 3.0).tolist() == exact


def test_dearer_lost_sales_and_longer_life_never_reduce_the_target():
    f = Forecast(np.full((3, 4), [[2.0], [9.0], [60.0]]), np.full((3, 4), 0.2))
    y = np.array([[stock_target(f, 0, life, r) for r in (0.5, 1, 3, 9, 30)]
                  for life in (1, 2, 4)])
    assert (np.diff(y, axis=0) >= 0).all() and (np.diff(y, axis=1) >= 0).all()
    assert (y >= 0).all()


@pytest.mark.parametrize("name", NAMES)
def test_loop_balances_and_repeats(setting, name):
    a, b = run_loop(setting, name, 5), run_loop(setting, name, 5)
    assert (a.order == b.order).all() and (a.sales == b.sales).all()
    assert (a.order >= 0).all() and (a.sales <= a.demand).all()
    assert (a.order.sum(1) >= a.sales.sum(1) + a.waste.sum(1)).all()


@pytest.mark.parametrize("name", [k for k in NAMES if k != "T"])
def test_demand_hidden_by_an_empty_shelf_changes_no_order(setting, name):
    a = run_loop(setting, name, 5)
    demand = draw_demand(setting.truth, 5)
    assert (a.demand == demand[:, WARM:].sum(2)).all()
    demand[:, WARM:, -1] += 50 * (a.sales < a.demand)
    b = run_loop(setting, name, 5, demand=demand)
    assert (a.order == b.order).all() and (b.demand.sum() > a.demand.sum())


def test_recorded_margin_ranks_like_the_truth(setting):
    """Lost margin is demand minus sales, and every policy faces the same demand."""
    runs = {k: run_loop(setting, k, 5) for k in ("P0", "P1", "P2", "P4")}
    truth = {k: cost(r, 3.0) for k, r in runs.items()}
    assert rank(truth) == rank({k: -recorded_margin(r, 3.0) for k, r in runs.items()})


def test_judges_agree_when_the_log_hides_nothing(setting):
    demand = draw_demand(setting.truth, 5)
    log = (demand, np.zeros(demand.shape, bool))
    live = run_loop(setting, "T", 5, log=log)
    offline = run_loop(setting, "T", 5, log=log, backtest=True)
    assert cost(live, 3.0) == cost(offline, 3.0)
    assert cost(offline, 3.0, days=~offline.logged_short) == cost(offline, 3.0)


def test_regret_is_zero_only_for_the_right_choice():
    truth = {"a": 10.0, "b": 12.0}
    assert regret(truth, truth) == 0
    assert np.isclose(regret({"a": 5.0, "b": 1.0}, truth), 20.0)


def test_stable_world_keeps_its_level(setting):
    s = stable(setting.truth, setting.panel, 120)
    weeks = s.truth.mean[:, :119].reshape(80, 17, 7).sum(2)
    assert np.allclose(weeks, weeks[:, :1])
    r = run_loop(s, "P2", 3)
    assert r.order.shape == (80, 120 - WARM)


def test_busy_day_world_has_the_same_mean_and_variance(setting):
    t = replace(setting.truth, own_variance=np.full(80, 0.3), idle=0.0)
    a, b = (np.concatenate([draw_demand(replace(t, peaks=x), s).sum(2) for s in range(8)], 1)
            for x in (False, True))
    assert abs(b.mean() / a.mean() - 1) < 0.03
    assert abs(b.var(1).mean() / a.var(1).mean() - 1) < 0.1


@pytest.mark.parametrize("name", [k for k in NAMES if k != "T"])
def test_orders_do_not_depend_on_what_happens_later(setting, name):
    """Different demand from day 45 on: orders up to that day, included, are the same."""
    demand = draw_demand(setting.truth, 5)
    later = demand.copy()
    later[:, 45:] = 3 * later[:, 45:] + 1
    a, b = (run_loop(setting, name, 5, demand=x) for x in (demand, later))
    same = 45 - WARM + 1
    assert (a.order[:, :same] == b.order[:, :same]).all()
    assert (a.order[:, same:] != b.order[:, same:]).any()


def test_live_score_needs_the_cost_of_a_lost_sale():
    """More sales and more waste: better when a lost sale is dear, whatever plain counts say."""
    class Result:
        def __init__(self, sold, wasted):
            self.sales, self.waste = np.array([sold]), np.array([wasted])
            self.demand = np.array([100.0])
    careful, generous = Result(90.0, 2.0), Result(95.0, 10.0)
    assert careful.sales.sum() - careful.waste.sum() > generous.sales.sum() - generous.waste.sum()
    assert recorded_margin(generous, 3.0) > recorded_margin(careful, 3.0)
    assert cost(generous, 3.0) < cost(careful, 3.0)


def test_scale_multiplies_the_target(setting):
    a, b = (run_loop(setting, "T", 5, scale=s) for s in (1.0, 1.5))
    assert (b.target == np.ceil(1.5 * a.target)).all()


def test_unknown_policy_is_refused():
    with pytest.raises(ValueError):
        Policy("P9", 3.0, 1)
