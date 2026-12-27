from dataclasses import replace

import numpy as np
import pytest

from shelflife.data import HOURS, Panel
from shelflife.recover import METHODS, fit_censored, recover, sellout_mask


def panel(rate=1.0, n=60, days=60, seed=0):
    rng = np.random.default_rng(seed)
    level = rng.gamma(4, rate / 4, n)[:, None, None]
    shock = rng.gamma(4, 1 / 4, (n, days))[:, :, None]
    sales = rng.poisson(np.broadcast_to(level * shock, (n, days, HOURS))).astype(np.int32)
    zero = np.zeros(n, int)
    return Panel(sales=sales, out=np.zeros_like(sales, bool), discount=np.ones((n, days)),
                 discount_missing=np.zeros((n, days), bool), holiday=np.arange(days) % 7 > 4,
                 dates=np.datetime64("2024-04-01") + np.arange(days), city=zero,
                 store=np.arange(n) // 10, product=np.arange(n), cat1=zero, cat3=zero)


@pytest.mark.parametrize("method", METHODS)
def test_nothing_changes_without_stockouts(method):
    p = panel()
    assert np.allclose(recover(p, method).demand, p.sales.sum(2))


@pytest.mark.parametrize("method", METHODS)
def test_never_below_recorded_sales(method):
    m, _ = sellout_mask(panel(), np.random.default_rng(1), share=0.5)
    assert (recover(m, method).demand >= m.sales.sum(2) - 1e-9).all()


def test_mask_sells_out_the_busy_days():
    p = panel()
    m, truth = sellout_mask(p, np.random.default_rng(1), share=0.5)
    cut = m.out.any(2)
    assert (truth == p.sales.sum(2)).all()
    assert abs((m.sales.sum(2) < truth).mean() - 0.5) < 0.05
    assert truth[cut].mean() > truth[~cut].mean()
    assert (m.sales[m.out] == 0).all()


def test_mask_leaves_real_stockouts_alone():
    p = panel()
    p.out[0, 0, 10:] = True
    m, _ = sellout_mask(p, np.random.default_rng(1), share=0.5)
    assert (m.sales[0, 0] == p.sales[0, 0]).all() and (m.out[0, 0] == p.out[0, 0]).all()


def test_censored_model_removes_most_of_the_bias():
    m, truth = sellout_mask(panel(n=200), np.random.default_rng(1), share=0.5)
    bias = {k: recover(m, k).demand.sum() / truth.sum() - 1 for k in ("R0", "R2")}
    assert bias["R0"] < -0.05
    assert abs(bias["R2"]) < abs(bias["R0"]) / 4


def test_day_without_any_stock_is_flagged_and_filled():
    p = panel()
    p.sales[3, 5] = 0
    p.out[3, 5] = True
    for k in ("R1", "R2"):
        r = recover(p, k)
        assert r.no_information[3, 5] and r.no_information.sum() == 1
        assert r.demand[3, 5] > 0


def test_boosted_model_does_not_learn_from_the_burst_before_an_empty_shelf():
    m, truth = sellout_mask(panel(n=400), np.random.default_rng(1), share=0.5)
    assert abs(recover(m, "R3").demand.sum() / truth.sum() - 1) < 0.05


def test_level_follows_a_change_of_regime():
    p = panel(n=100)
    p.sales[0, 30:] *= 8
    fit, *_ = fit_censored(p)
    before, after = p.sales[0, :20].sum(1).mean(), p.sales[0, 40:].sum(1).mean()
    assert abs(fit.mean[0, :20].mean() / before - 1) < 0.2
    assert abs(fit.mean[0, 40:].mean() / after - 1) < 0.2


def test_each_series_keeps_its_own_dispersion():
    p = panel(n=100, days=90)
    steady = np.random.default_rng(3).poisson(2.0, p.sales[:20].shape)
    p.sales[:20] = steady
    fit, *_ = fit_censored(p)
    assert np.median(fit.size[:20]) > 3 * np.median(fit.size[20:])


def test_extreme_discounts_do_not_blow_up_expected_demand():
    p = panel(n=200)
    x = np.zeros(p.sales.shape[:2])
    rng = np.random.default_rng(4)
    x[rng.random(x.shape) < 0.25] = 0.4
    x[rng.random(x.shape) < 0.01] = 0.95                       # rare, and no stronger than a discount of 50%
    p = replace(p, discount=1 - x)
    lift = np.exp(3.0 * np.minimum(x, 0.5))
    p.sales[:] = rng.poisson(p.sales * lift[:, :, None])
    fit, y, *_ = fit_censored(p)
    rare = x > 0.9
    assert abs(fit.mean[rare].sum() / y[rare].sum() - 1) < 0.25
