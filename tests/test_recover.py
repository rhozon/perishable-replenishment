import numpy as np
import pytest

from shelflife.data import HOURS, Panel
from shelflife.recover import METHODS, recover, sellout_mask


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
