from dataclasses import replace

import numpy as np
import pytest

from shelflife.recover import fit_censored, sellout_mask
from shelflife.world import World, calibrate, draw_demand, retailer_replay, sell
from tests.test_recover import panel

LOTS = 10**9


@pytest.fixture(scope="module")
def truth():
    m, _ = sellout_mask(panel(), np.random.default_rng(1), share=0.4)
    return calibrate(m)


def play(world, order, days=20):
    return [world.step(np.full(world.n, order)) for _ in range(days)]


def test_same_seed_same_world(truth):
    a, b = play(World(truth, 5, life=2), 12), play(World(truth, 5, life=2), 12)
    assert all((x.sales == y.sales).all() and (x.waste == y.waste).all() for x, y in zip(a, b))
    c = play(World(truth, 6, life=2), 12)
    assert any((x.sales != y.sales).any() for x, y in zip(a, c))


def test_demand_does_not_depend_on_orders(truth):
    a, b = World(truth, 5, life=1), World(truth, 5, life=1)
    play(a, 3), play(b, 50)
    assert (a.true_demand() == b.true_demand()).all()


@pytest.mark.parametrize("life", [1, 2, 4])
@pytest.mark.parametrize("newest_first", [False, True])
def test_units_balance(truth, life, newest_first):
    w = World(truth, 5, life=life, newest_first=newest_first)
    seen = play(w, 12)
    sold = sum(s.sales.sum(1) for s in seen)
    wasted = sum(s.waste for s in seen)
    assert (w.stock.sum(1) + sold + wasted == 12 * 20).all()
    assert w.stock.shape[1] == life and (w.stock >= 0).all()


def test_unlimited_stock_sells_all_demand(truth):
    w = World(truth, 5, life=1)
    seen = play(w, LOTS)
    assert (np.stack([s.sales.sum(1) for s in seen], 1) == w.true_demand()).all()
    assert not any(s.out.any() for s in seen)


def test_no_stock_sells_nothing_and_is_flagged(truth):
    s = World(truth, 5, life=1).step(np.zeros(truth.n))
    assert s.sales.sum() == 0 and s.out.all()


def test_one_day_product_never_carries_over(truth):
    w = World(truth, 5, life=1)
    play(w, 40, days=3)
    assert w.stock.sum() == 0


def test_oldest_units_leave_first(truth):
    w = World(truth, 5, life=3)
    w.stock[:] = [10**6, 0, 0]              # one day left, then two, then three
    w.step(np.full(w.n, 7))
    assert (w.stock == [0, 7, 0]).all()     # old lot covered demand and the rest expired


def test_calibration_recovers_level_and_dispersion():
    p = panel(n=300)
    t = calibrate(p)
    assert abs(t.mean.sum() / p.sales.sum() - 1) < 0.02
    w = World(t, 1, life=1)
    play(w, LOTS, days=60)
    y, d = p.sales.sum(2), w.true_demand()
    assert abs(d.var(1).mean() / y.var(1).mean() - 1) < 0.15


def test_replay_matches_the_stockout_rate_it_was_given():
    m, _ = sellout_mask(panel(n=200), np.random.default_rng(1), share=0.4)
    r = retailer_replay(calibrate(m), m, seed=3)
    assert abs(r.out.mean() - m.out.mean()) < 0.03


def test_fit_is_unbiased_when_shelves_empty_early():
    p = panel(n=300)
    m, truth = sellout_mask(p, np.random.default_rng(1), share=0.7)
    assert abs(fit_censored(m)[0].mean.sum() / truth.sum() - 1) < 0.04


def test_replay_follows_a_store_that_rationed_and_then_restocked():
    p = panel(n=300, days=90)
    rng = np.random.default_rng(8)
    level = np.where(np.arange(90) < 45, 0.4, 1.6)
    stock = np.ceil(p.sales.sum(2).mean(1, keepdims=True) * level * np.exp(0.3 * rng.standard_normal((300, 90))))
    sales, out = sell(p.sales, stock.astype(np.int64))
    short = replace(p, sales=sales.astype(p.sales.dtype), out=out)
    r = retailer_replay(calibrate(short), short, seed=3)
    real, simulated = sales.sum(2), r.sales.sum(2)
    for half in (slice(0, 38), slice(52, 90)):     # the path moves over about ten days
        assert abs(simulated[:, half].mean() / real[:, half].mean() - 1) < 0.1
        assert abs(r.out[:, half].mean() - out[:, half].mean()) < 0.05
    # Falls short by about 19%: after restocking few days sell out, so stock is barely seen.
    assert abs(simulated.var(1).mean() / real.var(1).mean() - 1) < 0.25


def test_replay_sells_the_last_units_on_days_flagged_empty():
    m, _ = sellout_mask(panel(n=100), np.random.default_rng(1), share=0.4)
    m.out[:, 3], m.sales[:, 3] = True, 0
    m.sales[:50, 3, 0] = 2                   # the shelf was declared empty after selling two
    r = retailer_replay(calibrate(m), m, seed=3)
    assert (r.sales[50:, 3] == 0).all()
    assert 1.0 < r.sales[:50, 3].sum(1).mean() <= 2.0


def test_days_without_any_buyer_are_calibrated():
    p = panel(n=300)
    assert calibrate(p).idle < 0.003
    p.sales[np.random.default_rng(2).random(p.sales.shape[:2]) < 0.05] = 0
    t = calibrate(p)
    assert abs(t.idle - 0.05) < 0.015
    demand = draw_demand(t, 1).sum(2)
    assert abs((demand == 0).mean() / (p.sales.sum(2) == 0).mean() - 1) < 0.1
    assert abs(demand.mean() / p.sales.sum(2).mean() - 1) < 0.03
