import numpy as np
import pytest

from shelflife.recover import fit_censored, sellout_mask
from shelflife.world import World, calibrate, retailer_replay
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
