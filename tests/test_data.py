import os

import numpy as np
import polars as pl
import pytest

from shelflife.data import HOURS, clean_discount, load, panel_from_frame


def frame(n_series=2, days=3):
    rows = []
    for s in range(n_series):
        for d in range(days):
            h = [0.0] * 24
            h[8] = 0.3
            h[2] = 0.1
            o = [0] * 24
            o[20] = o[21] = 1
            rows.append(dict(city_id=0, store_id=s, first_category_id=1, third_category_id=2,
                             product_id=7, dt=f"2024-04-0{d + 1}", sale_amount=0.4, hours_sale=h,
                             stock_hour6_22_cnt=2, hours_stock_status=o, discount=1.0,
                             holiday_flag=0))
    return pl.DataFrame(rows)


def test_panel_keeps_opening_hours_in_units():
    p = panel_from_frame(frame())
    assert p.sales.shape == (2, 3, HOURS)
    assert p.sales[0, 0, 2] == 3          # 8 am is the third opening hour, 0.3 = 3 units
    assert p.sales.sum() == 2 * 3 * 3     # the 2 am sale is outside opening hours
    assert p.out[0, 0].sum() == 2


def test_incomplete_series_is_rejected():
    with pytest.raises(ValueError, match="incomplete"):
        panel_from_frame(frame()[:-1])


def test_status_count_must_agree():
    with pytest.raises(ValueError, match="stock status"):
        panel_from_frame(frame().with_columns(pl.lit(5).alias("stock_hour6_22_cnt")))


def test_discount_rule():
    out, missing = clean_discount(np.array([0.0, 0.8, 1.05]))
    assert out.tolist() == [1.0, 0.8, 1.0]
    assert missing.tolist() == [True, False, False]


def test_take_and_days_slice_every_field():
    p = panel_from_frame(frame()).take([1]).days(1, 3)
    assert p.sales.shape == (1, 2, HOURS)
    assert p.store.tolist() == [1]
    assert p.discount.shape == (1, 2) and p.holiday.shape == (2,) and len(p.dates) == 2


@pytest.mark.skipif("SHELFLIFE_DATA" not in os.environ, reason="raw data not available")
@pytest.mark.parametrize("split,days", [("train", 90), ("eval", 7)])
def test_real_files(split, days):
    p = load(split)
    assert p.sales.shape == (50_000, days, HOURS)
    assert len(np.unique(p.product)) == 865 and len(np.unique(p.store)) == 898
