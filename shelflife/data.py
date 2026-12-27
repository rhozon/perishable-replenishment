"""Load FreshRetailNet-50K into dense arrays, one row per store-product series.

One tenth in the source equals one unit in 99.6% of the hourly sales, so sales are stored
as whole units. Only the opening hours covered by the stock count (6:00 to 22:00) are
kept: they hold about 95% of the volume, and shelves are refilled before 6:00.
"""

import os
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import polars as pl

OPEN, CLOSE = 6, 22
HOURS = CLOSE - OPEN
UNIT = 0.1
BY_SERIES = ("sales", "out", "discount", "discount_missing", "city", "store", "product",
             "cat1", "cat3")
BY_DAY = ("sales", "out", "discount", "discount_missing")
COLUMNS = ["city_id", "store_id", "product_id", "first_category_id", "third_category_id", "dt",
           "sale_amount", "hours_sale", "hours_stock_status", "stock_hour6_22_cnt", "discount",
           "holiday_flag"]


@dataclass(frozen=True)
class Panel:
    sales: np.ndarray             # (series, day, hour) units sold
    out: np.ndarray               # (series, day, hour) True when flagged out of stock
    discount: np.ndarray          # (series, day) 1.0 = full price
    discount_missing: np.ndarray  # (series, day)
    holiday: np.ndarray           # (day,) weekend or public holiday
    dates: np.ndarray             # (day,)
    city: np.ndarray
    store: np.ndarray
    product: np.ndarray
    cat1: np.ndarray
    cat3: np.ndarray

    def take(self, idx):
        return replace(self, **{f: getattr(self, f)[idx] for f in BY_SERIES})

    def days(self, start, stop):
        return replace(self, holiday=self.holiday[start:stop], dates=self.dates[start:stop],
                       **{f: getattr(self, f)[:, start:stop] for f in BY_DAY})


def clean_discount(x):
    """Zero is read as 'not recorded'; the few values above one are clipped to full price."""
    x = np.asarray(x, dtype=float)
    missing = x <= 0
    return np.where(missing, 1.0, np.minimum(x, 1.0)), missing


def panel_from_frame(df):
    df = df.sort("store_id", "product_id", "dt")
    dates = df["dt"].unique().sort().to_numpy().astype("datetime64[D]")
    n = df.select(pl.struct("store_id", "product_id").n_unique()).item()
    t = len(dates)
    if df.height != n * t:
        raise ValueError(f"incomplete series: {df.height} rows for {n} series and {t} days")
    sales = df["hours_sale"].explode().to_numpy().reshape(n, t, 24)
    out = df["hours_stock_status"].explode().to_numpy().reshape(n, t, 24).astype(bool)
    if np.abs(sales.sum(2).ravel() - df["sale_amount"].to_numpy()).max() > 1e-6:
        raise ValueError("hourly sales do not add up to the daily amount")
    sales, out = sales[:, :, OPEN:CLOSE], out[:, :, OPEN:CLOSE]
    if (out.sum(2).ravel() != df["stock_hour6_22_cnt"].to_numpy()).any():
        raise ValueError("stock status does not match the out-of-stock count")
    discount, missing = clean_discount(df["discount"].to_numpy())
    first = df[::t]
    return Panel(
        sales=np.rint(sales / UNIT).astype(np.int32), out=out,
        discount=discount.reshape(n, t), discount_missing=missing.reshape(n, t),
        holiday=df["holiday_flag"][:t].to_numpy().astype(bool), dates=dates,
        city=first["city_id"].to_numpy(), store=first["store_id"].to_numpy(),
        product=first["product_id"].to_numpy(), cat1=first["first_category_id"].to_numpy(),
        cat3=first["third_category_id"].to_numpy())


def load(split, folder=None):
    folder = Path(folder or os.environ["SHELFLIFE_DATA"])
    cache = folder / f"panel_{split}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return Panel(**{f.name: z[f.name] for f in fields(Panel)})
    p = panel_from_frame(pl.read_parquet(folder / f"{split}.parquet", columns=COLUMNS))
    np.savez(cache, **{f.name: getattr(p, f.name) for f in fields(Panel)})
    return p
