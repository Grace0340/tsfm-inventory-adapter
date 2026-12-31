"""Semi-synthetic perishable replenishment on FreshRetailNet-50K, with known true demand.

Ground truth: every observed series is stocked out on some hours, so the latent hourly demand is
reconstructed once from the original data (in-stock hours keep their sales; stocked-out hours get the
day's in-stock sales rate times the series' in-stock hourly profile). This reconstructed demand is the
truth of the semi-synthetic world.

Observed world: a historical policy (order up to k x the 7-day mean of observed sales) replays the
truth with perishable stock (shelf life M days, FIFO, lead time L days). Hours after the shelf runs empty
are flagged out of stock and their sales are lost, as in the original data. Models only ever see the
observed world; costs are always scored on the truth.

Day dynamics (for every series): the order placed at the end of day t arrives at the start of day t+L.
Stock is held in age buckets, oldest first; sales consume the oldest units; units reaching age M at the
end of a day are wasted.
"""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "frn50k" / "data"
CACHE = ROOT / os.environ.get("FRN_CACHE", "cache_frn")
LOST, WASTE, HOLD = 1.0, float(os.environ.get("FRN_WASTE", 0.5)), 0.02
M, L = int(os.environ.get("FRN_M", 3)), int(os.environ.get("FRN_L", 2))
DAYS = int(os.environ.get("FRN_DAYS", 97))


def stock_day(buckets, arrival, demand):
    """One day for arrays of series: buckets (n, M-1) oldest first, from the end of the previous day.
    Returns (buckets at the end of the day, sales, lost, waste, held units)."""
    stock = np.concatenate([buckets, arrival[:, None]], axis=1)
    cum = np.cumsum(stock, axis=1)
    sold_cum = np.minimum(cum, demand[:, None])
    sold = np.diff(np.concatenate([np.zeros((len(stock), 1)), sold_cum], axis=1), axis=1)
    left = stock - sold
    waste = left[:, 0]
    return left[:, 1:], sold.sum(1), demand - sold.sum(1), waste, left[:, 1:].sum(1)


def day_cost(lost, waste, held):
    return LOST * lost + WASTE * waste + HOLD * held


def censor_hours(hourly, available):
    """Hourly sales and out-of-stock flags when `available` units are on the shelf at opening."""
    cum = np.cumsum(hourly, axis=-1)
    sold_cum = np.minimum(cum, available[..., None])
    sales = np.diff(np.concatenate([np.zeros(hourly.shape[:-1] + (1,)), sold_cum], axis=-1), axis=-1)
    before = np.concatenate([np.zeros(hourly.shape[:-1] + (1,)), sold_cum[..., :-1]], axis=-1)
    oos = (available[..., None] - before) <= 1e-9
    return sales, oos


def recover(sales_h, oos_h, profile=None):
    """Daily demand estimate from censored hourly data: in-stock sales divided by the share of the
    series' in-stock hourly profile covered by in-stock hours. Days with less than 15% coverage get
    the mean of the series' well-covered days."""
    instock = ~oos_h
    if profile is None:
        rate = (sales_h * instock).sum(1) / np.maximum(instock.sum(1), 1)
        rate = np.where(instock.sum(1) > 0, rate, rate.mean(0, keepdims=True))
        profile = rate / np.maximum(rate.sum(-1, keepdims=True), 1e-9)
    cover = (profile[:, None, :] * instock).sum(-1)
    seen = (sales_h * instock).sum(-1)
    est = seen / np.maximum(cover, 1e-9)
    good = cover >= 0.9
    fallback = np.nanmean(np.where(good, est, np.nan), axis=1)
    fallback = np.where(np.isnan(fallback), np.nanmean(np.where(cover > 0.15, est, np.nan), axis=1), fallback)
    est = np.where(cover >= 0.15, est, np.nan_to_num(fallback)[:, None])
    return np.where(oos_h.any(-1), np.maximum(est, sales_h.sum(-1)), sales_h.sum(-1)), profile
