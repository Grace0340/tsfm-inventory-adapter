"""VN2 data, the official simulation rules and the rolling-origin episodes.

Column t of the sales matrix is the week labelled dates[t]; T0 = 156 is week 0 of the
competition (2024-04-08). An episode with week 0 at column e has rounds k = 1..6: order k is
decided with sales up to column e+k-1, is placed before week e+k and arrives at the start of
week e+k+2. The score is the cost of weeks e+3..e+8, as in the competition.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "vn2-inventory-competition" / "Data"
CACHE = ROOT / "cache"
HOLD, SHORT = 0.2, 1.0
CRITICAL = SHORT / (SHORT + HOLD)
T0 = 156
WEEKS, ROUNDS = 8, 6
SCORED = slice(2, 8)


def load():
    sales = pd.read_csv(DATA / "Week 8 - 2024-06-03 - Sales.csv").set_index(["Store", "Product"])
    flags = pd.read_csv(DATA / "Week 0 - In Stock.csv").set_index(["Store", "Product"])
    init = pd.read_csv(DATA / "Week 0 - 2024-04-08 - Initial State.csv").set_index(["Store", "Product"])
    master = pd.read_csv(DATA / "Week 0 - Master.csv").set_index(["Store", "Product"])
    assert sales.index.equals(flags.index) and sales.index.equals(init.index)
    return {
        "Y": sales.to_numpy(float),
        "F": flags[sales.columns].to_numpy(bool),
        "dates": pd.to_datetime(sales.columns),
        "init": init,
        "master": master.loc[sales.index],
        "index": sales.index,
    }


def masked(Y, F, t):
    """Sales up to column t, with the weeks flagged out of stock set to NaN."""
    S = Y[:, : t + 1].copy()
    S[~F[:, : t + 1]] = np.nan
    return S


def benchmark_forecast(d, t, horizon=8):
    """The VN2 benchmark forecast made with sales up to column t: a 13-week moving average of
    deseasonalized in-stock sales, reseasonalized for the next `horizon` weeks."""
    S = masked(d["Y"], d["F"], t)
    weeks = d["dates"][: t + 1].isocalendar().week.to_numpy()
    with np.errstate(all="ignore"):
        season = pd.Series(np.nanmean(S, axis=0)).groupby(weeks).mean()
        season = season / season.mean()
        base = np.nanmean(S[:, -13:] / season.reindex(weeks[-13:]).to_numpy(), axis=1)
    future = d["dates"][t] + pd.to_timedelta(7 * np.arange(1, horizon + 1), unit="D")
    factors = season.reindex(future.isocalendar().week.to_numpy()).fillna(1.0).to_numpy()
    return np.nan_to_num(base)[:, None] * factors[None, :]


def play_week(state, demand, order):
    E, T1, T2 = state
    start = E + T1
    sales = np.minimum(start, demand)
    lost = demand - sales
    E = start - sales
    return (E, T2, order), HOLD * E + SHORT * lost


def run_episode(d, e, policy, state):
    """Play weeks e+1..e+8 from `state` (end inventory, in transit W+1, in transit W+2 at the
    end of week e). policy(t, state) returns the orders decided with sales up to column t.
    Returns the cost of each week, shape (series, 8)."""
    costs = []
    for k in range(1, WEEKS + 1):
        order = policy(e + k - 1, state) if k <= ROUNDS else np.zeros(len(state[0]))
        state, cost = play_week(state, d["Y"][:, e + k], order)
        costs.append(cost)
    return np.stack(costs, axis=1)


def order_up_to(level, state):
    E, T1, T2 = state
    return np.maximum(np.round(level - (E + T1 + T2)), 0.0)


def benchmark_policy(d, coverage=4.0):
    cache = {}

    def policy(t, state):
        if t not in cache:
            cache[t] = benchmark_forecast(d, t)
        f = cache[t]
        whole = int(np.floor(coverage))
        level = f[:, :whole].sum(1) + (coverage - whole) * f[:, whole]
        return order_up_to(level, state)

    return policy


def official_state(d):
    s = d["init"]
    return tuple(s[c].to_numpy(float) for c in ["End Inventory", "In Transit W+1", "In Transit W+2"])


def warmup_state(d, e, weeks=8):
    """A common starting state for a historical episode: from column e-weeks, stock two weeks of
    recent mean demand, then play the benchmark policy up to the end of week e."""
    t0 = e - weeks
    m = np.nan_to_num(np.nanmean(masked(d["Y"], d["F"], t0)[:, -13:], axis=1))
    state = (np.round(2 * m), np.round(m), np.round(m))
    bench = benchmark_policy(d)
    for w in range(t0 + 1, e + 1):
        state, _ = play_week(state, d["Y"][:, w], bench(w - 1, state))
    return state


def episodes():
    """Week-0 columns of the historical episodes, split by time with gaps of 4 weeks."""
    return {
        "train": list(range(64, 119)),
        "val": list(range(123, 135)),
        "test": list(range(139, 149)),
        "official": [T0],
    }


def episode_state(d, e):
    return official_state(d) if e == T0 else warmup_state(d, e)
