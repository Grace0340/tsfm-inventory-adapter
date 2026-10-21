"""Build the semi-synthetic world for a random sample of FreshRetailNet-50K series (see frn_common)."""
import argparse
import time

import numpy as np
import pandas as pd

from frn_common import CACHE, DATA, DAYS, L, M, censor_hours, day_cost, recover, stock_day

parser = argparse.ArgumentParser()
parser.add_argument("--series", type=int, default=10000)
parser.add_argument("--target-oos", type=float, default=0.20, help="share of out-of-stock hours within 6-22h")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--exclude", default="", help="cache folder whose series are left out of the sample")
parser.add_argument("--hourly-alpha", type=float, default=0.0,
                    help="if > 0, redraw the hourly truth from a day-specific Dirichlet profile with this concentration "
                         "(daily totals unchanged), so that the profile-based recovery is misspecified")
parser.add_argument("--tilt", type=float, default=0.0,
                    help="evening tilt of the day profile per unit of log demand level relative to the series mean")
args = parser.parse_args()
start = time.time()

df = pd.concat([pd.read_parquet(DATA / f"{s}.parquet") for s in ["train", "eval"]], ignore_index=True)
df = df.sort_values(["store_id", "product_id", "dt"])
keys = df[["store_id", "product_id"]].drop_duplicates().to_numpy()
if args.exclude:
    used = {tuple(k) for k in np.load(CACHE.parent / args.exclude / "world.npz", allow_pickle=True)["keys"].tolist()}
    keys = np.array([k for k in keys if tuple(k.tolist()) not in used])
    print(f"excluded {len(used)} series of {args.exclude}; {len(keys)} left")
rng = np.random.default_rng(args.seed)
pick = keys[np.sort(rng.choice(len(keys), args.series, replace=False))]
df = df.merge(pd.DataFrame(pick, columns=["store_id", "product_id"]), on=["store_id", "product_id"])
n = len(pick)
grid = lambda col: np.stack(df[col].to_numpy()).reshape(n, DAYS, -1).astype(np.float32)
sales_h, oos_h = grid("hours_sale"), grid("hours_stock_status").astype(bool)
cov = {c: df[c].to_numpy(np.float32).reshape(n, DAYS) for c in ["discount", "holiday_flag", "activity_flag", "precpt", "avg_temperature"]}
dates = pd.to_datetime(df["dt"].to_numpy().reshape(n, DAYS)[0])
print(f"loaded {n} series x {DAYS} days, {time.time() - start:.0f}s; original oos hours 6-22h {oos_h[..., 6:22].mean():.3f}")

# Truth: in-stock hours keep their sales, stocked-out hours get the recovered rate.
daily_true, profile = recover(sales_h, oos_h)
in_sales = (sales_h * ~oos_h).sum(-1)
in_share = (profile[:, None, :] * ~oos_h).sum(-1)
rate = np.where(in_share >= 0.15, in_sales / np.maximum(in_share, 1e-9), daily_true)
truth_h = np.where(oos_h, rate[..., None] * profile[:, None, :], sales_h).astype(np.float32)
truth = truth_h.sum(-1)
if args.hourly_alpha > 0:
    # day-specific profiles: busier days shift demand towards the evening, plus Dirichlet noise
    level = np.log(np.maximum(truth, 1e-6) / np.maximum(truth.mean(1, keepdims=True), 1e-6))
    tilt = np.exp(args.tilt * np.clip(level, -2, 2)[..., None] * (np.arange(24) - 14) / 8)
    base = profile[:, None, :] * tilt
    base = base / np.maximum(base.sum(-1, keepdims=True), 1e-12)
    draw = np.random.default_rng(args.seed + 100).gamma(args.hourly_alpha * base + 1e-8)
    truth_h = (truth[..., None] * draw / np.maximum(draw.sum(-1, keepdims=True), 1e-12)).astype(np.float32)
    truth = truth_h.sum(-1)
    print(f"misspecified hourly truth: alpha={args.hourly_alpha}, tilt={args.tilt}")
print(f"truth: mean daily demand {truth.mean():.3f} vs observed sales {sales_h.sum(-1).mean():.3f}")


def replay(k):
    """The historical policy on the truth: order up to k x mean observed sales of the last 7 days."""
    buckets = np.zeros((n, M - 1))
    pipeline = [np.zeros(n) for _ in range(L)]
    obs_h, flags_h = np.zeros_like(truth_h), np.zeros(truth_h.shape, bool)
    states, costs = [], []
    for t in range(DAYS):
        arrival = pipeline.pop(0)
        avail = buckets.sum(1) + arrival
        obs_h[:, t], flags_h[:, t] = censor_hours(truth_h[:, t], avail)
        buckets, sold, lost, waste, held = stock_day(buckets, arrival, truth[:, t])
        costs.append(day_cost(lost, waste, held))
        recent = obs_h[:, max(0, t - 6) : t + 1].sum(-1).mean(1)
        position = buckets.sum(1) + sum(pipeline)
        order = np.maximum(k * recent * (L + 1) - position, 0) if t >= 6 else truth[:, t]
        pipeline.append(order)
        states.append(np.concatenate([buckets, np.stack(pipeline, 1)], axis=1))
    return obs_h, flags_h, np.stack(states, 1), np.stack(costs, 1)


lo, hi = 0.6, 2.5
for _ in range(14):
    k = (lo + hi) / 2
    obs_h, flags_h, states, costs = replay(k)
    share = flags_h[:, 7:, 6:22].mean()
    lo, hi = (lo, k) if share < args.target_oos else (k, hi)
print(f"historical policy k={k:.3f}: oos hours 6-22h {share:.3f}, days with a stockout {flags_h[:, 7:, 6:22].any(-1).mean():.3f}")

obs = obs_h.sum(-1)
rec, _ = recover(obs_h, flags_h)
mask = np.where(flags_h[..., 6:22].any(-1), np.nan, obs)
err = lambda x: np.abs(x[:, 7:] - truth[:, 7:]).sum() / truth[:, 7:].sum()
print(f"daily demand error vs truth: observed {err(obs):.3f}, recovered {err(rec):.3f}; "
      f"bias observed {(obs[:, 7:] - truth[:, 7:]).sum() / truth[:, 7:].sum():+.3f}, recovered {(rec[:, 7:] - truth[:, 7:]).sum() / truth[:, 7:].sum():+.3f}")
CACHE.mkdir(exist_ok=True)
np.savez_compressed(CACHE / "world.npz", truth=truth, truth_h=truth_h, obs=obs, obs_h=obs_h, flags_h=flags_h, recovered=rec,
                    masked=mask, states=states, hist_cost=costs, keys=pick, dates=dates.strftime("%Y-%m-%d").to_numpy(),
                    k=k, **{f"cov_{c}": v for c, v in cov.items()})
print(f"saved, {time.time() - start:.0f}s")
