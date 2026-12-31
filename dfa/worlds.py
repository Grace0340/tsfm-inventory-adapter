"""Further worlds, written to FRN_CACHE in the format of frn_prepare.

  param  daily demand from a parametric model that shares nothing with the recovery estimator: gamma demand around
         base level x weekday x AR(1) level x discount, activity and holiday effects; two-peak hourly profiles whose
         morning share varies by day and falls on promotion days, with Dirichlet noise. Only the covariates are real.
  peak   main world, but the hourly pattern of each series moves by up to 4 hours from a random day on.
  promo  main world, but demand moves towards the evening on promotion days.
  year   param over FRN_DAYS days for 3,000 series, with synthetic promotions and holidays, an annual cycle of
         product-specific strength and phase and three lasting level shifts per series.
  subst  main world, but a random share (mean 40%) of the demand lost by a product goes to a partner product of the
         same store within the hour; recorded sales include it.
  same   truth of the source world unchanged, replayed with another lead time (FRN_L).
peak and promo keep the daily totals of the main world. The historical policy is replayed as in frn_prepare, with
its multiplier k set to 20% stocked-out hours.
"""
import argparse
import time

import numpy as np

from frn_common import CACHE, DAYS, L, M, ROOT, censor_hours, day_cost, recover, stock_day

parser = argparse.ArgumentParser()
parser.add_argument("kind", choices=["param", "peak", "promo", "same", "year", "subst"])
parser.add_argument("--source", default="cache_frn")
parser.add_argument("--target-oos", type=float, default=0.20)
parser.add_argument("--seed", type=int, default=2026)
args = parser.parse_args()
assert CACHE.name != args.source, "set FRN_CACHE to a new folder"
start = time.time()
src = np.load(ROOT / args.source / "world.npz", allow_pickle=True)
cov = {k: src[k] for k in src.files if k.startswith("cov_")}
rng = np.random.default_rng(args.seed)
n = len(src["truth"])
keys, dates, season, partner, rate = src["keys"], src["dates"].astype(str), 0.0, None, None
if args.kind == "year":
    n = 3000
    keys, dates = keys[:n], (np.datetime64("2023-01-01") + np.arange(DAYS)).astype(str)
    discount, activity = np.ones((n, DAYS), np.float32), np.zeros((n, DAYS), np.float32)
    for i in range(n):
        t = int(rng.integers(0, 30))
        while t < DAYS:
            length = int(rng.integers(3, 8))
            discount[i, t : t + length], activity[i, t : t + length] = rng.uniform(0.6, 0.9), rng.random() < 0.6
            t += length + int(rng.integers(10, 40))
    holiday = np.zeros(DAYS, np.float32)
    holiday[[t for t in range(DAYS) if (np.datetime64(dates[t]).astype(int) + 3) % 7 >= 5]] = 1
    for t in rng.choice(DAYS - 7, 12, replace=False):
        holiday[t : t + 3] = 1
    cov = {"cov_discount": discount, "cov_activity_flag": activity, "cov_holiday_flag": np.tile(holiday, (n, 1))}
    season = rng.uniform(0.1, 0.5, n)[:, None] * np.sin(2 * np.pi * (np.arange(DAYS) / 365 + rng.random(n)[:, None]))
    for _ in range(3):
        season = season + rng.normal(0, 0.2, n)[:, None] * (np.arange(DAYS) >= rng.integers(60, DAYS, n)[:, None])
promo = (cov["cov_activity_flag"] > 0) | (cov["cov_discount"] < 0.9)
OPEN = np.arange(6, 22)
extra = {}
print(f"{args.kind}: {n} series, promotion days {promo.mean():.3f}, mean discount {cov['cov_discount'].mean():.3f}")

if args.kind in ("param", "year"):
    base = np.exp(rng.normal(-0.1, 0.7, n))
    weekday = np.exp(rng.normal(0, 0.10, (n, 7)) + np.array([0, 0, 0, 0, 0.05, 0.12, 0.10]))
    dow = np.array([np.datetime64(d).astype("datetime64[D]").astype(int) for d in dates])
    dow = (dow + 3) % 7                                             # Monday = 0
    ar = np.zeros((n, DAYS))
    ar[:, 0] = rng.normal(0, 0.08 / np.sqrt(1 - 0.9**2), n)
    for t in range(1, DAYS):
        ar[:, t] = 0.9 * ar[:, t - 1] + rng.normal(0, 0.08, n)
    slope = np.clip(rng.normal(1.5, 0.5, n), 0, None)[:, None]
    mu = base[:, None] * weekday[:, dow] * np.exp(ar + season + slope * np.clip(1 - cov["cov_discount"], 0, 0.7)
                                                  + 0.15 * (cov["cov_activity_flag"] > 0) + 0.10 * (cov["cov_holiday_flag"] > 0))
    cv = rng.uniform(0.25, 0.60, n)
    truth = rng.gamma(1 / cv[:, None] ** 2, mu * cv[:, None] ** 2)
    bump = lambda c: np.exp(-0.5 * ((OPEN - c[:, None]) / 2.0) ** 2)
    norm = lambda p: p / p.sum(-1, keepdims=True)
    am, pm = norm(bump(rng.normal(10, 1.2, n))), norm(bump(rng.normal(18, 1.2, n)))
    logit = rng.normal(0, 0.8, n)[:, None] + rng.normal(0, 0.7, (n, DAYS)) - 0.8 * promo
    share = (1 / (1 + np.exp(-logit)))[..., None]
    draw = rng.gamma(20 * (share * am[:, None] + (1 - share) * pm[:, None]) + 1e-8)
    truth_h = np.zeros((n, DAYS, 24), np.float32)
    truth_h[..., OPEN] = truth[..., None] * norm(draw)
    extra = {"model_mu": mu, "model_cv": cv}
else:
    truth_h = src["truth_h"].astype(np.float32).copy()
    if args.kind == "peak":
        shift, day0 = rng.integers(-4, 5, n), rng.integers(20, 80, n)
        for i in range(n):
            truth_h[i, day0[i] :, 6:22] = np.roll(truth_h[i, day0[i] :, 6:22], shift[i], axis=-1)
        extra = {"shift": shift, "shift_day": day0}
    elif args.kind == "promo":
        total = truth_h.sum(-1, keepdims=True)
        tilted = truth_h * np.exp(1.5 * (np.arange(24) - 14) / 8)
        tilted *= total / np.maximum(tilted.sum(-1, keepdims=True), 1e-12)
        truth_h = np.where(promo[..., None], tilted, truth_h).astype(np.float32)
    elif args.kind == "subst":
        order = rng.permutation(n)
        order = order[np.argsort(keys[order, 0], kind="stable")]
        partner, i = np.arange(n), 0
        while i < n - 1:
            a, b = order[i], order[i + 1]
            if keys[a, 0] == keys[b, 0]:
                partner[a], partner[b] = b, a
                i += 1
            i += 1
        rate = rng.beta(2, 3, (n, DAYS)) * (partner != np.arange(n))[:, None]
        extra = {"partner": partner, "rate": rate}
        print(f"series with a partner: {(partner != np.arange(n)).mean():.3f}")
truth = truth_h.sum(-1)
print(f"mean daily demand {truth.mean():.3f}, median CV over days {np.median(truth.std(1) / truth.mean(1)):.3f}, zero days {(truth <= 0).mean():.3f}")


def serve(demand, available, t):
    """One day with substitution, hour by hour: own demand first, then demand passed on by the partner."""
    left, lost = available.copy(), np.zeros(n)
    sales, flags = np.zeros_like(demand), np.zeros(demand.shape, bool)
    for h in range(demand.shape[1]):
        flags[:, h] = left <= 1e-9
        own = np.minimum(left, demand[:, h])
        left, miss = left - own, demand[:, h] - own
        got = np.minimum(left, (rate[:, t] * miss)[partner])
        left, sales[:, h] = left - got, own + got
        lost += miss - got[partner]
    return sales, flags, lost


def replay(k):
    """Historical policy of frn_prepare: order up to k x mean observed sales of the last 7 days."""
    buckets, pipeline = np.zeros((n, M - 1)), [np.zeros(n) for _ in range(L)]
    obs_h, flags_h = np.zeros_like(truth_h), np.zeros(truth_h.shape, bool)
    states, costs = [], []
    for t in range(DAYS):
        arrival = pipeline.pop(0)
        if partner is None:
            obs_h[:, t], flags_h[:, t] = censor_hours(truth_h[:, t], buckets.sum(1) + arrival)
            buckets, _, lost, waste, held = stock_day(buckets, arrival, truth[:, t])
        else:
            obs_h[:, t], flags_h[:, t], lost = serve(truth_h[:, t], buckets.sum(1) + arrival, t)
            buckets, _, _, waste, held = stock_day(buckets, arrival, obs_h[:, t].sum(-1))
        costs.append(day_cost(lost, waste, held))
        recent = obs_h[:, max(0, t - 6) : t + 1].sum(-1).mean(1)
        position = buckets.sum(1) + sum(pipeline)
        pipeline.append(np.maximum(k * recent * (L + 1) - position, 0) if t >= 6 else truth[:, t])
        states.append(np.concatenate([buckets, np.stack(pipeline, 1)], axis=1))
    return obs_h, flags_h, np.stack(states, 1), np.stack(costs, 1)


lo, hi = 0.6, 2.5
for _ in range(14):
    k = (lo + hi) / 2
    obs_h, flags_h, states, costs = replay(k)
    lo, hi = (lo, k) if flags_h[:, 7:, 6:22].mean() < args.target_oos else (k, hi)
print(f"historical policy k={k:.3f}: oos hours 6-22h {flags_h[:, 7:, 6:22].mean():.3f}")
obs = obs_h.sum(-1)
rec, _ = recover(obs_h, flags_h)
y = truth[:, 7:]
for name, x in [("observed", obs), ("recovered", rec)]:
    print(f"{name}: WAPE {np.abs(x[:, 7:] - y).sum() / y.sum():.3f}, bias {(x[:, 7:] - y).sum() / y.sum():+.3f}")
CACHE.mkdir(exist_ok=True)
np.savez_compressed(CACHE / "world.npz", truth=truth, truth_h=truth_h, obs=obs, obs_h=obs_h, flags_h=flags_h, recovered=rec,
                    masked=np.where(flags_h[..., 6:22].any(-1), np.nan, obs), states=states, hist_cost=costs, keys=keys,
                    dates=dates, k=k, **cov, **extra)
print(f"saved, {time.time() - start:.0f}s")
