"""A forecaster trained on the retailer's own data: gradient-boosted quantile regression with the covariates of Chronos-2.

At every origin t, one LightGBM model per horizon and level is fitted on the demand recovered at t (targets up to day t)
and forecasts t+1 and t+2. Settings were fixed before the first run. Writes lgbm.npz in the world's cache folder.
"""
import time
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np

from frn_common import CACHE

LEVELS = np.round(np.arange(0.1, 0.91, 0.1), 1)
PARAMS = dict(objective="quantile", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.9, verbosity=-1, num_threads=1, seed=0)
ROUNDS, ROWS = 150, 60000
w = np.load(CACHE / "world.npz", allow_pickle=True)
c = np.load(CACHE / "causal.npz")
REC, ORIGINS = c["rec"], c["origins"]
OOS = w["flags_h"][..., 6:22].mean(-1).astype(np.float32)
COV = [w[f"cov_{k}"].astype(np.float32) for k in ["discount", "activity_flag", "holiday_flag"]]
N = len(OOS)


def inputs(R, s, h):
    """What is known at day s about the demand of day s+h; R: demand of days 0..t as recovered at day t >= s."""
    past = R[:, max(0, s - 27) : s + 1]
    scale = past.mean(1) + 0.05
    days = np.arange(max(0, s - 27), s + 1)
    same = past[:, days % 7 == (s + h) % 7].mean(1)
    disc = COV[0]
    X = np.column_stack([np.log(scale), past[:, -1] / scale, past[:, -3:].mean(1) / scale, past[:, -7:].mean(1) / scale, same / scale, past.std(1) / scale,
                         np.full(N, (s + h) % 7), *[v[:, s + h] for v in COV], disc[:, s + h] - disc[:, max(0, s - 6) : s + 1].mean(1), disc[:, s],
                         OOS[:, max(0, s - 6) : s + 1].mean(1), OOS[:, s]])
    return X, scale


def forecast(j):
    t = int(ORIGINS[j])
    R, rng = REC[j][:, : t + 1], np.random.default_rng(t)
    out = np.zeros((N, 3, len(LEVELS)), np.float32)
    for h in (1, 2):
        rows = [(*inputs(R, s, h), R[:, s + h]) for s in range(max(6, t - 27), t - h + 1)]
        X, scale, y = (np.concatenate([r[i] for r in rows]) for i in range(3))
        pick = rng.choice(len(y), min(ROWS, len(y)), replace=False)
        data = lgb.Dataset(X[pick], y[pick] / scale[pick], categorical_feature=[6], free_raw_data=False)
        Xt, st = inputs(R, t, h)
        for k, u in enumerate(LEVELS):
            out[:, h - 1, k] = lgb.train({**PARAMS, "alpha": u}, data, ROUNDS).predict(Xt, num_threads=1) * st
    out[:, 2] = out[:, 1]                             # the third horizon is not used with L = 2
    return np.maximum(np.sort(out, -1), 0)


if __name__ == "__main__":
    start = time.time()
    with ProcessPoolExecutor(8) as pool:
        q = np.stack(list(pool.map(forecast, range(len(ORIGINS)))))
    np.savez_compressed(CACHE / "lgbm.npz", q=q, origins=ORIGINS, levels=LEVELS)
    test = np.concatenate([np.arange(e, e + 9) for e in (39, 48, 57, 66, 75, 84)])
    y = w["truth"][:, test + 2].T
    for name, f, mid in [("lgbm", q, 4), ("chronos2_rec_cov_causal", np.load(CACHE / "chronos2_rec_cov_causal.npz")["q"], 10)]:
        med = f[test - ORIGINS[0]][:, :, 1, mid]
        print(f"{name}: WAPE {np.abs(med - y).sum() / y.sum():.3f}, bias {(med - y).sum() / y.sum():+.3f}")
    print(f"saved {q.shape}, {time.time() - start:.0f}s", flush=True)
