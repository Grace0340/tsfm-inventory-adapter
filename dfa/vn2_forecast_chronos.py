"""Cache zero-shot Chronos-2 quantile forecasts for every forecast origin of the VN2 episodes.

Variants of the context, all with sales up to column t:
  raw    weekly sales as recorded
  mask   weeks flagged out of stock set to NaN (Chronos-2 treats NaN as missing)
  agg3   the rolling 3-week sum of sales; its 3-step-ahead forecast is the lead-time demand
         D_{t+1} + D_{t+2} + D_{t+3} directly, instead of a sum of marginal quantiles
  cov    raw sales with the in-stock flag as a past-only covariate
  xl     raw sales with cross-learning: one call per origin, so that a batch never mixes origins
Output: cache/chronos2_<variant>.npz with q of shape (origins, series, horizon, levels).
"""
import argparse
import time

import numpy as np
import torch
from chronos import Chronos2Pipeline

from checkpoints import pinned
from vn2_common import CACHE, load

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="amazon/chronos-2")
parser.add_argument("--t-min", type=int, default=60)
parser.add_argument("--t-max", type=int, default=161)
parser.add_argument("--horizon", type=int, default=4)
parser.add_argument("--batch", type=int, default=512)
parser.add_argument("--variants", default="raw,mask,agg3")
args = parser.parse_args()

d = load()
Y, F = d["Y"], d["F"]
N = Y.shape[0]
origins = np.arange(args.t_min, args.t_max + 1)
pipe = Chronos2Pipeline.from_pretrained(args.model, **pinned(args.model), device_map="cuda", torch_dtype=torch.float32)
levels = [float(q) for q in pipe.quantiles]
print("quantile levels:", levels)

roll3 = np.full_like(Y, np.nan)
roll3[:, 2:] = Y[:, 2:] + Y[:, 1:-1] + Y[:, :-2]
Ym = Y.copy()
Ym[~F] = np.nan

CACHE.mkdir(exist_ok=True)
for variant in args.variants.split(","):
    start = time.time()
    horizon = 3 if variant == "agg3" else args.horizon
    if variant == "xl":
        preds = []
        for t in origins:
            contexts = [torch.tensor(Y[i, : t + 1], dtype=torch.float32) for i in range(N)]
            preds += pipe.predict_quantiles(contexts, prediction_length=horizon, quantile_levels=levels,
                                            batch_size=100, cross_learning=True)[0]
    elif variant == "cov":
        contexts = [{"target": Y[i, : t + 1].astype(np.float32), "past_covariates": {"in_stock": F[i, : t + 1].astype(np.float32)}}
                    for t in origins for i in range(N)]
        preds = pipe.predict_quantiles(contexts, prediction_length=horizon, quantile_levels=levels, batch_size=args.batch)[0]
    else:
        source = {"raw": Y, "mask": Ym, "agg3": roll3}[variant]
        first = 2 if variant == "agg3" else 0
        contexts = [torch.tensor(source[i, first : t + 1], dtype=torch.float32) for t in origins for i in range(N)]
        preds = pipe.predict_quantiles(contexts, prediction_length=horizon, quantile_levels=levels, batch_size=args.batch)[0]
    q = torch.stack([p[0] for p in preds]).numpy().reshape(len(origins), N, horizon, len(levels))
    q = np.maximum(np.sort(q, axis=-1), 0.0)
    if variant == "agg3":
        q = q[:, :, 2:3, :]
    np.savez_compressed(CACHE / f"chronos2_{variant}.npz", q=q, origins=origins, levels=np.array(levels))
    print(f"{variant}: {len(contexts)} contexts, {time.time() - start:.0f}s, q {q.shape}")
