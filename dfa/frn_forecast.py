"""Cache zero-shot Chronos-2 daily quantile forecasts on the semi-synthetic FreshRetailNet world.

Context variants, all with days up to t:
  obs      observed (censored) daily sales
  mask     days with any stocked-out hour within 6-22h set to NaN
  rec      demand recovered from in-stock hours (frn_common.recover)
  rec_cov  rec, with the stocked-out share of 6-22h as a past covariate and discount, activity and
           holiday flags as known future covariates
  truth    the true demand (oracle context, not observable)
Output: cache_frn/chronos2_<variant>.npz with q of shape (origins, series, horizon, levels).
"""
import argparse
import time

import numpy as np
import torch
from chronos import Chronos2Pipeline

from checkpoints import pinned
from frn_common import CACHE

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="amazon/chronos-2")
parser.add_argument("--t-min", type=int, default=40)
parser.add_argument("--t-max", type=int, default=93)
parser.add_argument("--horizon", type=int, default=3)
parser.add_argument("--batch", type=int, default=1024)
parser.add_argument("--variants", default="obs,mask,rec,truth,rec_cov")
args = parser.parse_args()

w = np.load(CACHE / "world.npz")
N = w["truth"].shape[0]
H = args.horizon
origins = np.arange(args.t_min, args.t_max + 1)
pipe = Chronos2Pipeline.from_pretrained(args.model, **pinned(args.model), device_map="cuda", torch_dtype=torch.float32)
levels = [float(q) for q in pipe.quantiles]
source = {"obs": w["obs"], "mask": w["masked"], "rec": w["recovered"], "truth": w["truth"], "rec_cov": w["recovered"]}
oos_share = w["flags_h"][..., 6:22].mean(-1).astype(np.float32)
known = {c: w[f"cov_{c}"].astype(np.float32) for c in ["discount", "activity_flag", "holiday_flag"]}

for variant in args.variants.split(","):
    start = time.time()
    X = source[variant].astype(np.float32)
    if variant == "rec_cov":
        contexts = [{"target": X[i, : t + 1],
                     "past_covariates": {"oos_share": oos_share[i, : t + 1], **{c: v[i, : t + 1] for c, v in known.items()}},
                     "future_covariates": {c: v[i, t + 1 : t + 1 + H] for c, v in known.items()}}
                    for t in origins for i in range(N)]
    else:
        contexts = [torch.from_numpy(X[i, : t + 1]) for t in origins for i in range(N)]
    preds = pipe.predict_quantiles(contexts, prediction_length=H, quantile_levels=levels, batch_size=args.batch)[0]
    q = torch.stack([p[0] for p in preds]).numpy().reshape(len(origins), N, H, len(levels))
    q = np.maximum(np.sort(q, axis=-1), 0.0)
    np.savez_compressed(CACHE / f"chronos2_{variant}.npz", q=q, origins=origins, levels=np.array(levels))
    print(f"{variant}: {len(contexts)} contexts, {time.time() - start:.0f}s, q {q.shape}", flush=True)
