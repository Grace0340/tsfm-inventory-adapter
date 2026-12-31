"""Causal demand recovery and Chronos-2 forecasts for the rolling evaluation.

At every origin t the recovery (hourly profile and fallback mean) is re-estimated on days 0..t only, and this
version is the context of the forecast at t. Context and covariates are otherwise those of rec_cov in
frn_forecast. Output in the world's cache folder:
  causal.npz                   rec: (origins, series, days), NaN after the origin; origins
  chronos2_rec_cov_causal.npz  q: (origins, series, horizon, levels); origins; levels
"""
import argparse
import time
import warnings

import numpy as np
import torch
from chronos import Chronos2Pipeline

from checkpoints import pinned
from frn_common import CACHE, DAYS
from recovery import run

warnings.filterwarnings("ignore", message="Mean of empty slice")
parser = argparse.ArgumentParser()
parser.add_argument("--model", default="amazon/chronos-2")
parser.add_argument("--t-min", type=int, default=14)
parser.add_argument("--t-max", type=int, default=93)
parser.add_argument("--horizon", type=int, default=3)
parser.add_argument("--batch", type=int, default=1024)
parser.add_argument("--recover", choices=["profile", "tilt", "tobit"], default="profile", help="see recovery.py")
parser.add_argument("--context", choices=["rec", "obs", "truth"], default="rec", help="history shown to the forecaster; obs and truth reuse causal.npz")
args = parser.parse_args()

z = np.load(CACHE / "world.npz", allow_pickle=True)
w = {k: z[k] for k in z.files if k not in ("keys", "dates", "truth", "truth_h")}
truth = z["truth"]
obs_h, flags_h = w["obs_h"], w["flags_h"]
suffix = "" if args.recover == "profile" else f"_{args.recover}"
N, H = len(obs_h), args.horizon
origins = np.arange(args.t_min, args.t_max + 1)
start = time.time()
rec = np.full((len(origins), N, DAYS), np.nan, np.float32)
for j, t in enumerate(origins):
    if args.context == "rec":
        rec[j, :, : t + 1] = run(args.recover, w, t)
if args.context != "rec":
    rec[:] = (truth if args.context == "truth" else w["obs"])[None]
    suffix = f"_{args.context}"
assert all(np.isfinite(rec[j, :, : t + 1]).all() for j, t in enumerate(origins))
if args.context == "rec":
    np.savez_compressed(CACHE / f"causal{suffix}.npz", rec=rec, origins=origins)
print(f"causal recovery: {len(origins)} origins, {time.time() - start:.0f}s", flush=True)

pipe = Chronos2Pipeline.from_pretrained(args.model, **pinned(args.model), device_map="cuda", torch_dtype=torch.float32)
levels = [float(q) for q in pipe.quantiles]
oos_share = flags_h[..., 6:22].mean(-1).astype(np.float32)
known = {c: w[f"cov_{c}"].astype(np.float32) for c in ["discount", "activity_flag", "holiday_flag"]}
qs = []
for j, t in enumerate(origins):
    contexts = [{"target": rec[j, i, : t + 1],
                 "past_covariates": {"oos_share": oos_share[i, : t + 1], **{c: v[i, : t + 1] for c, v in known.items()}},
                 "future_covariates": {c: v[i, t + 1 : t + 1 + H] for c, v in known.items()}} for i in range(N)]
    preds = pipe.predict_quantiles(contexts, prediction_length=H, quantile_levels=levels, batch_size=args.batch)[0]
    qs.append(torch.stack([p[0] for p in preds]).numpy().reshape(N, H, len(levels)))
    if j % 10 == 0:
        print(f"origin {t}: {time.time() - start:.0f}s", flush=True)
q = np.maximum(np.sort(np.stack(qs), -1), 0.0).astype(np.float32)
np.savez_compressed(CACHE / f"chronos2_rec_cov_causal{suffix}.npz", q=q, origins=origins, levels=np.array(levels))
print(f"saved q {q.shape}, {time.time() - start:.0f}s", flush=True)
