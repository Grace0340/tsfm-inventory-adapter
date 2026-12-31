"""Cache zero-shot daily quantile forecasts of TimesFM-2.5 or TiRex on the semi-synthetic FRN world,
with the recovered demand as context (as chronos2_rec), in the format of frn_forecast.py.

Usage (each model with its own package path, see scripts/run_frn.sh):
    python frn_forecast_fm.py timesfm      # google/timesfm-2.5-200m-pytorch, deciles 0.1..0.9
    python frn_forecast_fm.py tirex        # NX-AI/TiRex, deciles 0.1..0.9
Output: cache_frn/<model>_rec.npz with q of shape (origins, series, horizon, levels).
"""
import sys
import time

import numpy as np
import torch

from checkpoints import pinned
from frn_common import CACHE

T_MIN, T_MAX, HORIZON = 40, 93, 3
LEVELS = np.round(np.arange(0.1, 0.91, 0.1), 2).astype(np.float32)
model_name = sys.argv[1]
X = np.load(CACHE / "world.npz")["recovered"].astype(np.float32)
N = len(X)

if model_name == "timesfm":
    import timesfm

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", **pinned("google/timesfm-2.5-200m-pytorch"))
    compiled = {}

    def predict(ctx):
        # With torch 2.3, left-padded contexts give NaN (fully masked attention rows), so every
        # context is cut to the largest multiple of the 32-step patch and never padded.
        length = 32 * (ctx.shape[1] // 32)
        if compiled.get("length") != length:
            model.compile(timesfm.ForecastConfig(max_context=length, max_horizon=128, normalize_inputs=True, per_core_batch_size=512,
                                                 use_continuous_quantile_head=True, force_flip_invariance=True,
                                                 infer_is_positive=True, fix_quantile_crossing=True))
            compiled["length"] = length
        _, q = model.forecast(horizon=HORIZON, inputs=[row for row in ctx[:, -length:]])
        return np.asarray(q)[:, :HORIZON, 1:]
elif model_name == "tirex":
    from tirex import load_model

    model = load_model("NX-AI/TiRex", device="cuda", hf_kwargs=pinned("NX-AI/TiRex"))

    def predict(ctx):
        q, _ = model.forecast(context=torch.tensor(ctx), prediction_length=HORIZON, output_type="numpy", batch_size=1024)
        return q[:, :HORIZON]
else:
    sys.exit(f"unknown model {model_name}")

start = time.time()
out = np.stack([predict(X[:, : t + 1]) for t in range(T_MIN, T_MAX + 1)])
assert out.shape == (T_MAX - T_MIN + 1, N, HORIZON, len(LEVELS)), out.shape
print(f"NaN forecasts: {np.isnan(out).any(axis=(-1, -2)).mean():.4f} of contexts")
out = np.maximum(np.sort(np.nan_to_num(out, nan=0.0), axis=-1), 0.0)
np.savez_compressed(CACHE / f"{model_name}_rec.npz", q=out, origins=np.arange(T_MIN, T_MAX + 1), levels=LEVELS)
print(f"{model_name}: {out.shape}, {time.time() - start:.0f}s, mean median {out[..., 4].mean():.3f} vs mean recovered {X[:, T_MIN + 1 :].mean():.3f}", flush=True)
