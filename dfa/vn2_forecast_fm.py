"""Cache zero-shot VN2 quantile forecasts of other foundation models, in the format of vn2_forecast_chronos.py.

Usage (each model in its own virtual environment):
    python vn2_forecast_fm.py timesfm      # google/timesfm-2.5-200m-pytorch, deciles 0.1..0.9
    python vn2_forecast_fm.py tirex        # NX-AI/TiRex, deciles 0.1..0.9
One call per origin with the raw sales up to that origin, so that no context ever sees later weeks.
"""
import sys
import time

import numpy as np
import torch

from checkpoints import pinned
from vn2_common import CACHE, load

T_MIN, T_MAX, HORIZON = 60, 161, 4
LEVELS = np.round(np.arange(0.1, 0.91, 0.1), 2).astype(np.float32)
model_name = sys.argv[1]
d = load()
Y = d["Y"].astype(np.float32)
N = len(Y)

if model_name == "timesfm":
    import timesfm

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", **pinned("google/timesfm-2.5-200m-pytorch"))
    compiled = {}

    def predict(ctx):
        # With torch 2.3, left-padded contexts give NaN (fully masked attention rows), so every
        # context is cut to the largest multiple of the 32-step patch and never padded.
        length = 32 * (ctx.shape[1] // 32)
        if compiled.get("length") != length:
            model.compile(timesfm.ForecastConfig(max_context=length, max_horizon=128, normalize_inputs=True, per_core_batch_size=128,
                                                 use_continuous_quantile_head=True, force_flip_invariance=True,
                                                 infer_is_positive=True, fix_quantile_crossing=True))
            compiled["length"] = length
        _, q = model.forecast(horizon=HORIZON, inputs=[row for row in ctx[:, -length:]])
        return np.asarray(q)[:, :HORIZON, 1:]
elif model_name == "tirex":
    from tirex import load_model

    model = load_model("NX-AI/TiRex", device="cuda", hf_kwargs=pinned("NX-AI/TiRex"))

    def predict(ctx):
        q, _ = model.forecast(context=torch.tensor(ctx), prediction_length=HORIZON, output_type="numpy")
        return q[:, :HORIZON]
else:
    sys.exit(f"unknown model {model_name}")

start = time.time()
out = np.stack([predict(Y[:, : t + 1]) for t in range(T_MIN, T_MAX + 1)])
assert out.shape == (T_MAX - T_MIN + 1, N, HORIZON, len(LEVELS)), out.shape
bad = np.isnan(out).any(axis=(-1, -2))
zero = np.stack([(Y[:, : t + 1] == 0).all(1) for t in range(T_MIN, T_MAX + 1)])
print(f"NaN forecasts: {bad.mean():.4f} of contexts, {(bad & zero).sum()} of {bad.sum()} on all-zero contexts")
out = np.maximum(np.sort(np.nan_to_num(out, nan=0.0), axis=-1), 0.0)
np.savez_compressed(CACHE / f"{model_name}_raw.npz", q=out, origins=np.arange(T_MIN, T_MAX + 1), levels=LEVELS)
med = out[..., 4]
print(f"{model_name}: {out.shape}, {time.time() - start:.0f}s, mean median forecast {med.mean():.3f} vs mean sales {Y[:, T_MIN + 1 :].mean():.3f}")
