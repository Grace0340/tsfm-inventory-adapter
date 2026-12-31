"""Causal forecasts of the foundation models with the recovered demand alone as context (no covariates).

    python roll_forecast_fm.py chronos2|timesfm|tirex      # the package of TimesFM / TiRex must be on PYTHONPATH
The context at origin t is the recovery made at t (causal.npz of roll_forecast.py). TimesFM needs at least one full
32-step patch, so the origins start at day 35 for all three models. Output: <model>_rec_causal.npz.
"""
import sys
import time

import numpy as np
import torch

from checkpoints import pinned
from frn_common import CACHE

T_MIN, HORIZON = 35, 3
name = sys.argv[1]
z = np.load(CACHE / "causal.npz")
rec, origins = z["rec"], z["origins"]
rec, origins = rec[origins >= T_MIN], origins[origins >= T_MIN]
levels = np.round(np.arange(0.1, 0.91, 0.1), 2)

if name == "chronos2":
    from chronos import Chronos2Pipeline

    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", **pinned("amazon/chronos-2"), device_map="cuda", torch_dtype=torch.float32)
    levels = np.array([float(q) for q in pipe.quantiles])

    def predict(ctx):
        preds = pipe.predict_quantiles([torch.from_numpy(row) for row in ctx], prediction_length=HORIZON,
                                       quantile_levels=levels.tolist(), batch_size=1024)[0]
        return torch.stack([p[0] for p in preds]).numpy()
elif name == "timesfm":
    import timesfm

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", **pinned("google/timesfm-2.5-200m-pytorch"))
    compiled = {}

    def predict(ctx):
        # with torch 2.3 left-padded contexts give NaN, so contexts are cut to a multiple of the patch length
        length = 32 * (ctx.shape[1] // 32)
        if compiled.get("length") != length:
            model.compile(timesfm.ForecastConfig(max_context=length, max_horizon=128, normalize_inputs=True, per_core_batch_size=512,
                                                 use_continuous_quantile_head=True, force_flip_invariance=True,
                                                 infer_is_positive=True, fix_quantile_crossing=True))
            compiled["length"] = length
        return np.asarray(model.forecast(horizon=HORIZON, inputs=[row for row in ctx[:, -length:]])[1])[:, :HORIZON, 1:]
elif name == "tirex":
    from tirex import load_model

    model = load_model("NX-AI/TiRex", device="cuda", hf_kwargs=pinned("NX-AI/TiRex"))

    def predict(ctx):
        return model.forecast(context=torch.tensor(ctx), prediction_length=HORIZON, output_type="numpy", batch_size=1024)[0][:, :HORIZON]
else:
    sys.exit(f"unknown model {name}")

start = time.time()
q = np.stack([np.asarray(predict(np.ascontiguousarray(rec[j, :, : t + 1]))) for j, t in enumerate(origins)])
assert q.shape == (len(origins), rec.shape[1], HORIZON, len(levels)), q.shape
print(f"NaN forecasts: {np.isnan(q).any(axis=(-1, -2)).mean():.4f} of contexts")
q = np.maximum(np.sort(np.nan_to_num(q, nan=0.0), -1), 0.0).astype(np.float32)
np.savez_compressed(CACHE / f"{name}_rec_causal.npz", q=q, origins=origins, levels=levels)
print(f"saved {name} {q.shape}, {time.time() - start:.0f}s", flush=True)
