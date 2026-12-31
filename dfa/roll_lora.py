"""LoRA fine-tuning of Chronos-2 on recovered demand, one model per rolling window.

For test start e0 the model is fine-tuned with the package's own LoRA mode on the demand recovered at day e0 (days
0..e0) and then forecasts the origins max(14, e0-31)..e0+8 with the same contexts as roll_forecast.py. The policies are
then calibrated on these forecasts by rolling.py --windows e0. Training origins are in-sample for the fine-tuned model.
Output: chronos2_lora_<e0>.npz in FRN_CACHE; times and parameter counts are printed.
"""
import argparse
import tempfile
import time

import numpy as np
import torch
from chronos import Chronos2Pipeline

from checkpoints import pinned
from frn_common import CACHE

parser = argparse.ArgumentParser()
parser.add_argument("--windows", default="39,48,57,66,75,84")
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--horizon", type=int, default=3)
args = parser.parse_args()
w, c = np.load(CACHE / "world.npz", allow_pickle=True), np.load(CACHE / "causal.npz")
rec, first, H = c["rec"], int(c["origins"][0]), args.horizon
oos = w["flags_h"][..., 6:22].mean(-1).astype(np.float32)
known = {k: w[f"cov_{k}"].astype(np.float32) for k in ["discount", "activity_flag", "holiday_flag"]}
N = rec.shape[1]
base = Chronos2Pipeline.from_pretrained("amazon/chronos-2", **pinned("amazon/chronos-2"), device_map="cuda", torch_dtype=torch.float32)
levels = [float(q) for q in base.quantiles]
for e0 in [int(e) for e in args.windows.split(",")]:
    start = time.time()
    inputs = [{"target": rec[e0 - first, i, : e0 + 1],
               "past_covariates": {"oos_share": oos[i, : e0 + 1], **{k: v[i, : e0 + 1] for k, v in known.items()}},
               "future_covariates": {k: None for k in known}} for i in range(N)]
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        pipe = base.fit(inputs, prediction_length=H, finetune_mode="lora", learning_rate=args.lr, num_steps=args.steps,
                        batch_size=256, output_dir=tmp, disable_tqdm=True, logging_steps=args.steps // 4)
    fit = time.time() - start
    n_lora = sum(p.numel() for n, p in pipe.model.named_parameters() if "lora" in n.lower())
    n_all = sum(p.numel() for p in pipe.model.parameters())
    origins, qs = np.arange(max(14, e0 - 31), e0 + 9), []
    for t in origins:
        contexts = [{"target": rec[t - first, i, : t + 1],
                     "past_covariates": {"oos_share": oos[i, : t + 1], **{k: v[i, : t + 1] for k, v in known.items()}},
                     "future_covariates": {k: v[i, t + 1 : t + 1 + H] for k, v in known.items()}} for i in range(N)]
        preds = pipe.predict_quantiles(contexts, prediction_length=H, quantile_levels=levels, batch_size=1024)[0]
        qs.append(torch.stack([p[0] for p in preds]).float().cpu().numpy().reshape(N, H, len(levels)))
    q = np.maximum(np.sort(np.stack(qs), -1), 0.0).astype(np.float32)
    np.savez_compressed(CACHE / f"chronos2_lora_{e0}.npz", q=q, origins=origins, levels=np.array(levels))
    print(f"window {e0}: fine-tuning {fit:.0f}s, LoRA parameters {n_lora} of {n_all}, forecasts {time.time() - start - fit:.0f}s", flush=True)
    del pipe
    torch.cuda.empty_cache()
