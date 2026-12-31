"""Controls for the average and service measures from the saved plans of rolling, without training.

    python roll_controls.py NAME [runoff]        writes rev2/rescore[_runoff]_NAME.npz and .json
runoff: every episode is followed for M-1 further days without orders; waste and holding of units already ordered count,
lost sales do not. Episodes without data for these days are left out for all methods.
World settings (FRN_CACHE, FRN_M, ...) are those of the run.
"""
import json
import sys

import numpy as np

from roll_policies import runoff_source

name, runoff = sys.argv[1], len(sys.argv) > 2
sys.argv = ["rolling.py"]
source = open("rolling.py", encoding="utf-8").read().split("# ---- policies ---")[0]
exec(compile(runoff_source(source) if runoff else source, "rolling.py", "exec"), globals())
plans, old = np.load(f"rev/roll_{name}_plans.npz"), np.load(f"rev/roll_{name}.npz")
windows = [int(e) for e in old["windows"]]


def load(e0, method):
    """Saved plans of one window as full-length arrays (origins, series), one per seed."""
    first, out = e0 - 8 - L - T0, []
    for run in plans[f"{e0}|{method}"]:
        if run.shape[-1] == N and run.shape[0] == 2:
            run = np.moveaxis(run, 0, -1)
        S, d1 = np.full((len(ORIGINS), N), np.nan, np.float32), np.full((len(ORIGINS), N, L - 1), np.nan, np.float32)
        S[first : first + len(run)], d1[first : first + len(run)] = run[..., 0], run[..., 1:]
        out.append({"S": tens(S), "d1": tens(d1)})
    return out


def components(plan, es):
    global LOST, WASTE, HOLD
    keep, out = (LOST, WASTE, HOLD), []
    for prices in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]:
        LOST, WASTE, HOLD = prices
        out.append(float(series_cost(plan, es, TRUTH).sum()))
    LOST, WASTE, HOLD = keep
    return out


mix = lambda members, weights: {k: sum(v * m[k] for v, m in zip(weights, members)) for k in ("S", "d1")}
third, half = [1 / 3] * 3, [0.5, 0.5]
RULES = {"scalar": lambda g, s, f, d: g, "segments": lambda g, s, f, d: s, "full": lambda g, s, f, d: f, "direct": lambda g, s, f, d: d,
         "full+segments": lambda g, s, f, d: mix([f, s], half), "full+scalar": lambda g, s, f, d: mix([f, g], half),
         "two thirds": lambda g, s, f, d: mix([f, s], [2 / 3, 1 / 3]), "two thirds, scalar": lambda g, s, f, d: mix([f, g], [2 / 3, 1 / 3]),
         "direct+segments": lambda g, s, f, d: mix([d, s], half), "direct+scalar": lambda g, s, f, d: mix([d, g], half),
         "full+direct": lambda g, s, f, d: mix([f, d], half), "pool of 3": lambda g, s, f, d: mix([f, s, d], third)}
cost, parts, used, hist, demand = {k: [] for k in RULES}, {k: [] for k in RULES}, [], [0.0, 0.0], 0.0
for e0 in windows:
    g, s = load(e0, "scalar")[0], load(e0, "segments")[0]
    pairs = list(zip(load(e0, "full"), load(e0, "direct")))
    test = [e for e in range(e0, e0 + 3) if not runoff or e + 5 + L + M < TRUTH.shape[1]]
    used.append(len(test))
    for k, rule in RULES.items():
        runs = [rule(g, s, f, d) for f, d in (pairs if k not in ("scalar", "segments") else pairs[:1])]
        x = np.stack([series_cost(p, test, TRUTH).cpu().numpy() for p in runs])
        cost[k].append(x if len(x) == len(pairs) else np.repeat(x, len(pairs), 0))
        parts[k].append(np.mean([components(p, test) for p in runs], 0).tolist())
    for e in test:
        demand += float(TRUTH[:, e + L : e + L + 7].sum())
        hist[0] += float((TRUTH - OBS)[:, e + L : e + L + 7].sum())
        hist[1] += float(w["hist_cost"][:, e + L : e + L + 7].sum())
out = {k: np.stack(x).astype(np.float32) for k, x in cost.items()}
if not runoff:
    for k in ("scalar", "full", "full+segments", "direct"):
        a, b = out[k].astype(float).sum(), old[k].astype(float).sum()
        assert abs(a / b - 1) < 1e-4, (k, a, b)
stem = f"rev2/rescore{'_runoff' if runoff else ''}_{name}"
np.savez_compressed(f"{stem}.npz", windows=np.array(windows), **out)
json.dump({"windows": windows, "episodes": used, "demand": demand, "historical_lost_cost": hist, "parts": parts}, open(f"{stem}.json", "w"), indent=1)
s = out["scalar"].astype(float).sum()
print(f"{name:9s}{' runoff' if runoff else ''} episodes {used} | " + " | ".join(f"{k} {100 * (1 - x.astype(float).sum() / s):.2f}" for k, x in out.items()), flush=True)
