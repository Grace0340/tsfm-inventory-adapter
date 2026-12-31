"""Pool of three (adapter, segment-wise scalar, end-to-end policy) and realised-cost weights from the saved plans of rolling.

No training. Reads rev/roll_<name>_plans.npz, rebuilds the averages and scores them on the test episodes as rolling does.
The recomputed DFA-S has to agree with the stored one. World settings (FRN_CACHE, FRN_M, ...) are those of the run.
    python roll_pool.py <name>        writes rev/roll_pool_<name>.npz
"""
import sys

import numpy as np

name = sys.argv[1]
sys.argv = ["rolling.py"]
source = open("rolling.py", encoding="utf-8").read().split("# ---- policies ---")[0]
exec(compile(source, "rolling.py", "exec"), globals())

plans, old = np.load(f"rev/roll_{name}_plans.npz"), np.load(f"rev/roll_{name}.npz")
test_windows = [int(e) for e in old["windows"]]
GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def load(e0, method):
    """Saved plans of one window as full-length arrays (origins, series), one per seed."""
    a = plans[f"{e0}|{method}"]
    first = e0 - 8 - L - T0                       # first validation origin
    out = []
    for run in a:
        if run.shape[-1] == N and run.shape[0] == 2:  # layout of the first runs: (S, d1) x origins x series
            run = np.moveaxis(run, 0, -1)
        S = np.full((len(ORIGINS), N), np.nan, np.float32)
        d1 = np.full((len(ORIGINS), N, L - 1), np.nan, np.float32)
        S[first : first + len(run)], d1[first : first + len(run)] = run[..., 0], run[..., 1:]
        out.append({"S": tens(S), "d1": tens(d1)})
    return out


def mix(members, weights):
    return {k: sum(v * m[k] for v, m in zip(weights, members)) for k in ("S", "d1")}


out = {k: [] for k in ("full+segments", "pool of 3", "realised weight", "realised weight, pool of 3")}
past, weights = [], []
for e0 in test_windows:
    full, seg, direct = load(e0, "full"), load(e0, "segments")[0], load(e0, "direct")
    test = [e0, e0 + 1, e0 + 2]
    v = [0.5, 0.5]                                # weight of the adapter (or of the mean of adapter and end-to-end policy)
    if past:
        cost = np.zeros((2, len(GRID)))
        for p0, runs, seg0 in past:
            es = [e for e in range(p0, p0 + 3) if e + L + 6 <= e0]
            for r, (f, d) in enumerate(runs):
                for g, x in enumerate(GRID):
                    cost[0, g] += float(series_cost(mix([f, seg0], [x, 1 - x]), es, REC[e0 - T0]).sum())
                    cost[1, g] += float(series_cost(mix([f, d, seg0], [x / 2, x / 2, 1 - x]), es, REC[e0 - T0]).sum())
        v = [GRID[int(np.argmin(c))] for c in cost]
    past.append((e0, list(zip(full, direct)), seg))
    past = past[-6:]                              # keeps the memory bounded in the long world
    weights.append(v)
    plan = {"full+segments": lambda f, d: mix([f, seg], [0.5, 0.5]), "pool of 3": lambda f, d: mix([f, seg, d], [1 / 3] * 3),
            "realised weight": lambda f, d: mix([f, seg], [v[0], 1 - v[0]]),
            "realised weight, pool of 3": lambda f, d: mix([f, d, seg], [v[1] / 2, v[1] / 2, 1 - v[1]])}
    for k, p in plan.items():
        out[k].append(np.stack([series_cost(p(f, d), test, TRUTH).cpu().numpy() for f, d in zip(full, direct)]))
out = {k: np.stack(x).astype(np.float32) for k, x in out.items()}
a, b = out["full+segments"].astype(float).sum(), old["full+segments"].astype(float).sum()
assert abs(a / b - 1) < 1e-4, (a, b)
np.savez_compressed(f"rev/roll_pool_{name}.npz", windows=np.array(test_windows), weights=np.array(weights), scalar=old["scalar"], **out)
s = float(old["scalar"].astype(float).sum())
print(f"{name:9s} check {a / b - 1:+.1e} | " + " | ".join(f"{k} {100 * (1 - x.astype(float).sum() / s):.2f}" for k, x in out.items()), "| weights", weights, flush=True)
