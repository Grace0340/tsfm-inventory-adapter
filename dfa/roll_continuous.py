"""One continuous run over the six test windows and the disagreement of the members, from the saved plans of rolling.

No training. The stock is carried from day to day over the whole test period instead of being reset to the historical
state at every episode; the policy of a window sets the orders of its nine origins e0..e0+8. The first order is placed
on the first test origin, from the historical state of that day.
World settings (FRN_CACHE, FRN_M, ...) are those of the run.
    python roll_continuous.py <name>        writes rev/continuous_<name>.npz
"""
import sys

import numpy as np

name = sys.argv[1]
sys.argv = ["rolling.py"]
source = open("rolling.py", encoding="utf-8").read().split("# ---- policies ---")[0]
exec(compile(source, "rolling.py", "exec"), globals())

plans, old = np.load(f"rev/roll_{name}_plans.npz"), np.load(f"rev/roll_{name}.npz")
starts = [int(e) for e in old["windows"]]
assert (np.diff(starts) == 9).all()


def load(e0, method):
    """(S, d1) at the origins e0..e0+8, one entry per seed."""
    out = []
    for run in plans[f"{e0}|{method}"]:
        if run.shape[-1] == N and run.shape[0] == 2:
            run = np.moveaxis(run, 0, -1)
        run = run[8 + L :]                        # the saved plans begin at the first validation origin, e0 - 8 - L
        assert len(run) == 9
        out.append({"S": tens(run[..., 0], torch.float64), "d1": tens(run[..., 1:], torch.float64)})
    return out


mix = lambda *ms: {k: sum(m[k] for m in ms) / len(ms) for k in ("S", "d1")}
base = {m: [load(e0, m) for e0 in starts] for m in ("scalar", "segments", "full", "lean", "direct")}
seeds = range(len(base["full"][0]))
plan = {"scalar": lambda i, s: base["scalar"][i][0], "segments": lambda i, s: base["segments"][i][0],
        **{m: (lambda i, s, m=m: base[m][i][s]) for m in ("full", "lean", "direct")},
        "full+segments": lambda i, s: mix(base["full"][i][s], base["segments"][i][0]),
        "full+lean (DFA-E)": lambda i, s: mix(base["full"][i][s], base["lean"][i][s]),
        "pool of 3": lambda i, s: mix(base["full"][i][s], base["segments"][i][0], base["direct"][i][s])}


def run(policy):
    """Per-series cost of every scored day, (days, series)."""
    S = torch.cat([policy(i)["S"] for i in range(len(starts))])
    d1 = torch.cat([policy(i)["d1"] for i in range(len(starts))])
    es, K = np.array([starts[0]]), len(S)
    B, pipe = start_state(es, torch.float64)
    D = tens(TRUTH[:, starts[0] + 1 : starts[0] + K + L].T, torch.float64)
    assert torch.isfinite(D).all() and len(D) == K - 1 + L
    step = substitution_day(es) if PARTNER is not None else (lambda B, arr, D, k: day(B, arr, D))
    out, pipe = [], list(pipe)
    for k in range(K - 1 + L):
        if k < K:
            P = B
            for h in range(L - 1):
                P = day(P, pipe[h], d1[k : k + 1, :, h])[0]
            order = torch.relu(S[k : k + 1] - sum(P))
        pipe.append(order if k < K else 0 * order)
        B, c = step(B, pipe.pop(0), D[k : k + 1], k)
        if k >= L - 1:
            out.append(c[0])
    return torch.stack(out)


cost = {m: torch.stack([run(lambda i: p(i, s)) for s in (seeds if m not in ("scalar", "segments") else [0])]).mean(0).cpu().numpy() for m, p in plan.items()}
assert len(cost["scalar"]) == 9 * len(starts)
by_window = {m: c.reshape(len(starts), 9, N).sum(1).astype(np.float32) for m, c in cost.items()}

# disagreement of the members: log ratio of each target to the one of the global scalar, at the scored origins
x = {m: np.concatenate([torch.stack([torch.log((p["S"] + 0.05) / (base["scalar"][i][0]["S"] + 0.05)) for p in base[m][i]]).mean(0).cpu().numpy().ravel() for i in range(len(starts))])
     for m in ("segments", "full", "lean", "direct")}
pairs = [("full", "segments"), ("full", "lean"), ("full", "direct"), ("lean", "segments"), ("direct", "segments")]
corr = {f"{a}|{b}": float(np.corrcoef(x[a], x[b])[0, 1]) for a, b in pairs}
gap = {f"{a}|{b}": float(np.mean(np.abs(x[a] - x[b]))) for a, b in pairs}
np.savez_compressed(f"rev/continuous_{name}.npz", windows=np.array(starts), corr=np.array([corr[k] for k in corr]), gap=np.array([gap[k] for k in gap]),
                    pairs=np.array(list(corr)), **by_window)
t = {m: float(c.astype(float).sum()) for m, c in by_window.items()}
print(f"{name:9s} " + " ".join(f"{m} {100 * (1 - t[m] / t['scalar']):+.2f}" for m in t), "| corr", {k: round(v, 2) for k, v in corr.items()}, "| gap", {k: round(v, 2) for k, v in gap.items()}, flush=True)
