"""Closed loop: from day 39 on, every policy generates its own sales, stockout flags, recovered demand, forecasts, features
and inventory states, and is fitted again in every window on its own history.

    python closed_loop.py NAME POLICY RECOVERY [open]        POLICY: scalar, full, full+segments; RECOVERY: profile, tobit
LOOP_SEED (environment): training seed, 0 by default; other seeds are added to the file name.
open: the observations stay those of the historical policy, as in roll_continuous (a check of this script).
Writes rev2/loop_NAME_POLICY_RECOVERY.npz (cost per window and series) and .json (service measures per window).
"""
import json
import os
import sys

import numpy as np

name, policy, recovery = sys.argv[1:4]
closed, seed = len(sys.argv) < 5, int(os.environ.get("LOOP_SEED", 0))
suffix = "" if recovery == "profile" else f"_{recovery}"
sys.argv = ["rolling.py", "--causal", f"causal{suffix}", "--forecast", f"chronos2_rec_cov_causal{suffix}"]
source = open("rolling.py", encoding="utf-8").read().split("# ---- experiment ---")[0]
exec(compile(source, "rolling.py", "exec"), globals())
from checkpoints import pinned
from frn_common import censor_hours
from recovery import run as recover_days

assert L == 2 and PARTNER is None
WINDOWS = [39, 48, 57, 66, 75, 84]
truth_h, obs_h, flags_h = w["truth_h"], w["obs_h"].copy(), w["flags_h"].copy()
OBS, OOS, STATES, REC = OBS.copy(), OOS.copy(), STATES.copy(), REC.copy()
cov = {k: w[f"cov_{k}"].astype(np.float32) for k in ["discount", "activity_flag", "holiday_flag"]}
H = GQ.shape[2]


def feature_row(j, t):
    """One row of rolling.features()."""
    q = lambda h, u: interp(GQ[j, :, h], torch.full((N,), float(u), device=dev), GLEV).cpu().numpy()
    R = past(t, 28)
    scale = R.mean(1) + 0.05
    disc, act, hol = cov["discount"], cov["activity_flag"], cov["holiday_flag"]
    return np.column_stack([
        *[np.log1p(q(L - 1, u) / scale) for u in [0.1, 0.3, 0.5, 0.7, CR, 0.9]], np.log1p(q(0, 0.5) / scale),
        np.log(scale), np.log1p(past(t, 7).mean(1) / scale), R.std(1) / scale,
        OOS[:, max(0, t - 6) : t + 1].mean(1), OOS[:, max(0, t - 27) : t + 1].mean(1), OOS[:, t], (OBS[:, max(0, t - 27) : t + 1] == 0).mean(1),
        np.full(N, np.sin(2 * np.pi * ((t + L) % 7) / 7)), np.full(N, np.cos(2 * np.pi * ((t + L) % 7) / 7)),
        disc[:, t + L], act[:, t + L], hol[:, t + L], disc[:, t + L] - disc[:, max(0, t - 6) : t + 1].mean(1)]).astype(np.float32)


assert np.allclose(feature_row(50 - T0, 50), FEATS[50 - T0], atol=1e-4)
if closed:
    from chronos import Chronos2Pipeline

    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", **pinned("amazon/chronos-2"), device_map="cuda", torch_dtype=torch.float32)
    assert np.allclose([float(q) for q in pipeline.quantiles], LEV)


def observe(t):
    """Everything known at the end of day t, from the history of the policy itself."""
    j = t - T0
    REC[j, :, : t + 1] = recover_days(recovery, {"obs_h": obs_h, "flags_h": flags_h, **{f"cov_{k}": v for k, v in cov.items()}}, t)
    contexts = [{"target": REC[j, i, : t + 1].astype(np.float32),
                 "past_covariates": {"oos_share": OOS[i, : t + 1].astype(np.float32), **{c: v[i, : t + 1] for c, v in cov.items()}},
                 "future_covariates": {c: v[i, t + 1 : t + 1 + H] for c, v in cov.items()}} for i in range(N)]
    preds = pipeline.predict_quantiles(contexts, prediction_length=H, quantile_levels=[float(q) for q in pipeline.quantiles], batch_size=1024)[0]
    q = torch.stack([p[0] for p in preds]).numpy().reshape(N, H, -1)
    GQ[j] = tens(np.maximum(np.minimum(np.sort(q, -1), (1.5 * past(t, 28).max(1) + 1)[:, None, None]), 0))
    LOG_SCALE[j] = np.log(past(t, 28).mean(1) + 0.05)
    FEATS[j] = feature_row(j, t)


def fit(e0):
    """Plan of the policy at one origin, fitted on what is known at day e0."""
    ep = {"train": list(range(max(T_FIRST, e0 - 29 - L), e0 - 14 - L)), "val": list(range(e0 - 8 - L, e0 - 5 - L))}
    labels, es = REC[e0 - T0], np.array(ep["train"] + ep["val"])
    model = train(ep, labels, seed)["model"] if policy != "scalar" else None
    Sa, Da = {a: level(L - 1, a) for a in A_GRID}, {ap: ahead(ap) for ap in AP_GRID}
    cands = [(a, ap, m) for a in A_GRID for ap in AP_GRID for m in M_GRID]
    cost = torch.stack([series_cost({"S": m * Sa[a], "d1": Da[ap]}, es, labels) for a, ap, m in cands]) if policy != "full" else None
    if policy == "scalar":
        pick = np.full(N, int(cost.sum(1).argmin()))
    elif policy == "full+segments":
        cut = lambda v: np.searchsorted(np.quantile(v, np.arange(1, args.bins) / args.bins), v)
        seg = torch.tensor(cut(labels[:, : e0 + 1].mean(1)) * args.bins + cut(OOS[:, : e0 + 1].mean(1)), device=dev)
        pick = np.zeros(N, int)
        for g in seg.unique():
            pick[(seg == g).cpu().numpy()] = int(cost[:, seg == g].sum(1).argmin())
    if policy != "full":
        a, ap, m = (tens([cands[i][c] for i in pick]) for c in range(3))
        print(f"  window {e0}: a {float(a.mean()):.2f}, a_p {float(ap.mean()):.2f}, m {float(m.mean()):.2f}", flush=True)

    def plan(t):
        G, out = GQ[t - T0], []
        with torch.no_grad():
            if model is not None:
                out.append(model(tens(FEATS[t - T0]), G))
            if policy != "full":
                out.append((m * interp(G[:, L - 1], a, GLEV), interp(G[:, : L - 1], ap[:, None], GLEV)))
        return [sum(x[i].double() for x in out) / len(out) for i in (0, 1)]
    return plan


start, first = time.time(), WINDOWS[0]
B, pipe = [[x[0] for x in part] for part in start_state(np.array([first]), torch.float64)]
rows = []                                             # per scored day: cost per series, and lost, waste, held, stocked-out hours
for t in range(first, WINDOWS[-1] + 8 + L):
    if t <= WINDOWS[-1] + 8:
        if t in WINDOWS:
            plan = fit(t)
        S, d1 = plan(t)
        P = day(B, pipe[0], d1[..., 0])[0]
        order = torch.relu(S - sum(P))
        if closed:
            STATES[:, t] = torch.stack([*B, *pipe, order], 1).cpu().numpy()
    else:
        order = 0 * order
    pipe.append(order)
    arrival, D = pipe.pop(0), tens(TRUTH[:, t + 1], torch.float64)
    sales, flags = censor_hours(truth_h[:, t + 1].astype(float), (sum(B) + arrival).cpu().numpy())
    if closed:
        obs_h[:, t + 1], flags_h[:, t + 1] = sales, flags
        OBS[:, t + 1], OOS[:, t + 1] = sales.sum(-1), flags[:, 6:22].mean(-1)
    lost = torch.relu(D - sum(B) - arrival)
    B, cst = day(B, arrival, D)
    held = sum(B)
    if t + 1 >= first + L:
        waste = (cst - LOST * lost - HOLD * held) / WASTE
        rows.append((cst.cpu().numpy(), [float(lost.sum()), float(waste.sum()), float(held.sum()), float(flags[:, 6:22].mean()), float(D.sum())]))
    if closed and t + 1 <= WINDOWS[-1] + 8:
        observe(t + 1)
    if t % 9 == 3:
        print(f"day {t + 1}, {time.time() - start:.0f}s", flush=True)
assert len(rows) == 54
cost = np.stack([r[0] for r in rows]).reshape(6, 9, N).sum(1)
parts = np.array([r[1] for r in rows]).reshape(6, 9, 5)
bias = []
for e0 in WINDOWS:
    r, y = REC[e0 - T0][:, max(7, e0 - 27) : e0 + 1], TRUTH[:, max(7, e0 - 27) : e0 + 1]
    bias.append([float((r - y).sum() / y.sum()), float(np.abs(r - y).sum() / y.sum())])
stem = f"rev2/loop{'' if closed else 'open'}_{name}_{policy}_{recovery}" + (f"_s{seed}" if seed else "")
np.savez_compressed(f"{stem}.npz", windows=np.array(WINDOWS), cost=cost.astype(np.float32))
json.dump({"lost": parts[..., 0].sum(1).tolist(), "waste": parts[..., 1].sum(1).tolist(), "held": parts[..., 2].sum(1).tolist(),
           "stocked_out_hours": parts[..., 3].mean(1).tolist(), "demand": parts[..., 4].sum(1).tolist(), "recovery_bias_wape_28d": bias}, open(f"{stem}.json", "w"), indent=1)
print(f"done {name} {policy} {recovery} closed={closed}: total {cost.sum():.0f}, by window {cost.sum(1).round().tolist()}, "
      f"stocked-out hours {parts[..., 3].mean(1).round(3).tolist()}, bias {[round(b[0], 3) for b in bias]}, {time.time() - start:.0f}s", flush=True)
