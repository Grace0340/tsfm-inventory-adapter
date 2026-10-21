"""Scalar calibrations and adapters for perishable replenishment (shelf life M, lead time L=2, FIFO,
lost sales) on the semi-synthetic world of frn_prepare, with forecasts from frn_forecast.

State at the end of day t, before ordering: M-1 age buckets, oldest first (the oldest expires at the
end of t+1), and p1 in transit (arrives t+1). The order placed at the end of day t arrives at t+2.
Policy (projection): play day t+1 with demand d1 (a forecast quantile of D_{t+1} at level a_p) to get
the stock P left for day t+2; order up to S, a forecast quantile of D_{t+2} at level a times exp(b),
net of P.

Episodes start at origin o with the historical state, order at origins o..o+6 and are scored on
days o+2..o+8. Tuning and training simulate on labels (observed sales, recovered demand or the
truth); test costs are always scored on the truth.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from scipy.stats import gamma
from torch import nn

from frn_common import CACHE, HOLD, LOST, WASTE, M

FEATURE_GROUPS = {"forecast": range(0, 7), "history": range(7, 10), "stockout": range(10, 14),
                  "calendar": range(14, 16), "covariates": range(16, 20)}

parser = argparse.ArgumentParser()
parser.add_argument("--ablate", default="", help="feature groups to drop one at a time for the main adapter")
parser.add_argument("--fair-pinball", action="store_true", help="pinball adapters over (tau, tau_p), then a tuned multiplier")
parser.add_argument("--no-label-ablation", action="store_true")
parser.add_argument("--label-set", default="obs,truth", help="labels of the label ablation")
parser.add_argument("--feature-sets", default="", help="';'-separated feature groups to drop ('none' keeps all); "
                    "the main adapter takes the set with the lowest validation cost")
parser.add_argument("--fixed-drop", default="", help="feature groups dropped by the main (lean) adapter, fixed in advance")
parser.add_argument("--constant", action="store_true", help="also train one global triple through the simulation")
parser.add_argument("--direct-drops", default="", help="';'-separated feature groups dropped by direct end-to-end policies "
                    "that output S and d1 as multiples of the local scale, without the forecast quantile functions")
parser.add_argument("--ensemble", action="store_true",
                    help="input ensembles: average S and d1 of the full and the lean adapter of the same seed, "
                         "plus seed ensembles of each feature set as controls (needs --fixed-drop)")
parser.add_argument("--seeds", type=int, default=3)
parser.add_argument("--epochs", type=int, default=400)
parser.add_argument("--hidden", type=int, default=32)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--bases", default="chronos2_obs,chronos2_mask,chronos2_rec,chronos2_rec_cov,chronos2_truth,ma_rec")
parser.add_argument("--labels", default="rec", help="labels for the main runs")
parser.add_argument("--label-ablation", default="chronos2_rec_cov", help="base for the obs/rec/truth label ablation")
parser.add_argument("--out", default="results_frn.json")
args = parser.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(16)

w = np.load(CACHE / "world.npz")
assert w["states"].shape[-1] == M - 1 + 2, "world built with another shelf life"
TRUTH, OBS, REC = w["truth"], w["obs"], w["recovered"]
STATES = w["states"]
OOS = w["flags_h"][..., 6:22].mean(-1)
N = len(TRUTH)
LABELS = {"obs": OBS, "rec": REC, "truth": TRUTH}
SPLIT = os.environ.get("FRN_SPLIT", "main")
# scored days: main 42-68 / 71-81 / 84-94; early 42-62 / 63-71 / 72-82
EP = {"main": {"train": list(range(40, 61)), "val": list(range(69, 74)), "test": list(range(82, 87))},
      "early": {"train": list(range(40, 55)), "val": list(range(61, 64)), "test": list(range(70, 75))}}[SPLIT]
SEG_END = max(EP["val"]) + 8
TUNE = ["train", "val"]
T_MIN, T_MAX = 40, 93
ORIGINS = np.arange(T_MIN, T_MAX + 1)
CR = LOST / (LOST + WASTE + HOLD)
CAP = np.stack([1.5 * REC[:, max(0, t - 27) : t + 1].max(1) + 1 for t in ORIGINS])
LOG_SCALE = np.stack([np.log(REC[:, max(0, t - 27) : t + 1].mean(1) + 0.05) for t in ORIGINS]).astype(np.float32)


def load_bases():
    bases = {}
    for name in args.bases.split(","):
        if name == "ma_rec":
            continue
        z = np.load(CACHE / f"{name}.npz")
        o = z["origins"]
        q = z["q"][T_MIN - o[0] : T_MAX - o[0] + 1].astype(np.float32)
        if name.endswith("mask"):
            seen = np.stack([np.isfinite(w["masked"][:, : t + 1]).sum(1) for t in ORIGINS])
            q = np.where((seen >= 7)[:, :, None, None], q, np.load(CACHE / "chronos2_obs.npz")["q"][T_MIN - o[0] : T_MAX - o[0] + 1])
        bases[name] = {"levels": z["levels"].astype(np.float32), "q": q}
    levels = next(iter(bases.values()))["levels"] if bases else np.array([0.01, 0.05, *np.round(np.arange(0.1, 0.91, 0.05), 2), 0.95, 0.99], np.float32)
    if "ma_rec" in args.bases.split(","):
        # 7-day mean of recovered demand x weekday factor of the last 28 days, gamma with the 28-day CV
        steps = []
        for t in ORIGINS:
            R = REC[:, max(0, t - 27) : t + 1]
            m28, m7 = R.mean(1) + 1e-6, REC[:, max(0, t - 6) : t + 1].mean(1)
            days = np.arange(t - R.shape[1] + 1, t + 1) % 7
            cv = np.clip(R.std(1) / m28, 0.2, 3.0)
            mus = [m7 * np.clip(R[:, days == (t + h) % 7].mean(1) / m28, 0.3, 3.0) for h in (1, 2, 3)]
            shape = (1 / cv**2)[:, None, None]
            mu = np.stack(mus, 1)[..., None]
            steps.append(np.where(mu > 0, gamma.ppf(levels, a=shape, scale=np.maximum(mu, 1e-6) / shape), 0.0))
        bases["ma_rec"] = {"levels": levels, "q": np.stack(steps).astype(np.float32)}
    for b in bases.values():
        b["q"] = np.maximum(np.minimum(np.sort(b["q"], -1), CAP[:, :, None, None]), 0)
    return bases


BASES = load_bases()
print("bases:", list(BASES), flush=True)


def interp(G, u, levels):
    lev = torch.as_tensor(levels, device=G.device)
    u = u.expand(G.shape[:-1]).clamp(float(lev[0]), float(lev[-1])).contiguous()
    hi = torch.searchsorted(lev, u).clamp(1, len(lev) - 1)
    lo = hi - 1
    wt = (u - lev[lo]) / (lev[hi] - lev[lo])
    return G.gather(-1, lo.unsqueeze(-1)).squeeze(-1) * (1 - wt) + G.gather(-1, hi.unsqueeze(-1)).squeeze(-1) * wt


def q_np(G, u, levels):
    G = torch.as_tensor(G)
    return interp(G, torch.full(G.shape[:-1], float(u)), levels).numpy()


def features(base):
    G, lev = BASES[base]["q"], BASES[base]["levels"]
    cov = {c: w[f"cov_{c}"] for c in ["discount", "activity_flag", "holiday_flag"]}
    rows = []
    for j, t in enumerate(ORIGINS):
        R = REC[:, max(0, t - 27) : t + 1]
        scale = R.mean(1) + 0.05
        qs = [np.log1p(q_np(G[j, :, 1], u, lev) / scale) for u in [0.1, 0.3, 0.5, 0.7, CR, 0.9]]
        rows.append(np.column_stack([
            *qs, np.log1p(q_np(G[j, :, 0], 0.5, lev) / scale),
            np.log(scale), np.log1p(REC[:, max(0, t - 6) : t + 1].mean(1) / scale), R.std(1) / scale,
            OOS[:, max(0, t - 6) : t + 1].mean(1), OOS[:, max(0, t - 27) : t + 1].mean(1), OOS[:, t],
            (OBS[:, max(0, t - 27) : t + 1] == 0).mean(1),
            np.full(N, np.sin(2 * np.pi * ((t + 2) % 7) / 7)), np.full(N, np.cos(2 * np.pi * ((t + 2) % 7) / 7)),
            cov["discount"][:, t + 2], cov["activity_flag"][:, t + 2], cov["holiday_flag"][:, t + 2],
            cov["discount"][:, t + 2] - cov["discount"][:, max(0, t - 6) : t + 1].mean(1),
        ]))
    return np.stack(rows).astype(np.float32)


# ---- simulation (numpy, plans of shape (origins, series)) -----------------------------------------
def day(B, arr, D):
    """One day, FIFO: B is the list of M-1 buckets, oldest first. Works on numpy arrays and tensors.
    Returns the buckets at the end of the day and the cost."""
    minimum = torch.minimum if torch.is_tensor(D) else np.minimum
    left, r = [], D
    for s in [*B, arr]:
        sold = minimum(s, r)
        r = r - sold
        left.append(s - sold)
    return left[1:], LOST * r + WASTE * left[0] + HOLD * sum(left[1:])


def episode_play(plan_at, B, p1, demand):
    """Episodes from the end of day o: orders at origins o..o+6, cost on days o+2..o+8.
    plan_at(k) gives (S, d1) at origin o+k; demand(k) the demand of day o+k+1."""
    cost = 0.0
    for k in range(8):
        if k < 7:
            S, d1 = plan_at(k)
            P, _ = day(B, p1, d1)
            order = S - sum(P)
            order = torch.relu(order) if torch.is_tensor(order) else np.maximum(order, 0)
        B, c = day(B, p1, demand(k))
        p1 = order if k < 7 else 0 * p1
        if k >= 1:
            cost = cost + c
    return cost


def series_cost(plan, split, labels=TRUTH):
    """Per-series cost summed over the episodes of a split; vectorised over episodes."""
    es = np.array(EP[split])
    B = [STATES[:, es, i].T for i in range(M - 1)]
    p1 = STATES[:, es, M - 1].T
    at = lambda k: (plan["S"][es + k - T_MIN], plan["d1"][es + k - T_MIN])
    return episode_play(at, B, p1, lambda k: labels[:, es + k + 1].T).sum(0)


def total(plan, labels):
    return float(sum(series_cost(plan, s, labels).sum() for s in TUNE))


def scalar_plan(base, a, ap, m=1.0):
    b = BASES[base]
    return {"S": m * q_np(b["q"][:, :, 1], a, b["levels"]), "d1": q_np(b["q"][:, :, 0], ap, b["levels"])}


A_GRID = np.round(np.arange(0.30, 0.991, 0.03), 2)
AP_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
M_GRID = [1.0, 1.15, 1.3, 1.5, 1.75, 2.0]


def segments(t_end=SEG_END):
    """Quartiles of volume (mean recovered demand) crossed with quartiles of the stocked-out share,
    both over the days seen by the tuning episodes."""
    vol, oos = REC[:, : t_end + 1].mean(1), OOS[:, : t_end + 1].mean(1)
    qv = np.searchsorted(np.quantile(vol, [0.25, 0.5, 0.75]), vol)
    qo = np.searchsorted(np.quantile(oos, [0.25, 0.5, 0.75]), oos)
    return {"volume x oos (16 groups)": qv * 4 + qo, "per series": np.arange(N)}


def tune_scalar(base, labels, with_segments=False):
    """Global (a, a_p, m) with the lowest train+val cost on the labels; optionally the same grid per segment."""
    b = BASES[base]
    Sa = {a: q_np(b["q"][:, :, 1], a, b["levels"]) for a in A_GRID}
    Da = {ap: q_np(b["q"][:, :, 0], ap, b["levels"]) for ap in AP_GRID}
    cands = [(a, ap, m) for a in A_GRID for ap in AP_GRID for m in M_GRID]
    cost = np.stack([sum(series_cost({"S": m * Sa[a], "d1": Da[ap]}, s, labels) for s in TUNE) for a, ap, m in cands])
    a, ap, m = cands[int(np.argmin(cost.sum(1)))]
    out = {f"scalar ({a=:.2f}, {ap=:.2f}, {m=:.2f})": {"S": m * Sa[a], "d1": Da[ap]}}
    if with_segments:
        for name, seg in segments().items():
            pick = np.zeros(N, int)
            for g in np.unique(seg):
                pick[seg == g] = np.argmin(cost[:, seg == g].sum(1))
            plan = {"S": np.zeros_like(Sa[a]), "d1": np.zeros_like(Sa[a])}
            for c in np.unique(pick):
                ca, cap, cm = cands[c]
                plan["S"][:, pick == c] = cm * Sa[ca][:, pick == c]
                plan["d1"][:, pick == c] = Da[cap][:, pick == c]
            out[f"scalar by {name}"] = plan
    return out


# ---- adapters -------------------------------------------------------------------------------------
class Adapter(nn.Module):
    """Per series and origin: level a and log-multiplier b for S, level a_p for the projection."""

    def __init__(self, nf, mu, sd, hidden):
        super().__init__()
        self.register_buffer("mu", torch.tensor(mu))
        self.register_buffer("sd", torch.tensor(sd))
        init = torch.tensor([float(np.log(CR / (1 - CR))), 0.0, 0.0])
        if nf == 0:
            # no features: one global triple, trained through the simulation
            self.const = nn.Parameter(init)
            return
        self.net = nn.Sequential(nn.Linear(nf, hidden), nn.Tanh(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.net[2].weight)
        with torch.no_grad():
            self.net[2].bias.copy_(init)

    def raw(self, x):
        if hasattr(self, "const"):
            return self.const.expand(*x.shape[:-1], 3)
        return self.net((x - self.mu) / self.sd)

    def forward(self, x, G, levels):
        o = self.raw(x)
        return torch.exp(o[..., 1]) * interp(G[..., 1, :], torch.sigmoid(o[..., 0]), levels), interp(G[..., 0, :], torch.sigmoid(o[..., 2]), levels)


class Direct(nn.Module):
    """End-to-end policy without the forecast quantile functions: S and d1 are the local scale times
    exp of two network outputs. The last input column is the log scale and is not standardised."""

    def __init__(self, nf, mu, sd, hidden):
        super().__init__()
        self.register_buffer("mu", torch.tensor(mu))
        self.register_buffer("sd", torch.tensor(sd))
        self.net = nn.Sequential(nn.Linear(nf, hidden), nn.Tanh(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.net[2].weight)
        with torch.no_grad():
            self.net[2].bias.copy_(torch.tensor([float(np.log(1.5)), 0.0]))

    def forward(self, x, G, levels):
        o = self.net((x[..., :-1] - self.mu) / self.sd)
        return torch.exp(x[..., -1] + o[..., 0]), torch.exp(x[..., -1] + o[..., 1])


def sim_loss(model, X, G, levels, split, labels):
    es = np.array(EP[split])
    tens = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    B = [tens(STATES[:, es, i].T) for i in range(M - 1)]
    p1 = tens(STATES[:, es, M - 1].T)
    D = tens(labels[:, es[:, None] + np.arange(1, 9)].transpose(1, 0, 2))

    def at(k):
        j = torch.tensor(es + k - T_MIN, device=dev)
        return model(X[j], G[j], levels)

    return episode_play(at, B, p1, lambda k: D[..., k]).sum(0).mean()


def pinball_loss(model, X, G, levels, split, labels, tau=None, tau_p=0.5):
    tau = CR if tau is None else tau
    j = np.unique([e + k - T_MIN for e in EP[split] for k in range(7)])
    S, d1 = model(X[j], G[j], levels)
    t = ORIGINS[j]
    D2 = torch.tensor(labels[:, t + 2].T, dtype=torch.float32, device=dev)
    D1 = torch.tensor(labels[:, t + 1].T, dtype=torch.float32, device=dev)
    pin = lambda y, q, tau: torch.maximum(tau * (y - q), (tau - 1) * (y - q)).sum()
    return (pin(D2, S, tau) + pin(D1, d1, tau_p)) / D2.sum()


def train_adapter(base, objective, labels, seed, drop=(), tau=None, tau_p=0.5, direct=False):
    torch.manual_seed(seed)
    keep = [i for i in range(FEATS[base].shape[-1]) if not any(i in FEATURE_GROUPS[g] for g in drop)]
    F = FEATS[base][..., keep]
    tr = np.unique([e + k - T_MIN for e in EP["train"] for k in range(7)])
    flat = F[tr].reshape(len(tr) * N, F.shape[-1])
    mu, sd = flat.mean(0), flat.std(0) + 1e-6
    if direct:
        F = np.concatenate([F, LOG_SCALE[..., None]], -1)
    X = torch.tensor(F, device=dev)
    G = torch.tensor(BASES[base]["q"], device=dev)
    levels = torch.tensor(BASES[base]["levels"], device=dev)
    model = (Direct if direct else Adapter)(len(keep), mu, sd, args.hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = sim_loss if objective == "decision" else lambda *a: pinball_loss(*a, tau=tau, tau_p=tau_p)
    best, state = np.inf, None
    for epoch in range(args.epochs):
        opt.zero_grad()
        loss_fn(model, X, G, levels, "train", labels).backward()
        opt.step()
        if epoch % 10 == 9:
            with torch.no_grad():
                v = float(loss_fn(model, X, G, levels, "val", labels))
            if v < best:
                best, state = v, {k: p.clone() for k, p in model.state_dict().items()}
    model.load_state_dict(state)
    INFO["params"] = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        S, d1 = model(X, G, levels)
    return {"S": S.cpu().numpy(), "d1": d1.cpu().numpy()}


INFO = {}


# ---- experiment -----------------------------------------------------------------------------------
start = time.time()
test_j = np.unique([e + k - T_MIN for e in EP["test"] for k in range(7)])
print(f"\nforecast accuracy of D_t+2 on test origins (truth): WAPE of the median, scaled pinball at {CR:.3f}")
for name, b in BASES.items():
    y = TRUTH[:, ORIGINS[test_j] + 2].T
    med, qc = q_np(b["q"][test_j, :, 1], 0.5, b["levels"]), q_np(b["q"][test_j, :, 1], CR, b["levels"])
    pin = np.maximum(CR * (y - qc), (CR - 1) * (y - qc)).sum() / y.sum()
    print(f"  {name:20s} WAPE {np.abs(y - med).sum() / y.sum():.3f}  bias {(med - y).sum() / y.sum():+.3f}  pinball {pin:.4f}")

FEATS = {b: features(b) for b in BASES}
print(f"features {time.time() - start:.0f}s", flush=True)
plans, multi = {}, {}
hist = float(w["hist_cost"][:, np.array(EP["test"])[:, None] + np.arange(2, 9)].sum()) if WASTE == 0.5 else float("nan")
print(f"world {CACHE.name}: M={M}, WASTE={WASTE}, critical ratio {CR:.3f}", flush=True)
for base in BASES:
    plans[f"{base} zero-shot (a={CR:.3f}, ap=0.5)"] = scalar_plan(base, CR, 0.5)
    for tag, plan in tune_scalar(base, LABELS[args.labels], with_segments=base == args.label_ablation).items():
        plans[f"{base} [{args.labels}] {tag}"] = plan
    print(f"scalars {base}: {time.time() - start:.0f}s", flush=True)


def add_adapter(name, base, objective, labels, **kw):
    t0 = time.time()
    runs = [train_adapter(base, objective, LABELS[labels], s, **kw) for s in range(args.seeds)]
    multi[name], plans[name] = runs, runs[0]
    print(f"{name}: {INFO['params']} parameters, {(time.time() - t0) / args.seeds:.0f}s per seed, {time.time() - start:.0f}s", flush=True)


main = args.label_ablation
for base in BASES:
    if not (args.feature_sets and base == main):
        add_adapter(f"{base} adapter[{args.labels}]", base, "decision", args.labels)
selected = ()
if args.feature_sets:
    # candidate feature sets for the main adapter; the one with the lowest validation cost is kept
    val_cost = {}
    for spec in args.feature_sets.split(";"):
        drop = () if spec == "none" else tuple(spec.split(","))
        name = f"{main} adapter[{args.labels}]" + (f" without {'+'.join(drop)}" if drop else "")
        add_adapter(name, main, "decision", args.labels, drop=drop)
        val_cost[drop] = (np.mean([series_cost(p, "val", LABELS[args.labels]).sum() for p in multi[name]]), name)
    selected, (v, picked) = min(val_cost.items(), key=lambda kv: kv[1][0])
    tag = "+".join(selected) if selected else "none"
    print("validation cost by feature set:", {("+".join(k) or "none"): round(float(c), 1) for k, (c, _) in val_cost.items()}, flush=True)
    sel_name = f"{main} adapter[{args.labels}] val-selected (dropped: {tag})"
    multi[sel_name], plans[sel_name] = multi[picked], plans[picked]
if args.fixed_drop:
    selected = tuple(args.fixed_drop.split(","))
    for base in BASES:
        add_adapter(f"{base} adapter[{args.labels}] lean (dropped: {'+'.join(selected)})", base, "decision", args.labels, drop=selected)
if args.ensemble and args.fixed_drop:
    avg = lambda ps: {k: np.mean([p[k] for p in ps], 0) for k in ps[0]}
    for base in BASES:
        full = multi[f"{base} adapter[{args.labels}]"]
        lean = multi[f"{base} adapter[{args.labels}] lean (dropped: {'+'.join(selected)})"]
        name = f"{base} ensemble[{args.labels}] full+lean per seed"
        multi[name] = [avg([f, l]) for f, l in zip(full, lean)]
        plans[name] = multi[name][0]
        plans[f"{base} ensemble[{args.labels}] full+lean all seeds"] = avg(full + lean)
        plans[f"{base} ensemble[{args.labels}] full seeds"] = avg(full)
        plans[f"{base} ensemble[{args.labels}] lean seeds"] = avg(lean)
if args.constant:
    add_adapter(f"{main} constant[{args.labels}]", main, "decision", args.labels, drop=tuple(FEATURE_GROUPS))
for spec in [s for s in args.direct_drops.split(";") if s]:
    drop = () if spec == "none" else tuple(spec.split(","))
    add_adapter(f"{main} direct[{args.labels}] (dropped: {'+'.join(drop) or 'none'})", main, "decision", args.labels,
                drop=drop, direct=True)
add_adapter(f"{main} adapter-pinball[{args.labels}]", main, "pinball", args.labels)
if args.fair_pinball:
    # predict-then-optimise with tuned calibration: pinball adapters over (tau, tau_p), each followed by
    # a global multiplier on S; the triple with the lowest train+val decision cost is kept
    best = None
    for tau in [CR, 0.8, 0.9, 0.95]:
        for tau_p in [0.5, 0.9]:
            runs = [train_adapter(main, "pinball", LABELS[args.labels], s, tau=tau, tau_p=tau_p) for s in range(args.seeds)]
            for m in [0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0]:
                scaled = [{"S": m * p["S"], "d1": p["d1"]} for p in runs]
                cost = total(scaled[0], LABELS[args.labels])
                if best is None or cost < best[0]:
                    best = (cost, f"tau={tau:.2f}, tau_p={tau_p:.1f}, m={m:.2f}", scaled)
    name = f"{main} adapter-pinball+tuned[{args.labels}] ({best[1]})"
    multi[name], plans[name] = best[2], best[2][0]
    print(f"{name}: {time.time() - start:.0f}s", flush=True)
for group in [g for g in args.ablate.split(",") if g]:
    add_adapter(f"{main} adapter[{args.labels}] without {group}", main, "decision", args.labels, drop=(group,))
for lab in [] if args.no_label_ablation else args.label_set.split(","):
    if lab != args.labels:
        for tag, plan in tune_scalar(main, LABELS[lab]).items():
            plans[f"{main} [{lab}] {tag}"] = plan
        add_adapter(f"{main} adapter[{lab}]" + (f" without {'+'.join(selected)}" if selected else ""), main, "decision", lab, drop=selected)

# ---- report ---------------------------------------------------------------------------------------
rows = {}
for name, plan in plans.items():
    runs = multi.get(name, [plan])
    tests = [series_cost(p, "test") for p in runs]
    rows[name] = {"test": float(np.mean([t.sum() for t in tests])), "test_sd": float(np.std([t.sum() for t in tests])),
                  "_series": np.mean(tests, 0)}
refs = {"scalar": next(n for n in rows if n.startswith(f"{main} [{args.labels}] scalar ("))}
for key, prefix in [("segments", f"{main} [{args.labels}] scalar by volume"), ("pinball+tuned", f"{main} adapter-pinball+tuned")]:
    found = [n for n in rows if n.startswith(prefix)]
    if found:
        refs[key] = found[0]
boot = np.random.default_rng(0).integers(0, N, size=(2000, N))
for r in rows.values():
    for key, ref in refs.items():
        a, b = rows[ref]["_series"], r["_series"]
        rel = (a[boot].sum(1) - b[boot].sum(1)) / a[boot].sum(1)
        r[f"vs {key}"] = [float((a.sum() - b.sum()) / a.sum()), float(np.quantile(rel, 0.025)), float(np.quantile(rel, 0.975))]
print(f"\nhistorical policy test cost {hist:.0f}; references: {refs}")
print(f"{'method':66s} {'test':>16s}   " + " | ".join(f"vs {k} (95% CI)" for k in refs))
fmt = lambda v: f"{100 * v[0]:+6.2f} [{100 * v[1]:+.2f},{100 * v[2]:+.2f}]"
for name, r in rows.items():
    sd = f"+-{r['test_sd']:.0f}" if r["test_sd"] else ""
    print(f"{name:66s} {r['test']:9.0f}{sd:>7s}   " + " | ".join(fmt(r[f"vs {k}"]) for k in refs))
json.dump({"references": refs, "historical": hist, "rows": {k: {kk: vv for kk, vv in v.items() if kk != "_series"} for k, v in rows.items()}},
          open(args.out, "w"), indent=1)
np.savez_compressed(args.out.replace(".json", "_series.npz"), names=np.array(list(rows)), test=np.stack([r["_series"] for r in rows.values()]))
