"""VN2: several frozen forecasters as bases, two ordering policies, scalar tuning versus
decision-focused adapters, and a mixture adapter that combines a foundation model with the
classical seasonal moving average.

Policies, for the order decided with sales up to column t (arrives at the start of week t+3):
  ip    order up to a level S of the lead-time demand D_{t+1}+D_{t+2}+D_{t+3}, net of the inventory
        position (end inventory + both orders in transit)
  proj  project the stock at the start of week t+3 with lost sales,
        P = max(0, max(0, E + T1 - d1) + T2 - d2), where d1, d2 are forecast quantiles of
        D_{t+1}, D_{t+2} at level a_p; order up to a level S of D_{t+3}, net of P
Bases: cache/<model>_<variant>.npz (per-step quantiles, shape (origins, series, horizon, levels))
plus bench_gamma, the VN2 benchmark mean with a gamma distribution whose CV is the series' own.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import gamma
from torch import nn

from vn2_common import CACHE, CRITICAL, HOLD, SCORED, SHORT, benchmark_forecast, episode_state, episodes, load, masked, play_week

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", type=int, default=5)
parser.add_argument("--epochs", type=int, default=600)
parser.add_argument("--hidden", type=int, default=32)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--bases", default="all")
parser.add_argument("--mix", default="", help="comma-separated foundation bases to mix with bench_gamma")
parser.add_argument("--segments", action="store_true", help="tune (a, a_p) per demand segment instead of training adapters")
parser.add_argument("--out", default="results_vn2.json")
parser.add_argument("--ensemble-drop", default="", help="feature columns left out of the lean adapters that are averaged "
                    "with the full adapters (input ensemble)")
parser.add_argument("--drop-features", default="", help="comma-separated feature columns left out of the adapters "
                    "(6,7 are the stockout features: share of stocked-out weeks in the last 13, current week stocked out)")
args = parser.parse_args()
torch.set_num_threads(16)

d = load()
Y, F = d["Y"], d["F"]
N = len(Y)
EP = episodes()
TUNE = ["train", "val"]
T_MIN, T_MAX = 60, 161
ORIGINS = np.arange(T_MIN, T_MAX + 1)
STATES = {e: episode_state(d, e) for split in EP.values() for e in split}
BENCH = np.stack([benchmark_forecast(d, t) for t in ORIGINS])

ROLL3 = np.zeros_like(Y)
ROLL3[:, 2:] = Y[:, 2:] + Y[:, 1:-1] + Y[:, :-2]
CAP3 = np.stack([1.5 * ROLL3[:, : t + 1].max(1) + 3 for t in ORIGINS])
CAP1 = np.stack([1.5 * Y[:, : t + 1].max(1) + 2 for t in ORIGINS])
OBSERVED = np.stack([F[:, : t + 1].sum(1) for t in ORIGINS])


def load_bases():
    bases = {}
    for path in sorted(CACHE.glob("*.npz")):
        name = path.stem
        if name.endswith("agg3"):
            continue
        z = np.load(path)
        o = z["origins"]
        assert o[0] <= T_MIN and o[-1] >= T_MAX, name
        q = z["q"][T_MIN - o[0] : T_MAX - o[0] + 1, :, :3].astype(np.float32)
        if name.endswith("mask"):
            raw = np.load(path.with_name(name.replace("mask", "raw") + ".npz"))["q"][T_MIN - o[0] : T_MAX - o[0] + 1, :, :3]
            q = np.where((OBSERVED >= 13)[:, :, None, None], q, raw)
        bases[name] = {"levels": z["levels"].astype(np.float32), "steps": q}
    levels = np.array([0.01, 0.05] + [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.95, 0.99], np.float32)
    S = np.stack([masked(Y, F, t)[:, -52:] for t in ORIGINS])
    cv = np.clip(np.nan_to_num(np.nanstd(S, -1) / np.nanmean(S, -1), nan=1.0, posinf=1.0), 0.2, 4.0)
    mu = BENCH[:, :, :3]
    shape = 1 / cv[..., None, None] ** 2
    steps = gamma.ppf(levels, a=shape, scale=np.maximum(mu, 1e-6)[..., None] / shape)
    bases["bench_gamma"] = {"levels": levels, "steps": np.where(mu[..., None] > 0, steps, 0.0).astype(np.float32)}
    for b in bases.values():
        b["steps"] = np.maximum(np.minimum(np.sort(b["steps"], -1), CAP1[:, :, None, None]), 0)
        b["lt"] = np.minimum(b["steps"].sum(2), CAP3[..., None])
    return bases


BASES = load_bases()
if args.bases != "all":
    BASES = {k: v for k, v in BASES.items() if k in args.bases.split(",") or k == "bench_gamma"}
print("bases:", {k: v["levels"][[0, -1]].tolist() for k, v in BASES.items()})


def interp(G, u, levels):
    """Quantile function G (..., levels) at level u (...), linear between levels, clamped to the grid."""
    lev = torch.as_tensor(levels)
    u = u.expand(G.shape[:-1]).clamp(float(lev[0]), float(lev[-1])).contiguous()
    hi = torch.searchsorted(lev, u).clamp(1, len(lev) - 1)
    lo = hi - 1
    w = (u - lev[lo]) / (lev[hi] - lev[lo])
    return G.gather(-1, lo.unsqueeze(-1)).squeeze(-1) * (1 - w) + G.gather(-1, hi.unsqueeze(-1)).squeeze(-1) * w


def q_np(G, u, levels):
    G = torch.as_tensor(G)
    return interp(G, torch.full(G.shape[:-1], float(u)), levels).numpy()


def features(base):
    G, lev = BASES[base]["lt"], BASES[base]["levels"]
    rows = []
    for j, t in enumerate(ORIGINS):
        S, R = masked(Y, F, t), Y[:, : t + 1]
        m52 = np.nan_to_num(np.nanmean(S[:, -52:], 1))
        scale = np.where(np.isnan(np.nanmean(S[:, -13:], 1)), m52, np.nanmean(S[:, -13:], 1))
        m4 = np.where(np.isnan(np.nanmean(S[:, -4:], 1)), scale, np.nanmean(S[:, -4:], 1))
        denom = 3 * scale + 0.5
        bench3 = BENCH[j, :, :3].sum(1)
        qs = [np.log1p(q_np(G[j], u, lev) / denom) for u in [0.1, 0.3, 0.5, 0.7, CRITICAL, 0.9, 0.95]]
        rows.append(np.column_stack([
            np.log1p(bench3 / denom), np.log((bench3 + 0.1) / (3 * scale + 0.1)),
            np.log1p(scale), np.log1p(m4 / (scale + 0.1)),
            (R[:, -13:] == 0).mean(1), (R[:, -52:] == 0).mean(1),
            (~F[:, t - 12 : t + 1]).mean(1), (~F[:, t]).astype(float),
            np.nan_to_num(np.nanstd(S[:, -26:], 1) / (np.nanmean(S[:, -26:], 1) + 0.1)),
            np.log1p(t - np.argmax(R > 0, axis=1)), *qs,
        ]))
    return np.stack(rows).astype(np.float32)


# ---- simulation with plans: arrays over (origin index, series) ------------------------------------
def run(plan, e):
    state, costs = STATES[e], []
    for k in range(1, 9):
        if k <= 6:
            j = e + k - 1 - T_MIN
            E, T1, T2 = state
            if "d1" in plan:
                held = np.maximum(np.maximum(E + T1 - plan["d1"][j], 0) + T2 - plan["d2"][j], 0)
            else:
                held = E + T1 + T2
            order = np.maximum(np.round(plan["S"][j] - held), 0)
        else:
            order = np.zeros(N)
        state, c = play_week(state, Y[:, e + k], order)
        costs.append(c)
    return np.stack(costs, 1)[:, SCORED].sum(1)


def series_cost(plan, split):
    return np.sum([run(plan, e) for e in EP[split]], axis=0)


def total(plan, splits=TUNE):
    return float(sum(series_cost(plan, s).sum() for s in splits))


LEAD = np.stack([Y[:, t + 1 : t + 4].sum(1) if t + 3 < Y.shape[1] else np.full(N, np.nan) for t in ORIGINS])


def pinball(S_lt, split):
    idx = np.unique([e + k - 1 - T_MIN for e in EP[split] for k in range(1, 7)])
    r = LEAD[idx] - S_lt[idx]
    return float(np.maximum(CRITICAL * r, (CRITICAL - 1) * r).sum() / LEAD[idx].sum())


def scalar_plan(base, policy, a, ap=None):
    b = BASES[base]
    if policy == "ip":
        return {"S": q_np(b["lt"], a, b["levels"])}
    st = b["steps"]
    return {"S": q_np(st[:, :, 2], a, b["levels"]), "d1": q_np(st[:, :, 0], ap, b["levels"]), "d2": q_np(st[:, :, 1], ap, b["levels"])}


def tune_scalar(base, policy):
    grid = np.round(np.arange(0.30, 0.991, 0.02 if policy == "ip" else 0.03), 2)
    if policy == "ip":
        a = min(grid, key=lambda a: total(scalar_plan(base, "ip", a)))
        return scalar_plan(base, "ip", a), f"a={a:.2f}"
    cands = [(a, ap) for a in grid for ap in [0.3, 0.4, 0.5, 0.6, 0.7]]
    a, ap = min(cands, key=lambda c: total(scalar_plan(base, "proj", *c)))
    return scalar_plan(base, "proj", a, ap), f"a={a:.2f},ap={ap:.1f}"


# ---- adapters -------------------------------------------------------------------------------------
class Adapter(nn.Module):
    """Per series and origin: a quantile level a for the order-up-to level, a log-multiplier b, a
    level a_p for the projection (proj policy) and mixture weights over the bases (mixtures)."""

    def __init__(self, nf, mu, sd, n_bases, policy, hidden):
        super().__init__()
        self.mu, self.sd, self.policy, self.n_bases = torch.tensor(mu), torch.tensor(sd), policy, n_bases
        n_out = 2 + (policy == "proj") + (n_bases if n_bases > 1 else 0)
        self.net = nn.Sequential(nn.Linear(nf, hidden), nn.Tanh(), nn.Linear(hidden, n_out))
        nn.init.zeros_(self.net[2].weight)
        with torch.no_grad():
            bias = torch.zeros(n_out)
            bias[0] = float(np.log(0.65 / 0.35)) if policy == "ip" else float(np.log(CRITICAL / (1 - CRITICAL)))
            self.net[2].bias.copy_(bias)

    def forward(self, x, Gs, levels):
        """Gs: per base, (..., levels) lead-time quantiles (ip) or (..., 3, levels) step quantiles (proj)."""
        o = self.net((x - self.mu) / self.sd)
        a = torch.sigmoid(o[..., 0])
        w = torch.softmax(o[..., -self.n_bases :], -1) if self.n_bases > 1 else torch.ones(*o.shape[:-1], 1)
        mix = lambda step, u: sum(w[..., i] * interp(G if step is None else G[..., step, :], u, lev) for i, (G, lev) in enumerate(zip(Gs, levels)))
        if self.policy == "ip":
            return torch.exp(o[..., 1]) * mix(None, a), None, None
        ap = torch.sigmoid(o[..., 2])
        return torch.exp(o[..., 1]) * mix(2, a), mix(0, ap), mix(1, ap)


def sim_loss(model, X, Gs, levels, split):
    es = EP[split]
    idx = torch.tensor([[e + k - 1 - T_MIN for k in range(1, 7)] for e in es])
    D = torch.tensor(np.stack([Y[:, e + 1 : e + 9] for e in es]), dtype=torch.float32)
    S0 = torch.tensor(np.stack([np.stack(STATES[e]) for e in es]), dtype=torch.float32)
    E, T1, T2 = S0[:, 0], S0[:, 1], S0[:, 2]
    cost = 0.0
    for k in range(8):
        if k < 6:
            S, d1, d2 = model(X[idx[:, k]], [G[idx[:, k]] for G in Gs], levels)
            held = E + T1 + T2 if d1 is None else torch.relu(torch.relu(E + T1 - d1) + T2 - d2)
            order = torch.relu(S - held)
        else:
            order = torch.zeros_like(E)
        start = E + T1
        sales = torch.minimum(start, D[..., k])
        lost = D[..., k] - sales
        E, T1, T2 = start - sales, T2, order
        if k >= 2:
            cost = cost + HOLD * E + SHORT * lost
    return cost.sum(-1).mean()


def pinball_loss(model, X, Gs, levels, split):
    idx = torch.tensor(np.unique([e + k - 1 - T_MIN for e in EP[split] for k in range(1, 7)]))
    S, _, _ = model(X[idx], [G[idx] for G in Gs], levels)
    D = torch.tensor(LEAD[idx.numpy()], dtype=torch.float32)
    r = D - S
    return torch.maximum(CRITICAL * r, (CRITICAL - 1) * r).sum() / D.sum()


def train_adapter(bases, policy, objective, seed, feats=None):
    torch.manual_seed(seed)
    F = (feats or FEATS)[bases[0]]
    X = torch.tensor(F)
    key = "lt" if policy == "ip" else "steps"
    Gs = [torch.tensor(BASES[b][key]) for b in bases]
    levels = [torch.tensor(BASES[b]["levels"]) for b in bases]
    tr = np.unique([e + k - 1 - T_MIN for e in EP["train"] for k in range(1, 7)])
    flat = F[tr].reshape(-1, X.shape[-1])
    model = Adapter(X.shape[-1], flat.mean(0), flat.std(0) + 1e-6, len(bases), policy, args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = sim_loss if objective == "decision" else pinball_loss
    best, state = np.inf, None
    for epoch in range(args.epochs):
        opt.zero_grad()
        loss_fn(model, X, Gs, levels, "train").backward()
        opt.step()
        if epoch % 10 == 9:
            with torch.no_grad():
                v = float(loss_fn(model, X, Gs, levels, "val"))
            if v < best:
                best, state = v, {k: p.clone() for k, p in model.state_dict().items()}
    model.load_state_dict(state)
    with torch.no_grad():
        S, d1, d2 = model(X, Gs, levels)
        plan = {"S": S.numpy()} if d1 is None else {"S": S.numpy(), "d1": d1.numpy(), "d2": d2.numpy()}
    return plan, sum(p.numel() for p in model.parameters())


# ---- experiment -----------------------------------------------------------------------------------
start = time.time()
FEATS = {b: features(b) for b in BASES}
FEATS_LEAN = ({b: np.delete(f, [int(i) for i in args.ensemble_drop.split(",")], axis=-1) for b, f in FEATS.items()}
              if args.ensemble_drop else None)
if args.drop_features:
    FEATS = {b: np.delete(f, [int(i) for i in args.drop_features.split(",")], axis=-1) for b, f in FEATS.items()}
print(f"features {time.time() - start:.0f}s, {next(iter(FEATS.values())).shape[-1]} per series and origin")
plans, multi = {}, {}
bench_cov = lambda c: {"S": BENCH[:, :, : int(c)].sum(-1) + (c - int(c)) * BENCH[:, :, int(c)]}
plans["bench official (4 wk)"] = bench_cov(4.0)
grid = np.arange(2.0, 5.01, 0.25)
c = min(grid, key=lambda c: total(bench_cov(c)))
plans[f"bench tuned ({c:.2f} wk)"] = bench_cov(c)
for base in BASES:
    for policy in ["ip", "proj"]:
        plan, tag = tune_scalar(base, policy)
        plans[f"{base} {policy} scalar ({tag})"] = plan
    print(f"scalars {base}: {time.time() - start:.0f}s")


def demand_segments(t_end=126):
    """Syntetos-Boylan classes (ADI 1.32, CV^2 0.49) from the in-stock weeks of the two years before
    t_end (the last week seen by the training episodes), crossed with volume above/below the median."""
    H = masked(Y, F, t_end)[:, -104:]
    observed, positive = (~np.isnan(H)).sum(1), (H > 0).sum(1)
    adi = observed / np.maximum(positive, 1)
    sizes = np.where(H > 0, H, np.nan)
    cv2 = np.nan_to_num((np.nanstd(sizes, 1) / np.nanmean(sizes, 1)) ** 2)
    sbc = (adi >= 1.32) * 2 + (cv2 >= 0.49)
    volume = np.nan_to_num(np.nanmean(H, 1))
    return {"sbc4": sbc, "sbc4 x volume": sbc * 2 + (volume > np.median(volume)), "per series": np.arange(N)}


def segment_plans(base):
    """Grid of (a, a_p) for the proj policy; each segment takes the cell with the lowest train+val cost."""
    grid = [(a, ap) for a in np.round(np.arange(0.30, 0.991, 0.03), 2) for ap in [0.3, 0.4, 0.5, 0.6, 0.7]]
    cands = [scalar_plan(base, "proj", a, ap) for a, ap in grid]
    cost = np.stack([sum(series_cost(p, s) for s in TUNE) for p in cands])
    out = {}
    for name, seg in demand_segments().items():
        pick = np.zeros(N, int)
        for g in np.unique(seg):
            pick[seg == g] = np.argmin(cost[:, seg == g].sum(1))
        out[f"{base} proj tuned by {name} ({len(np.unique(seg))} groups)"] = {
            k: np.take_along_axis(np.stack([c[k] for c in cands], -1), pick[None, :, None], -1)[..., 0] for k in ["S", "d1", "d2"]}
    return out


if args.segments:
    print("segments:", {k: np.bincount(v).tolist() for k, v in demand_segments().items() if k != "per series"})
    for base in BASES:
        plans.update(segment_plans(base))
        print(f"segments {base}: {time.time() - start:.0f}s")


def add_adapter(name, bases, policy, objective, feats=None):
    runs = []
    for seed in range(args.seeds):
        plan, n_params = train_adapter(bases, policy, objective, seed, feats)
        runs.append(plan)
    multi[name] = runs
    plans[name] = runs[0]
    print(f"{name}: {n_params} parameters, {time.time() - start:.0f}s")


avg = lambda ps: {k: np.mean([p[k] for p in ps], 0) for k in ps[0]}
for base in BASES if not args.segments else []:
    for policy in ["ip", "proj"]:
        add_adapter(f"{base} {policy} adapter", [base], policy, "decision")
        if FEATS_LEAN is not None:
            add_adapter(f"{base} {policy} adapter lean", [base], policy, "decision", FEATS_LEAN)
            full, lean = multi[f"{base} {policy} adapter"], multi[f"{base} {policy} adapter lean"]
            multi[f"{base} {policy} ensemble full+lean per seed"] = [avg([f, l]) for f, l in zip(full, lean)]
            plans[f"{base} {policy} ensemble full+lean per seed"] = multi[f"{base} {policy} ensemble full+lean per seed"][0]
            plans[f"{base} {policy} ensemble full+lean all seeds"] = avg(full + lean)
if not args.segments:
    first_fm = next(b for b in BASES if b != "bench_gamma")
    add_adapter(f"{first_fm} ip adapter-pinball", [first_fm], "ip", "pinball")
for fm in [m for m in args.mix.split(",") if m in BASES and not args.segments]:
    for policy in ["ip", "proj"]:
        add_adapter(f"mix {fm}+bench_gamma {policy} adapter", [fm, "bench_gamma"], policy, "decision")

# ---- report ---------------------------------------------------------------------------------------
rows = {}
for name, plan in plans.items():
    runs = multi.get(name, [plan])
    tests = [series_cost(p, "test") for p in runs]
    offs = [series_cost(p, "official").sum() for p in runs]
    rows[name] = {"tune": total(plan), "test": float(np.mean([t.sum() for t in tests])), "test_sd": float(np.std([t.sum() for t in tests])),
                  "official": float(np.mean(offs)), "official_sd": float(np.std(offs)), "_series": np.mean(tests, 0)}
fm_scalars = [n for n in rows if "scalar" in n and not n.startswith("bench_gamma")]
refs = {"best FM scalar": min(fm_scalars, key=lambda n: rows[n]["tune"]),
        "bench tuned": next(n for n in rows if n.startswith("bench tuned"))}
boot = np.random.default_rng(0).integers(0, N, size=(2000, N))
for name, r in rows.items():
    for key, ref in refs.items():
        a, b = rows[ref]["_series"], r["_series"]
        rel = (a[boot].sum(1) - b[boot].sum(1)) / a[boot].sum(1)
        r[f"vs {key}"] = [float((a.sum() - b.sum()) / a.sum()), float(np.quantile(rel, 0.025)), float(np.quantile(rel, 0.975))]

print(f"\nreferences: {refs}")
print(f"{'method':52s} {'tune':>9s} {'test':>16s} {'official':>14s}   saving vs best FM scalar | vs bench tuned (95% CI)")
for name, r in rows.items():
    sd = f"+-{r['test_sd']:.0f}" if r["test_sd"] else ""
    osd = f"+-{r['official_sd']:.0f}" if r["official_sd"] else ""
    v1, v2 = r["vs best FM scalar"], r["vs bench tuned"]
    print(f"{name:52s} {r['tune']:9.0f} {r['test']:9.0f}{sd:>7s} {r['official']:7.0f}{osd:>7s}   "
          f"{100 * v1[0]:+6.2f} [{100 * v1[1]:+.2f},{100 * v1[2]:+.2f}] | {100 * v2[0]:+6.2f} [{100 * v2[1]:+.2f},{100 * v2[2]:+.2f}]")
json.dump({"references": refs, "rows": {k: {kk: vv for kk, vv in v.items() if kk != "_series"} for k, v in rows.items()}},
          open(args.out, "w"), indent=1)
