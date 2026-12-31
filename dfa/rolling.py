"""Rolling evaluation with causal recovery and the ensemble controls.

Policy, simulation, features and training are those of frn_train. Differences:
  - contexts and features at origin t use demand recovered from days 0..t only (roll_forecast.py);
  - the labels of a window use demand recovered from days 0..e0, e0 being the first test origin;
  - test windows start at e0 (3 episodes, scored on e0+2..e0+10); validation episodes e0-10..e0-8 are scored up
    to day e0; training episodes max(14, e0-31)..e0-17 are scored up to day e0-9.
Test costs are scored on the truth. Per-series test costs of every method, seed and window go to <out>.npz,
the plans at validation and test origins to <out>_plans.npz.
"""
import argparse
import copy
import json
import time
import types

import numpy as np
import torch
from torch import nn

from frn_common import CACHE, HOLD, L, LOST, WASTE, M

parser = argparse.ArgumentParser()
parser.add_argument("--windows", default="39,48,57,66,75,84")
parser.add_argument("--forecast", default="chronos2_rec_cov_causal")
parser.add_argument("--causal", default="causal", help="file with the recovered demand of every origin")
parser.add_argument("--labels", choices=["rec", "truth", "obs"], default="rec", help="truth: reference with the true demand as labels; obs: recorded sales")
parser.add_argument("--seeds", type=int, default=3)
parser.add_argument("--epochs", type=int, default=400)
parser.add_argument("--hidden", type=int, default=32)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--extra", action="store_true", help="training variants and extra baselines instead of the ensemble controls")
parser.add_argument("--baselines", action="store_true", help="SPO+ and reinforcement-learning baselines of roll_baselines.py")
parser.add_argument("--study", action="store_true", help="feature groups, optimiser control, larger pools and weights from realised costs")
parser.add_argument("--bins", type=int, default=4, help="quantile groups of volume and of stockout share for the segment-wise scalar")
parser.add_argument("--eta", type=float, default=0.1, help="width eta of the softplus order in training, in units")
parser.add_argument("--out", default="rev/roll_main")
args = parser.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
T_FIRST = 14
GROUPS = {"forecast": range(0, 7), "history": range(7, 10), "stockout": range(10, 14),
          "calendar": range(14, 16), "covariates": range(16, 20)}
CONTEXT = ("stockout", "calendar", "covariates")
CR = LOST / (LOST + WASTE + HOLD)

w = np.load(CACHE / "world.npz", allow_pickle=True)
TRUTH, OBS, STATES = w["truth"], w["obs"], w["states"]
OOS = w["flags_h"][..., 6:22].mean(-1)
N = len(TRUTH)
PARTNER, RATE = (w["partner"], w["rate"]) if "partner" in w.files else (None, None)
c = np.load(CACHE / f"{args.causal}.npz")
z = np.load(CACHE / f"{args.forecast}.npz")
ORIGINS, LEV = z["origins"], z["levels"].astype(np.float32)
T0 = int(ORIGINS[0])
assert T0 >= c["origins"][0]
REC = c["rec"][T0 - int(c["origins"][0]) :][: len(ORIGINS)]        # REC[t - T0, :, s]: demand of day s as recovered at day t
assert len(ORIGINS) == len(REC) and (np.diff(ORIGINS) == 1).all()
T_FIRST = max(T_FIRST, T0)
past = lambda t, k: REC[t - T0, :, max(0, t - k + 1) : t + 1]
CAP = np.stack([1.5 * past(t, 28).max(1) + 1 for t in ORIGINS])
LOG_SCALE = np.stack([np.log(past(t, 28).mean(1) + 0.05) for t in ORIGINS]).astype(np.float32)
Q = np.maximum(np.minimum(np.sort(z["q"].astype(np.float32), -1), CAP[:, :, None, None]), 0).astype(np.float32)
tens = lambda a, dtype=torch.float32: torch.as_tensor(np.asarray(a), dtype=dtype, device=dev)


def interp(G, u, lev):
    u = u.expand(G.shape[:-1]).clamp(float(lev[0]), float(lev[-1])).contiguous()
    hi = torch.searchsorted(lev, u).clamp(1, len(lev) - 1)
    lo = hi - 1
    wt = (u - lev[lo]) / (lev[hi] - lev[lo])
    return G.gather(-1, lo.unsqueeze(-1)).squeeze(-1) * (1 - wt) + G.gather(-1, hi.unsqueeze(-1)).squeeze(-1) * wt


GQ, GLEV = tens(Q), tens(LEV)
level = lambda h, u: interp(GQ[:, :, h], torch.full(GQ.shape[:2], float(u), device=dev), GLEV)
ahead = lambda u: interp(GQ[:, :, : L - 1], torch.full((*GQ.shape[:2], L - 1), float(u), device=dev), GLEV)      # days before arrival


def features():
    qs = {u: level(L - 1, u).cpu().numpy() for u in [0.1, 0.3, 0.5, 0.7, CR, 0.9]}
    med1 = level(0, 0.5).cpu().numpy()
    disc, act, hol = (w[f"cov_{k}"] for k in ["discount", "activity_flag", "holiday_flag"])
    rows = []
    for j, t in enumerate(ORIGINS):
        R = past(t, 28)
        scale = R.mean(1) + 0.05
        rows.append(np.column_stack([
            *[np.log1p(q[j] / scale) for q in qs.values()], np.log1p(med1[j] / scale),
            np.log(scale), np.log1p(past(t, 7).mean(1) / scale), R.std(1) / scale,
            OOS[:, max(0, t - 6) : t + 1].mean(1), OOS[:, max(0, t - 27) : t + 1].mean(1), OOS[:, t],
            (OBS[:, max(0, t - 27) : t + 1] == 0).mean(1),
            np.full(N, np.sin(2 * np.pi * ((t + L) % 7) / 7)), np.full(N, np.cos(2 * np.pi * ((t + L) % 7) / 7)),
            disc[:, t + L], act[:, t + L], hol[:, t + L], disc[:, t + L] - disc[:, max(0, t - 6) : t + 1].mean(1)]))
    return np.stack(rows).astype(np.float32)


FEATS = features()


# ---- simulation ------------------------------------------------------------------------------------
def day(B, arr, D):
    left, r = [], D
    for s in [*B, arr]:
        sold = torch.minimum(s, r)
        r = r - sold
        left.append(s - sold)
    return left[1:], LOST * r + WASTE * left[0] + HOLD * sum(left[1:])


def substitution_day(es):
    """day() for the test simulation of a world with substitution: own demand is served first, then a share of the
    partner's unmet demand; what the partner product serves is not a lost sale."""
    partner = torch.as_tensor(PARTNER, device=dev)

    def step(B, arr, D, k):
        stock = sum(B) + arr
        own = torch.minimum(stock, D)
        want = (tens(RATE[:, es + k + 1].T, D.dtype) * (D - own))[:, partner]
        got = torch.minimum(stock - own, want)
        left, cst = day(B, arr, own + got)
        return left, cst + LOST * (D - own - got[:, partner])
    return step


def play(targets, B, pipe, demand, zero=None, eta=0.0, step=lambda B, arr, D, k: day(B, arr, D)):
    """Episodes from the end of day o. targets(k) lists (S, d1) of one or more members at origin o+k; the order is
    the mean of the members' orders. d1 holds the projected demands of the L-1 days before arrival, pipe the
    orders in transit. Cost of days o+L..o+L+6. zero collects the shares of zero orders; eta > 0
    replaces the positive part of the order by eta * softplus(. / eta)."""
    positive = (lambda x: eta * nn.functional.softplus(x / eta)) if eta else torch.relu
    def project(d1):
        P = B
        for h in range(L - 1):
            P = day(P, pipe[h], d1[..., h])[0]
        return sum(P)

    cost, pipe = 0.0, list(pipe)
    for k in range(6 + L):
        if k < 7:
            orders = [positive(S - project(d1)) for S, d1 in targets(k)]
            order = sum(orders) / len(orders)
            if zero is not None:
                zero.append(float((order <= 0).double().mean()))
        pipe.append(order if k < 7 else 0 * order)
        B, cst = step(B, pipe.pop(0), demand(k), k)
        if k >= L - 1:
            cost = cost + cst
    return cost


def start_state(es, dtype):
    return [[tens(STATES[:, es, i].T, dtype) for i in r] for r in (range(M - 1), range(M - 1, M + L - 2))]


def series_cost(plans, es, demand, zero=None):
    """Per-series cost over the episodes es. plans: one plan or a list of members whose orders are averaged."""
    es = np.asarray(es)
    if callable(plans):                           # a policy that acts on the inventory state
        return plans(es, demand, zero)
    plans = plans if isinstance(plans, list) else [plans]
    B, pipe = start_state(es, torch.float64)
    D = tens(demand[:, es[:, None] + np.arange(1, 7 + L)].transpose(1, 0, 2), torch.float64)
    assert torch.isfinite(D).all()
    at = lambda k: [(p["S"][es + k - T0].double(), p["d1"][es + k - T0].double()) for p in plans]
    if PARTNER is not None and demand is TRUTH and args.labels != "truth":
        return play(at, B, pipe, lambda k: D[..., k], zero, step=substitution_day(es)).sum(0)
    return play(at, B, pipe, lambda k: D[..., k], zero).sum(0)


# ---- policies --------------------------------------------------------------------------------------
class Adapter(nn.Module):
    def __init__(self, nf, mu, sd, hidden, group_of=None, random_init=False):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.group_of = group_of                  # group dropout: index of the droppable group of each input, or -1
        self.net = nn.Sequential(nn.Linear(nf, hidden), nn.Tanh(), nn.Linear(hidden, 3))
        if random_init:                           # PyTorch default instead of the zero-shot policy
            return
        nn.init.zeros_(self.net[2].weight)
        with torch.no_grad():
            self.net[2].bias.copy_(torch.tensor([float(np.log(CR / (1 - CR))), 0.0, 0.0]))

    def forward(self, x, G):
        x = (x - self.mu) / self.sd
        if self.training and self.group_of is not None:
            keep = torch.rand(*x.shape[:-1], int(self.group_of.max()) + 2, device=x.device) < 0.5
            keep[..., -1] = True                  # index -1: inputs that are never dropped
            x = x * keep[..., self.group_of]
        o = self.net(x)
        return (torch.exp(o[..., 1]) * interp(G[..., L - 1, :], torch.sigmoid(o[..., 0]), GLEV),
                interp(G[..., : L - 1, :], torch.sigmoid(o[..., 2:3]), GLEV))


class Direct(nn.Module):
    """End-to-end policy: S and d1 are the local scale (last input, in logs) times exp of the outputs."""

    def __init__(self, nf, mu, sd, hidden):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.net = nn.Sequential(nn.Linear(nf, hidden), nn.Tanh(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.net[2].weight)
        with torch.no_grad():
            self.net[2].bias.copy_(torch.tensor([float(np.log(1.5)), 0.0]))

    def forward(self, x, G):
        o = self.net((x[..., :-1] - self.mu) / self.sd)
        return torch.exp(x[..., -1] + o[..., 0]), torch.exp(x[..., -1:] + o[..., 1:2]).expand(*o.shape[:-1], L - 1)


def train(ep, labels, seed, drop=(), direct=False, pinball=False, group_dropout=False, random_init=False, eta=0.0,
          levels=(CR, 0.5), trace=None, constant=False):
    torch.manual_seed(seed)
    keep = [i for i in range(FEATS.shape[-1]) if not any(i in GROUPS[g] for g in drop)]
    F = FEATS[..., keep]
    if constant:                                  # one (a, b, a_p) for all series and days
        F, keep = np.zeros_like(F[..., :1]), [0]
    tr = np.unique([e + k - T0 for e in ep["train"] for k in range(7)])
    flat = F[tr].reshape(-1, len(keep))
    mu, sd = tens(flat.mean(0)), tens(flat.std(0) + 1e-6)
    X = tens(np.concatenate([F, LOG_SCALE[..., None]], -1) if direct else F)
    if direct:
        model = Direct(len(keep), mu, sd, args.hidden)
    else:
        group_of = None
        if group_dropout:
            group_of = torch.tensor([next((g for g, name in enumerate(CONTEXT) if i in GROUPS[name]), -1) for i in keep], device=dev)
        model = Adapter(len(keep), mu, sd, args.hidden, group_of, random_init)
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    data = {}
    for split in ["train", "val"]:
        es = np.array(ep[split])
        D = tens(labels[:, es[:, None] + np.arange(1, 7 + L)].transpose(1, 0, 2))
        assert torch.isfinite(D).all()
        j = np.unique([e + k - T0 for e in es for k in range(7)])
        data[split] = (es, *start_state(es, torch.float32), D, torch.tensor(j, device=dev),
                       tens(labels[:, ORIGINS[j] + L].T), tens(labels[:, ORIGINS[j] + 1].T))

    def loss(split, zero=None):
        es, B, pipe, D, j, D2, D1 = data[split]
        if pinball:
            S, d1 = model(X[j], GQ[j])
            pin = lambda y, q, tau: torch.maximum(tau * (y - q), (tau - 1) * (y - q)).sum()
            return (pin(D2, S, levels[0]) + (pin(D1, d1[..., 0], levels[1]) if L > 1 else 0)) / D2.sum()
        idx = [torch.tensor(es + k - T0, device=dev) for k in range(7)]
        return play(lambda k: [model(X[idx[k]], GQ[idx[k]])], B, pipe, lambda k: D[..., k], zero,
                    eta if split == "train" else 0.0).sum(0).mean()

    best, state = np.inf, None
    for epoch in range(args.epochs):
        if trace is not None and epoch % 25 == 0:
            zero = []
            with torch.no_grad():
                loss("train", zero)
            trace.append(float(np.mean(zero)))
        model.train()
        opt.zero_grad()
        loss("train").backward()
        opt.step()
        if epoch % 10 == 9:
            model.eval()
            with torch.no_grad():
                v = float(loss("val"))
            if v < best:
                best, state = v, {k: p.clone() for k, p in model.state_dict().items()}
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        S, d1 = model(X, GQ)
    return {"S": S, "d1": d1, "model": model, "X": X}


def weight_average(runs):
    """One network with the mean weights of several trained networks of the same shape."""
    model = copy.deepcopy(runs[0]["model"])
    states = [r["model"].state_dict() for r in runs]
    model.load_state_dict({k: sum(s[k] for s in states) / len(states) for k in states[0]})
    with torch.no_grad():
        S, d1 = model(runs[0]["X"], GQ)
    return {"S": S, "d1": d1}


def tuned_pinball(ep, labels, seeds):
    """Pinball adapters over (tau, tau_p) with a global multiplier; lowest label cost of the first seed."""
    best = None
    for levels in [(tau, tau_p) for tau in (CR, 0.8, 0.9, 0.95) for tau_p in (0.5, 0.9)]:
        runs = [train(ep, labels, s, pinball=True, levels=levels) for s in seeds]
        for m in [0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0]:
            scaled = [{"S": m * r["S"], "d1": r["d1"]} for r in runs]
            cost = float(series_cost(scaled[0], ep["train"] + ep["val"], labels).sum())
            if best is None or cost < best[0]:
                best = (cost, scaled)
    return best[1]


A_GRID = np.round(np.arange(0.30, 0.991, 0.03), 2)
AP_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
M_GRID = [1.0, 1.15, 1.3, 1.5, 1.75, 2.0]


def tune_scalars(ep, labels, e0):
    """Global and segment-wise (a, a_p, m) with the lowest label cost over training and validation episodes."""
    es = np.array(ep["train"] + ep["val"])
    Sa, Da = {a: level(L - 1, a) for a in A_GRID}, {ap: ahead(ap) for ap in AP_GRID}
    cands = [(a, ap, m) for a in A_GRID for ap in AP_GRID for m in M_GRID]
    cost = torch.stack([series_cost({"S": m * Sa[a], "d1": Da[ap]}, es, labels) for a, ap, m in cands])
    a, ap, m = cands[int(cost.sum(1).argmin())]
    vol, oos = labels[:, : e0 + 1].mean(1), OOS[:, : e0 + 1].mean(1)
    cut = lambda v: np.searchsorted(np.quantile(v, np.arange(1, args.bins) / args.bins), v)
    seg = torch.tensor(cut(vol) * args.bins + cut(oos), device=dev)
    S, d1 = torch.zeros_like(Sa[a]), torch.zeros_like(Da[ap])
    for g in seg.unique():
        ca, cap, cm = cands[int(cost[:, seg == g].sum(1).argmin())]
        S[:, seg == g] = cm * Sa[ca][:, seg == g]
        d1[:, seg == g] = Da[cap][:, seg == g]
    if args.study:                                # the best cell of every series
        pick, PER["S"], PER["d1"] = cost.argmin(0), torch.zeros_like(S), torch.zeros_like(d1)
        for g in pick.unique():
            ca, cap, cm = cands[int(g)]
            PER["S"][:, pick == g] = cm * Sa[ca][:, pick == g]
            PER["d1"][:, pick == g] = Da[cap][:, pick == g]
    return {"S": m * Sa[a], "d1": Da[ap]}, {"S": S, "d1": d1}, (float(a), float(ap), float(m))


# ---- experiment ------------------------------------------------------------------------------------
mean = lambda *ps: {k: sum(p[k] for p in ps) / len(ps) for k in ("S", "d1")}
start = time.time()
windows = [int(e) for e in args.windows.split(",")]
series, zeros, info, saved, PAST, PER = {}, {}, {}, {}, [], {}


def record(e0, ep, methods, cell, v=None):
    info[e0] = {"scalar": cell, "weight_full": v, "train": [ep["train"][0], ep["train"][-1]], "scored": [e0 + L, e0 + L + 8]}
    for name, runs in methods.items():
        zero = []
        series.setdefault(name, []).append(np.stack([series_cost(p, ep["test"], TRUTH, zero).cpu().numpy() for p in runs]))
        zeros.setdefault(name, []).append(float(np.mean(zero)))
    j = np.arange(min(ep["val"]), max(ep["test"]) + 7) - T0
    for name in ["scalar", "segments", "full", "lean", "direct", "pinball", "group dropout", "pinball tuned", "full softplus", "full random init"]:
        if name in methods:
            saved[f"{e0}|{name}"] = np.stack([torch.cat([p["S"][j].unsqueeze(-1), p["d1"][j]], -1).cpu().numpy() for p in methods[name]]).astype(np.float32)
    print(f"window {e0} (scored {e0 + L}-{e0 + L + 8}): scalar {cell}, weight of full {v}, {time.time() - start:.0f}s", flush=True)


for e0 in windows:
    ep = {"train": list(range(max(T_FIRST, e0 - 29 - L), e0 - 14 - L)), "val": list(range(e0 - 8 - L, e0 - 5 - L)), "test": list(range(e0, e0 + 3))}
    assert max(ep["val"]) + L + 6 <= e0 and max(ep["train"]) + 6 < min(ep["val"])
    labels = TRUTH if args.labels == "truth" else np.where(np.arange(OBS.shape[1]) <= e0, OBS, np.nan) if args.labels == "obs" else REC[e0 - T0]                          # NaN after e0, so any look-ahead in training fails an assertion
    scalar, segment, cell = tune_scalars(ep, labels, e0)
    seeds = range(args.seeds)
    if args.baselines:
        import roll_baselines

        full = [train(ep, labels, s) for s in seeds]
        record(e0, ep, {"scalar": [scalar], "segments": [segment], "full": full, "full+segments": [mean(f, segment) for f in full],
                        **roll_baselines.build(types.SimpleNamespace(**globals()), ep, labels, seeds)}, cell)
        continue
    if args.study:
        full, lean = [train(ep, labels, s) for s in seeds], [train(ep, labels, s, drop=CONTEXT) for s in seeds]
        direct = [train(ep, labels, s, drop=("forecast",), direct=True) for s in seeds]
        dropout = [train(ep, labels, s, group_dropout=True) for s in seeds]
        blend = lambda f, v: {k: v * f[k] + (1 - v) * segment[k] for k in ("S", "d1")}
        # weight of the adapter with the lowest cost over the earlier test episodes that are complete at day e0,
        # measured on the demand recovered by then; 0.5 in the first window
        grid, v = [0.0, 0.25, 0.5, 0.75, 1.0], 0.5
        if PAST:
            cost = np.zeros(len(grid))
            for p0, runs, seg0 in PAST:
                es = [e for e in range(p0, p0 + 3) if e + L + 6 <= e0]
                cost += [sum(float(series_cost({k: g * f[k] + (1 - g) * seg0[k] for k in ("S", "d1")}, es, labels).sum()) for f in runs) for g in grid]
            v = grid[int(np.argmin(cost))]
        PAST.append((e0, full, segment))
        methods = {"scalar": [scalar], "segments": [segment], "per series": [dict(PER)],
                   "global triple": [train(ep, labels, s, constant=True) for s in seeds], "full": full, "lean": lean,
                   "direct": direct, "group dropout": dropout,
                   **{f"without {g}": [train(ep, labels, s, drop=(g,)) for s in seeds] for g in GROUPS},
                   "full+segments": [mean(f, segment) for f in full],
                   "pool of 3": [mean(f, segment, d) for f, d in zip(full, direct)],
                   "pool of 4": [mean(f, segment, d, l) for f, d, l in zip(full, direct, lean)],
                   "pool of 5": [mean(f, segment, d, l, g) for f, d, l, g in zip(full, direct, lean, dropout)],
                   "full+segments, realised weight": [blend(f, v) for f in full]}
        record(e0, ep, methods, cell, v)
        continue
    if args.extra:
        traces = {"relu": [], "softplus": [], "random init": []}
        full = [train(ep, labels, s, trace=traces["relu"] if s == 0 else None) for s in seeds]
        soft = [train(ep, labels, s, eta=args.eta, trace=traces["softplus"] if s == 0 else None) for s in seeds]
        rand = [train(ep, labels, s, random_init=True, trace=traces["random init"] if s == 0 else None) for s in seeds]
        pinball = tuned_pinball(ep, labels, seeds)
        record(e0, ep, {
            "scalar": [scalar], "segments": [segment], "zero-shot": [{"S": level(L - 1, CR), "d1": ahead(0.5)}],
            "full": full, "full+segments": [mean(f, segment) for f in full], "pinball tuned": pinball,
            "pinball tuned+segments": [mean(p, segment) for p in pinball],
            "full softplus": soft, "full softplus+segments": [mean(f, segment) for f in soft],
            "full random init": rand, "full random init+segments": [mean(f, segment) for f in rand],
            "full, seed outputs averaged": [mean(*full)], "full, seed weights averaged": [weight_average(full)]}, cell)
        info[e0]["zero_orders_training"] = traces       # seed 0, every 25 iterations
        continue
    full = [train(ep, labels, s) for s in seeds]
    lean = [train(ep, labels, s, drop=CONTEXT) for s in seeds]
    direct = [train(ep, labels, s, drop=("forecast",), direct=True) for s in seeds]
    methods = {
        "scalar": [scalar], "segments": [segment], "full": full, "lean": lean, "direct": direct,
        "pinball": [train(ep, labels, s, pinball=True) for s in seeds],
        "group dropout": [train(ep, labels, s, group_dropout=True) for s in seeds],
        "full+lean (DFA-E)": [mean(f, l) for f, l in zip(full, lean)],
        "lean+direct": [mean(l, d) for l, d in zip(lean, direct)],
        "full+direct": [mean(f, d) for f, d in zip(full, direct)],
        "lean+segments": [mean(l, segment) for l in lean],
        "full+segments": [mean(f, segment) for f in full],
        "full+lean+direct": [mean(f, l, d) for f, l, d in zip(full, lean, direct)],
        "full+lean, orders averaged": [[f, l] for f, l in zip(full, lean)],
    }
    grid = [0.0, 0.25, 0.5, 0.75, 1.0]             # weight of the full adapter, chosen on the validation labels
    mix = lambda f, l, v: {k: v * f[k] + (1 - v) * l[k] for k in ("S", "d1")}
    val = [sum(float(series_cost(mix(f, l, v), ep["val"], labels).sum()) for f, l in zip(full, lean)) for v in grid]
    v = grid[int(np.argmin(val))]
    methods["full+lean, validated weight"] = [mix(f, l, v) for f, l in zip(full, lean)]
    record(e0, ep, methods, cell, v)

# ---- report ----------------------------------------------------------------------------------------
avg = {n: np.stack([r.mean(0) for r in runs]) for n, runs in series.items()}      # (windows, series), seed means
boot = torch.tensor(np.random.default_rng(0).integers(0, N, size=(2000, N)), device=dev)


def saving(a, b):
    """Relative saving of b over a with a 95% interval, series resampled in pairs."""
    ta, tb = tens(a, torch.float64), tens(b, torch.float64)
    sa, sb = (torch.stack([t[i].sum(1) for i in boot.split(200)]).flatten() for t in (ta, tb))
    rel = ((sa - sb) / sa).cpu().numpy()
    return [float(100 * (a.sum() - b.sum()) / a.sum()), *(100 * np.quantile(rel, [0.025, 0.975])).tolist()]


members = {"full+lean (DFA-E)": ("full", "lean"), "lean+direct": ("lean", "direct"), "full+direct": ("full", "direct"),
           "lean+segments": ("lean", "segments"), "full+segments": ("full", "segments"),
           "full+lean+direct": ("full", "lean", "direct"), "full+lean, orders averaged": ("full", "lean")}
report = {"windows": info, "rows": {}}
fmt = lambda s: f"{s[0]:+6.2f} [{s[1]:+.2f},{s[2]:+.2f}]"
print(f"\nsaving over the global scalar (%), {CACHE.name}; last column: all windows")
for n, x in avg.items():
    by = [saving(avg["scalar"][i], x[i]) for i in range(len(windows))]
    pooled = saving(avg["scalar"].sum(0), x.sum(0))
    sd = float(np.stack([r.sum(1) if len(r) > 1 else np.repeat(r.sum(1), args.seeds) for r in series[n]]).sum(0).std())
    report["rows"][n] = {"cost": x.sum(1).tolist(), "total": float(x.sum()), "seed_sd": sd, "saving": by, "pooled": pooled, "zero_orders": zeros[n]}
    print(f"{n:30s} " + " ".join(f"{b[0]:+7.2f}" for b in by) + f"   {fmt(pooled)}   total {x.sum():.0f} +-{sd:.0f}, zero orders {np.mean(zeros[n]):.3f}")
print("\nensemble against its members, all windows: saving over the mean cost of the members | over the better member")
for n, ms in [(n, ms) for n, ms in members.items() if n in avg]:
    tot = [avg[m].sum(0) for m in ms]
    better = min(tot, key=lambda t: t.sum())
    report["rows"][n]["gain_mean"], report["rows"][n]["gain_best"] = saving(sum(tot) / len(tot), avg[n].sum(0)), saving(better, avg[n].sum(0))
    print(f"{n:30s} {fmt(report['rows'][n]['gain_mean'])} | {fmt(report['rows'][n]['gain_best'])}")
print("\nlean against full (positive: lean is cheaper), and series on which DFA-E costs more than both members")
report["lean_vs_full"], report["worse_than_both"] = [], []
for i, e0 in enumerate(windows if "full+lean (DFA-E)" in avg else []):
    f, l, e = avg["full"][i], avg["lean"][i], avg["full+lean (DFA-E)"][i]
    report["lean_vs_full"].append(saving(f, l))
    report["worse_than_both"].append(float((e > np.maximum(f, l) + 1e-9).mean()))
    print(f"  window {e0}: {fmt(report['lean_vs_full'][-1])}   {100 * report['worse_than_both'][-1]:.1f}%")
json.dump(report, open(f"{args.out}.json", "w"), indent=1)
np.savez_compressed(f"{args.out}.npz", windows=np.array(windows), **{n: np.stack([r if len(r) == args.seeds else np.repeat(r, args.seeds, 0) for r in runs]).astype(np.float32) for n, runs in series.items()})
np.savez_compressed(f"{args.out}_plans.npz", **saved)
print(f"done, {time.time() - start:.0f}s", flush=True)
