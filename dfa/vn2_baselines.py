"""VN2 inventory-position policies on frozen Chronos-2 lead-time quantiles: zero-shot critical
fractile, globally tuned quantile level or safety factor, and decision-focused adapters.

Every method outputs an order-up-to level S_t for the lead-time demand D_{t+1}+D_{t+2}+D_{t+3}
(two weeks of lead time plus one week of review) and orders max(0, round(S_t - inventory position)).
Splits are by time (see common.episodes); scalars are tuned on train+val, adapters are trained on
train with early stopping on val. Test = 10 rolling historical episodes + the official VN2 rounds.
"""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from vn2_common import CACHE, CRITICAL, HOLD, SCORED, SHORT, T0, episode_state, episodes, load, masked, order_up_to, play_week
from vn2_common import benchmark_forecast

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", type=int, default=5)
parser.add_argument("--epochs", type=int, default=600)
parser.add_argument("--hidden", type=int, default=32)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--out", default="results_vn2_baselines.json")
args = parser.parse_args()
torch.set_num_threads(16)

d = load()
Y, F = d["Y"], d["F"]
N = len(Y)
EP = episodes()
caches = {v: np.load(CACHE / f"chronos2_{v}.npz") for v in ["raw", "mask", "agg3", "cov", "xl"]}
LEV = caches["raw"]["levels"].astype(np.float32)
T_MIN = int(caches["raw"]["origins"][0])
T_MAX = int(caches["raw"]["origins"][-1])
ORIGINS = np.arange(T_MIN, T_MAX + 1)
LEVt = torch.tensor(LEV)

# Lead-time demand quantiles are capped at 1.5x the largest 3-week sales of the history (+3): a
# few series never in stock, or with a single spike, make Chronos-2 extrapolate to absurd levels.
ROLL3 = np.full_like(Y, 0.0)
ROLL3[:, 2:] = Y[:, 2:] + Y[:, 1:-1] + Y[:, :-2]
CAP = np.stack([1.5 * ROLL3[:, : t + 1].max(1) + 3 for t in ORIGINS])
OBSERVED = np.stack([F[:, : t + 1].sum(1) for t in ORIGINS])
sum3 = lambda v: caches[v]["q"][:, :, :3].sum(2)
BASES = {
    "sum_raw": sum3("raw"),
    "sum_mask": np.where((OBSERVED >= 13)[..., None], sum3("mask"), sum3("raw")),
    "agg_raw": caches["agg3"]["q"][:, :, 0],
    "sum_cov": sum3("cov"),
    "sum_xl": sum3("xl"),
}
BASES = {k: np.minimum(G, CAP[..., None]).astype(np.float32) for k, G in BASES.items()}


def interp(G, u):
    """Quantile function G (..., levels) evaluated at level u (...), linear between levels."""
    u = u.expand(G.shape[:-1]).clamp(float(LEV[0]), float(LEV[-1])).contiguous()
    hi = torch.searchsorted(LEVt, u).clamp(1, len(LEV) - 1)
    lo = hi - 1
    w = (u - LEVt[lo]) / (LEVt[hi] - LEVt[lo])
    g_lo = G.gather(-1, lo.unsqueeze(-1)).squeeze(-1)
    g_hi = G.gather(-1, hi.unsqueeze(-1)).squeeze(-1)
    return g_lo + w * (g_hi - g_lo)


def quantile_np(G, u):
    return interp(torch.tensor(G, dtype=torch.float32), torch.tensor(u, dtype=torch.float32)).numpy()


def features(t, G):
    S = masked(Y, F, t)
    R = Y[:, : t + 1]
    m52 = np.nan_to_num(np.nanmean(S[:, -52:], 1))
    scale = np.where(np.isnan(np.nanmean(S[:, -13:], 1)), m52, np.nanmean(S[:, -13:], 1))
    m4 = np.where(np.isnan(np.nanmean(S[:, -4:], 1)), scale, np.nanmean(S[:, -4:], 1))
    first = np.argmax(R > 0, axis=1)
    denom = 3 * scale + 0.5
    qs = [np.log1p(quantile_np(G, np.full(N, u, np.float32)) / denom) for u in [0.1, 0.3, 0.5, 0.7, CRITICAL, 0.9, 0.95]]
    bench3 = BENCH[t][:, :3].sum(1)
    return np.column_stack([
        np.log1p(bench3 / denom), np.log((bench3 + 0.1) / (3 * scale + 0.1)),
        np.log1p(scale), np.log1p(m4 / (scale + 0.1)),
        (R[:, -13:] == 0).mean(1), (R[:, -52:] == 0).mean(1),
        (~F[:, t - 12 : t + 1]).mean(1), (~F[:, t]).astype(float),
        np.nan_to_num(np.nanstd(S[:, -26:], 1) / (np.nanmean(S[:, -26:], 1) + 0.1)),
        np.log1p(t - first), *qs,
    ]).astype(np.float32)


LEAD = np.full((len(ORIGINS), N), np.nan)
for j, t in enumerate(ORIGINS):
    if t + 3 < Y.shape[1]:
        LEAD[j] = Y[:, t + 1 : t + 4].sum(1)
STATES = {e: episode_state(d, e) for split in EP.values() for e in split}
BENCH = {t: benchmark_forecast(d, t) for t in ORIGINS}


def run(level, e):
    """Play one episode with the order-up-to levels level[(origin index), series]."""
    state, costs = STATES[e], []
    for k in range(1, 9):
        order = order_up_to(level[e + k - 1 - T_MIN], state) if k <= 6 else np.zeros(N)
        state, c = play_week(state, Y[:, e + k], order)
        costs.append(c)
    return np.stack(costs, 1)[:, SCORED].sum(1)


def series_cost(level, split):
    return np.sum([run(level, e) for e in EP[split]], axis=0)


def total(level, splits):
    return float(sum(series_cost(level, s).sum() for s in splits))


def pinball(level, split):
    idx = np.unique([e + k - 1 - T_MIN for e in EP[split] for k in range(1, 7)])
    idx = idx[~np.isnan(LEAD[idx]).any(1)]
    S, D = level[idx], LEAD[idx]
    loss = np.maximum(CRITICAL * (D - S), (CRITICAL - 1) * (D - S))
    return float(loss.sum() / D.sum()), float((D <= S).mean())


# ---- scalar baselines --------------------------------------------------------------------------
TUNE = ["train", "val"]
levels = {}
bench_cov = lambda c: np.stack([BENCH[t][:, : int(c)].sum(1) + (c - int(c)) * BENCH[t][:, int(c)] for t in ORIGINS])
levels["bench_cov4 (official)"] = bench_cov(4.0)
grid = np.arange(2.0, 5.01, 0.25)
best = min(grid, key=lambda c: total(bench_cov(c), TUNE))
levels[f"bench_cov tuned ({best:.2f} wk)"] = bench_cov(best)

for name, G in BASES.items():
    levels[f"chronos2 {name} @0.833 zero-shot"] = quantile_np(G, np.full(G.shape[:-1], CRITICAL, np.float32))
for name in BASES:
    G = BASES[name]
    agrid = np.round(np.arange(0.30, 0.991, 0.01), 2)
    curve = {a: total(quantile_np(G, np.full(G.shape[:-1], a, np.float32)), TUNE) for a in agrid}
    a = min(curve, key=curve.get)
    levels[f"chronos2 {name} tuned level ({a:.2f})"] = quantile_np(G, np.full(G.shape[:-1], a, np.float32))
    med = quantile_np(G, np.full(G.shape[:-1], 0.5, np.float32))
    cgrid = np.round(np.arange(0.5, 3.01, 0.05), 2)
    c = min(cgrid, key=lambda c: total(c * med, TUNE))
    levels[f"chronos2 {name} median x tuned factor ({c:.2f})"] = c * med


# ---- adapters ------------------------------------------------------------------------------------
class Adapter(nn.Module):
    """S = exp(b) * G(sigmoid(a)), (a, b) = MLP(features): a per-series, per-origin choice of the
    quantile level of the frozen forecast and a multiplicative correction."""

    def __init__(self, nf, a0, mu, sd, hidden):
        super().__init__()
        self.mu, self.sd = torch.tensor(mu), torch.tensor(sd)
        self.net = nn.Sequential(nn.Linear(nf, hidden), nn.Tanh(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.net[2].weight)
        with torch.no_grad():
            self.net[2].bias.copy_(torch.tensor([np.log(a0 / (1 - a0)), 0.0]))

    def forward(self, x, G):
        o = self.net((x - self.mu) / self.sd)
        return torch.exp(o[..., 1]) * interp(G, torch.sigmoid(o[..., 0]))


def episode_tensors(G, X, split):
    es = EP[split]
    D = torch.tensor(np.stack([Y[:, e + 1 : e + 9] for e in es]), dtype=torch.float32)
    S0 = torch.tensor(np.stack([np.stack(STATES[e]) for e in es]), dtype=torch.float32)
    idx = torch.tensor([[e + k - 1 - T_MIN for k in range(1, 7)] for e in es])
    return D, S0, X[idx], G[idx]


def sim_loss(model, batch):
    D, S0, X, G = batch
    E, T1, T2 = S0[:, 0], S0[:, 1], S0[:, 2]
    cost = 0.0
    for k in range(8):
        order = torch.relu(model(X[:, k], G[:, k]) - (E + T1 + T2)) if k < 6 else torch.zeros_like(E)
        start = E + T1
        sales = torch.minimum(start, D[..., k])
        lost = D[..., k] - sales
        E, T1, T2 = start - sales, T2, order
        if k >= 2:
            cost = cost + HOLD * E + SHORT * lost
    return cost.sum(-1).mean()


def pinball_loss(model, X, G, idx):
    S = model(X[torch.tensor(idx)], G[torch.tensor(idx)])
    D = torch.tensor(LEAD[idx], dtype=torch.float32)
    r = D - S
    return torch.maximum(CRITICAL * r, (CRITICAL - 1) * r).sum() / D.sum()


def train(base, objective, seed):
    torch.manual_seed(seed)
    G = torch.tensor(BASES[base], dtype=torch.float32)
    X = torch.tensor(FEATS[base])
    tr_idx = np.unique([e + k - 1 - T_MIN for e in EP["train"] for k in range(1, 7)])
    va_idx = np.unique([e + k - 1 - T_MIN for e in EP["val"] for k in range(1, 7)])
    mu, sd = FEATS[base][tr_idx].reshape(-1, FEATS[base].shape[-1]).mean(0), FEATS[base][tr_idx].reshape(-1, FEATS[base].shape[-1]).std(0) + 1e-6
    model = Adapter(X.shape[-1], CRITICAL, mu, sd, args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    tr, va = episode_tensors(G, X, "train"), episode_tensors(G, X, "val")
    best, state = np.inf, None
    for epoch in range(args.epochs):
        opt.zero_grad()
        loss = sim_loss(model, tr) if objective == "decision" else pinball_loss(model, X, G, tr_idx)
        loss.backward()
        opt.step()
        if epoch % 10 == 9:
            with torch.no_grad():
                v = float(sim_loss(model, va) if objective == "decision" else pinball_loss(model, X, G, va_idx))
            if v < best:
                best, state = v, {k: p.clone() for k, p in model.state_dict().items()}
    model.load_state_dict(state)
    with torch.no_grad():
        return model(X, G).numpy(), sum(p.numel() for p in model.parameters())


start = time.time()
FEATS = {b: np.stack([features(t, BASES[b][j]) for j, t in enumerate(ORIGINS)]) for b in BASES}
print(f"features {time.time() - start:.0f}s")
adapter_runs = {}
for base in BASES:
    for objective in ["decision", "pinball"] if base == "sum_raw" else ["decision"]:
        name = f"adapter {objective} on {base}"
        runs = []
        for seed in range(args.seeds):
            level, n_params = train(base, objective, seed)
            runs.append(level)
        adapter_runs[name] = runs
        levels[name + " (seed 0)"] = runs[0]
        print(f"{name}: {n_params} parameters, {time.time() - start:.0f}s")


# ---- report ------------------------------------------------------------------------------------
def summary(level):
    test = series_cost(level, "test")
    official = series_cost(level, "official")
    pb, cover = pinball(level, "test")
    return {"tune": total(level, TUNE), "test": float(test.sum()), "official": float(official.sum()), "pinball": pb, "coverage": cover}


rows = {name: summary(level) for name, level in levels.items()}
refs = {
    "chronos": min((n for n in rows if "tuned" in n and "chronos2" in n), key=lambda n: rows[n]["tune"]),
    "bench": next(n for n in rows if n.startswith("bench_cov tuned")),
}
rng = np.random.default_rng(0)
boot = rng.integers(0, N, size=(2000, N))
for name, runs in adapter_runs.items():
    tests = [series_cost(l, "test") for l in runs]
    offs = [series_cost(l, "official").sum() for l in runs]
    mean_test = np.mean(tests, axis=0)
    rows[name + " (seed 0)"].update({
        "test_seeds_mean": float(np.mean([t.sum() for t in tests])), "test_seeds_sd": float(np.std([t.sum() for t in tests])),
        "official_seeds_mean": float(np.mean(offs)), "official_seeds_sd": float(np.std(offs)),
    })
    for key, ref in refs.items():
        ref_test = series_cost(levels[ref], "test")
        rel = [(ref_test[b].sum() - mean_test[b].sum()) / ref_test[b].sum() for b in boot]
        rows[name + " (seed 0)"][f"saving_vs_{key}"] = float((ref_test.sum() - mean_test.sum()) / ref_test.sum())
        rows[name + " (seed 0)"][f"ci_vs_{key}"] = [float(np.quantile(rel, 0.025)), float(np.quantile(rel, 0.975))]

print(f"\nreferences: {refs}\n")
print(f"{'method':58s} {'tune':>9s} {'test':>9s} {'official':>9s} {'pinball':>8s} {'cover':>6s}")
for name, r in rows.items():
    print(f"{name:58s} {r['tune']:9.1f} {r['test']:9.1f} {r['official']:9.1f} {r['pinball']:8.4f} {r['coverage']:6.3f}")
print()
for name, r in rows.items():
    if "test_seeds_mean" in r:
        print(f"{name:34s} test {r['test_seeds_mean']:.1f}+-{r['test_seeds_sd']:.1f}  official {r['official_seeds_mean']:.1f}+-{r['official_seeds_sd']:.1f}"
              + "".join(f"  vs {k} {100 * r[f'saving_vs_{k}']:+.2f}% [{100 * r[f'ci_vs_{k}'][0]:+.2f}, {100 * r[f'ci_vs_{k}'][1]:+.2f}]" for k in refs))
json.dump({"references": refs, "rows": rows}, open(args.out, "w"), indent=1)
