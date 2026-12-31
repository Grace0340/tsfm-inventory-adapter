"""Classical replenishment rules, each with one parameter set for all series tuned as the global scalar is.

projected level   order up to m Q(a) of the arrival day, net of the expected projected stock (mean over nine demand quantiles)
position          order up to m (median demand of the days before arrival + Q(a) of the arrival day), net of the position
position+waste    the same plus the units expected to expire before the arrival under median demand
retailer rule     k x mean recovered demand of the last 7 days x (L+1), net of the position; no forecast
    python classic_rules.py NAME [arguments of rolling.py]        writes rev2/classic_NAME.npz
"""
import sys

import numpy as np

name = sys.argv[1]
sys.argv = ["rolling.py", *sys.argv[2:]]
source = open("rolling.py", encoding="utf-8").read().split("# ---- experiment ---")[0]
exec(compile(source, "rolling.py", "exec"), globals())
NODES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
Qa, med = {a: level(L - 1, a).double() for a in A_GRID}, ahead(0.5).double()
nodes = [ahead(u).double() for u in NODES]
week = tens(np.stack([past(t, 7).mean(1) for t in ORIGINS]), torch.float64)


def flow(B, arr, D):
    """Stock by age after one day and the units that expire."""
    left, r = [], D
    for s in [*B, arr]:
        sold = torch.minimum(s, r)
        r = r - sold
        left.append(s - sold)
    return left[1:], left[0]


def projected(j, B, pipe):
    total = 0.0
    for d in nodes:
        P = B
        for h in range(L - 1):
            P = flow(P, pipe[h], d[j][..., h])[0]
        total = total + sum(P)
    return total / len(nodes)


def expiring(j, B, pipe):
    P, out = B, 0.0
    for h in range(L - 1):
        P, gone = flow(P, pipe[h], med[j][..., h])
        out = out + gone
    return out


position = lambda B, pipe: sum(B) + (sum(pipe) if len(pipe) else 0.0)
RULES = {"projected level": (lambda j, B, pipe, a, m: m * Qa[a][j] - projected(j, B, pipe), [(a, m) for a in A_GRID for m in M_GRID]),
         "position": (lambda j, B, pipe, a, m: m * (med[j].sum(-1) + Qa[a][j]) - position(B, pipe), [(a, m) for a in A_GRID for m in M_GRID]),
         "position+waste": (lambda j, B, pipe, a, m: m * (med[j].sum(-1) + Qa[a][j]) - position(B, pipe) + expiring(j, B, pipe), [(a, m) for a in A_GRID for m in M_GRID]),
         "retailer rule": (lambda j, B, pipe, k: k * (L + 1) * week[j] - position(B, pipe), [(k,) for k in np.round(np.arange(0.6, 3.01, 0.05), 2)])}


def play_rule(rule, cell):
    def run(es, demand, zero=None):
        es = np.asarray(es)
        B, pipe = start_state(es, torch.float64)
        D, pipe, cost = tens(demand[:, es[:, None] + np.arange(1, 7 + L)].transpose(1, 0, 2), torch.float64), list(pipe), 0.0
        step = substitution_day(es) if PARTNER is not None and demand is TRUTH else (lambda B, arr, D, k: day(B, arr, D))
        for k in range(6 + L):
            if k < 7:
                order = torch.relu(rule(es + k - T0, B, pipe, *cell))
            pipe.append(order if k < 7 else 0 * order)
            B, cst = step(B, pipe.pop(0), D[..., k], k)
            if k >= L - 1:
                cost = cost + cst
        return cost.sum(0)
    return run


out, picked = {k: [] for k in RULES}, {k: [] for k in RULES}
for e0 in [int(e) for e in args.windows.split(",")]:
    tune = [*range(max(T_FIRST, e0 - 29 - L), e0 - 14 - L), *range(e0 - 8 - L, e0 - 5 - L)]
    for k, (rule, cells) in RULES.items():
        cell = min(cells, key=lambda c: float(series_cost(play_rule(rule, c), tune, REC[e0 - T0]).sum()))
        picked[k].append([float(c) for c in cell])
        out[k].append(series_cost(play_rule(rule, cell), [e0, e0 + 1, e0 + 2], TRUTH).cpu().numpy())
np.savez_compressed(f"rev2/classic_{name}.npz", **{k: np.stack(x).astype(np.float32) for k, x in out.items()}, **{f"{k}|cells": np.array(v) for k, v in picked.items()})
print(f"{name:12s} " + " | ".join(f"{k} {np.stack(x).sum():.0f}" for k, x in out.items()), picked, flush=True)
