"""Near-optimal reference cost in the parametric world (M=3, L=2) by dynamic programming.

The DP knows the demand model of every series: the mean of every day of the episode, including the latent AR(1) level
and future promotions, and the coefficient of variation. No forecast-based policy has this information, so up to the
discretisation its expected cost is a lower bound for all of them. State before an order: age buckets b1 (expires next)
and b2 and the order in transit p. Quantities are scaled by the mean demand of the episode. The resulting policy is
played on the realised demand of the same episodes that score the other methods in rolling.py.
"""
import argparse
import json

import numpy as np
import torch
from scipy.stats import gamma

from frn_common import CACHE, HOLD, L, LOST, M, WASTE

parser = argparse.ArgumentParser()
parser.add_argument("--series", type=int, default=500)
parser.add_argument("--batch", type=int, default=48)
parser.add_argument("--nb", type=int, default=22)
parser.add_argument("--nq", type=int, default=36)
parser.add_argument("--nd", type=int, default=24)
parser.add_argument("--runs", default="param,extra_param")
parser.add_argument("--out", default="rev/bound_param.json")
args = parser.parse_args()
assert (M, L) == (3, 2)
dev = "cuda" if torch.cuda.is_available() else "cpu"
w = np.load(CACHE / "world.npz", allow_pickle=True)
truth, states, mu, cv = w["truth"], w["states"], w["model_mu"], w["model_cv"]
pick = np.sort(np.random.default_rng(1).choice(len(truth), args.series, replace=False))
windows = [39, 48, 57, 66, 75, 84]
problems = [(i, e) for i in pick for e0 in windows for e in range(e0, e0 + 3)]
prob = (np.arange(args.nd) + 0.5) / args.nd
tens = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
BTOP, QTOP, POW = 3.5, 4.5, 1.4
node = lambda n, top: top * (torch.arange(n, device=dev) / (n - 1)) ** POW
bg, qg = node(args.nb, BTOP), node(args.nq, QTOP)


def locate(x):
    lo = torch.searchsorted(bg, x.contiguous(), right=True).sub(1).clamp(0, args.nb - 2)
    return lo, ((x - bg[lo]) / (bg[lo + 1] - bg[lo])).clamp(0, 1)


def day(b1, b2, p, d):
    s1 = torch.minimum(b1, d)
    d = d - s1
    s2 = torch.minimum(b2, d)
    d = d - s2
    s3 = torch.minimum(p, d)
    b2, p = b2 - s2, p - s3
    return b2, p, LOST * (d - s3) + WASTE * (b1 - s1) + HOLD * (b2 + p)


def expected(V, b1, b2, p, demand, count):
    """E[cost of the day + V(next state, q)] for every q on the grid; states (P, S), demand (P, nd), V (P, nb, nb, nq)."""
    P, out = len(V), 0.0
    flat = V.reshape(P, args.nb * args.nb, args.nq)
    for k in range(args.nd):
        n1, n2, cost = day(b1, b2, p, demand[:, k : k + 1])
        (i, u), (j, v) = locate(n1), locate(n2)
        take = lambda a, b: flat.gather(1, (a * args.nb + b).unsqueeze(-1).expand(-1, -1, args.nq))
        u, v = u.unsqueeze(-1), v.unsqueeze(-1)
        out = out + (1 - u) * ((1 - v) * take(i, j) + v * take(i, j + 1)) + u * ((1 - v) * take(i + 1, j) + v * take(i + 1, j + 1))
        if count:
            out = out + cost.unsqueeze(-1)
    return out / args.nd


G1, G2, G3 = (x.flatten() for x in torch.meshgrid(bg, bg, qg, indexing="ij"))
cost_dp, value_dp = np.zeros((len(problems), 1)), np.zeros((len(problems), 1))
for s in range(0, len(problems), args.batch):
    part = problems[s : s + args.batch]
    i, e = np.array([p[0] for p in part]), np.array([p[1] for p in part])
    days = e[:, None] + np.arange(1, 9)
    m = mu[i[:, None], days]
    unit = m.mean(1, keepdims=True)
    shape = 1 / cv[i] ** 2
    base = gamma.ppf(prob[None], a=shape[:, None]) / shape[:, None]
    base = base / base.mean(1, keepdims=True)
    D = [tens(base * (m / unit)[:, k : k + 1]) for k in range(8)]
    P = len(part)
    b1, b2, p = (x[None].expand(P, -1) for x in (G1, G2, G3))
    V = [None] * 8
    V[7] = sum(day(b1, b2, p, D[7][:, k : k + 1])[2] for k in range(args.nd)).div(args.nd).reshape(P, args.nb, args.nb, args.nq)
    for k in range(6, 0, -1):
        V[k] = expected(V[k + 1], b1, b2, p, D[k], True).min(-1).values.reshape(P, args.nb, args.nb, args.nq)
    x1, x2, x3 = (tens(states[i, e, c] / unit[:, 0])[:, None] for c in range(3))
    actual, total = tens(truth[i[:, None], days] / unit), 0.0
    for k in range(8):
        if k < 7:
            q = expected(V[k + 1], x1, x2, x3, D[k], k > 0)[:, 0]
            if k == 0:
                value_dp[s : s + P, 0] = q.min(-1).values.cpu().numpy() * unit[:, 0]
            order = qg[q.argmin(-1)][:, None]
        x1, x2, c = day(x1, x2, x3, actual[:, k : k + 1])
        x3 = order if k < 7 else 0 * order
        if k > 0:
            total = total + c
    cost_dp[s : s + P] = total.cpu().numpy() * unit
    if s // args.batch % 40 == 0:
        print(f"{s + P} of {len(problems)}", flush=True)

per_series = cost_dp.reshape(len(pick), -1).sum(1)
boot = np.random.default_rng(0).integers(0, len(pick), size=(2000, len(pick)))
out = {"series": len(pick), "dp_cost": float(per_series.sum()), "dp_value": float(value_dp.sum()), "methods": {}}
print(f"near-optimal policy: realised cost {per_series.sum():.0f}, its expected cost {value_dp.sum():.0f}, on {len(pick)} series")
for run in args.runs.split(","):
    z = np.load(f"rev/roll_{run}.npz")
    ref = z["scalar"].astype(float).mean(1).sum(0)[pick]
    for name in [n for n in z.files if n != "windows"]:
        x = z[name].astype(float).mean(1).sum(0)[pick]
        share = (ref[boot].sum(1) - x[boot].sum(1)) / (ref[boot].sum(1) - per_series[boot].sum(1))
        r = {"cost": float(x.sum()), "above_dp": float(x.sum() / per_series.sum() - 1),
             "gap_closed": [float((ref.sum() - x.sum()) / (ref.sum() - per_series.sum())), *np.quantile(share, [0.025, 0.975]).tolist()]}
        out["methods"][f"{run}|{name}"] = r
        print(f"  {run:12s} {name:34s} cost {r['cost']:8.0f}, {100 * r['above_dp']:+6.1f}% above, gap closed {100 * r['gap_closed'][0]:+6.1f}% "
              f"[{100 * r['gap_closed'][1]:.1f},{100 * r['gap_closed'][2]:.1f}]")
json.dump(out, open(args.out, "w"), indent=1)
print("done")
