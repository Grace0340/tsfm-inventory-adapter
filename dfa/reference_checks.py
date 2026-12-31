"""Checks of the dynamic-programming reference in the parametric world, on the problems of reference_dp.

grid    the reference of reference_dp with finer grids (first 100 of the 500 series)
latent  the planner knows the parameters of the series, future promotions and the latent level of the current day, but not
        its future path; it plans again every day with the conditional mean and the added variance
class   the best fixed (a, a_p, m) of the projection policy when the quantiles come from the true distribution, with the
        full latent path or with its current level only; the triple is chosen on the test episodes themselves, so this is
        the lowest cost a global triple can reach
    python reference_checks.py        writes rev2/bound.json
"""
import json
import time

import numpy as np
import torch
from scipy.stats import gamma

from frn_common import CACHE, HOLD, L, LOST, M, ROOT, WASTE

assert (M, L) == (3, 2) and CACHE.name == "cache_frn_param"
dev, BTOP, QTOP, POW = "cuda" if torch.cuda.is_available() else "cpu", 3.5, 4.5, 1.4
w = np.load(CACHE / "world.npz", allow_pickle=True)
truth, states, mu, cv = w["truth"], w["states"], w["model_mu"], w["model_cv"]
tens = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)

# the latent level, from the generator of worlds with its seed
src, rng, n, DAYS = np.load(ROOT / "cache_frn/world.npz", allow_pickle=True), np.random.default_rng(2026), len(truth), truth.shape[1]
base = np.exp(rng.normal(-0.1, 0.7, n))
rng.normal(0, 0.10, (n, 7))
ar = np.zeros((n, DAYS))
ar[:, 0] = rng.normal(0, 0.08 / np.sqrt(1 - 0.9**2), n)
for t in range(1, DAYS):
    ar[:, t] = 0.9 * ar[:, t - 1] + rng.normal(0, 0.08, n)
fixed = mu / np.exp(ar)                                 # mean without the latent level: must repeat across equal weekdays
quiet = (src["cov_activity_flag"] == 0) & (src["cov_holiday_flag"] == 0) & (src["cov_discount"] >= 1)
spread = [np.ptp(np.log(fixed[i, d::7][quiet[i, d::7]])) for i in range(200) for d in range(7) if quiet[i, d::7].sum() > 1]
assert max(spread) < 1e-5, max(spread)

pick = np.sort(np.random.default_rng(1).choice(n, 500, replace=False))
problems = [(i, e) for i in pick for e0 in (39, 48, 57, 66, 75, 84) for e in range(e0, e0 + 3)]


def day(b1, b2, p, d):
    s1 = torch.minimum(b1, d)
    d = d - s1
    s2 = torch.minimum(b2, d)
    d = d - s2
    s3 = torch.minimum(p, d)
    b2, p = b2 - s2, p - s3
    return b2, p, LOST * (d - s3) + WASTE * (b1 - s1) + HOLD * (b2 + p)


def solve(probs, nb, nq, nd, latent, batch=24):
    """Realised cost of the planner on every problem, and its own expected cost (full path only)."""
    node = lambda k, top: top * (torch.arange(k, device=dev) / (k - 1)) ** POW
    bg, qg, prob = node(nb, BTOP), node(nq, QTOP), (np.arange(nd) + 0.5) / nd
    G = [x.flatten()[None] for x in torch.meshgrid(bg, bg, qg, indexing="ij")]

    def locate(x):
        lo = torch.searchsorted(bg, x.contiguous(), right=True).sub(1).clamp(0, nb - 2)
        return lo, ((x - bg[lo]) / (bg[lo + 1] - bg[lo])).clamp(0, 1)

    def expected(V, b1, b2, p, D, count):
        flat, out = V.reshape(len(V), nb * nb, nq), 0.0
        for k in range(nd):
            n1, n2, cost = day(b1, b2, p, D[:, k : k + 1])
            (i, u), (j, v) = locate(n1), locate(n2)
            take = lambda a, b: flat.gather(1, (a * nb + b).unsqueeze(-1).expand(-1, -1, nq))
            u, v = u.unsqueeze(-1), v.unsqueeze(-1)
            out = out + (1 - u) * ((1 - v) * take(i, j) + v * take(i, j + 1)) + u * ((1 - v) * take(i + 1, j) + v * take(i + 1, j + 1))
            if count:
                out = out + cost.unsqueeze(-1)
        return out / nd

    total, value = np.zeros(len(probs)), np.zeros(len(probs))
    for s in range(0, len(probs), batch):
        part = probs[s : s + batch]
        i, e = np.array([p[0] for p in part]), np.array([p[1] for p in part])
        days, P = e[:, None] + np.arange(1, 9), len(part)
        unit = (fixed[i[:, None], days] * np.exp(ar[i, e])[:, None]).mean(1, keepdims=True)
        grid = [x.expand(P, -1) for x in G]

        def demand(k):
            """Demand points of the eight days as seen at the end of day e+k."""
            if not latent:
                m, c = mu[i[:, None], days], np.repeat(cv[i][:, None], 8, 1)
            else:
                h = np.maximum(np.arange(1, 9) - k, 0)
                var = 0.08**2 * (1 - 0.81**h) / (1 - 0.81)
                m = fixed[i[:, None], days] * np.exp(0.9**h * ar[i, e + k][:, None] + var / 2)
                c = np.sqrt((1 + cv[i][:, None] ** 2) * np.exp(var) - 1)
            shape = 1 / c[..., None] ** 2
            x = gamma.ppf(prob, a=shape) / shape
            return tens(x / x.mean(-1, keepdims=True) * (m / unit)[..., None])

        def values(D, k):
            """V[k+1]: cost of days k+1.. after the order of day k, by backward induction."""
            V = sum(day(*grid, D[:, 7, q : q + 1])[2] for q in range(nd)).div(nd).reshape(P, nb, nb, nq)
            for q in range(6, k, -1):
                V = expected(V, *grid, D[:, q], True).min(-1).values.reshape(P, nb, nb, nq)
                kept[q] = V
            return V

        kept, D = {}, demand(0)
        kept[7] = sum(day(*grid, D[:, 7, q : q + 1])[2] for q in range(nd)).div(nd).reshape(P, nb, nb, nq)
        values(D, 0)
        x1, x2, x3 = (tens(states[i, e, c] / unit[:, 0])[:, None] for c in range(3))
        actual, cost = tens(truth[i[:, None], days] / unit), 0.0
        for k in range(8):
            if k < 7:
                if latent and k > 0:
                    D = demand(k)
                    V = values(D, k) if k < 6 else sum(day(*grid, D[:, 7, q : q + 1])[2] for q in range(nd)).div(nd).reshape(P, nb, nb, nq)
                else:
                    V = kept[k + 1]
                q = expected(V, x1, x2, x3, D[:, k], k > 0)[:, 0]
                if k == 0:
                    value[s : s + P] = q.min(-1).values.cpu().numpy() * unit[:, 0]
                order = qg[q.argmin(-1)][:, None]
            x1, x2, c = day(x1, x2, x3, actual[:, k : k + 1])
            x3 = order if k < 7 else 0 * order
            if k > 0:
                cost = cost + c
        total[s : s + P] = (cost[:, 0].cpu().numpy() * unit[:, 0])
    return total, value


def projection_class(probs, latent):
    """Lowest realised cost of one (a, a_p, m) for all series, with quantiles of the true distribution."""
    i, e = np.array([p[0] for p in probs]), np.array([p[1] for p in probs])
    levels = np.round(np.arange(0.30, 0.991, 0.02), 2)

    def quantiles(h):
        """(problems, 7 origins, levels) of the demand h days after the origin."""
        t = e[:, None] + np.arange(7)
        m, c = mu[i[:, None], t + h], np.repeat(cv[i][:, None], 7, 1)
        if latent:
            var = 0.08**2 * (1 - 0.81**h) / (1 - 0.81)
            m = fixed[i[:, None], t + h] * np.exp(0.9**h * ar[i[:, None], t] + var / 2)
            c = np.sqrt((1 + c**2) * np.exp(var) - 1)
        shape = 1 / c[..., None] ** 2
        return tens(gamma.ppf(levels, a=shape) / shape * m[..., None])

    Q1, Q2, actual, best = quantiles(1), quantiles(2), tens(truth[i[:, None], e[:, None] + np.arange(1, 9)]), None
    for ia in range(len(levels)):
        for ip in range(0, len(levels), 3):
            for m in (0.85, 0.92, 1.0, 1.08, 1.16, 1.3):
                b1, b2, p = (tens(states[i, e, c]) for c in range(3))
                cost = 0.0
                for k in range(8):
                    if k < 7:
                        r1, r2, _ = day(b1, b2, p, Q1[:, k, ip])
                        order = torch.relu(m * Q2[:, k, ia] - r1 - r2)
                    b1, b2, c = day(b1, b2, p, actual[:, k])
                    p = order if k < 7 else 0 * order
                    if k > 0:
                        cost = cost + c
                if best is None or float(cost.sum()) < best[0]:
                    best = (float(cost.sum()), [float(levels[ia]), float(levels[ip]), m], cost.cpu().numpy())
    return best


out, start = {}, time.time()
few = problems[: 100 * 18]
for nb, nq, nd in [(22, 36, 24), (22, 36, 60), (32, 54, 60), (42, 72, 60)]:
    c, v = solve(few, nb, nq, nd, False, 24 if nb < 40 else 8)
    out[f"grid {nb}x{nb}x{nq}, {nd} points, 100 series"] = [float(c.sum()), float(v.sum())]
    print(nb, nq, nd, "realised", round(c.sum()), "expected", round(v.sum()), f"{time.time() - start:.0f}s", flush=True)
series = {}
for label, latent in [("path", False), ("latent", True)]:
    c, v = solve(problems, 22, 36, 60, latent)
    b = projection_class(problems, latent)
    out[f"planner, {label}"], out[f"projection class, {label}"] = [float(c.sum()), float(v.sum())], [b[0], b[1]]
    series[f"planner {label}"], series[f"class {label}"] = c.reshape(500, 18).sum(1), b[2].reshape(500, 18).sum(1)
    print(label, "planner", round(c.sum()), "best projection policy", round(b[0]), b[1], f"{time.time() - start:.0f}s", flush=True)
json.dump(out, open("rev2/bound.json", "w"), indent=1)
np.savez_compressed("rev2/bound.npz", pick=pick, **series)
print("done", flush=True)
