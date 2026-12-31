"""Two alternatives to frn_common.recover, both using only the days they are given.

tilt    day-specific hourly profiles: the profile of a series is multiplied by an hourly tilt shared by all days of
        the same group (promotion day or not x tercile of the day's demand level), estimated from in-stock hours.
tobit   censored regression on daily sales, without any assumption on hourly profiles: log demand is a smooth series
        level plus pooled weekday, promotion, discount and holiday effects with normal errors; a day with a stocked-out
        hour is right-censored at its sales and receives its conditional expectation (EM algorithm).
Run as a script, it prints the error of both and of the original estimator in the world of FRN_CACHE.
"""
import numpy as np
import torch

from frn_common import CACHE, recover

DEV = "cuda" if torch.cuda.is_available() else "cpu"
tens = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=DEV)


def promo_days(cov):
    return (cov["activity_flag"] > 0) | (cov["discount"] < 0.9)


def tilt(sales_h, oos_h, cov, iterations=8):
    base = recover(sales_h, oos_h)[1]
    S, I, p = tens(sales_h), tens(~oos_h), tens(base)[:, None, :]
    seen, promo = (S * I).sum(-1), torch.as_tensor(promo_days(cov), device=DEV)
    shape = torch.ones(6, S.shape[-1], dtype=torch.float64, device=DEV)
    group = promo.long() * 3 + 1
    for _ in range(iterations):
        P = p * shape[group]
        P = P / P.sum(-1, keepdim=True).clamp_min(1e-12)
        cover = (P * I).sum(-1)
        rate = seen / cover.clamp_min(1e-9)
        ok = cover >= 0.15
        mean = (rate * ok).sum(1, keepdim=True) / ok.sum(1, keepdim=True).clamp_min(1)
        rel = rate / mean.clamp_min(1e-9)
        cuts = torch.quantile(rel[ok][:: max(1, int(ok.sum()) // 1_000_000)], tens([1 / 3, 2 / 3]))
        group = promo.long() * 3 + torch.bucketize(rel, cuts)
        for g in range(6):
            sel = (group == g) & ok
            expected = (rate[sel][:, None] * p.expand_as(S)[sel] * I[sel]).sum(0)
            ratio = (S[sel] * I[sel]).sum(0) / expected.clamp_min(1e-9)
            shape[g] = torch.where(expected > 1e-6 * expected.sum(), ratio, torch.ones_like(ratio)).clamp(0.05, 20)
    good = cover >= 0.9
    fallback = torch.where(good.any(1), (rate * good).sum(1) / good.sum(1).clamp_min(1), mean[:, 0])
    est = torch.where(ok, rate, fallback[:, None])
    total = S.sum(-1)
    return torch.where(torch.as_tensor(oos_h.any(-1), device=DEV), torch.maximum(est, total), total).cpu().numpy()


def tobit(sales_h, oos_h, cov, weekday, iterations=40, width=10.0, eps=0.1):
    total = tens(sales_h.sum(-1))
    cens = torch.as_tensor(oos_h.any(-1), device=DEV)
    y = torch.log(total + eps)
    n, T = y.shape
    X = torch.stack([*[tens(np.broadcast_to(weekday == d, (n, T))) for d in range(1, 7)], tens(promo_days(cov)),
                     tens(cov["discount"]), tens(cov["holiday_flag"] > 0)], -1)
    X = X - X.mean((0, 1))
    days = torch.arange(T, dtype=torch.float64, device=DEV)
    K = torch.exp(-0.5 * ((days[:, None] - days) / width) ** 2)
    K = K / K.sum(1, keepdim=True)
    normal = torch.distributions.Normal(tens(0.0), tens(1.0))
    gram = torch.linalg.inv((X.flatten(0, 1).T @ X.flatten(0, 1)) + 1e-6 * torch.eye(X.shape[-1], dtype=torch.float64, device=DEV))
    beta, z, var = torch.zeros(X.shape[-1], dtype=torch.float64, device=DEV), y.clone(), torch.zeros_like(y)
    for _ in range(iterations):
        effect = X @ beta
        alpha = (z - effect) @ K.T
        beta = gram @ torch.einsum("ntk,nt->k", X, z - alpha)
        mu = alpha + X @ beta
        sq = (z - mu) ** 2 + var
        sd = torch.sqrt((sq.sum(1) + 10 * sq.mean()) / (T + 10))[:, None]          # shrunk towards the pooled variance
        a = (y - mu) / sd
        h = torch.exp(normal.log_prob(a) - torch.log((1 - normal.cdf(a)).clamp_min(1e-12))).clamp_max(50)
        z = torch.where(cens, torch.maximum(mu + sd * h, y), y)
        var = torch.where(cens, (sd**2 * (1 + a * h - h**2)).clamp_min(0), torch.zeros_like(y))
    mean = torch.exp(mu + sd**2 / 2) * ((1 - normal.cdf(a - sd)).clamp_min(1e-12) / (1 - normal.cdf(a)).clamp_min(1e-12)).clamp_max(50) - eps
    cap = 3 * total.max(1, keepdim=True).values + 1
    return torch.where(cens, torch.minimum(torch.maximum(mean, total), cap), total).cpu().numpy()


def run(name, w, t):
    """Demand of days 0..t as recovered at the end of day t."""
    s, f = w["obs_h"][:, : t + 1], w["flags_h"][:, : t + 1]
    cov = {k: w[f"cov_{k}"][:, : t + 1] for k in ["activity_flag", "discount", "holiday_flag"]}
    if name == "profile":
        return recover(s, f)[0]
    return tilt(s, f, cov) if name == "tilt" else tobit(s, f, cov, np.arange(t + 1) % 7)


if __name__ == "__main__":
    z = np.load(CACHE / "world.npz", allow_pickle=True)
    w = {k: z[k] for k in z.files if k not in ("keys", "dates")}
    for name in ["profile", "tilt", "tobit"]:
        out = []
        for t in (39, 66, 93):
            r, y = run(name, w, t)[:, 7:], w["truth"][:, 7 : t + 1]
            assert np.isfinite(r).all()
            out.append(f"day {t}: WAPE {np.abs(r - y).sum() / y.sum():.3f}, bias {(r - y).sum() / y.sum():+.3f}")
        print(f"{CACHE.name:18s} {name:8s} " + " | ".join(out), flush=True)
