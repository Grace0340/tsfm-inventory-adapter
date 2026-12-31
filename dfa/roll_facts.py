"""Descriptive numbers: worlds, recovery error, forecast accuracy, savings by type of series.

  python roll_facts.py forecast      seasonal moving average with a Gamma distribution for cache_frn (no pretrained model)
  python roll_facts.py report        writes rev/facts.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import gamma

HERE = Path(__file__).resolve().parent
WINDOWS = [39, 48, 57, 66, 75, 84]


def forecast(cache="cache_frn", H=3):
    c = np.load(HERE / cache / "causal.npz")
    rec, origins = c["rec"], c["origins"]
    levels = np.array([0.01, 0.05] + [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.95, 0.99], np.float32)
    out = np.zeros((len(origins), rec.shape[1], H, len(levels)), np.float32)
    for j, t in enumerate(origins):
        days = np.arange(max(0, t - 27), t + 1)
        R = rec[j][:, days]
        cv = np.clip(R.std(1) / np.maximum(R.mean(1), 1e-6), 0.2, 3.0)
        for h in range(1, H + 1):
            same = days % 7 == (t + h) % 7
            factor = np.clip(R[:, same].mean(1) / np.maximum(R.mean(1), 1e-6), 0.3, 3.0)
            mu = R[:, -7:].mean(1) * factor
            shape = 1 / cv**2
            out[j, :, h - 1] = gamma.ppf(levels[None], a=shape[:, None], scale=(np.maximum(mu, 1e-6) / shape)[:, None])
    np.savez_compressed(HERE / cache / "ma_gamma.npz", q=out, origins=origins, levels=levels)
    print("saved", out.shape)


def report():
    facts = {"worlds": {}, "forecast": {}, "types": {}}
    for d in sorted(HERE.glob("cache_frn*")):
        if not (d / "world.npz").exists():
            continue
        w = np.load(d / "world.npz", allow_pickle=True)
        truth, obs, flags = w["truth"], w["obs"], w["flags_h"][..., 6:22]
        y = truth[:, 7:]
        f = {"series": len(truth), "days": truth.shape[1], "k": float(w["k"]) if "k" in w.files else None,
             "mean_demand": float(truth.mean()), "zero_days": float((truth <= 0).mean()),
             "oos_hours": float(flags[:, 7:].mean()), "oos_days": float(flags[:, 7:].any(-1).mean()),
             "observed": [float(np.abs(obs[:, 7:] - y).sum() / y.sum()), float((obs[:, 7:] - y).sum() / y.sum())], "recovered": {}}
        for p in sorted(d.glob("causal*.npz")):
            c = np.load(p)
            t = 84 if truth.shape[1] < 200 else 416
            if not (len(c["origins"]) and c["origins"][0] <= t <= c["origins"][-1]):
                print("skipped", d.name, p.stem)
                continue
            j = t - int(c["origins"][0])
            r, y1 = c["rec"][j][:, 7 : t + 1], truth[:, 7 : t + 1]
            f["recovered"][p.stem] = [float(np.abs(r - y1).sum() / y1.sum()), float((r - y1).sum() / y1.sum())]
        facts["worlds"][d.name] = f
        print(d.name, f, flush=True)
    w = np.load(HERE / "cache_frn/world.npz", allow_pickle=True)
    truth, rho = w["truth"], 1 / 1.52
    test = np.concatenate([np.arange(e, e + 9) for e in WINDOWS])
    for name in ["chronos2_rec_cov_causal", "chronos2_rec_cov_causal_obs", "chronos2_rec_cov_causal_truth", "ma_gamma",
                 "chronos2_rec_causal", "timesfm_rec_causal", "tirex_rec_causal"]:
        p = HERE / "cache_frn" / f"{name}.npz"
        if not p.exists():
            print("missing", name)
            continue
        z = np.load(p)
        o, lev = z["origins"], z["levels"].astype(float)
        use = test[(test >= o[0]) & (test <= o[-1])] if len(o) == 80 else np.concatenate([np.arange(e, e + 9) for e in WINDOWS[3:]])
        q = z["q"][use - o[0]][:, :, 1].astype(float)
        y = truth[:, use + 2].T
        at = lambda u: np.apply_along_axis(lambda v: np.interp(u, lev, v), -1, q)
        med, qr = at(0.5), at(rho)
        pin = np.maximum(rho * (y - qr), (rho - 1) * (y - qr)).sum() / y.sum()
        facts["forecast"][name] = {"wape": float(np.abs(med - y).sum() / y.sum()), "bias": float((med - y).sum() / y.sum()), "pinball": float(pin), "origins": len(use)}
        print(name, facts["forecast"][name], flush=True)
    for world in ["main", "fresh"]:
        d = HERE / ("cache_frn" if world == "main" else "cache_frn_fresh")
        w, c = np.load(d / "world.npz", allow_pickle=True), np.load(d / "causal.npz")
        early = c["rec"][39 - int(c["origins"][0])][:, :40]
        groups = {"volume": early.mean(1), "stockout": w["flags_h"][:, :40, 6:22].mean((1, 2)), "cv": w["truth"].std(1) / w["truth"].mean(1)}
        z = np.load(HERE / f"rev/roll_{world}.npz")
        cost = {k: z[k].astype(float).mean(1).sum(0) for k in ["scalar", "segments", "full", "full+segments"]}
        rng = np.random.default_rng(0)
        out = {"cheaper_series": {k: float((cost[k] < cost["scalar"]).mean()) for k in cost if k != "scalar"}}
        for g, v in groups.items():
            q = np.searchsorted(np.quantile(v, [0.25, 0.5, 0.75]), v)
            out[g] = []
            for i in range(4):
                idx = np.flatnonzero(q == i)
                b = idx[rng.integers(0, len(idx), (2000, len(idx)))]
                row = {}
                for k in cost:
                    if k != "scalar":
                        rel = 100 * (1 - cost[k][b].sum(1) / cost["scalar"][b].sum(1))
                        row[k] = [float(100 * (1 - cost[k][idx].sum() / cost["scalar"][idx].sum())), *np.quantile(rel, [0.025, 0.975]).tolist()]
                out[g].append(row)
        facts["types"][world] = out
    json.dump(facts, open(HERE / "rev/facts.json", "w"), indent=1)
    print("done")


if __name__ == "__main__":
    {"forecast": forecast, "report": report}[sys.argv[1]]()
