"""Re-analyses of the stored per-series costs: windows as units, first window left out, clustered intervals of the continuous runs. Writes check_windows.json."""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent / "rev"
KEYS = np.load(R / "keys.npz")
MAIN17 = ["main", "fresh", "oos10", "oos30", "m2", "m5", "waste025", "waste100", "lead1", "lead3", "mis1", "mis2", "peak", "promo", "subst", "param", "year"]
PPO = ["main", "fresh", "mis1", "mis2", "peak", "promo", "subst", "param", "year"]
T975 = {5: 2.571, 12: 2.179}
out = {}


def keys(world):
    k = KEYS[world] if world in KEYS.files else KEYS["main"]
    return k[:3000] if world == "year" else k


def load(name, method):
    if method == "PPO":                                                       # configuration selected on the validation episodes
        return np.load(R.parent / "rev3" / f"unit_{name[10:]}.npz")["PPO tuned"].astype(float).mean(1)
    return np.load(R / f"{name}.npz")[method].astype(float).mean(1)          # (windows, series), seed mean


def saving(a, b, group=None, n=2000):
    """Saving of b over a in %, 95% interval; series or whole groups resampled in pairs."""
    a, b = np.atleast_2d(a).sum(0), np.atleast_2d(b).sum(0)
    if group is not None:
        g = np.unique(group, return_inverse=True)[1]
        a, b = np.bincount(g, a), np.bincount(g, b)
    rng, x = np.random.default_rng(0), []
    for _ in range(n // 200):
        i = rng.integers(0, len(a), (200, len(a)))
        x.append(100 * (1 - b[i].sum(1) / a[i].sum(1)))
    return [100 * (1 - b.sum() / a.sum()), *np.quantile(np.concatenate(x), [0.025, 0.975])]


def both(a, b, world):
    return {"series": saving(a, b), "product": saving(a, b, keys(world)[:, 1])}


def windows(a, b):
    """Mean saving over windows with a t interval, windows as the units."""
    s = 100 * (1 - b.sum(1) / a.sum(1))
    h = T975[len(s) - 1] * s.std(ddof=1) / np.sqrt(len(s))
    return [s.mean(), s.mean() - h, s.mean() + h, int((s > 0).sum()), len(s)]


if __name__ == "__main__":
    for w in MAIN17:
        s, f, d = (load(f"roll_{w}", m) for m in ("scalar", "full", "full+segments"))
        out.setdefault("windows as units", {})[w] = {"vs scalar": windows(s, d), "vs DFA": windows(f, d)}
        out.setdefault("without window 1", {}).setdefault(w, {})["vs DFA"] = [both(f[:1], d[:1], w), both(f[1:], d[1:], w)]
        if w in PPO:
            p = load(f"roll_base_{w}", "PPO")
            out["windows as units"][w]["vs PPO"] = windows(p, d)
            out["without window 1"][w]["vs PPO"] = [both(p[:1], d[:1], w), both(p[1:], d[1:], w)]
        if w != "year":
            c = np.load(R / f"continuous_{w}.npz")
            out.setdefault("continuous", {})[w] = {k: both(c[m].astype(float), c["full+segments"].astype(float), w) for k, m in (("vs scalar", "scalar"), ("vs DFA", "full"), ("vs direct", "direct"))}
    for w in ["main", "mis1", "mis2", "promo", "param"]:
        c = {m: load(f"roll_{w}_tobit", m) for m in ("scalar", "full", "direct", "full+segments", "full+lean+direct", "lean")}
        out.setdefault("tobit", {})[w] = {f"DFA-S vs {m}": both(c[m], c["full+segments"], w) for m in c if m != "full+segments"} | {
            f"{m} vs scalar": both(c["scalar"], c[m], w) for m in c if m != "scalar"}
    for m in ["chronos2", "timesfm", "tirex"]:
        for w in ["main", "fresh", "param"]:
            c = {k: load(f"roll_fm_{m}" + ("" if w == "main" else f"_{w}"), k) for k in ("scalar", "full", "direct", "full+segments")}
            out.setdefault("fm", {})[f"{m} {w}"] = {"direct vs scalar": both(c["scalar"], c["direct"], w), "DFA vs direct": both(c["direct"], c["full"], w), "DFA-S vs direct": both(c["direct"], c["full+segments"], w)}
    ma, ch = {m: load("roll_context_ma", m) for m in ("scalar", "full", "full+segments", "direct")}, {m: load("roll_main", m) for m in ("scalar", "full", "full+segments")}
    out["chronos over moving average"] = {m: both(ma[m], ch[m], "main") for m in ch} | {"best against best": both(ma["full"], ch["full+segments"], "main")}
    json.dump(out, open(Path(__file__).with_suffix(".json"), "w"), indent=1)
    sign = lambda x: "+" if x[1] > 0 else "-" if x[2] < 0 else "0"
    fmt = lambda x: f"{x[0]:6.2f} [{x[1]:6.2f},{x[2]:6.2f}]"
    print("windows as units"); [print(f"  {w:9s}", {k: [round(x, 2) for x in v] for k, v in r.items()}) for w, r in out["windows as units"].items()]
    for k in ("vs scalar", "vs DFA", "vs PPO"):
        print("  signs", k, [sign(r[k]) for r in out["windows as units"].values() if k in r])
    print("window 1 | windows 2 to last"); [print(f"  {w:9s} {k}", *(f"{fmt(x['series'])} p{fmt(x['product'])}" for x in v)) for w, r in out["without window 1"].items() for k, v in r.items()]
    print("continuous"); [print(f"  {w:9s} {k:10s} {fmt(v['series'])} p{fmt(v['product'])}") for w, r in out["continuous"].items() for k, v in r.items()]
    for part in ("tobit", "fm"):
        print(part); [print(f"  {w:14s} {k:28s} {fmt(v['series'])} p{fmt(v['product'])}") for w, r in out[part].items() for k, v in r.items()]
    print("chronos over moving average", {k: fmt(v["series"]) for k, v in out["chronos over moving average"].items()})
