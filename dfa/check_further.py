"""Analysis of the results in rev2/. Writes check_further.json; prints what is there."""
import json
from pathlib import Path

import numpy as np

from check_windows import KEYS, MAIN17, PPO, R, keys, saving, windows

R2 = R.parent / "rev2"
out = {}
sign = lambda x: "+" if x[1] > 0 else "-" if x[2] < 0 else "0"
fmt = lambda x: f"{x[0]:6.2f} [{x[1]:6.2f},{x[2]:6.2f}]"


def npz(path):
    """Result file as a dict; PPO is the configuration selected on the validation episodes (rev3/)."""
    if not path.exists():
        return None
    r = dict(np.load(path))
    if "PPO" in r:
        name = path.stem.replace("roll_base_", "").replace("confirm_", "confirm").replace("ppo_", "")
        r["PPO"] = np.load(R2.parent / "rev3" / f"unit_{name}.npz")["PPO tuned"]
    return r


def cost(z, k):
    x = z[k].astype(float)
    return x.mean(1) if x.ndim == 3 else x


def compare(a, b, k):
    """Saving of b over a: series and product intervals, windows in which b is cheaper."""
    d = b.sum(1) < a.sum(1)
    return {"series": saving(a, b), "product": saving(a, b, k[:, 1]), "windows": [int(d.sum()), len(d)],
            "worst": float((100 * (1 - b.sum(1) / a.sum(1))).min())}


def show(title, r):
    print(f"  {title:44s} {fmt(r['series'])}  p{fmt(r['product'])}  {r['windows'][0]}/{r['windows'][1]} worst {r['worst']:.2f}")


def counts(part, name):
    for u in ("series", "product"):
        s = [sign(r[name][u]) for r in part.values() if name in r]
        print(f"  {name:36s} {u:8s} cheaper {s.count('+')}, tied {s.count('0')}, dearer {s.count('-')} of {len(s)}")


# ---------------------------------------------------------------- 
parts = [npz(R2 / f"confirm_{p}.npz") for p in range(3)]
parts = [p for p in parts if p is not None]
if parts:
    print(f"confirmation, {len(parts)} samples")
    k = np.concatenate([p["keys"] for p in parts])
    c = {m: np.concatenate([cost(p, m) for p in parts], 1) for m in parts[0] if m not in ("windows", "keys")}
    pairs = [("scalar", m) for m in c if m != "scalar"] + [(m, "full+segments") for m in c if m not in ("scalar", "full+segments")] + [("two thirds", "pool of 3"), ("PPO", "pool of 3"), ("full", "pool of 3")]
    out["confirm"] = {f"{b} vs {a}": compare(c[a], c[b], k) for a, b in pairs}
    out["confirm"]["totals"] = {m: float(x.sum()) for m, x in c.items()}
    out["confirm"]["products"] = len(np.unique(k[:, 1]))
    out["confirm"]["by window vs scalar"] = {m: (100 * (1 - x.sum(1) / c["scalar"].sum(1))).tolist() for m, x in c.items()}
    out["confirm"]["by sample"] = {f"{b} vs {a}": [saving(cost(p, a), cost(p, b)) for p in parts] for a, b in pairs}
    seeds = {m: np.sum([p[m].astype(float).sum((0, 2)) for p in parts], 0) for m in c}
    out["confirm"]["seed sd"] = {m: float(x.std()) for m, x in seeds.items()}
    out["confirm"]["windows as units"] = {f"{b} vs {a}": windows(c[a], c[b]) for a, b in pairs}
    new = ~np.isin(k[:, 1], KEYS["main"][:, 1])
    out["confirm"]["series of new products"] = int(new.sum())
    out["confirm"]["new products"] = {f"{b} vs {a}": compare(c[a][:, new], c[b][:, new], k[new]) for a, b in [("scalar", "full+segments"), ("full", "full+segments"), ("full+segments", "pool of 3")]}
    for n, r in out["confirm"].items():
        if isinstance(r, dict) and "series" in r:
            show(n, r)
    print("  by window", {m: np.round(x, 2).tolist() for m, x in out["confirm"]["by window vs scalar"].items()})
    print("  new products", out["confirm"]["series of new products"], {n: fmt(r["series"]) for n, r in out["confirm"]["new products"].items()})

# ---------------------------------------------------------------- 
for stem, title in [("rescore", "controls"), ("rescore_runoff", "run-off, stored targets")]:
    part = {}
    for w in MAIN17:
        z = npz(R2 / f"{stem}_{w}.npz")
        if z is None:
            continue
        c = {m: cost(z, m) for m in z if m != "windows"}
        part[w] = {f"{m} vs scalar": compare(c["scalar"], x, keys(w)) for m, x in c.items() if m != "scalar"} | {
            f"{m} vs DFA-S": compare(c["full+segments"], x, keys(w)) for m, x in c.items() if m != "full+segments"} | {
            "pool vs two thirds": compare(c["two thirds"], c["pool of 3"], keys(w)), "DFA vs direct": compare(c["direct"], c["full"], keys(w))}
    if part:
        out[stem] = part
        print(f"\n{title}: saving over the scalar, %")
        names = ["full", "full+segments", "full+scalar", "two thirds", "two thirds, scalar", "direct", "direct+segments", "direct+scalar", "full+direct", "pool of 3"]
        print("  " + " ".join(f"{n[:13]:>13s}" for n in ["", *names]))
        for w, r in part.items():
            print("  " + f"{w:>13s} " + " ".join(f"{r[n + ' vs scalar']['series'][0]:13.2f}" for n in names))
        for n in [*(f"{m} vs DFA-S" for m in names if m != "full+segments"), "scalar vs DFA-S", "pool vs two thirds", "DFA vs direct"]:
            counts(part, n)

for w in ("main", "m5"):
    z = npz(R2 / f"runoff_{w}.npz")
    if z is not None:
        c = {m: cost(z, m) for m in z if m not in ("windows", "keys")}
        out[f"runoff fit {w}"] = r = {f"{m} vs scalar": compare(c["scalar"], x, z["keys"]) for m, x in c.items() if m != "scalar"} | {
            f"DFA-S vs {m}": compare(c[m], c["full+segments"], z["keys"]) for m in c if m not in ("scalar", "full+segments")}
        print(f"\nfitted with run-off, {w}")
        [show(n, x) for n, x in r.items()]

# ---------------------------------------------------------------- 
part = {}
for w in PPO:
    z, a, b = npz(R2 / f"policies_{w}.npz"), np.load(R / f"roll_{w}.npz"), npz(R / f"roll_base_{w}.npz")
    if z is not None:
        c = {"direct all": cost(z, "direct all"), "state": cost(z, "state"), "PPO": cost(b, "PPO"), **{m: cost(a, m) for m in ("scalar", "full", "direct", "full+segments")}}
        part[w] = {f"{m} vs scalar": compare(c["scalar"], x, keys(w)) for m, x in c.items() if m != "scalar"} | {
            f"DFA-S vs {m}": compare(c[m], c["full+segments"], keys(w)) for m in c if m not in ("scalar", "full+segments")} | {
            "state vs PPO": compare(c["PPO"], c["state"], keys(w)), "DFA vs direct all": compare(c["direct all"], c["full"], keys(w)), "direct all vs direct": compare(c["direct"], c["direct all"], keys(w))}
if part:
    out["policies"] = part
    print("\nstronger learned policies")
    for w, r in part.items():
        print(f" {w}")
        [show(n, x) for n, x in r.items()]
    [counts(part, n) for n in next(iter(part.values()))]
part = {}
for w in ["main", "mis1", "mis2", "promo", "param", "peak", "subst", "oos30", "year"]:
    a = npz(R / f"roll_{w}_tobit.npz") if w in ("main", "mis1", "mis2", "promo", "param") else npz(R2 / f"roll_{w}_tobit.npz")
    if a is None:
        continue
    c = {m: cost(a, m) for m in ("scalar", "segments", "full", "direct", "full+segments", "pinball tuned") if m in a}
    z, q, old = npz(R2 / f"ppo_{w}_tobit.npz"), npz(R2 / f"classic_{w}_tobit.npz"), np.load(R / f"roll_{w}.npz")
    if z is not None:
        c |= {m: cost(z, m) for m in ("PPO", "state", "direct all")}
    if q is not None:
        c |= {m: cost(q, m) for m in q if "|" not in m}
    part[w] = {f"{m} vs scalar": compare(c["scalar"], x, keys(w)) for m, x in c.items() if m != "scalar"} | {
        f"DFA-S vs {m}": compare(c[m], c["full+segments"], keys(w)) for m in c if m not in ("scalar", "full+segments")} | {
        "tobit vs profile, scalar": compare(cost(old, "scalar"), c["scalar"], keys(w)), "tobit vs profile, DFA-S": compare(cost(old, "full+segments"), c["full+segments"], keys(w))}
out["tobit"] = part
print("\ncensored regression")
for w, r in part.items():
    print(f" {w}")
    [show(n, x) for n, x in r.items()]

# ---------------------------------------------------------------- 
part = {}
for w in ("main", "mis2", "param"):
    for rec in ("profile", "tobit"):
        z = {p: npz(R2 / f"loop_{w}_{p}_{rec}.npz") for p in ("scalar", "full", "full+segments")}
        if z["scalar"] is None:
            continue
        part[f"{w} {rec}"] = r = {}
        for p, x in z.items():
            if x is not None:
                j = json.load(open(R2 / f"loop_{w}_{p}_{rec}.json"))
                r[p] = {"total": float(x["cost"].astype(float).sum()), "by window": x["cost"].astype(float).sum(1).tolist(), "stocked_out": j["stocked_out_hours"], "bias": [b[0] for b in j["recovery_bias_wape_28d"]],
                        "lost": sum(j["lost"]) / sum(j["demand"]), "waste": sum(j["waste"]) / sum(j["demand"])}
        g = z["scalar"]["cost"].astype(float)
        for p in ("full", "full+segments"):
            if z[p] is not None:
                r[f"{p} vs scalar"] = compare(g, z[p]["cost"].astype(float), keys(w))
        if z["full"] is not None and z["full+segments"] is not None:
            r["DFA-S vs DFA"] = compare(z["full"]["cost"].astype(float), z["full+segments"]["cost"].astype(float), keys(w))
if part:
    out["loop"] = part
    print("\nclosed loop")
    for n, r in part.items():
        print(f" {n}")
        for p, x in r.items():
            show(p, x) if "series" in x else print(f"  {p:14s} {x['total']:9.0f} stocked-out {np.round(x['stocked_out'], 3).tolist()} bias {np.round(x['bias'], 3).tolist()} lost {x['lost']:.3f} waste {x['waste']:.3f}")

# ---------------------------------------------------------------- 
part = {}
for w in MAIN17:
    z = npz(R2 / f"classic_{w}.npz")
    if z is not None:
        a = np.load(R / f"roll_{w}.npz")
        c = {m: cost(z, m) for m in z if "|" not in m}
        part[w] = {f"{m} vs scalar": compare(cost(a, "scalar"), x, keys(w)) for m, x in c.items()} | {f"DFA-S vs {m}": compare(x, cost(a, "full+segments"), keys(w)) for m, x in c.items()}
if part:
    out["classic"] = part
    print("\nclassical rules: saving over the scalar, %")
    names = [n for n in next(iter(part.values())) if n.endswith("vs scalar")]
    for w, r in part.items():
        print(f"  {w:9s}", {n[:-10]: round(r[n]["series"][0], 2) for n in names}, "DFA-S vs projected level", fmt(r["DFA-S vs projected level"]["series"]))
    [counts(part, n) for n in next(iter(part.values()))]

# ---------------------------------------------------------------- 
if (R2 / "bound.json").exists():
    out["bound"] = json.load(open(R2 / "bound.json"))
    print("\n", json.dumps(out["bound"], indent=1))
part = {}
for w in ("main", "fresh", "param"):
    z, a = npz(R2 / f"roll_lgbm_{w}.npz"), np.load(R / f"roll_{w}.npz")
    if z is not None:
        part[w] = {f"Chronos-2 vs LightGBM, {m}": compare(cost(z, m), cost(a, m), keys(w)) for m in ("scalar", "full", "full+segments")} | {
            f"LightGBM {m} vs its scalar": compare(cost(z, "scalar"), cost(z, m), keys(w)) for m in ("full", "full+segments")} | {
            "LightGBM DFA vs direct": compare(cost(z, "direct"), cost(z, "full"), keys(w))}
if part:
    out["lgbm"] = part
    print("\nLightGBM")
    for w, r in part.items():
        print(f" {w}")
        [show(n, x) for n, x in r.items()]
z = npz(R2 / "roll_waste200.npz")
if z is not None:
    out["waste200"] = r = {f"{m} vs scalar": compare(cost(z, "scalar"), cost(z, m), keys("main")) for m in ("full", "full+segments", "direct")} | {"DFA-S vs DFA": compare(cost(z, "full"), cost(z, "full+segments"), keys("main"))}
    print("\nwaste cost 2")
    [show(n, x) for n, x in r.items()]
json.dump(out, open(Path(__file__).with_suffix(".json"), "w"), indent=1)
