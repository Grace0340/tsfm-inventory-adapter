"""Per-series test costs of the lean adapter and the references, grouped by quartiles of volume and of
the stocked-out share (both over the days seen by tuning, as in the segment baseline).
Usage: FRN_CACHE=<cache> python frn_hetero.py <results_series.npz> <out.json>"""
import json
import sys

import numpy as np

from frn_common import CACHE

w = np.load(CACHE / "world.npz")
z = np.load(sys.argv[1])
names, test = list(z["names"]), z["test"]
pick = lambda p: test[next(i for i, n in enumerate(names) if n.startswith(p) or p in n)]
base = "chronos2_rec_cov"
rows = {"scalar": pick(f"{base} [rec] scalar ("), "segments": pick(f"{base} [rec] scalar by volume"),
        "pinball+tuned": pick(f"{base} adapter-pinball+tuned"), "lean": pick("lean (dropped") if any("lean" in n for n in names)
        else pick("without stockout+calendar+covariates"), "full": pick(f"{base} adapter[rec]")}
if len(sys.argv) > 3:
    # optional third file with the input ensemble of the same world and series
    ze = np.load(sys.argv[3])
    en = list(ze["names"])
    rows["ensemble"] = ze["test"][next(i for i, n in enumerate(en) if "ensemble[rec] full+lean per seed" in n)]
KEYS = [k for k in ["segments", "pinball+tuned", "lean", "full", "ensemble"] if k in rows]
T_END = 81
vol = w["recovered"][:, : T_END + 1].mean(1)
oos = w["flags_h"][..., 6:22].mean(-1)[:, : T_END + 1].mean(1)
truth = w["truth"]
cv = truth[:, : T_END + 1].std(1) / (truth[:, : T_END + 1].mean(1) + 1e-9)
rng = np.random.default_rng(0)
out = {"n": int(len(vol))}
for gname, x in [("volume", vol), ("oos share", oos), ("cv", cv)]:
    edges = np.quantile(x, [0.25, 0.5, 0.75])
    g = np.searchsorted(edges, x)
    res = []
    for q in range(4):
        m = g == q
        idx = np.flatnonzero(m)
        boot = rng.choice(idx, size=(2000, len(idx)))
        r = {"range": [float(x[m].min()), float(x[m].max())], "n": int(m.sum()), "scalar_cost": float(rows["scalar"][m].sum())}
        for k in KEYS:
            a, b = rows["scalar"], rows[k]
            rel = (a[boot].sum(1) - b[boot].sum(1)) / a[boot].sum(1)
            r[k] = [float((a[m].sum() - b[m].sum()) / a[m].sum()), float(np.quantile(rel, 0.025)), float(np.quantile(rel, 0.975))]
        res.append(r)
    out[gname] = res
    print(gname)
    for q, r in enumerate(res):
        print(f"  Q{q + 1} [{r['range'][0]:.3f},{r['range'][1]:.3f}] n={r['n']} scalar={r['scalar_cost']:.0f} "
              + " ".join(f"{k}={100 * r[k][0]:+.2f}[{100 * r[k][1]:+.2f},{100 * r[k][2]:+.2f}]" for k in KEYS))
out["share_series_lean_better"] = float((rows["lean"] < rows["scalar"]).mean())
out["share_series_lean_equal"] = float((rows["lean"] == rows["scalar"]).mean())
if "ensemble" in rows:
    out["share_series_ensemble_better"] = float((rows["ensemble"] < rows["scalar"]).mean())
print("share of series below the scalar: lean", out["share_series_lean_better"], "ensemble", out.get("share_series_ensemble_better"))
json.dump(out, open(sys.argv[2], "w"), indent=1)
