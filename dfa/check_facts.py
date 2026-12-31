"""Additional checks: continuous run, clustered intervals,
disagreement of the members, controls for the pool of three. Writes check_facts.json and tab_checks.tex."""
import json

import numpy as np

from make_tables import RES, ci, cost, num, saving, table

S, E, P3 = "full+segments", "full+lean (DFA-E)", "pool of 3"
SETTINGS = ["main", "fresh", "oos10", "oos30", "m2", "m5", "waste025", "waste100", "lead1", "lead3", "mis1", "mis2", "peak", "promo", "subst", "param", "year"]
KEYS = np.load(RES / "keys.npz")
keys = lambda w: KEYS[w] if w in KEYS.files else KEYS["main"]
sig = lambda v: "+" if v[1] > 0 else "-" if v[2] < 0 else "0"
out = {}


def put(k, v):
    out[k] = v
    print(k, json.dumps(v, default=lambda x: round(float(x), 3)))


def clustered(ref, x, ids):
    """Saving (%) with a 95% interval; whole clusters are resampled, 2,000 draws."""
    g = np.unique(ids, return_inverse=True)[1].ravel()
    a, b = np.bincount(g, ref), np.bincount(g, x)
    draws = np.random.default_rng(0).integers(0, len(a), size=(2000, len(a)))
    r = 1 - b[draws].sum(1) / a[draws].sum(1)
    return (100 * (1 - x.sum() / ref.sum()), *(100 * np.quantile(r, [0.025, 0.975])))


put("clusters", {w: [len(np.unique(keys(w)[:, j])) for j in (0, 1)] for w in ("main", "fresh", "year")})
flips = []
for tag, j in (("store", 0), ("product", 1)):
    res = {}
    for w in SETTINGS:
        rows = {"scalar": (cost(w, "scalar"), cost(w, S)), "DFA": (cost(w, "full"), cost(w, S)), "pool": (cost(w, S), cost(f"pool_{w}", P3))}
        if (RES / f"roll_base_{w}.npz").exists():
            rows["PPO"] = (cost(f"base_{w}", "PPO"), cost(f"base_{w}", S))
        res[w] = {}
        for k, (a, b) in rows.items():
            a, b = a.sum(0), b.sum(0)
            res[w][k] = clustered(a, b, keys(w)[:, j])
            if sig(res[w][k]) != sig(saving(a, b)):
                flips.append((tag, w, k, saving(a, b), res[w][k]))
    put(f"clustered by {tag}", res)
    put(f"width ratio {tag}", [float(np.median([(res[w][k][2] - res[w][k][1]) / np.subtract(*saving({"scalar": cost(w, "scalar"), "DFA": cost(w, "full")}[k].sum(0), cost(w, S).sum(0))[:0:-1]) for w in SETTINGS])) for k in ("scalar", "DFA")])
put("significance changes", flips)

C = {w: {k: v.astype(np.float64) for k, v in np.load(RES / f"continuous_{w}.npz").items() if v.ndim == 2} for w in SETTINGS if w != "year"}
cs = lambda w, m, ref: saving(C[w][ref].sum(0), C[w][m].sum(0))
put("continuous vs scalar", {w: {m: cs(w, m, "scalar")[0] for m in C[w] if m != "scalar"} for w in C})
for name, m, ref in (("DFA-S vs scalar", S, "scalar"), ("DFA-S vs DFA", S, "full"), ("DFA-S vs DFA-E", S, E), ("pool vs DFA-S", P3, S), ("DFA-S vs E2E", S, "direct")):
    r = {w: cs(w, m, ref) for w in C}
    put(f"continuous {name}", r)
    put(f"continuous {name}, signs", {t: [w for w in r if sig(r[w]) == t] for t in "+0-"})
put("continuous windows below scalar", sum(int((C[w][S].sum(1) > C[w]["scalar"].sum(1)).sum()) for w in C))
put("continuous cost per series-day / episode cost per series-day, main", {m: float(C["main"][m].sum() / 54 / (cost("main", m).sum() / 18 / 7)) for m in ("scalar", "full", S)})

Z = {w: np.load(RES / f"continuous_{w}.npz") for w in C}
pairs = [str(p) for p in Z["main"]["pairs"]]
for k in ("corr", "gap"):
    put(k, {p: [float(min(Z[w][k][i] for w in Z)), float(max(Z[w][k][i] for w in Z))] for i, p in enumerate(pairs)})

put("weight controls", {w: {k: 100 * (1 - cost(f"weight_{w}", k).sum() / cost(w, "scalar").sum()) for k in (S, "two thirds", "two seeds", P3)} for w in SETTINGS})
for a, b in (("two thirds", S), (P3, "two thirds"), (P3, "two seeds"), ("two seeds", "two thirds")):
    r = {w: saving(cost(f"weight_{w}", b).sum(0), cost(f"weight_{w}", a).sum(0)) for w in SETTINGS}
    put(f"{a} vs {b}", r)
    put(f"{a} vs {b}, signs", {t: sum(sig(v) == t for v in r.values()) for t in "+0-"})
tot = {w: {k: cost(f"weight_{w}", k).sum() for k in (S, "two thirds", P3)} for w in SETTINGS}
put("share of the pool gain from the weight", {w: float((t[S] - t["two thirds"]) / (t[S] - t[P3])) for w, t in tot.items()})
# ---- counts quoted in the text, with resampled series and with resampled products ---------------------
BASE = [w for w in SETTINGS if (RES / f"roll_base_{w}.npz").exists()]
c = lambda r, m: cost(r, m).sum(0)


def count(name, rows):
    a, b = ({t: [k for k, (r, x, w) in rows.items() if sig(f(r, x, w)) == t] for t in "+0-"} for f in (lambda r, x, w: saving(r, x), lambda r, x, w: clustered(r, x, keys(w)[:, 1])))
    put(f"count {name}", {"series": [len(a[t]) for t in "+0-"], "product": [len(b[t]) for t in "+0-"], "changed": [k for t in "+0-" for k in a[t] if k not in b[t]]})


count("DFA-S vs E2E", {w: (c(w, "direct"), c(w, S), w) for w in SETTINGS})
count("DFA-S vs DFA-E", {w: (c(w, E), c(w, S), w) for w in SETTINGS})
count("DFA-S vs DFA", {w: (c(w, "full"), c(w, S), w) for w in SETTINGS})
count("DFA-S vs PPO", {w: (c("base_" + w, "PPO"), c("base_" + w, S), w) for w in BASE})
count("realised weight vs DFA-S", {w: (c(w, S), c("pool_" + w, "realised weight"), w) for w in SETTINGS})
count("pool vs DFA-S", {w: (c(w, S), c("pool_" + w, P3), w) for w in SETTINGS})
count("pool vs PPO", {w: (c("base_" + w, "PPO"), c("pool_" + w, P3), w) for w in BASE})
count("DFA-S vs scalar, windows", {f"{w}{i}": (cost(w, "scalar")[i], cost(w, S)[i], w) for w in SETTINGS for i in range(len(cost(w, S)))})
count("DFA vs DFA-lean, windows", {f"{w}{i}": (cost(w, "lean")[i], cost(w, "full")[i], w) for w in ("main", "fresh", "mis1", "mis2", "peak", "promo", "param") for i in range(6)})
fm = [(m, t) for m in ("chronos2", "timesfm", "tirex") for t in ("", "_fresh", "_param")]
count("foundation models, DFA-S vs DFA", {m + t: (c(f"fm_{m}{t}", "full"), c(f"fm_{m}{t}", S), t[1:] or "main") for m, t in fm})
count("foundation models, DFA-S vs DFA-E", {m + t: (c(f"fm_{m}{t}", E), c(f"fm_{m}{t}", S), t[1:] or "main") for m, t in fm})
put("DFA-S vs DFA-E, windows 4-6", {w: saving(cost(w, E)[3:].sum(0), cost(w, S)[3:].sum(0)) for w in ("main", "fresh")})
low = {w: {m: float((100 * (1 - cost("weight_" + w, m).sum(1) / cost("weight_" + w, "scalar").sum(1))).min()) for m in (S, "two thirds", P3)} for w in SETTINGS}
put("worst window better with two thirds", sum(d["two thirds"] > d[S] for d in low.values()))
json.dump(out, open("check_facts.json", "w"), indent=1, default=float)

# ---- appendix table -----------------------------------------------------------------------------------
blocks = [("Same demand model as the recovery estimator", [("Main", "main"), ("Fresh sample", "fresh"), ("10\\% stocked out", "oos10"), ("30\\% stocked out", "oos30"),
           ("Shelf life $M=2$", "m2"), ("Shelf life $M=5$", "m5"), ("Waste $c_w=0.25$", "waste025"), ("Waste $c_w=1.0$", "waste100"),
           ("Lead time $L=1$", "lead1"), ("Lead time $L=3$", "lead3")]),
          ("Demand that the recovery estimator does not match", [("Day-spec., mild", "mis1"), ("Day-spec., strong", "mis2"), ("Shifted peaks", "peak"),
           ("Promotion-dep.", "promo"), ("Substitution", "subst"), ("Parametric", "param"), ("430 days", "year")])]
P, lines = out["clustered by product"], []
for i, (title, items) in enumerate(blocks):
    lines.append(("\\midrule\n" if i else "") + f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{title}}}}}\\\\")
    for label, w in items:
        cont = [num(cs(w, S, "scalar")[0]), ci(cs(w, S, "full"))] if w in C else ["--", "--"]
        lines.append(f"{label} & {ci(P[w]['scalar'])} & {ci(P[w]['DFA'])} & {ci(P[w]['PPO']) if 'PPO' in P[w] else '--'} & {cont[0]} & {cont[1]} \\\\")
table("tab_checks.tex", "tab:checks",
      "checks",
      "lrrrrr", " & \\multicolumn{3}{c}{Products resampled} & \\multicolumn{2}{c}{Continuous run} \\\\\n\\cmidrule{2-4}\\cmidrule{5-6}\nSetting & Scalar & DFA & PPO & Scalar & DFA \\\\",
      lines, size="\\fontsize{7}{8.8}\\selectfont", sep=1)
