"""Tables of the results in rev3/: versions of PPO and issuing rule. Writes facts_variants.json as well."""
import json

import numpy as np

from make_tables import HERE, R3, cost as cost1, num, saving, table, th
from make_tables_further import PPO_WORLDS, S, SMALL, cost, ci, load, mark, pair, products, worst

facts = {}
TOBIT = ("main", "mis1", "mis2", "promo", "param")
P3 = "pool of 3"
sig = lambda v: "+" if v[1] > 0 else "-" if v[2] < 0 else "0"


def put(k, v):
    facts[k] = v
    print(k, json.dumps(v, default=lambda x: round(float(x), 3)))


def configurations():
    worlds, lines = ("main", "mis2", "param"), []
    tune = {w: {**np.load(R3 / f"tune_{w}.npz"), **{"combined": np.load(R3 / f"combined_{w}.npz")["combined"]}} for w in worlds}
    score = json.load(open(R3 / "selected.json"))["score"]
    for label, k in [("First configuration", "base"), ("Learning rate $3\\times10^{-4}$", "lr 3e-4"), ("Learning rate $3\\times10^{-3}$", "lr 3e-3"), ("128 hidden units", "width 128"),
                     ("600 iterations", "600 iterations"), ("Reward aligned with arrival", "aligned"), ("128 units and 600 iterations", "combined")]:
        test = [100 * (tune[w][k].astype(float).mean(1).sum() / tune[w]["base"].astype(float).mean(1).sum() - 1) for w in worlds]
        put(f"config {k}", [100 * (score[k] - 1), *test, float(np.mean(test))])
        lines.append(f"{label} & " + ("ref." if k == "base" else num(100 * (score[k] - 1))) + " & " + " & ".join("ref." if k == "base" else num(x) for x in (*test, np.mean(test))) + " \\\\")
    table("tab_ppotune.tex", "tab:ppotune",
          "ppotune",
          "lrrrrr", " & Validation & \\multicolumn{4}{c}{Test} \\\\\n\\cmidrule{3-6}\nConfiguration & Mean & Main & Day-specific, strong & Parametric & Mean \\\\", lines, size=SMALL["size"])


VERSIONS = ("PPO, first", "PPO, all", "PPO")


def both_versions():
    """First configuration, selected one with the reward unit over all origins, selected one with the unit of the training episodes."""
    lines = []

    def row(label, c, ids, tag=""):
        a = [saving(c["scalar"].sum(0), c[m].sum(0))[0] for m in VERSIONS]
        v = [pair(c[m], c[S], ids) for m in VERSIONS]
        short = label.replace("Promotion-dep.\\ profiles", "Promotion-dep.").replace("Stochastic substitution", "Substitution").replace("unused series", "series")
        lines.append(f"{short} & {' & '.join(num(x) for x in a)} & {' & '.join(ci(x) for x in v)} \\\\")
        put(f"row {tag}{label}", {"savings": a, "worst": [worst(c["scalar"], c[m]) for m in (*VERSIONS, S)], "DFA-S vs PPO, products": v,
                             "DFA-S vs PPO, series": [saving(c[m].sum(0), c[S].sum(0)) for m in VERSIONS],
                             "without window 1": [pair(c[m][1:], c[S][1:], ids) for m in VERSIONS], "windows PPO cheaper": int((c["PPO"].sum(1) < c[S].sum(1)).sum()),
                             "windows PPO above scalar": int((c["PPO"].sum(1) > c["scalar"].sum(1)).sum()),
                             "selected over first": [pair(c["PPO, first"], c[m], ids) for m in ("PPO, all", "PPO")], "training over all": pair(c["PPO, all"], c["PPO"], ids),
                             "by window": (100 * (1 - c["PPO"].sum(1) / c["scalar"].sum(1))).tolist()})

    lines.append("\\multicolumn{7}{@{}l}{\\emph{Profile method (default)}}\\\\")
    for label, w in PPO_WORLDS:
        c = {m: cost1(f"base_{w}", m) for m in ("scalar", *VERSIONS)} | {S: cost1(w, S)}
        row(label, c, products(w))
        pool, state = cost1(f"pool_{w}", P3), cost(f"policies_{w}", "state")
        put(f"other {label}", {"pool vs PPO, series": saving(c["PPO"].sum(0), pool.sum(0)), "pool vs PPO, products": pair(c["PPO"], pool, products(w)),
                               "state above PPO": 100 * (state.sum() / c["PPO"].sum() - 1), "DFA-S vs state": pair(state, c[S], products(w))})
    c = {m: np.concatenate([cost(f"confirm_{p}", m) for p in range(3)], 1) for m in ("scalar", *VERSIONS, S, P3)}
    ids = np.concatenate([load(f"confirm_{p}")["keys"][:, 1] for p in range(3)])
    row("30,000 unused series", c, ids)
    put("pool vs PPO, confirmation", pair(c["PPO"], c[P3], ids))
    lines.append("\\midrule\n\\multicolumn{7}{@{}l}{\\emph{Censored regression}}\\\\")
    for label, w in [x for x in PPO_WORLDS if x[1] in TOBIT]:
        row(label, {m: cost(f"ppo_{w}_tobit", m) for m in VERSIONS} | {m: cost1(f"{w}_tobit", m) for m in ("scalar", S)}, products(w), "censored, ")
    table("tab_ppoboth.tex", "tab:ppoboth",
          "ppoboth",
          "lrrrrrr", " & \\multicolumn{3}{c}{Saving of PPO} & \\multicolumn{3}{c}{Saving of DFA-S over PPO} \\\\\n\\cmidrule{2-4}\\cmidrule{5-7}\nWorld & First & All & Train & First & All & Train \\\\", lines, size=SMALL["size"], sep=0.8)


def lifo():
    lines, cols = [], []
    for w in ("main", "m5"):
        z = np.load(R3 / f"lifo_{w}.npz")
        x = {k: z[k].astype(float).mean(1) for k in z.files if k not in ("windows", "keys")}
        f = {k: cost1(f"pool_{w}" if k == P3 else w, k) for k in x}
        cols += [(f, products(w)), (x, products(w))]
        put(f"lifo {w}", {"cost of the scalar over fifo": x["scalar"].sum() / f["scalar"].sum(), "windows DFA-S below scalar": int((x[S].sum(1) < x["scalar"].sum(1)).sum()),
                          "DFA-S vs DFA": pair(x["full"], x[S], z["keys"][:, 1]), "pool vs DFA-S": pair(x[S], x[P3], z["keys"][:, 1]), "worst": {k: worst(x["scalar"], x[k]) for k in x}})
    lines.append("Global scalar (cost) & " + " & ".join(th(c["scalar"].sum()) for c, _ in cols) + " \\\\\n\\midrule")
    for label, k in [("Segment-wise scalar", "segments"), ("End-to-end policy", "direct"), ("DFA", "full"), ("DFA-S", S), ("Pool of three", P3)]:
        lines.append(f"{label} & " + " & ".join(ci(pair(c["scalar"], c[k], i)) for c, i in cols) + " \\\\")
    lines.append("\\midrule\nDFA-S over DFA & " + " & ".join(ci(pair(c["full"], c[S], i)) for c, i in cols) + " \\\\")
    table("tab_lifo.tex", "tab:lifo",
          "lifo",
          "lrrrr", " & \\multicolumn{2}{c}{Main world, $M=3$} & \\multicolumn{2}{c}{Shelf life $M=5$} \\\\\n\\cmidrule{2-3}\\cmidrule{4-5}\nPolicy & Oldest first & Newest first & Oldest first & Newest first \\\\", lines, **SMALL)


def spo():
    for label, w in PPO_WORLDS:
        a, b, r = (cost1(f"base_{w}", m) for m in ("SPO+", "SPO+ held", "scalar"))
        put(f"spo {label}", {"daily": 100 * (1 - a.sum() / r.sum()), "held": 100 * (1 - b.sum() / r.sum()), "held over daily": pair(a, b, products(w))})


if __name__ == "__main__":
    configurations(), both_versions(), lifo(), spo()
    json.dump(facts, open(HERE / "facts_variants.json", "w"), indent=1, default=float)
