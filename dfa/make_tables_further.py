"""Tables of the results in rev2/ and the further numbers quoted in the text (facts_further.json)."""
import json
from functools import lru_cache

import numpy as np

from make_tables import HERE, R3, RES, ci, num, saving, table, th
from make_tables import cost as cost1

R2 = RES.parent / "rev2"
S = "full+segments"
KEYS = np.load(RES / "keys.npz")
SMALL = dict(size="\\fontsize{7}{8.8}\\selectfont", sep=1.5)
FIRST = [("Main", "main"), ("Fresh sample", "fresh"), ("10\\% stocked-out hours", "oos10"), ("30\\% stocked-out hours", "oos30"), ("Shelf life $M=2$", "m2"), ("Shelf life $M=5$", "m5"),
         ("Waste cost $c_w=0.25$", "waste025"), ("Waste cost $c_w=1.0$", "waste100"), ("Lead time $L=1$", "lead1"), ("Lead time $L=3$", "lead3")]
SECOND = [("Day-specific, mild", "mis1"), ("Day-specific, strong", "mis2"), ("Shifted peaks", "peak"), ("Promotion-dep.\\ profiles", "promo"), ("Stochastic substitution", "subst"),
          ("Parametric demand", "param"), ("Parametric, 430 days", "year")]
PPO_WORLDS = FIRST[:2] + SECOND
facts = {}


@lru_cache(None)
def load(name):
    z = np.load(R2 / f"{name}.npz")
    r = {k: z[k] for k in z.files}
    if name.startswith(("confirm_", "ppo_")):          # versions of PPO as in make_tables.runs
        w = name.replace("confirm_", "confirm").replace("ppo_", "")
        r["PPO, first"], r["PPO"], r["PPO, all"] = r["PPO"], np.load(R3 / f"unit_{w}.npz")["PPO tuned"], np.load(R3 / f"final_{w}.npz")["PPO tuned"]
    return r


def cost(name, m):
    x = load(name)[m].astype(np.float64)
    return x.mean(1) if x.ndim == 3 else x


def products(w):
    return (KEYS[w] if w in KEYS.files else KEYS["main"])[:, 1]


def clustered(ref, x, ids):
    g = np.unique(ids, return_inverse=True)[1].ravel()
    a, b = np.bincount(g, ref), np.bincount(g, x)
    d = np.random.default_rng(0).integers(0, len(a), size=(2000, len(a)))
    return (100 * (1 - x.sum() / ref.sum()), *(100 * np.quantile(1 - b[d].sum(1) / a[d].sum(1), [0.025, 0.975])))


pair = lambda a, b, ids: clustered(a.sum(0), b.sum(0), ids[: a.shape[1]])
worst = lambda a, b: float((100 * (1 - b.sum(1) / a.sum(1))).min())
mark = lambda v: num(v[0]) + ("" if v[1] <= 0 <= v[2] else "$^{*}$")
section = lambda title, n, first: ("" if first else "\\midrule\n") + f"\\multicolumn{{{n}}}{{@{{}}l}}{{\\emph{{{title}}}}}\\\\"
T1, T2 = "Same demand model as the recovery estimator", "Demand that the recovery estimator does not match"


def confirmation():
    c = {m: np.concatenate([cost(f"confirm_{p}", m) for p in range(3)], 1) for m in load("confirm_0") if m not in ("windows", "keys", "PPO, first", "PPO, all")}
    ids = np.concatenate([load(f"confirm_{p}")["keys"][:, 1] for p in range(3)])
    lines = []
    for r in [("Segment-wise scalar", "segments"), ("End-to-end policy", "direct"), ("End-to-end, all 20 features", "direct all"), ("State policy", "state"), ("PPO", "PPO"), ("DFA", "full"), None,
              ("DFA-S", S), ("DFA + global scalar", "full+scalar"), ("DFA-S, weight 2/3 for DFA", "two thirds"), ("Pool of three", "pool of 3")]:
        if r is None:
            lines.append("\\midrule")
            continue
        label, m = r
        a, b = pair(c["scalar"], c[m], ids), pair(c[m], c[S], ids)
        wins = int((c[S].sum(1) < c[m].sum(1)).sum())
        lines.append(f"{label} & {ci(a)} & {num(worst(c['scalar'], c[m]))} & {'ref. & --' if m == S else ci(b) + f' & {wins} of 6'} \\\\")
    table("tab_confirm.tex", "tab:confirm",
          "confirm",
          "lrrrr", "Policy & Saving over scalar & Worst & DFA-S vs.\\ policy & Windows \\\\", lines, **SMALL)


def state_policies():
    lines = [section("Profile method (default)", 8, True)]
    for tobit in (False, True):
        if tobit:
            lines.append(section("Censored regression", 8, False))
        for label, w in (PPO_WORLDS if not tobit else [x for x in PPO_WORLDS if x[1] in ("main", "mis1", "mis2", "promo", "param")]):
            z = f"ppo_{w}_tobit" if tobit else f"policies_{w}"
            base = f"{w}_tobit" if tobit else w
            c = {"PPO": cost(z, "PPO") if tobit else cost1(f"base_{w}", "PPO"), "state": cost(z, "state"), "all": cost(z, "direct all"), S: cost1(base, S), "scalar": cost1(base, "scalar")}
            ids = products(w)
            lines.append(f"{label} & " + " & ".join(num(saving(c["scalar"].sum(0), c[m].sum(0))[0]) for m in (S, "PPO", "state", "all")) + " & " + " & ".join(ci(pair(c[m], c[S], ids)) for m in ("PPO", "state")) + f" & {mark(pair(c['all'], c[S], ids))} \\\\")
    table("tab_state.tex", "tab:state",
          "state",
          "lrrrrrrr", " & \\multicolumn{4}{c}{Saving over the global scalar} & \\multicolumn{3}{c}{Saving of DFA-S over} \\\\\n\\cmidrule{2-5}\\cmidrule{6-8}\nWorld & DFA-S & PPO & State & E2E-20 & PPO & State policy & E2E-20 \\\\", lines, size=SMALL["size"], sep=1)


def closed_loop():
    lines, costs = [], {}
    for i, (rec, title) in enumerate([("profile", "Profile method (default)"), ("tobit", "Censored regression")]):
        lines.append(section(title, 8, i == 0))
        for label, w in [("Main", "main"), ("Day-specific, strong", "mis2"), ("Parametric demand", "param")]:
            files = {m: [f"loop_{w}_{m}_{rec}{s}" for s in (("",) if m == "scalar" else ("", "_s1", "_s2"))] for m in ("scalar", "full", S)}
            each = {m: [cost(f, "cost") for f in files[m]] for m in files}
            c = {m: np.mean(each[m], 0) for m in files}
            info = {m: [json.load(open(R2 / f"{f}.json")) for f in files[m]] for m in files}
            j = {m: {k: np.mean([x[k] for x in info[m]], 0) for k in ("stocked_out_hours", "recovery_bias_wape_28d")} for m in files}
            runs = {m: sorted(100 * (1 - x.sum() / c["scalar"].sum()) for x in each[m]) for m in ("full", S)}
            facts[f"loop seeds {w} {rec}"] = {**runs, "DFA-S vs DFA": sorted(100 * (1 - b.sum() / a.sum()) for a, b in zip(each["full"], each[S]))}
            costs[w, rec] = c
            ids = products(w)
            hours = lambda m: f"{100 * np.mean(j[m]['stocked_out_hours']):.1f}"
            lines.append(f"{label} & {th(c['scalar'].sum())} & {hours('scalar')} & {hours(S)} & {num(100 * j[S]['recovery_bias_wape_28d'][-1][0], 1)} & " + " & ".join(ci(pair(c[a], c[b], ids)) for a, b in (("scalar", S), ("scalar", "full"), ("full", S))) + " \\\\")
            lines.append("\\quad single seeds & & & & & " + " & ".join(f"{num(v[0])} to {num(v[-1])}" for v in (runs[S], runs["full"], facts[f"loop seeds {w} {rec}"]["DFA-S vs DFA"])) + " \\\\")
            if rec == "tobit":
                facts[f"closed loop, regression over profile, {w}"] = {m: pair(costs[w, "profile"][m], c[m], ids) for m in c}
            facts[f"loop hours {w} {rec}"] = [100 * float(np.mean(j[m]["stocked_out_hours"])) for m in c]
    table("tab_loop.tex", "tab:loop",
          "loop",
          "lrrrrrrr", " & Scalar & \\multicolumn{2}{c}{Stocked out} & & \\multicolumn{2}{c}{Saving over the scalar} & DFA-S \\\\\n\\cmidrule{3-4}\\cmidrule{6-7}\nWorld & cost & Scalar & DFA-S & Bias & DFA-S & DFA & vs.\\ DFA \\\\", lines, size=SMALL["size"], sep=1)


def trained_forecaster():
    lines = []
    for label, w in [("Main", "main"), ("Fresh sample", "fresh"), ("Parametric demand", "param")]:
        a, b, ids = {m: cost1(w, m) for m in ("scalar", "full", S)}, {m: cost(f"roll_lgbm_{w}", m) for m in ("scalar", "full", S)}, products(w)
        lines.append(f"{label} & " + " & ".join(th(b[m].sum()) for m in b) + " & " + " & ".join(ci(pair(x, y, ids)) for x, y in ((b["scalar"], a["scalar"]), (b[S], a[S]), (b["scalar"], a[S]))) + " \\\\")
        facts[f"Chronos-2 DFA-S vs LightGBM scalar, {w}"] = [saving(b["scalar"].sum(0), a[S].sum(0)), pair(b["scalar"], a[S], ids)]
        facts[f"LightGBM DFA-S vs LightGBM scalar, {w}"] = [saving(b["scalar"].sum(0), b[S].sum(0)), pair(b["scalar"], b[S], ids)]
    table("tab_lgbm.tex", "tab:lgbm",
          "lgbm",
          "lrrrrrr", " & \\multicolumn{3}{c}{Test cost with LightGBM} & \\multicolumn{3}{c}{Saving of Chronos-2 over LightGBM} \\\\\n\\cmidrule{2-4}\\cmidrule{5-7}\nWorld & Scalar & DFA & DFA-S & Scalar, both & DFA-S, both & DFA-S vs.\\ scalar \\\\", lines, size=SMALL["size"], sep=1)


def shares():
    lines = []
    for i, (title, items) in enumerate([(T1, FIRST), (T2, SECOND)]):
        lines.append(section(title, 9, i == 0))
        for label, w in items:
            j = json.load(open(R2 / f"rescore_{w}.json"))
            v = {m: 100 * np.sum(j["parts"][m], 0) / j["demand"] for m in ("scalar", "full", S, "pool of 3")}
            assert (v[S][:2] < v["scalar"][:2]).all(), w
            lines.append(f"{label} & " + " & ".join(num(v[m][k]) for k in (0, 1) for m in v) + " \\\\")
    table("tab_service.tex", "tab:service",
          "service",
          "lrrrrrrrr", " & \\multicolumn{4}{c}{Lost sales (\\%)} & \\multicolumn{4}{c}{Waste (\\%)} \\\\\n\\cmidrule{2-5}\\cmidrule{6-9}\nSetting & Scalar & DFA & DFA-S & Pool & Scalar & DFA & DFA-S & Pool \\\\", lines, size=SMALL["size"], sep=2)


def alternatives():
    lines = []
    for i, (title, items) in enumerate([(T1, FIRST), (T2, SECOND)]):
        lines.append(section(title, 10, i == 0))
        for label, w in items:
            r, o, k, ids = f"rescore_{w}", f"rescore_runoff_{w}", cost(f"classic_{w}", "projected level"), products(w)
            g, d = cost(r, "scalar"), cost(r, S)
            one = [num(saving(g.sum(0), d.sum(0))[0])] + [num(saving(g.sum(0), cost(r, m).sum(0))[0]) + ("" if (v := pair(d, cost(r, m), ids))[1] <= 0 <= v[2] else "$^{*}$") for m in ("full+scalar", "direct+segments", "two thirds", "pool of 3")]
            lines.append(f"{label} & " + " & ".join(one) + f" & {num(saving(g.sum(0), k.sum(0))[0])} & {num(saving(cost(o, 'scalar').sum(0), cost(o, S).sum(0))[0])} & {num(saving(cost(o, 'scalar').sum(0), cost(o, 'pool of 3').sum(0))[0])} & {mark(pair(cost(o, 'full'), cost(o, S), ids))} \\\\")
    table("tab_alternatives.tex", "tab:alternatives",
          "alternatives",
          "lrrrrrrrrr", " & DFA-S & DFA & E2E & 2/3 & Pool & PIL & \\multicolumn{3}{c}{With run-off} \\\\\n\\cmidrule{8-10}\nSetting & & + G & + Seg & & & & DFA-S & Pool & DFA-S vs.\\ DFA \\\\", lines, size=SMALL["size"], sep=1)


def censored():
    lines = []
    for label, w in [x for x in FIRST if x[1] in ("main", "oos30")] + SECOND:
        old = w in ("main", "mis1", "mis2", "promo", "param")
        c = {m: (cost1(f"{w}_tobit", m) if old else cost(f"roll_{w}_tobit", m)) for m in ("scalar", "full", "direct", S)}
        ids = products(w)
        short = label.replace("Stochastic s", "S").replace(" profiles", "").replace("stocked-out hours", "stocked out")
        lines.append(f"{short} & {mark(pair(cost1(w, 'scalar'), c['scalar'], ids))} & " + " & ".join(ci(pair(a, b, ids)) for a, b in ((cost1(w, S), c[S]), (c["scalar"], c[S]), (c["full"], c[S]))) + f" & {mark(pair(c['direct'], c[S], ids))} \\\\")
    table("tab_tobit.tex", "tab:tobit",
          "tobit",
          "lrrrrr", " & \\multicolumn{2}{c}{Regression vs.\\ profile method} & \\multicolumn{3}{c}{DFA-S with the regression, over} \\\\\n\\cmidrule{2-3}\\cmidrule{4-6}\nWorld & Global scalar & DFA-S & Global scalar & DFA & End-to-end \\\\", lines, size=SMALL["size"], sep=1)


def service():
    for w in ("main", "param"):
        j = json.load(open(R2 / f"rescore_{w}.json"))
        facts[f"service {w}"] = {m: (100 * np.sum(p, 0) / j["demand"]).tolist() for m, p in j["parts"].items() if m in ("scalar", "full", S, "direct", "pool of 3")}
        facts[f"historical policy over scalar, {w}"] = j["historical_lost_cost"][1] / cost(f"rescore_{w}", "scalar").sum()
    b = json.load(open(R2 / "bound.json"))
    old = json.load(open(RES / "bound_param.json"))["methods"]
    ref, p = old["param|scalar"]["cost"], b["planner, latent"][0]
    facts["share of the gap to the planner without future levels"] = {k: 100 * (ref - old[k]["cost"]) / (ref - p) for k in ("param|full", "param|full+segments", "param_tobit|full+segments", "truth_param|full+segments", "truth_param|full")}
    facts["class above planner"] = {k: 100 * (b[f"projection class, {k}"][0] / b[f"planner, {k}"][0] - 1) for k in ("path", "latent")}
    facts["class closes"] = {k: 100 * (ref - b[f"projection class, {k}"][0]) / (ref - old_ref) for old_ref in [json.load(open(RES / "bound_param.json"))["dp_cost"]] for k in ("path", "latent")}


if __name__ == "__main__":
    confirmation(), state_policies(), closed_loop(), trained_forecaster(), alternatives(), censored(), service(), shares()
    json.dump(facts, open(HERE / "facts_further.json", "w"), indent=1, default=float)
    print(json.dumps(facts, indent=1, default=lambda x: round(float(x), 3)))
