"""Tables (LaTeX), built directly from the result files of the rolling evaluation."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "rev"
R3 = HERE / "rev3"
N_BOOT = 2000
WORLD_ROWS = [("Main (also $c_w=0.25$ and $1.0$)", ""), ("Fresh sample", "_fresh"), ("10\\% stocked-out hours", "_oos10"), ("30\\% stocked-out hours", "_oos30"), ("Shelf life $M=2$", "_m2"), ("Shelf life $M=5$", "_m5"),
              ("Lead time $L=1$", "_lead1"), ("Lead time $L=3$", "_lead3"), None, ("Day-specific profiles, mild", "_mis1"), ("Day-specific profiles, strong", "_mis2"), ("Shifted peaks", "_peak"),
              ("Promotion-dependent profiles", "_promo"), ("Stochastic substitution", "_subst"), ("Parametric demand", "_param"), ("Parametric, 430 days", "_year")]


@lru_cache(None)
def runs(name):
    """{method: costs (windows, seeds, series)} of one rolling evaluation. In the baseline runs, PPO is the configuration selected
    on the validation episodes with the reward unit of the training episodes; "PPO, first" is the first configuration and "PPO, all"
    the selected one with the reward unit over all origins."""
    z = np.load(RES / f"roll_{name}.npz")
    r = {k: z[k].astype(np.float64) for k in z.files if k != "windows"}
    if name.startswith("base_"):
        r["PPO, first"], r["PPO"] = r["PPO"], np.load(R3 / f"unit_{name[5:]}.npz")["PPO tuned"].astype(np.float64)
        r["PPO, all"] = np.load(R3 / f"final_{name[5:]}.npz")["PPO tuned"].astype(np.float64)
        r["SPO+ held"] = np.load(R3 / f"spo_{name[5:]}.npz")["SPO+ held"].astype(np.float64)
    return r


def cost(name, method):
    return runs(name)[method].mean(1)


@lru_cache(None)
def draws(n):
    return np.random.default_rng(0).integers(0, n, size=(N_BOOT, n))


def saving(ref, x):
    """Saving (%) of x over ref with a 95% interval; per-series costs, series resampled in pairs."""
    b = draws(len(ref))
    r = np.concatenate([(ref[i] - x[i]).sum(1) / ref[i].sum(1) for i in np.array_split(b, 20)])
    return (100 * (ref.sum() - x.sum()) / ref.sum(), *(100 * np.quantile(r, [0.025, 0.975])))


def sv(name, method, ref="scalar", ref_name=None):
    return saving(cost(ref_name or name, ref).sum(0), cost(name, method).sum(0))


def by_window(name, method, ref="scalar"):
    return 100 * (1 - cost(name, method).sum(1) / cost(name, ref).sum(1))


num = lambda x, d=2: f"{round(x, d) + 0.0:.{d}f}".replace("-", "$-$")
ci = lambda v: f"{num(v[0])} [{num(v[1])}, {num(v[2])}]"
worst = lambda name, m: num(by_window(name, m).min())
th = lambda x: f"{x:,.0f}"


def total(name, m):
    r = runs(name)[m].sum((0, 2))
    return th(r.mean()) + (f" ({th(r.std())})" if r.std() > 1e-6 * r.mean() else "")


def write(name, text):
    (HERE / name).write_text(text, encoding="utf-8")
    print("wrote", name)


def table(name, label, caption, cols, head, lines, star=True, place="t", size="\\footnotesize", sep=3):
    env = "table*" if star else "table"
    write(name, f"\\begin{{{env}}}[{place}]\n\\caption{{{caption}}}\n\\label{{{label}}}\n{size}\\setlength{{\\tabcolsep}}{{{sep}pt}}\n"
          f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}{cols}@{{}}}}\n\\toprule\n{head}\n\\midrule\n" + "\n".join(lines) + f"\n\\botrule\n\\end{{tabular*}}\n\\end{{{env}}}\n")


def tables():
    # ---- main comparison ----------------------------------------------------------------------------
    S = "full+segments"
    rows = [("Zero-shot", "extra", "zero-shot"), ("Global scalar", "", "scalar"), ("Segment-wise scalar", "", "segments"),
            ("Per-series scalar", "study", "per series"), None,
            ("Pinball calibrator, tuned", "extra", "pinball tuned"), ("SPO+", "base", "SPO+"),
            ("End-to-end policy", "", "direct"), ("PPO", "base", "PPO"), None,
            ("DFA (20 features)", "", "full"), ("DFA-lean (10 features)", "", "lean"), ("DFA, group dropout", "", "group dropout"),
            ("DFA-E (DFA, DFA-lean)", "", "full+lean (DFA-E)"), ("DFA-S (DFA, segments)", "", S)]
    lines = []
    for r in rows:
        if r is None:
            lines.append("\\midrule")
            continue
        label, pre, m = r
        cells = []
        for w in ("main", "fresh"):
            run = f"{pre}_{w}" if pre else w
            if not (RES / f"roll_{run}.npz").exists():
                cells.append("-- & -- & --" if w == "main" else "-- & --")
                continue
            c = (total(run, m) + " & ") if w == "main" else ""
            cells.append(c + ("ref. & ref." if m == "scalar" else f"{num(sv(run, m)[0]) if m == 'zero-shot' else ci(sv(run, m))} & {worst(run, m)}"))
        lines.append(f"{label} & {cells[0]} & {cells[1]} \\\\")
    table("tab_main.tex", "tab:main",
          "main",
          "lrrrrr", " & \\multicolumn{3}{c}{Main world} & \\multicolumn{2}{c}{Fresh sample} \\\\\n\\cmidrule{2-4}\\cmidrule{5-6}\nMethod & Test cost & Saving (\\%) & Worst & Saving (\\%) & Worst \\\\", lines, size="\\fontsize{7}{8.8}\\selectfont", sep=1.5)

    # ---- all worlds -----------------------------------------------------------------------------------
    blocks = [("Same demand model as the recovery estimator", [("Main", "main"), ("Fresh sample", "fresh"), ("10\\% stocked-out hours", "oos10"), ("30\\% stocked-out hours", "oos30"),
               ("Shelf life $M=2$", "m2"), ("Shelf life $M=5$", "m5"), ("Waste cost $c_w=0.25$", "waste025"), ("Waste cost $c_w=1.0$", "waste100"),
               ("Lead time $L=1$", "lead1"), ("Lead time $L=3$", "lead3")]),
              ("Demand that the recovery estimator does not match", [("Day-specific, mild", "mis1"), ("Day-specific, strong", "mis2"),
               ("Shifted peaks", "peak"), ("Promotion-dep.\\ profiles", "promo"), ("Stochastic substitution", "subst"),
               ("Parametric demand", "param"), ("Parametric, 430 days", "year")])]
    lines = []
    for i, (title, items) in enumerate(blocks):
        lines.append(("\\midrule\n" if i else "") + f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{title}}}}}\\\\")
        for label, w in items:
            lines.append(f"{label} & {th(cost(w, 'scalar').sum())} & {ci(sv(w, S))} & {worst(w, S)} & {num(sv(w, 'full')[0])} & {worst(w, 'full')} & {ci(sv(w, S, 'full'))} & {num(sv(w, 'full+lean (DFA-E)')[0])} \\\\")
    table("tab_worlds.tex", "tab:worlds",
          "worlds",
          "lrrrrrrr", " & Scalar & \\multicolumn{2}{c}{DFA-S vs.\\ scalar} & \\multicolumn{2}{c}{DFA vs.\\ scalar} & DFA-S & DFA-E vs. \\\\\n\\cmidrule{3-4}\\cmidrule{5-6}\nSetting & cost & Saving & Worst & Saving & Worst & vs.\\ DFA & scalar \\\\", lines, size="\\fontsize{7}{8.8}\\selectfont", sep=1.5)

    # ---- learned baselines by world ------------------------------------------------------------------
    lines = []
    for label, w in [("Main", "main"), ("Fresh sample", "fresh"), ("Day-specific, mild", "mis1"), ("Day-specific, strong", "mis2"), ("Shifted peaks", "peak"),
                     ("Promotion-dep.\\ profiles", "promo"), ("Substitution", "subst"), ("Parametric demand", "param"), ("Parametric, 430 days", "year")]:
        pt = num(sv(f"extra_{w}", "pinball tuned")[0]) if (RES / f"roll_extra_{w}.npz").exists() else "--"
        lines.append(f"{label} & {num(sv(w, S)[0])} & {num(sv(w, 'direct')[0])} & {pt} & {num(sv('base_' + w, 'SPO+')[0])} & {num(sv('base_' + w, 'SPO+ held')[0])} & {num(sv('base_' + w, 'PPO')[0])} & {worst(w, S)} / {worst('base_' + w, 'PPO')} & {ci(sv('base_' + w, S, 'PPO'))} \\\\")
    table("tab_learned.tex", "tab:learned",
          "learned",
          "lrrrrrrrr", " & \\multicolumn{6}{c}{Saving over the global scalar} & Worst window & DFA-S \\\\\n\\cmidrule{2-7}\nWorld & DFA-S & E2E & Pinball & SPO+ & Held & PPO & DFA-S / PPO & vs.\\ PPO \\\\", lines, size="\\fontsize{7}{8.8}\\selectfont", sep=1.5)

    # ---- recovery --------------------------------------------------------------------------------------
    facts = json.load(open(RES / "facts.json")) if (RES / "facts.json").exists() else None
    folder = {"main": "cache_frn"}
    lines = []
    for i, (label, w) in enumerate([("Main", "main"), ("Day-specific, mild", "mis1"), ("Day-specific, strong", "mis2"), ("Promotion-dep.", "promo"), ("Parametric", "param")]):
        base = cost(w, S).sum(0)
        for j, (tag, run, key) in enumerate([("Profile", w, "causal"), ("Tilted", f"{w}_tilt", "causal_tilt"), ("Cens.\\ regr.", f"{w}_tobit", "causal_tobit"), ("True labels", f"truth_{w}", None)]):
            if not (RES / f"roll_{run}.npz").exists():
                continue
            acc = "-- & --"
            if key and facts:
                a, b = facts["worlds"][folder.get(w, f"cache_frn_{w}")]["recovered"][key]
                acc = f"{a:.3f} & {num(100 * b, 1)}"
            elif key:
                acc = "-- & --"
            x = cost(run, S).sum(0)
            lines.append(f"{label if j == 0 else ''} & {tag} & {acc} & {th(cost(run, 'scalar').sum())} & {th(x.sum())} & {ci(sv(run, S))} & {'ref.' if j == 0 else ci(saving(base, x))} \\\\")
        lines.append("\\midrule")
    table("tab_recovery.tex", "tab:recovery",
          "recovery",
          "llrrrrrr", " & & \\multicolumn{2}{c}{Recovery error} & \\multicolumn{2}{c}{Test cost} & \\multicolumn{2}{c}{Saving of DFA-S (\\%) over} \\\\\n\\cmidrule{3-4}\\cmidrule{5-6}\\cmidrule{7-8}\nWorld & Recovery & WAPE & Bias & Scalar & DFA-S & scalar & DFA-S, profile \\\\", lines[:-1], size="\\fontsize{7}{8.8}\\selectfont", sep=1.5)

    # ---- what to average ---------------------------------------------------------------------------------
    pairs = [("DFA + segments (DFA-S)", S, ("full", "segments")), ("DFA + lean (DFA-E)", "full+lean (DFA-E)", ("full", "lean")), ("DFA + end-to-end", "full+direct", ("full", "direct")),
             ("Lean + segments", "lean+segments", ("lean", "segments")), ("Lean + end-to-end", "lean+direct", ("lean", "direct")), ("DFA + lean + end-to-end", "full+lean+direct", ("full", "lean", "direct"))]
    lines = []
    for label, m, mem in pairs:
        cells = []
        for w in ("main", "fresh", "mis2", "param"):
            tot = [cost(w, k).sum(0) for k in mem]
            best = min(tot, key=lambda t: t.sum())
            g = saving(best, cost(w, m).sum(0))
            star = "" if g[1] <= 0 <= g[2] else "$^{*}$"
            cells.append(f"{num(sv(w, m)[0])} & {num(saving(sum(tot) / len(tot), cost(w, m).sum(0))[0])} & {num(g[0])}{star}")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    for label, m in [("DFA-E, orders averaged", "full+lean, orders averaged"), ("DFA-E, validated weight", "full+lean, validated weight"), ("DFA, group dropout", "group dropout")]:
        lines.append(f"{label} & " + " & ".join(f"{num(sv(w, m)[0])} & -- & --" for w in ("main", "fresh", "mis2", "param")) + " \\\\")
    if (RES / "roll_study_main.npz").exists():
        for label, m in [("DFA-S, realised-cost weight", "full+segments, realised weight"), ("Pool of 3 (+ end-to-end)", "pool of 3"), ("Pool of 4 (+ lean)", "pool of 4"), ("Pool of 5 (+ group dropout)", "pool of 5")]:
            lines.append(f"{label} & " + " & ".join(f"{num(sv(f'study_{w}', m)[0])} & -- & --" if w != "fresh" else f"{num(sv('pool_fresh', {'pool of 3': 'pool of 3'}.get(m, 'realised weight'))[0])} & -- & --" if m in ("pool of 3", "full+segments, realised weight") else "-- & -- & --" for w in ("main", "fresh", "mis2", "param")) + " \\\\")
    table("tab_average.tex", "tab:average",
          "average",
          "l" + "rrr" * 4, " & \\multicolumn{3}{c}{Main} & \\multicolumn{3}{c}{Fresh sample} & \\multicolumn{3}{c}{Day-specific, strong} & \\multicolumn{3}{c}{Parametric} \\\\\n\\cmidrule{2-4}\\cmidrule{5-7}\\cmidrule{8-10}\\cmidrule{11-13}\nPolicies averaged" + " & S & mean & best" * 4 + " \\\\", lines, size="\\fontsize{7}{8.8}\\selectfont", sep=1)

    # ---- foundation models -----------------------------------------------------------------------------
    lines = []
    for i, (wl, suf) in enumerate([("Main", ""), ("Fresh", "_fresh"), ("Parametric", "_param")]):
        if i:
            lines.append("\\midrule")
        for j, (nm, k) in enumerate([("Chronos-2", "chronos2"), ("TimesFM-2.5", "timesfm"), ("TiRex", "tirex")]):
            r = f"fm_{k}{suf}"
            lines.append(f"{wl if j == 0 else ''} & {nm} & {th(cost(r, 'scalar').sum())} & {num(sv(r, 'direct')[0])} & {num(sv(r, 'full')[0])} & {ci(sv(r, S))} & {ci(sv(r, S, 'full'))} & {num(sv(r, 'full+lean (DFA-E)')[0])} & {num(sv(r, 'full+lean+direct')[0])} \\\\")
    table("tab_fm.tex", "tab:fm",
          "fm",
          "llrrrrrrr", "World & Model & Scalar & E2E & DFA & DFA-S & DFA-S vs.\\ DFA & DFA-E & Three m. \\\\", lines, size="\\fontsize{7}{8.8}\\selectfont", sep=1.5)

    # ---- LoRA ---------------------------------------------------------------------------------------------
    lines = []
    for label, m in [("Global scalar", "scalar"), ("DFA", "full"), ("DFA-S", S)]:
        fr, lo = cost("main", m), np.concatenate([cost(f"lora_{e}", m) for e in (39, 48, 57, 66, 75, 84)])
        lines.append(f"{label} & {th(fr.sum())} & {th(lo.sum())} & {ci(saving(fr.sum(0), lo.sum(0)))} & " + " & ".join(num(100 * (1 - lo[i].sum() / fr[i].sum())) for i in range(6)) + " \\\\")
    table("tab_lora.tex", "tab:lora",
          "lora",
          "lrrrrrrrrr", " & \\multicolumn{2}{c}{Test cost} & \\multicolumn{7}{c}{Saving by fine-tuning (\\%)} \\\\\n\\cmidrule{2-3}\\cmidrule{4-10}\nPolicy & Frozen & LoRA & All windows & 1 & 2 & 3 & 4 & 5 & 6 \\\\", lines)

    # ---- near-optimal reference -----------------------------------------------------------------------------
    b = json.load(open(RES / "bound_param.json"))
    pick = np.sort(np.random.default_rng(1).choice(10000, 500, replace=False))          # the series of rev_bound.py
    at = lambda run, m: cost(run, m).sum(0)[pick].sum()
    assert abs(at("param", "scalar") / b["methods"]["param|scalar"]["cost"] - 1) < 1e-5
    x = at("base_param", "PPO")
    b["methods"]["base_param|PPO"] = {"cost": x, "above_dp": x / b["dp_cost"] - 1}
    lines = []
    for label, k in [("Zero-shot", "extra_param|zero-shot"), ("Global scalar", "param|scalar"), ("Segment-wise scalar", "param|segments"), ("SPO+", "base_param|SPO+"), ("Pinball calibrator, tuned", "extra_param|pinball tuned"),
                     ("End-to-end policy", "param|direct"), ("PPO", "base_param|PPO"), ("DFA", "param|full"), ("DFA-S", "param|full+segments"),
                     ("Global scalar, true labels", "truth_param|scalar"), ("DFA, true labels", "truth_param|full"), ("DFA-S, true labels", "truth_param|full+segments"),
                     ("Global scalar, censored regression", "param_tobit|scalar"), ("DFA-S, censored regression", "param_tobit|full+segments")]:
        r = b["methods"][k]
        ref = b["methods"]["param|scalar"]["cost"]
        share = 100 * (ref - r["cost"]) / (ref - b["dp_cost"])
        lines.append(f"{label} & {th(r['cost'])} & {num(100 * r['above_dp'], 0)} & {'ref.' if k == 'param|scalar' else num(share, 1)} \\\\")
        if label == "DFA-S":
            lines.append("\\midrule")
    lines.append("\\midrule")
    extra = json.load(open(RES.parent / "rev2" / "bound.json"))
    for label, k in [("Projection policy, true distribution, current level", "projection class, latent"), ("Projection policy, true distribution, full path", "projection class, path"), ("Planner, current level only", "planner, latent")]:
        lines.append(f"{label} & {th(extra[k][0])} & {num(100 * (extra[k][0] / b['dp_cost'] - 1), 0)} & {num(100 * (ref - extra[k][0]) / (ref - b['dp_cost']), 1)} \\\\")
    lines.append("Near-optimal policy (full path) & " + f"{th(b['dp_cost'])} & 0 & 100.0 \\\\")
    return S, lines, b


def main():
    S, bound_lines, _ = tables()
    _items = [("Zero-shot", "extra_param|zero-shot")]
    table("tab_bound.tex", "tab:bound",
          "bound",
          "lrrr", "Policy & Test cost & Above reference (\\%) & Gap closed (\\%) \\\\", bound_lines, star=False)

    # ---- context, labels, ablation, sensitivity (need the runs of run_rolling.sh) ---------------------------------
    if (RES / "roll_context_truth.npz").exists():
        facts = json.load(open(RES / "facts.json"))
        f = lambda k: facts["forecast"][k]
        ref = cost("main", "scalar").sum(0)
        lines = []
        for label, run, key in [("Chronos-2, observed sales", "context_obs", "chronos2_rec_cov_causal_obs"), ("MA + gamma, recovered", "context_ma", "ma_gamma"),
                                ("Chronos-2, recovered (default)", "main", "chronos2_rec_cov_causal"), ("Chronos-2, true demand", "context_truth", "chronos2_rec_cov_causal_truth")]:
            a = f(key)
            lines.append(f"{label} & {a['wape']:.3f} & {num(100 * a['bias'], 1)} & {a['pinball']:.4f} & " + " & ".join(
                f"{th(cost(run, m).sum())} & {'ref.' if (run, m) == ('main', 'scalar') else num(saving(ref, cost(run, m).sum(0))[0])}" for m in ("scalar", "full", S)) + " \\\\")
        lines.append("\\midrule\n\\multicolumn{10}{@{}l}{\\emph{Panel B: labels used for tuning and training (default forecast)}}\\\\")
        for label, run in [("Observed sales", "labels_obs"), ("Recovered demand (default)", "main"), ("True demand", "truth_main")]:
            lines.append(f"{label} & & & & " + " & ".join(
                f"{th(cost(run, m).sum())} & {'ref.' if (run, m) == ('main', 'scalar') else num(saving(ref, cost(run, m).sum(0))[0])}" for m in ("scalar", "full", S)) + " \\\\")
        table("tab_info.tex", "tab:info",
              "info",
              "lrrrrrrrrr", " & & & & \\multicolumn{2}{c}{Global scalar} & \\multicolumn{2}{c}{DFA} & \\multicolumn{2}{c}{DFA-S} \\\\\n\\cmidrule{5-6}\\cmidrule{7-8}\\cmidrule{9-10}\nForecast & WAPE & Bias & Pinball & Cost & Saving & Cost & Saving & Cost & Saving \\\\", ["\\multicolumn{10}{@{}l}{\\emph{Panel A: forecast context}}\\\\"] + lines, size="\\fontsize{7}{8.8}\\selectfont", sep=1.5)

        lines = ["\\multicolumn{5}{@{}l}{\\emph{Panel A: inputs and optimiser}}\\\\"]
        for label, run, m in [("DFA, all 20 features", "study_main", "full"), ("\\quad without forecast features", "study_main", "without forecast"), ("\\quad without history features", "study_main", "without history"),
                              ("\\quad without stockout features", "study_main", "without stockout"), ("\\quad without calendar features", "study_main", "without calendar"), ("\\quad without covariates", "study_main", "without covariates"),
                              ("One global triple, trained by gradient", "study_main", "global triple"), ("DFA, softplus order in training", "extra_main", "full softplus"),
                              ("DFA, random initialisation", "extra_main", "full random init"), ("DFA, outputs of three seeds averaged", "extra_main", "full, seed outputs averaged"),
                              ("DFA, weights of three seeds averaged", "extra_main", "full, seed weights averaged")]:
            d = "ref." if m == "full" else ci(sv(run, m, "full"))
            p = "--"
            if run == "extra_main" or (RES / "roll_study_param.npz").exists():
                p = num(sv(run.replace("main", "param"), m)[0])
            lines.append(f"{label} & {total(run, m)} & {num(sv(run, m)[0])} & {d} & {p} \\\\")
        lines.append("\\midrule\n\\multicolumn{5}{@{}l}{\\emph{Panel B: settings of DFA-S}}\\\\")
        for label, run in [("Default (32 units, $4\\times4$ segments)", "main"), *[(f"{h} hidden units", f"hidden{h}") for h in (8, 16, 64, 128)],
                           *[(f"${b}\\times{b}$ segments", f"bins{b}") for b in (2, 3, 6, 8)], ("Ten seeds", "seeds10")]:
            lines.append(f"{label} & {total(run, S)} & {num(sv(run, S)[0])} & {'ref.' if run == 'main' else ci(saving(cost('main', S).sum(0), cost(run, S).sum(0)))} & -- \\\\")
        table("tab_ablation.tex", "tab:ablation",
              "ablation",
              "lrrrr", "Variant & Test cost & Saving (\\%) & Difference (\\%) & Parametric \\\\", lines, size="\\fontsize{7}{8.8}\\selectfont", sep=1.5)

    # ---- windows (appendix) ----------------------------------------------------------------------------------------
    lines = []
    for i, (wl, w) in enumerate([("Main world", "main"), ("Fresh sample", "fresh")]):
        lines.append(("\\midrule\n" if i else "") + f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{wl}}}}}\\\\")
        for label, run, m in [("Segment-wise scalar", w, "segments"), ("DFA", w, "full"), ("DFA-lean", w, "lean"), ("DFA-E", w, "full+lean (DFA-E)"), ("End-to-end policy", w, "direct"), ("PPO", f"base_{w}", "PPO"), ("DFA-S", w, S)]:
            lines.append(f"{label} & " + " & ".join(num(x) for x in by_window(run, m)) + f" & {num(sv(run, m)[0])} \\\\")
    table("tab_windows.tex", "tab:windows", "windows",
          "lrrrrrrr", "Method & 41--49 & 50--58 & 59--67 & 68--76 & 77--85 & 86--94 & All \\\\", lines)

    # ---- VN2 ----------------------------------------------------------------------------------------------------------
    v = json.load(open(RES.parent / "rev2" / "vn2.json"))
    names = [k.split("|", 1)[1] for k in v if k.startswith("recorded sales|")]
    pick = lambda start: next(n for n in names if n.startswith(start))
    lines = []
    c0, i0 = (v[f"{d}|" + pick("chronos2_xl proj scalar")]["cost"] for d in ("recorded sales", "imputed demand"))
    for r in [("Bench., 4 weeks", "bench official"), ("Bench., 3.25 weeks", "bench tuned"), ("MA+G, scalar", "bench_gamma proj scalar"), ("MA+G, DFA", "bench_gamma proj adapter"),
              ("MA+G, DFA-S", "bench_gamma proj adapter+segments"), None, ("C2, scalar", "chronos2_xl proj scalar"), ("C2, segments", "chronos2_xl proj segments"),
              ("C2, DFA", "chronos2_xl proj adapter"), ("C2, DFA-lean", "chronos2_xl proj adapter lean"), ("C2, DFA-E", "chronos2_xl proj ensemble full+lean per seed"), ("C2, DFA-S", "chronos2_xl proj adapter+segments")]:
        if r is None:
            lines.append("\\midrule")
            continue
        label, key = r
        n = key if key in names else pick(key)
        a, i = v[f"recorded sales|{n}"], v[f"imputed demand|{n}"]
        s1 = ci(a["vs scalar"]) if n.startswith("chronos2") and "scalar" not in n else "ref." if n.startswith("chronos2") else num(100 * (1 - a["cost"] / c0))
        s2 = "ref." if key == "bench tuned" else ci(a["vs bench"])
        s3 = "ref." if key == "bench tuned" else num(i["vs bench"][0])
        s4 = "ref." if n.startswith("chronos2_xl proj scalar") else num(100 * (1 - i["cost"] / i0))
        lines.append(f"{label} & {th(a['cost'])} & {s1} & {s2} & {100 * a['in_stock_weeks']:.1f} & {a['mean_inventory']:.2f} & {a['fill_rate']:.3f} & {s4} & {s3} \\\\")
    table("tab_vn2.tex", "tab:vn2",
          "vn2",
          "lrrrrrrrr", " & \\multicolumn{6}{c}{Recorded sales} & \\multicolumn{2}{c}{Imputed demand} \\\\\n\\cmidrule{2-7}\\cmidrule{8-9}\nMethod & Cost & vs.\\ scalar & vs.\\ bench. & In-st. & Inv. & Fill & vs.\\ scalar & vs.\\ bench. \\\\", lines, size="\\fontsize{7}{8.8}\\selectfont", sep=1.5)


    # ---- pool of three and realised-cost weights in all settings (appendix) ---------------------------------------------
    blocks = [("Same demand model as the recovery estimator", [("Main", "main"), ("Fresh sample", "fresh"), ("10\\% stocked-out hours", "oos10"), ("30\\% stocked-out hours", "oos30"),
               ("Shelf life $M=2$", "m2"), ("Shelf life $M=5$", "m5"), ("Waste cost $c_w=0.25$", "waste025"), ("Waste cost $c_w=1.0$", "waste100"),
               ("Lead time $L=1$", "lead1"), ("Lead time $L=3$", "lead3")]),
              ("Demand that the recovery estimator does not match", [("Day-specific, mild", "mis1"), ("Day-specific, strong", "mis2"), ("Shifted peaks", "peak"),
               ("Promotion-dep.\\ profiles", "promo"), ("Stochastic substitution", "subst"), ("Parametric demand", "param"), ("Parametric, 430 days", "year")])]
    lines = []
    for i, (title, items) in enumerate(blocks):
        lines.append(("\\midrule\n" if i else "") + f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{title}}}}}\\\\")
        for label, w in items:
            r, d, p3, rw = (x.sum(0) for x in (cost(w, "scalar"), cost(w, S), cost(f"pool_{w}", "pool of 3"), cost(f"pool_{w}", "realised weight")))
            lines.append(f"{label} & {num(saving(r, d)[0])} & {num(saving(r, p3)[0])} & {worst(f'pool_{w}', 'pool of 3')} & {ci(saving(d, p3))} & {num(saving(r, rw)[0])} & {ci(saving(d, rw))} \\\\")
    table("tab_pool.tex", "tab:pool",
          "pool",
          "lrrrrrr", " & DFA-S & \\multicolumn{3}{c}{Pool of three} & \\multicolumn{2}{c}{Realised-cost weight} \\\\\n\\cmidrule{2-2}\\cmidrule{3-5}\\cmidrule{6-7}\nSetting & vs.\\ scalar & vs.\\ scalar & Worst & vs.\\ DFA-S & vs.\\ scalar & vs.\\ DFA-S \\\\", lines, size="\\fontsize{7}{8.8}\\selectfont", sep=1.5)

    # ---- statistics of the worlds (appendix) ------------------------------------------------------------------------
    if (RES / "facts.json").exists():
        W = json.load(open(RES / "facts.json"))["worlds"]
        lines = []
        for item in WORLD_ROWS:
            if item is None:
                lines.append("\\midrule")
                continue
            f = W["cache_frn" + item[1]]
            r = f["recovered"]["causal"]
            lines.append(f"{item[0]} & {f['k']:.3f} & {f['mean_demand']:.2f} & {100 * f['oos_hours']:.1f} & {100 * f['oos_days']:.1f} & {f['observed'][0]:.3f} & {num(100 * f['observed'][1], 1)} & {r[0]:.3f} & {num(100 * r[1], 1)} \\\\")
        table("tab_worldstats.tex", "tab:worldstats",
              "worldstats",
              "lrrrrrrrr", " & & & \\multicolumn{2}{c}{Stocked out (\\%)} & \\multicolumn{2}{c}{Recorded sales} & \\multicolumn{2}{c}{Recovered demand} \\\\\n\\cmidrule{4-5}\\cmidrule{6-7}\\cmidrule{8-9}\nWorld & $k$ & Demand & Hours & Days & WAPE & Bias (\\%) & WAPE & Bias (\\%) \\\\", lines, place="ht", star=False, size="\\fontsize{7}{8.8}\\selectfont", sep=1.5)


if __name__ == "__main__":
    main()
