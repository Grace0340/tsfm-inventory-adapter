"""Checks of the baselines and of the issuing rule. Uses the functions of rolling.

    python roll_variants.py MODE NAME [arguments of rolling.py]        writes rev3/MODE_NAME.npz and .json
tune      PPO with one setting changed at a time; validation cost and test cost of every configuration
combined  PPO with the combined configuration of rev3/combined.json (written by pick)
final     PPO with the selected configuration of rev3/selected.json (written by pick)
unit      the same with the unit of the rewards computed on the training episodes of each window; the tables use this version
spo       SPO+ with a cell chosen every day and with the cell of the first day kept for the episode
lifo      the newest units are sold first, in the projection, in training and in the test: scalar, segments, DFA, DFA-S, pool
pick      no simulation: reads the validation costs of tune (and combined) and writes combined.json or selected.json
"""
import json
import sys
import types

CONFIGS = {"base": {}, "lr 3e-4": {"lr": 3e-4}, "lr 3e-3": {"lr": 3e-3}, "width 128": {"hidden": 128}, "600 iterations": {"iterations": 600},
           "aligned": {"aligned": True}}
TUNE_WORLDS = ["main", "mis2", "param"]


def pick():
    """Selection on validation costs only: mean over the worlds of the cost relative to the first configuration."""
    from pathlib import Path

    read = lambda mode: [json.load(open(f"rev3/{mode}_{w}.json"))["val"] for w in TUNE_WORLDS]
    tune, ratio = read("tune"), lambda x, y: sum(a / b for a, b in zip(x, y)) / len(x)
    base = [t["base"] for t in tune]
    score = {n: ratio([t[n] for t in tune], base) for n in CONFIGS}
    if not Path("rev3/combined_main.json").exists():
        better = sorted((n for n in CONFIGS if score[n] < 1), key=score.get)
        rates = [n for n in better if n.startswith("lr")]
        combined = {}
        for n in better:
            if n not in rates[1:]:
                combined.update(CONFIGS[n])
        json.dump(combined, open("rev3/combined.json", "w"))
        print("validation cost relative to the first configuration", {n: round(v, 5) for n, v in score.items()}, "combined:", combined)
        return
    combined = json.load(open("rev3/combined.json"))
    score["combined"] = ratio([c["combined"] for c in read("combined")], base)
    best = min(score, key=score.get)
    json.dump({"name": best, "config": combined if best == "combined" else CONFIGS[best], "score": score}, open("rev3/selected.json", "w"), indent=1)
    print("selected:", best, {n: round(v, 5) for n, v in score.items()})


def lifo_source(text):
    """rolling.day with the newest units sold first; the units left stay ordered from old to new."""
    old = "    for s in [*B, arr]:\n        sold = torch.minimum(s, r)\n        r = r - sold\n        left.append(s - sold)\n"
    assert text.count(old) == 1
    return text.replace(old, "    for s in [arr, *reversed(B)]:\n        sold = torch.minimum(s, r)\n        r = r - sold\n        left.insert(0, s - sold)\n")


if __name__ == "__main__" and sys.argv[1] == "pick":
    pick()
elif __name__ == "__main__":
    mode, name = sys.argv[1:3]
    sys.argv = ["rolling.py", *sys.argv[3:]]
    source = open("rolling.py", encoding="utf-8").read().split("# ---- experiment ---")[0]
    if mode == "lifo":
        source = lifo_source(source)
    exec(compile(source, "rolling.py", "exec"), globals())
    import roll_baselines

    mix = lambda members, weights: {k: sum(v * m[k] for v, m in zip(weights, members)) for k in ("S", "d1")}
    windows, start = [int(e) for e in args.windows.split(",")], time.time()
    configs = {"tune": CONFIGS, "combined": None, "final": None}.get(mode)
    if mode == "combined":
        configs = {"combined": json.load(open("rev3/combined.json"))}
    if mode in ("final", "unit"):
        configs = {"PPO tuned": {**json.load(open("rev3/selected.json"))["config"], "causal_unit": mode == "unit"}}
    cost, val = {}, {}
    for e0 in windows:
        ep = {"train": list(range(max(T_FIRST, e0 - 29 - L), e0 - 14 - L)), "val": list(range(e0 - 8 - L, e0 - 5 - L)), "test": list(range(e0, e0 + 3))}
        assert max(ep["val"]) + L + 6 <= e0 and max(ep["train"]) + 6 < min(ep["val"])
        labels, seeds, methods = REC[e0 - T0], range(args.seeds), {}
        g = types.SimpleNamespace(**globals())
        if configs is not None:
            for n, kw in configs.items():
                methods[n] = [roll_baselines.ppo(g, ep, labels, s, **kw) for s in seeds]
                val[n] = val.get(n, 0.0) + sum(p.val for p in methods[n]) / len(seeds)
        elif mode == "spo":
            methods = {"SPO+ daily": [roll_baselines.spo(g, ep, labels, s) for s in seeds], "SPO+ held": [roll_baselines.spo(g, ep, labels, s, hold=True) for s in seeds]}
        else:
            scalar, segment, _ = tune_scalars(ep, labels, e0)
            full = [train(ep, labels, s) for s in seeds]
            direct = [train(ep, labels, s, drop=("forecast",), direct=True) for s in seeds]
            methods = {"scalar": [scalar], "segments": [segment], "full": full, "direct": direct, "full+segments": [mix([f, segment], [0.5, 0.5]) for f in full],
                       "pool of 3": [mix([f, segment, d], [1 / 3] * 3) for f, d in zip(full, direct)]}
        for k, runs in methods.items():
            cost.setdefault(k, []).append(np.stack([series_cost(p, ep["test"], TRUTH).cpu().numpy() for p in runs]))
        print(f"window {e0}: " + " ".join(f"{k} {v[-1].mean(0).sum():.0f}" for k, v in cost.items()) + f", {time.time() - start:.0f}s", flush=True)
    np.savez_compressed(f"rev3/{mode}_{name}.npz", windows=np.array(windows), keys=w["keys"],
                        **{k: np.stack([r if len(r) == args.seeds else np.repeat(r, args.seeds, 0) for r in v]).astype(np.float32) for k, v in cost.items()})
    json.dump({"windows": windows, "configs": configs, "val": val, "test": {k: float(sum(r.mean(0).sum() for r in v)) for k, v in cost.items()}}, open(f"rev3/{mode}_{name}.json", "w"), indent=1)
    print("done", {k: round(float(sum(r.mean(0).sum() for r in v))) for k, v in cost.items()}, f"{time.time() - start:.0f}s", flush=True)
