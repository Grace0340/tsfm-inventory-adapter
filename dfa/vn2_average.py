"""VN2 with the average of the adapter and the segment-wise scalar, service metrics and imputed demand.

Runs vn2_train.py (projection and inventory-position policies, five seeds), then adds for the projection policy the scalar
tuned by segment (Syntetos-Boylan class x volume, 8 groups, data up to week 126) and its average with the adapter. Every
plan is scored on the test episodes twice: on recorded sales, and with the demand of stocked-out weeks imputed as the
series' mean in-stock sales times the store's index of that week (in-stock sales of the store's other products relative
to their own means), never below the recorded sales. The plans are the same in both cases.
"""
import json
import sys

import numpy as np

sys.argv = ["vn2_train.py", "--bases", "chronos2_xl", "--ensemble-drop", "6,7", "--out", "rev/vn2_base.json"]
g = {"__name__": "vn2_train", "__file__": "vn2_train.py"}
exec(compile(open("vn2_train.py", encoding="utf-8").read(), "vn2_train.py", "exec"), g)
Y, F, N, EP, multi, plans = (g[k] for k in ["Y", "F", "N", "EP", "multi", "plans"])
runs = {n: multi.get(n, [p]) for n, p in plans.items()}
for base in ["chronos2_xl", "bench_gamma"]:
    seg = next(p for n, p in g["segment_plans"](base).items() if "sbc4 x volume" in n)
    runs[f"{base} proj segments"] = [seg]
    runs[f"{base} proj adapter+segments"] = [g["avg"]([a, seg]) for a in multi[f"{base} proj adapter"]]


def play(plan, split):
    """Per-series cost, and service metrics over the scored weeks of a split."""
    cost, lost, held, demand, empty, weeks = np.zeros(N), 0.0, 0.0, 0.0, 0, 0
    for e in EP[split]:
        state = g["STATES"][e]
        for k in range(1, 9):
            order = np.zeros(N)
            if k <= 6:
                j = e + k - 1 - g["T_MIN"]
                E, T1, T2 = state
                stock = np.maximum(np.maximum(E + T1 - plan["d1"][j], 0) + T2 - plan["d2"][j], 0) if "d1" in plan else E + T1 + T2
                order = np.maximum(np.round(plan["S"][j] - stock), 0)
            d = Y[:, e + k]
            miss = np.maximum(d - state[0] - state[1], 0)
            state, c = g["play_week"](state, d, order)
            if k >= 3:
                cost += c
                lost, held, demand = lost + miss.sum(), held + state[0].sum(), demand + d.sum()
                empty, weeks = empty + (state[0] <= 0).sum(), weeks + N
    return cost, {"fill_rate": 1 - lost / demand, "mean_inventory": held / weeks, "stocked_out_weeks": empty / weeks, "in_stock_weeks": 1 - empty / weeks}


store = np.array([i[0] for i in g["d"]["index"]])
own = np.nan_to_num(np.nanmean(np.where(F, Y, np.nan), 1))
imputed = Y.copy()
for t in range(Y.shape[1]):
    for s in np.unique(store):
        m = store == s
        ok = m & F[:, t]
        index = Y[ok, t].sum() / max(own[ok].sum(), 1e-9) if ok.any() else 1.0
        out = m & ~F[:, t]
        imputed[out, t] = np.maximum(Y[out, t], own[out] * index)
last = max(EP["test"]) + 8
print(f"\nstocked-out series-weeks in the test episodes {(~F[:, min(EP['test']) + 1 : last + 1]).mean():.3f}; "
      f"imputation raises demand there by {imputed[:, min(EP['test']) + 1 : last + 1].sum() / Y[:, min(EP['test']) + 1 : last + 1].sum() - 1:+.3f}")
boot = np.random.default_rng(0).integers(0, N, size=(2000, N))
recorded, report = Y.copy(), {}
tuned = next(n for n in runs if n.startswith("bench tuned"))
for label, demand in [("recorded sales", recorded), ("imputed demand", imputed)]:
    Y[:] = demand                                 # the simulation functions read this array
    cost, metric = {}, {}
    for name, ps in runs.items():
        res = [play(p, "test") for p in ps]
        cost[name] = np.mean([r[0] for r in res], 0)
        metric[name] = {k: float(np.mean([r[1][k] for r in res])) for k in res[0][1]}
    print(f"\n{label}: cost, saving over the scalar of the same base and policy | over the tuned benchmark, fill rate, inventory, stocked-out weeks")
    for name, x in cost.items():
        base = next((n for n in cost if " scalar" in n and name.split(" ")[:2] == n.split(" ")[:2]), tuned)
        row = {"cost": float(x.sum()), **metric[name]}
        for key, ref in [("vs scalar", base), ("vs bench", tuned)]:
            r = 100 * (1 - x[boot].sum(1) / cost[ref][boot].sum(1))
            row[key] = [float(100 * (1 - x.sum() / cost[ref].sum())), *np.quantile(r, [0.025, 0.975]).tolist()]
        report[f"{label}|{name}"] = row
        a, b = row["vs scalar"], row["vs bench"]
        print(f"  {name:52s} {row['cost']:7.0f} {a[0]:+6.2f} [{a[1]:+.2f},{a[2]:+.2f}] | {b[0]:+6.2f} [{b[1]:+.2f},{b[2]:+.2f}]"
              f"  {row['fill_rate']:.3f}  {row['mean_inventory']:.2f}  {row['stocked_out_weeks']:.3f}")
json.dump(report, open("rev/vn2.json", "w"), indent=1)
print("done")
