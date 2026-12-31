"""What makes the pool of three better than DFA-S? Two controls from the saved plans of rolling, scored as in roll_pool.

(a) weight 2/3 for the adapter and 1/3 for the segment-wise scalar; (b) two adapters of different seeds and the scalar, equal weights.
    python roll_weights.py <name>        writes rev/roll_weight_<name>.npz
"""
import sys

name = sys.argv[1]
source = open("roll_pool.py", encoding="utf-8").read().split("out = {k: []")[0]
exec(compile(source, "roll_pool.py", "exec"), globals())

out = {k: [] for k in ("full+segments", "pool of 3", "two thirds", "two seeds")}
for e0 in test_windows:
    full, seg, direct = load(e0, "full"), load(e0, "segments")[0], load(e0, "direct")
    n, test = len(full), [e0, e0 + 1, e0 + 2]
    plan = {"full+segments": lambda s: mix([full[s], seg], [0.5, 0.5]), "pool of 3": lambda s: mix([full[s], seg, direct[s]], [1 / 3] * 3),
            "two thirds": lambda s: mix([full[s], seg], [2 / 3, 1 / 3]), "two seeds": lambda s: mix([full[s], full[(s + 1) % n], seg], [1 / 3] * 3)}
    for k, p in plan.items():
        out[k].append(np.stack([series_cost(p(s), test, TRUTH).cpu().numpy() for s in range(n)]))
out = {k: np.stack(x).astype(np.float32) for k, x in out.items()}
a, b = out["full+segments"].astype(float).sum(), old["full+segments"].astype(float).sum()
assert abs(a / b - 1) < 1e-4, (a, b)
np.savez_compressed(f"rev/roll_weight_{name}.npz", windows=np.array(test_windows), scalar=old["scalar"], **out)
s = float(old["scalar"].astype(float).sum())
print(f"{name:9s} " + " | ".join(f"{k} {100 * (1 - x.astype(float).sum() / s):.2f}" for k, x in out.items()), flush=True)
