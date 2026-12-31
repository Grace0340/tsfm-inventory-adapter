"""Look-ahead check of the fitted policies. No costs are compared.

Everything after the first test origin e0 is replaced by random numbers: recovered demand and forecasts of later origins,
sales, stock flags, inventory states and true demand of later days. Discount, promotion and holiday flags are known in
advance and stay. All policies are then fitted again with few iterations. A policy uses no later information if its
outputs at the origins up to e0 do not change in any bit. Runs on the CPU, where the operations are deterministic.

    python check_lookahead.py [e0] [number of series]
"""
import sys
import types

import numpy as np

e0, n = int(sys.argv[1]) if len(sys.argv) > 1 else 57, int(sys.argv[2]) if len(sys.argv) > 2 else 400
source = open("rolling.py", encoding="utf-8").read().split("# ---- experiment ---")[0]
source = source.replace('dev = "cuda" if torch.cuda.is_available() else "cpu"', 'dev = "cpu"')
loader = {}


def patched_load(noise):
    """np.load with n series and, if noise is set, random values after e0."""
    real, g = np.load, np.random.default_rng(1)

    def load(path, **kw):
        z = real(path, **kw)
        d = {}
        for k in z.files:
            x = z[k]
            if k in ("obs_h",):
                continue
            by_origin = k in ("rec", "q")
            if by_origin:
                x = x[:, :n].copy()
            elif x.ndim and x.shape[0] >= n and k not in ("origins", "levels", "dates"):
                x = x[:n].copy()
            if noise and k in ("rec", "q"):
                late = z["origins"] > e0
                x[late] = np.where(np.isfinite(x[late]), g.gamma(2.0, 3.0, x[late].shape), np.nan)
            if noise and k in ("truth", "obs"):
                x[:, e0 + 1 :] = g.gamma(2.0, 3.0, x[:, e0 + 1 :].shape)
            if noise and k == "states":
                x[:, e0 + 1 :] = g.gamma(2.0, 3.0, x[:, e0 + 1 :].shape)
            if noise and k == "flags_h":
                x[:, e0 + 1 :] = g.random(x[:, e0 + 1 :].shape) < 0.5
            d[k] = x
        return type("Z", (dict,), {"files": property(lambda s: list(s))})(d)
    return load, real


def outputs(noise):
    load, real = patched_load(noise)
    np.load = load
    try:
        sys.argv = ["rolling.py", "--epochs", "30"]
        g = {"__name__": "check"}
        exec(compile(source, "rolling.py", "exec"), g)
    finally:
        np.load = real
    g = types.SimpleNamespace(**g)
    import torch
    import roll_baselines

    L, T0 = g.L, g.T0
    ep = {"train": list(range(max(g.T_FIRST, e0 - 29 - L), e0 - 14 - L)), "val": list(range(e0 - 8 - L, e0 - 5 - L)), "test": list(range(e0, e0 + 3))}
    labels = g.REC[e0 - T0]
    j = slice(ep["train"][0] - T0, e0 + 1 - T0)
    flat = lambda p: torch.cat([p["S"][j].flatten(), p["d1"][j].flatten()]).numpy()
    scalar, segment, _ = g.tune_scalars(ep, labels, e0)
    out = {"global scalar": flat(scalar), "segment-wise scalar": flat(segment)}
    for name, kw in {"DFA": {}, "DFA-lean": {"drop": g.CONTEXT}, "end-to-end": {"drop": ("forecast",), "direct": True}, "end-to-end, 20 features": {"direct": True},
                     "pinball": {"pinball": True}, "group dropout": {"group_dropout": True}}.items():
        out[name] = flat(g.train(ep, labels, 0, **kw))
    out["SPO+"] = flat(roll_baselines.spo(g, ep, labels, 0, epochs=40))
    probe = [e0 - 8 - L, e0 - 9 - L]                      # scored before e0, so that the demand of the probe is the same in both runs
    for name, kw in {"PPO, unit over all origins": {}, "PPO, unit over the training episodes": {"causal_unit": True}}.items():
        policy = roll_baselines.ppo(g, ep, labels, 0, iterations=20, **kw)
        out[name] = np.concatenate([policy(probe, labels).numpy(), [policy.val]])
    text = open("roll_policies.py", encoding="utf-8").read()
    body = text[text.index("    def state_policy(") : text.index("    windows, start = ")]
    scope = dict(vars(g))
    exec("if True:\n" + body, scope)
    out["state policy"] = scope["state_policy"](ep, labels, 0)(probe, labels).numpy()
    return out


a, b = outputs(False), outputs(True)
print(f"window {e0}, {n} series: outputs up to e0 with the data after e0 replaced by random numbers")
for k in a:
    same = np.array_equal(a[k], b[k])
    print(f"  {k:38s} {'identical' if same else 'CHANGED, largest relative difference %.2e' % (np.abs(a[k] - b[k]).max() / np.abs(a[k]).max())}")
