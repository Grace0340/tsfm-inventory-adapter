"""Further learned policies and the confirmation samples. Uses the functions of rolling.

    python roll_policies.py MODE NAME [arguments of rolling.py]        writes rev2/MODE_NAME.npz and .json
confirm   samples that no earlier run has used: scalar, segments, DFA, DFA-S, weight 2/3, pool of three, end-to-end,
          end-to-end with the forecast features, state policy, PPO
policies  end-to-end with the forecast features and state policy
ppo       the same two and PPO (used with censored regression)
runoff    costs are followed for M-1 days after the last arrival, without new orders, so that the last orders are charged
          for their waste, in training and in the test; episodes are moved back so that no label after e0 is used
"""
import json
import sys
import types


def runoff_source(text):
    """rolling with M-1 further days per episode: only waste and holding of units already ordered are charged there."""
    for old, new, n in [
        ("np.arange(1, 7 + L)", "np.arange(1, 6 + L + M)", None),
        ("    positive = (lambda x: ", "    global LOST\n    price = LOST\n    positive = (lambda x: ", 1),
        ("for k in range(6 + L):", "for k in range(5 + L + M):", 1),
        ("        B, cst = step(B, pipe.pop(0), demand(k), k)\n",
         "        LOST = price if k < 6 + L else 0.0          # the price is zero there, also for demand passed on to a partner\n"
         "        B, cst = step(B, pipe.pop(0), demand(k), k)\n        LOST = price\n", 1)]:
        assert text.count(old) == (n or text.count(old)) and text.count(old) > 0, old
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    mode, name = sys.argv[1:3]
    sys.argv = ["rolling.py", *sys.argv[3:]]
    source = open("rolling.py", encoding="utf-8").read().split("# ---- experiment ---")[0]
    if mode == "runoff":
        source = runoff_source(source)
    exec(compile(source, "rolling.py", "exec"), globals())
    import roll_baselines

    mix = lambda members, weights: {k: sum(v * m[k] for v, m in zip(weights, members)) for k in ("S", "d1")}

    def components(plan, es):
        """Lost sales, waste and held units over the episodes es (the cost is linear in the three prices)."""
        global LOST, WASTE, HOLD
        keep, out = (LOST, WASTE, HOLD), []
        for prices in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]:
            LOST, WASTE, HOLD = prices
            out.append(float(series_cost(plan, es, TRUTH).sum()))
        LOST, WASTE, HOLD = keep
        return out

    def state_policy(ep, labels, seed, hidden=64):
        """Order as a function of the 20 features and the inventory state, trained with the pathwise gradient of the
        simulated cost. Network, inputs and output map are those of the PPO actor; optimiser and checkpoints those of DFA."""
        torch.manual_seed(seed)
        tr = np.unique([e + k - T0 for e in ep["train"] for k in range(7)])
        flat = FEATS[tr].reshape(-1, FEATS.shape[-1])
        X, scale = (tens(FEATS) - tens(flat.mean(0))) / tens(flat.std(0) + 1e-6), torch.exp(tens(LOG_SCALE))
        actor = nn.Sequential(nn.Linear(X.shape[-1] + M - 1 + L - 1, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1)).to(dev)
        with torch.no_grad():
            actor[4].weight.mul_(0.01)
            actor[4].bias.fill_(0.54)                 # softplus(0.54) = 1 day of mean demand

        def rollout(es, demand, dtype=torch.float32, step=lambda B, arr, D, k: day(B, arr, D), zero=None):
            es = np.asarray(es)
            B, pipe = start_state(es, dtype)
            D, pipe, cost = tens(demand[:, es[:, None] + np.arange(1, 7 + L)].transpose(1, 0, 2), dtype), list(pipe), 0.0
            assert torch.isfinite(D).all()
            for k in range(6 + L):
                if k < 7:
                    j = es + k - T0
                    x = torch.cat([X[j], torch.log1p(torch.stack([*B, *pipe], -1).float() / scale[j][..., None])], -1)
                    order = (scale[j] * nn.functional.softplus(actor(x)[..., 0])).to(dtype)
                    if zero is not None:
                        zero.append(float((order <= 1e-3).double().mean()))
                pipe.append(order if k < 7 else 0 * order)
                B, cst = step(B, pipe.pop(0), D[..., k], k)
                if k >= L - 1:
                    cost = cost + cst
            return cost

        opt = torch.optim.Adam(actor.parameters(), lr=args.lr, weight_decay=1e-4)
        best, state = np.inf, None
        for epoch in range(args.epochs):
            opt.zero_grad()
            rollout(ep["train"], labels).sum(0).mean().backward()
            opt.step()
            if epoch % 10 == 9:
                with torch.no_grad():
                    v = float(rollout(ep["val"], labels).sum(0).mean())
                if v < best:
                    best, state = v, {k: p.clone() for k, p in actor.state_dict().items()}
        actor.load_state_dict(state)

        def evaluate(es, demand, zero=None):
            kw = {"step": substitution_day(np.asarray(es))} if PARTNER is not None and demand is TRUTH else {}
            with torch.no_grad():
                return rollout(es, demand, torch.float64, zero=zero, **kw).sum(0)
        return evaluate

    windows, start = [int(e) for e in args.windows.split(",")], time.time()
    shift = M - 1 if mode == "runoff" else 0
    cost, parts, cells = {}, {}, {}
    for e0 in windows:
        ep = {"train": list(range(max(T_FIRST, e0 - 29 - L), e0 - 14 - L - shift)), "val": list(range(e0 - 8 - L - shift, e0 - 5 - L - shift)),
              "test": list(range(e0, e0 + 3))}
        assert max(ep["val"]) + L + 6 + shift <= e0 and max(ep["train"]) + 6 < min(ep["val"])
        labels, seeds = REC[e0 - T0], range(args.seeds)
        methods = {}
        if mode in ("confirm", "runoff"):
            scalar, segment, cells[e0] = tune_scalars(ep, labels, e0)
            full = [train(ep, labels, s) for s in seeds]
            direct = [train(ep, labels, s, drop=("forecast",), direct=True) for s in seeds]
            methods = {"scalar": [scalar], "segments": [segment], "full": full, "direct": direct,
                       "full+segments": [mix([f, segment], [0.5, 0.5]) for f in full],
                       "full+scalar": [mix([f, scalar], [0.5, 0.5]) for f in full],
                       "two thirds": [mix([f, segment], [2 / 3, 1 / 3]) for f in full],
                       "pool of 3": [mix([f, segment, d], [1 / 3] * 3) for f, d in zip(full, direct)]}
        if mode != "runoff":
            methods["direct all"] = [train(ep, labels, s, direct=True) for s in seeds]
            methods["state"] = [state_policy(ep, labels, s) for s in seeds]
        if mode in ("confirm", "ppo"):
            g = types.SimpleNamespace(**globals())
            methods["PPO"] = [roll_baselines.ppo(g, ep, labels, s) for s in seeds]
        for k, runs in methods.items():
            cost.setdefault(k, []).append(np.stack([series_cost(p, ep["test"], TRUTH).cpu().numpy() for p in runs]))
            if mode != "runoff":
                parts.setdefault(k, []).append(np.mean([components(p, ep["test"]) for p in runs], 0).tolist())
        print(f"window {e0}: " + " ".join(f"{k} {v[-1].mean(0).sum():.0f}" for k, v in cost.items()) + f", {time.time() - start:.0f}s", flush=True)
    np.savez_compressed(f"rev2/{mode}_{name}.npz", windows=np.array(windows), keys=w["keys"],
                        **{k: np.stack([r if len(r) == args.seeds else np.repeat(r, args.seeds, 0) for r in v]).astype(np.float32) for k, v in cost.items()})
    demand = float(sum(TRUTH[:, e + L : e + L + 7].sum() for e0 in windows for e in range(e0, e0 + 3)))
    json.dump({"windows": windows, "cells": cells, "demand": demand, "parts": parts}, open(f"rev2/{mode}_{name}.json", "w"), indent=1)
    print("done", {k: round(float(np.stack([r.mean(0).sum() for r in v]).sum())) for k, v in cost.items()}, f"{time.time() - start:.0f}s", flush=True)
