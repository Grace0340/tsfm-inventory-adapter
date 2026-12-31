"""Two further decision-focused baselines for rolling.py --baselines.

spo   SPO+ (Elmachtoub and Grigas): a network predicts, for every series and day, the cost of each of 72 calibration
      cells (a, a_p, m); the decision picks one cell, a linear problem over the simplex, and the network is trained with
      the SPO+ loss on the simulated seven-day costs of the cells. Checkpoints by the simulated validation cost.
ppo   deep reinforcement learning: a Gaussian policy that sees the 20 features and the inventory state (age buckets and
      orders in transit) and returns the order quantity, trained with proximal policy optimisation in the same
      simulation on the same labels. Checkpoints by the validation cost of the mean action.
"""
import numpy as np
import torch
from torch import nn


def build(g, ep, labels, seeds):
    return {"SPO+": [spo(g, ep, labels, s) for s in seeds], "PPO": [ppo(g, ep, labels, s) for s in seeds]}


def standardised(g, ep):
    tr = np.unique([e + k - g.T0 for e in ep["train"] for k in range(7)])
    flat = g.FEATS[tr].reshape(-1, g.FEATS.shape[-1])
    return (g.tens(g.FEATS) - g.tens(flat.mean(0))) / g.tens(flat.std(0) + 1e-6)


def episode_costs(g, plan, es, demand):
    """Cost of every episode and series, shape (episodes, series)."""
    B, pipe = g.start_state(es, torch.float32)
    D = g.tens(demand[:, es[:, None] + np.arange(1, 7 + g.L)].transpose(1, 0, 2))
    at = lambda k: [(plan["S"][es + k - g.T0], plan["d1"][es + k - g.T0])]
    return g.play(at, B, pipe, lambda k: D[..., k])


def spo(g, ep, labels, seed, epochs=400, hold=False):
    """hold: the cell chosen on the first day of an episode is kept for its seven orders, as in the training labels;
    otherwise a cell is chosen every day."""
    torch.manual_seed(seed)
    cells = [(a, ap, m) for a in g.A_GRID[::4] for ap in (0.5, 0.7, 0.9) for m in (1.0, 1.3, 1.5, 1.75)]
    es = np.array(ep["train"])
    Sa, Da = {a: g.level(g.L - 1, a) for a in g.A_GRID[::4]}, {ap: g.ahead(ap) for ap in (0.5, 0.7, 0.9)}
    C = torch.stack([episode_costs(g, {"S": m * Sa[a], "d1": Da[ap]}, es, labels) for a, ap, m in cells], -1)
    X = standardised(g, ep)
    x = X[es - g.T0]
    net = nn.Sequential(nn.Linear(x.shape[-1], g.args.hidden), nn.Tanh(), nn.Linear(g.args.hidden, len(cells))).to(g.dev)
    nn.init.zeros_(net[2].weight)
    with torch.no_grad():
        net[2].bias.copy_(C.mean((0, 1)))                                   # start: the best cell for all series
    zc = C.argmin(-1, keepdim=True)
    best_cost = C.gather(-1, zc)
    opt = torch.optim.Adam(net.parameters(), lr=g.args.lr, weight_decay=1e-4)

    def plan():
        with torch.no_grad():
            pick = torch.cat([net(chunk).argmin(-1) for chunk in X.split(16)])
        S, d1 = torch.zeros_like(Sa[g.A_GRID[0]]), torch.zeros_like(Da[0.5])
        for c in pick.unique():
            a, ap, m = cells[int(c)]
            S = torch.where(pick == c, m * Sa[a], S)
            d1 = torch.where((pick == c)[..., None], Da[ap], d1)
        return {"S": S, "d1": d1}

    a_of = torch.tensor([list(Sa).index(a) for a, _, _ in cells], device=g.dev)
    ap_of = torch.tensor([list(Da).index(ap) for _, ap, _ in cells], device=g.dev)
    m_of = g.tens([m for _, _, m in cells])
    SA, DA = torch.stack(list(Sa.values())), torch.stack(list(Da.values()))

    def held(es, demand, zero=None):
        es = np.asarray(es)
        with torch.no_grad():
            c = net(X[es - g.T0]).argmin(-1)                                # (episodes, series)
        B, pipe = g.start_state(es, torch.float64)
        D = g.tens(demand[:, es[:, None] + np.arange(1, 7 + g.L)].transpose(1, 0, 2), torch.float64)
        kw = {"step": g.substitution_day(es)} if g.PARTNER is not None and demand is g.TRUTH else {}

        def at(k):
            S = (m_of[c] * SA[:, es + k - g.T0].gather(0, a_of[c][None])[0]).double()
            i = ap_of[c][None, ..., None].expand(1, *c.shape, DA.shape[-1])
            return [(S, DA[:, es + k - g.T0].gather(0, i)[0].double())]
        return g.play(at, B, pipe, lambda k: D[..., k], zero, **kw).sum(0)

    decide = (lambda: held) if hold else plan
    best, state = np.inf, None
    for epoch in range(epochs):
        pred = net(x)
        loss = ((C - 2 * pred).max(-1, keepdim=True).values + 2 * pred.gather(-1, zc) - best_cost).sum(0).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if epoch % 20 == 19 or epoch == 0:
            v = float(g.series_cost(decide(), ep["val"], labels).sum())
            if v < best:
                best, state = v, {k: p.clone() for k, p in net.state_dict().items()}
    net.load_state_dict(state)
    return decide()


def ppo(g, ep, labels, seed, iterations=300, passes=3, parts=4, hidden=64, clip=0.2, lam=0.95, lr=1e-3, aligned=False, causal_unit=False):
    """aligned: the reward of an order starts with the day on which it arrives, and the critic also sees the day of the episode.
    causal_unit: the unit of the rewards is the mean local scale over the order days of the training episodes. Otherwise it is the mean
    over all origins, which includes days after the test window."""
    torch.manual_seed(seed)
    X, scale = standardised(g, ep), torch.exp(g.tens(g.LOG_SCALE))
    n_in = X.shape[-1] + g.M - 1 + g.L - 1
    mlp = lambda n_in: nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1)).to(g.dev)
    actor, critic = mlp(n_in), mlp(n_in + aligned)
    judged = lambda o, k: torch.cat([o, torch.full_like(o[..., :1], k / 6)], -1) if aligned else o
    log_sd = nn.Parameter(torch.tensor(-0.7, device=g.dev))
    with torch.no_grad():
        actor[4].weight.mul_(0.01)
        actor[4].bias.fill_(0.54)                                            # softplus(0.54) = 1 day of mean demand
        critic[4].weight.zero_()
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters(), log_sd], lr=lr)
    order_days = (np.array(ep["train"])[:, None] + np.arange(7) - g.T0).ravel()
    unit = float((scale[order_days] if causal_unit else scale).mean())      # unit of the rewards, one constant per window

    def rollout(es, demand, act, dtype=torch.float32, step=lambda B, arr, D, k: g.day(B, arr, D)):
        B, pipe = g.start_state(es, dtype)
        D = g.tens(demand[:, es[:, None] + np.arange(1, 7 + g.L)].transpose(1, 0, 2), dtype)
        obs, extra, costs, orders = [], [], [], []
        for k in range(6 + g.L):
            if k < 7:
                j = es + k - g.T0
                s = scale[j]
                o = torch.cat([X[j], torch.log1p(torch.stack([*B, *pipe], -1).float() / s[..., None])], -1)
                u, info = act(o, k)
                order = (s * nn.functional.softplus(u)).to(dtype)
                obs.append(o)
                extra.append(info)
                orders.append(order)
            pipe = [*pipe, order if k < 7 else 0 * order]
            B, cst = step(B, pipe[0], D[..., k], k)
            pipe = pipe[1:]
            costs.append(cst if k >= g.L - 1 else 0 * cst)
        return obs, extra, costs, orders

    def evaluate(es, demand, zero=None):
        es, kw = np.asarray(es), {}
        if g.PARTNER is not None and demand is g.TRUTH:       # test costs with substitution, as in series_cost
            kw = {'step': g.substitution_day(es)}
        with torch.no_grad():
            _, _, costs, orders = rollout(es, demand, lambda o, k: (actor(o)[..., 0], None), torch.float64, **kw)
        if zero is not None:
            zero.extend(float((q <= 1e-3).double().mean()) for q in orders)
        return sum(costs).sum(0)

    es = np.array(ep["train"])
    best, state = np.inf, None
    for it in range(iterations):
        with torch.no_grad():
            def sample(o, k):
                mu, sd = actor(o)[..., 0], log_sd.exp()
                u = mu + sd * torch.randn_like(mu)
                return u, (u, -0.5 * ((u - mu) / sd) ** 2 - log_sd, critic(judged(o, k))[..., 0])
            obs, info, costs, _ = rollout(es, labels, sample)
            r = [-c / unit for c in costs]
            if aligned:
                r = r[g.L - 1 :]                                             # the cost of the arrival day; nothing is dropped, earlier costs are zero
            r = [*r[:6], sum(r[6:])]                                         # the last order receives all remaining costs
            value = [i[2] for i in info]
            adv, last = [None] * 7, 0.0
            for k in reversed(range(7)):
                nxt = value[k + 1] if k < 6 else 0.0
                last = r[k] + nxt - value[k] + lam * last
                adv[k] = last
            flat = lambda xs: torch.stack(xs).flatten(0, 2)
            C = flat([judged(o, k) for k, o in enumerate(obs)])
            O, U, LP, V, A = flat(obs), flat([i[0] for i in info]), flat([i[1] for i in info]), flat(value), flat(adv)
            R = A + V
            A = (A - A.mean()) / (A.std() + 1e-6)
        for _ in range(passes):
            for idx in torch.randperm(len(O), device=g.dev).chunk(parts):
                mu = actor(O[idx])[..., 0]
                lp = -0.5 * ((U[idx] - mu) / log_sd.exp()) ** 2 - log_sd
                ratio = (lp - LP[idx]).exp()
                gain = torch.minimum(ratio * A[idx], ratio.clamp(1 - clip, 1 + clip) * A[idx]).mean()
                loss = -gain + 0.5 * ((critic(C[idx])[..., 0] - R[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
                opt.step()
        if it % 10 == 9:
            v = float(evaluate(ep["val"], labels).sum())
            if v < best:
                best, state = v, {k: p.clone() for k, p in actor.state_dict().items()}
    actor.load_state_dict(state)
    evaluate.val = best
    return evaluate
