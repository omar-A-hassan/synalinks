# License Apache 2.0
"""Gradient-based pieces, kept apart so the editor itself never needs PyTorch:
training checkpoint T, and the gradient fine-tuning baseline."""

import random

import numpy as np
import torch

from . import loopnet as L
from . import tasks as T

torch.set_default_dtype(torch.float64)


def batch(graphs, fields):
    """Disjoint union of graphs, so max aggregation never mixes them."""
    off, parts = 0, []
    for g in graphs:
        x = np.column_stack([g["edge"][f] if f in g["edge"] else np.full(len(g["start"]), g["query"][f]) for f in fields])
        goal = np.zeros(g["n"]); goal[g["goal"]] = 1
        parts.append((g["start"] + off, g["end"] + off, x, goal, g["edge"]["cost"], T.allowed(g)))
        off += g["n"]
    return off, max(g["n"] for g in graphs), [np.concatenate(p) for p in zip(*parts)]


def hints(n, loops, start, end, goal, cost, ok):
    """dist_k: best cost using at most k edges, for k = 0..loops+1 (Bellman-Ford rounds)."""
    dist = [np.where(goal > 0, 0.0, np.inf)]
    for _ in range(loops + 1):
        new = dist[-1].copy()
        np.minimum.at(new, start[ok], (cost + dist[-1][end])[ok])
        dist.append(new)
    return dist


def step_loss(P, h, end, x, start, n, goal, cost, ok, d_now, d_next):
    """Reach and pointer losses for state h, which should encode d_now."""
    reach = torch.as_tensor(np.isfinite(d_now).astype(float))
    logit = h @ P["reach_head"][:-1] + P["reach_head"][-1]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, reach)
    z = torch.relu(torch.cat([h[end], x], 1) @ P["msg_w1"].T + P["msg_b1"])
    score = (z @ P["msg_w2"].T + P["msg_b2"]) @ P["ptr_head"]
    with np.errstate(invalid="ignore"):
        good = ok & np.isfinite(d_next[start]) & np.isclose(cost + d_now[end], d_next[start])
    has_np = np.zeros(n, bool); has_np[start[good]] = True
    has = torch.as_tensor(has_np & (goal == 0))
    if not has.any():
        return loss
    st, gd = torch.as_tensor(start), torch.as_tensor(good)

    def lse(s):  # per-node log-sum-exp over its out-edges, stable for large scores
        top = torch.full((n,), -1e30).index_reduce(0, st, s, "amax", include_self=True).detach()
        return top + torch.log(torch.zeros(n).index_add(0, st, torch.exp(s - top[st])) + 1e-300)

    good_score = torch.where(gd, score, torch.full_like(score, -1e30))
    return loss + (lse(score)[has] - lse(good_score)[has]).mean()


def loss_fn(P, graphs, fields, extra=0):
    """Mean over loops of per-step reach and pointer losses (CLRS-style hints)."""
    n, loops, (start, end, x, goal, cost, ok) = batch(graphs, fields)
    loops += extra  # extra loops teach a stable fixed point
    dist = hints(n, loops, start, end, goal, cost, ok)
    xt, gt, et, stt = torch.as_tensor(x), torch.as_tensor(goal), torch.as_tensor(end), torch.as_tensor(start)
    h = torch.stack([gt, torch.ones(n)], 1) @ P["node_in"].T
    total = step_loss(P, h, et, xt, start, n, goal, cost, ok, dist[0], dist[1])
    for k in range(1, loops + 1):
        z = torch.relu(torch.cat([h[et], xt], 1) @ P["msg_w1"].T + P["msg_b1"])
        msg = z @ P["msg_w2"].T + P["msg_b2"]
        agg = torch.zeros_like(h).index_reduce(0, stt, msg, "amax", include_self=True)
        h = torch.relu(torch.cat([h, agg], 1) @ P["upd_w1"].T + P["upd_b1"]) @ P["upd_w2"].T + P["upd_b2"]
        total = total + step_loss(P, h, et, xt, start, n, goal, cost, ok, dist[k], dist[k + 1])
    return total / (loops + 1)


def params(W):
    return {k: torch.tensor(W[k], requires_grad=True) for k in L.TENSORS}


def to_weights(P, fields):
    return {"edge_fields": list(fields), **{k: v.detach().numpy().copy() for k, v in P.items()}}


def train_t(seed=0, steps=6000, d=8, H=16, H2=16):
    """Checkpoint T: same architecture as A, fit from random init on base routing (C0)."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    shapes = {"node_in": (d, 2), "msg_w1": (H, d + 1), "msg_b1": (H,), "msg_w2": (d, H), "msg_b2": (d,),
              "upd_w1": (H2, 2 * d), "upd_b1": (H2,), "upd_w2": (d, H2), "upd_b2": (d,),
              "reach_head": (d + 1,), "ptr_head": (d,)}
    P = {k: (torch.randn(*s) * (0.5 / np.sqrt(s[-1] if len(s) > 1 else 1))).requires_grad_() for k, s in shapes.items()}
    opt = torch.optim.Adam(P.values(), lr=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        graphs = [T.random_base(rng, 4, 10)[0] for _ in range(32)]
        loss = loss_fn(P, graphs, ["cost"], extra=rng.randint(0, 8))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(P.values(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0:
            print(step, round(loss.item(), 4), flush=True)
    return to_weights(P, ["cost"])


def finetune(W, cases, steps, lr=1e-2, seed=0):
    """Gradient baseline: fine-tune every weight on labelled DEV cases (new and old)."""
    torch.manual_seed(seed)
    P = params(W)
    opt = torch.optim.Adam(P.values(), lr=lr)
    graphs = [g for _, g in cases]
    for _ in range(steps):
        loss = loss_fn(P, graphs, W["edge_fields"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(P.values(), 1.0)
        opt.step()
    return to_weights(P, W["edge_fields"])


if __name__ == "__main__":
    import json, sys
    W = train_t()
    json.dump(L.to_json(W), open(sys.argv[1], "w"))
    dev = T.c1_cases(11, 100, 6, 14)
    print("T on held-out graphs (6-14 nodes):", T.score(W, dev))
