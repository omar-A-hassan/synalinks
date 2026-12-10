# License Apache 2.0
"""Routing cases, an independent Dijkstra oracle, and scoring.

Capabilities, added one at a time:
  C0  cheapest route by cost (what checkpoints A, B and T start with)
  C1  never use an edge with failed=1
  C2  if the query has is_truck=1, never use an edge with truck_banned=1
  C3  if the query has avoid_tolls=1, an edge with toll=1 costs TOLL more (still usable)
  C4  if the query has rush_hour=1, an edge with congested=1 costs double (held out: not in the prompt)
A graph always carries every field; a network only sees the fields it declares.
"""

import heapq
import random
from pathlib import Path

import numpy as np

from .loopnet import route

FIELDS = ("cost", "failed", "truck_banned", "toll", "congested")
QUERY = ("is_truck", "avoid_tolls", "rush_hour")
TOLL = 5.0


def allowed(graph):
    e = graph["edge"]
    ok = e["failed"] == 0
    if graph["query"].get("is_truck", 0):
        ok &= e["truck_banned"] == 0
    return ok


def eff_cost(graph):
    e, q = graph["edge"], graph["query"]
    rush = 1 + e.get("congested", 0) * q.get("rush_hour", 0)
    return e["cost"] * rush + TOLL * e.get("toll", 0) * q.get("avoid_tolls", 0)


def oracle(graph):
    """Optimal cost from source to goal over allowed edges, or None."""
    adj = {}
    for u, v, c, ok in zip(graph["start"], graph["end"], eff_cost(graph), allowed(graph)):
        if ok:
            adj.setdefault(int(u), []).append((int(v), float(c)))
    best, heap = {graph["source"]: 0.0}, [(0.0, graph["source"])]
    while heap:
        dist, u = heapq.heappop(heap)
        if u == graph["goal"]:
            return dist
        if dist > best[u]:
            continue
        for v, c in adj.get(u, ()):
            if dist + c < best.get(v, np.inf):
                best[v] = dist + c
                heapq.heappush(heap, (dist + c, v))
    return None


def path_cost(graph, path):
    """Cost of a path over allowed edges, or None if it uses a missing or forbidden edge."""
    edges = {(int(u), int(v)): (float(c), bool(ok)) for u, v, c, ok in
             zip(graph["start"], graph["end"], eff_cost(graph), allowed(graph))}
    total = 0.0
    for u, v in zip(path, path[1:]):
        c, ok = edges.get((u, v), (None, False))
        if not ok:
            return None
        total += c
    return total


def correct(graph, path):
    best = oracle(graph)
    if path is None:
        return False
    if best is None:
        return path == []
    if not path or path[0] != graph["source"] or path[-1] != graph["goal"]:
        return False
    cost = path_cost(graph, path)
    return cost is not None and abs(cost - best) <= 1e-9 * max(1.0, best)


def make_graph(n, start, end, cost, source, goal, **fields):
    m = len(start)
    edge = {"cost": np.asarray(cost, dtype=float)}
    for f in FIELDS[1:]:
        edge[f] = np.asarray(fields.get(f, np.zeros(m)), dtype=float)
    return {"n": n, "start": np.asarray(start, dtype=np.intp), "end": np.asarray(end, dtype=np.intp),
            "edge": edge, "query": {q: int(fields.get(q, 0)) for q in QUERY},
            "source": source, "goal": goal}


def with_flags(graph, failed=None, banned=None, truck=0, tolls=None, avoid=0, congested=None, rush=0):
    g = {**graph, "edge": dict(graph["edge"]), "query": {"is_truck": truck, "avoid_tolls": avoid, "rush_hour": rush}}
    m = len(graph["start"])
    for name, idx in (("failed", failed), ("truck_banned", banned), ("toll", tolls), ("congested", congested)):
        g["edge"][name] = np.zeros(m)
        if idx is not None:
            g["edge"][name][list(np.atleast_1d(idx))] = 1.0
    return g


def edge_index(graph):
    return {(int(u), int(v)): i for i, (u, v) in enumerate(zip(graph["start"], graph["end"]))}


def oracle_path(graph):
    """Any optimal path, for choosing which edge to close (uses Dijkstra with parents)."""
    adj = {}
    for u, v, c, ok in zip(graph["start"], graph["end"], eff_cost(graph), allowed(graph)):
        if ok:
            adj.setdefault(int(u), []).append((int(v), float(c)))
    best, parent, heap = {graph["source"]: 0.0}, {}, [(0.0, graph["source"])]
    while heap:
        dist, u = heapq.heappop(heap)
        if dist > best[u]:
            continue
        for v, c in adj.get(u, ()):
            if dist + c < best.get(v, np.inf):
                best[v], parent[v] = dist + c, u
                heapq.heappush(heap, (dist + c, v))
    if graph["goal"] not in best:
        return None
    path = [graph["goal"]]
    while path[-1] != graph["source"]:
        path.append(parent[path[-1]])
    return path[::-1]


def random_base(rng, n_lo, n_hi):
    """A random directed graph with a reachable source/goal pair of at least two hops."""
    while True:
        n = rng.randint(n_lo, n_hi)
        pairs = [(u, v) for u in range(n) for v in range(n) if u != v and rng.random() < 2.5 / n]
        if not pairs:
            continue
        start, end = zip(*pairs)
        g = make_graph(n, start, end, [rng.randint(1, 9) for _ in pairs], *rng.sample(range(n), 2))
        p = oracle_path(g)
        if p and len(p) >= 3:
            return g, p


def c1_cases(seed, count, n_lo, n_hi):
    """Pairs of (clean graph, same graph with one closure); 3/4 of closures hit the route."""
    rng, out = random.Random(seed), []
    for i in range(count):
        g, p = random_base(rng, n_lo, n_hi)
        ids = edge_index(g)
        on = [ids[e] for e in zip(p, p[1:])]
        off = sorted(set(range(len(g["start"]))) - set(on))
        closed = rng.choice(on if i % 4 or not off else off)
        out.append(("clean", g))
        out.append(("closure", with_flags(g, failed=closed)))
    return out


def c2_cases(seed, count, n_lo, n_hi):
    """Truck bans on the route; the same bans must be ignored for cars; closures still apply."""
    rng, out = random.Random(seed), []
    for i in range(count):
        g, p = random_base(rng, n_lo, n_hi)
        ids = edge_index(g)
        on = [ids[e] for e in zip(p, p[1:])]
        m = len(g["start"])
        banned = sorted({rng.choice(on)} | {j for j in range(m) if rng.random() < 0.1})
        closed = rng.choice(sorted(set(range(m)) - set(banned)))
        out.append(("clean", g))
        out.append(("truck", with_flags(g, banned=banned, truck=1)))
        out.append(("car_ignores_ban", with_flags(g, banned=banned, truck=0)))
        out.append(("closure_kept", with_flags(g, failed=closed, banned=banned, truck=i % 2)))
    return out


def c3_cases(seed, count, n_lo, n_hi):
    """Tolls on the route plus random others; ignored unless avoid_tolls; earlier rules still hold."""
    rng, out = random.Random(seed), []
    for i in range(count):
        g, p = random_base(rng, n_lo, n_hi)
        ids = edge_index(g)
        on = [ids[e] for e in zip(p, p[1:])]
        m = len(g["start"])
        tolls = sorted({rng.choice(on)} | {j for j in range(m) if rng.random() < 0.3})
        rest = sorted(set(range(m)) - set(on))
        banned = [rng.choice(rest)] if rest else None
        closed = rng.choice(rest) if rest else None
        out.append(("clean", g))
        out.append(("avoid_tolls", with_flags(g, tolls=tolls, avoid=1)))
        out.append(("tolls_ignored", with_flags(g, tolls=tolls, avoid=0)))
        out.append(("rules_kept", with_flags(g, failed=closed, banned=banned, truck=i % 2, tolls=tolls, avoid=1)))
    return out


def c4_cases(seed, count, n_lo, n_hi):
    """Congestion on the route plus random others; ignored unless rush_hour; earlier rules still hold."""
    rng, out = random.Random(seed), []
    for i in range(count):
        g, p = random_base(rng, n_lo, n_hi)
        ids = edge_index(g)
        on = [ids[e] for e in zip(p, p[1:])]
        m = len(g["start"])
        jam = sorted({rng.choice(on)} | {j for j in range(m) if rng.random() < 0.3})
        tolls = sorted(j for j in range(m) if rng.random() < 0.3)
        rest = sorted(set(range(m)) - set(on))
        closed = rng.choice(rest) if rest else None
        out.append(("clean", g))
        out.append(("rush_hour", with_flags(g, congested=jam, rush=1)))
        out.append(("rush_ignored", with_flags(g, congested=jam, rush=0)))
        out.append(("rules_kept", with_flags(g, failed=closed, tolls=tolls, avoid=1, congested=jam, rush=1,
                                             banned=[rng.choice(rest)] if rest else None, truck=i % 2)))
    return out


def score(W, cases, reference=None):
    """Accuracy per category against the oracle; with reference weights, also the
    share of cases whose route is unchanged (the retention check)."""
    acc, same = {}, {}
    for kind, g in cases:
        path = route(W, g)
        acc.setdefault(kind, []).append(correct(g, path))
        if reference is not None:
            same.setdefault(kind, []).append(path == route(reference, g))
    out = {k: f"{sum(v)}/{len(v)}" for k, v in acc.items()}
    if reference is not None:
        out["unchanged_vs_reference"] = {k: f"{sum(v)}/{len(v)}" for k, v in same.items()}
    return out


# --- Real road networks (TransportationNetworks, pinned) -----------------------
def read_tntp(path):
    rows = Path(path).read_text().splitlines()
    first = int(next(r.split(">", 1)[1] for r in rows if r.startswith("<FIRST THRU NODE>")))
    links = []
    for r in rows:
        r = r.strip()
        if r and r[0].isdigit():
            s, t, _, _, cost, *_ = r.split()
            if min(int(s), int(t)) >= first:  # through links only; zone connectors dropped
                links.append((int(s), int(t), float(cost)))
    nodes = sorted({x for s, t, _ in links for x in (s, t)})
    idx = {x: i for i, x in enumerate(nodes)}
    start, end, cost = zip(*[(idx[s], idx[t], c) for s, t, c in links])
    return len(nodes), start, end, cost


def road_cases(path, seed, count=48):
    """Real roads and free-flow costs; closures and truck bans are imposed scenarios."""
    n, start, end, cost = read_tntp(path)
    rng, out = random.Random(seed), []
    pairs = [(s, t) for s in range(n) for t in range(n) if s != t]
    rng.shuffle(pairs)
    for s, t in pairs:
        g = make_graph(n, start, end, cost, s, t)
        p = oracle_path(g)
        if not p or len(p) < 3:
            continue
        ids = edge_index(g)
        on = [ids[e] for e in zip(p, p[1:])]
        m = len(start)
        banned = sorted({rng.choice(on)} | {j for j in range(m) if rng.random() < 0.05})
        tolls = sorted({rng.choice(on)} | {j for j in range(m) if rng.random() < 0.3})
        out += [("clean", g), ("closure", with_flags(g, failed=rng.choice(on))),
                ("truck", with_flags(g, banned=banned, truck=1)),
                ("car_ignores_ban", with_flags(g, banned=banned, truck=0)),
                ("avoid_tolls", with_flags(g, tolls=tolls, avoid=1)),
                ("tolls_ignored", with_flags(g, tolls=tolls, avoid=0))]
        if len(out) == 6 * count:
            return out
    raise ValueError("not enough reachable pairs")
