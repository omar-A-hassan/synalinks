# License Apache 2.0
"""A generic looped message-passing network, run in NumPy.

The runner knows nothing about routing. Every loop, each directed edge u->v
builds a message from the receiver-side state of v and the edge's input fields,
each node takes the elementwise max of 0 and its outgoing messages, and an MLP
updates the node state. Readout heads give reachability and a next-hop pointer.
Which inputs exist is declared by name in the weights, so a checkpoint can grow.
"""

import json

import numpy as np

TENSORS = ("node_in", "msg_w1", "msg_b1", "msg_w2", "msg_b2",
           "upd_w1", "upd_b1", "upd_w2", "upd_b2", "reach_head", "ptr_head")


def relu(x):
    return np.maximum(x, 0.0)


def check(W):
    d = W["node_in"].shape[0]
    H = W["msg_b1"].shape[0]
    H2 = W["upd_b1"].shape[0]
    E = len(W["edge_fields"])
    shapes = {"node_in": (d, 2), "msg_w1": (H, d + E), "msg_b1": (H,), "msg_w2": (d, H),
              "msg_b2": (d,), "upd_w1": (H2, 2 * d), "upd_b1": (H2,), "upd_w2": (d, H2),
              "upd_b2": (d,), "reach_head": (d + 1,), "ptr_head": (d,)}
    for name, shape in shapes.items():
        if W[name].shape != shape:
            raise ValueError(f"{name} has shape {W[name].shape}, expected {shape}")
        if not np.isfinite(W[name]).all():
            raise ValueError(f"{name} is not finite")


def edge_inputs(W, graph):
    """Columns in declared order; a field is read from the edges, else broadcast from the query."""
    m = len(graph["start"])
    cols = []
    for field in W["edge_fields"]:
        if field in graph["edge"]:
            cols.append(np.asarray(graph["edge"][field], dtype=float))
        else:
            cols.append(np.full(m, float(graph["query"].get(field, 0.0))))
    return np.column_stack(cols) if cols else np.zeros((m, 0))


def forward(W, graph, trace=False):
    """Return reachable[n], next_hop[n] (-1 when none) and, with trace, per-loop states."""
    check(W)
    n, start, end = graph["n"], graph["start"], graph["end"]
    x = edge_inputs(W, graph)
    node_x = np.zeros((n, 2))
    node_x[graph["goal"], 0] = 1.0
    node_x[:, 1] = 1.0
    h = node_x @ W["node_in"].T
    states = [h]
    for _ in range(max(n, 1)):
        z = relu(np.concatenate([h[end], x], axis=1) @ W["msg_w1"].T + W["msg_b1"])
        msg = z @ W["msg_w2"].T + W["msg_b2"]
        agg = np.zeros_like(h)  # max(0, messages): a node with no edge sees zeros
        np.maximum.at(agg, start, msg)
        new = relu(np.concatenate([h, agg], axis=1) @ W["upd_w1"].T + W["upd_b1"]) @ W["upd_w2"].T + W["upd_b2"]
        done = np.allclose(new, h, rtol=0, atol=1e-7)
        h = new
        if trace:
            states.append(h)
        if done:
            break
    z = relu(np.concatenate([h[end], x], axis=1) @ W["msg_w1"].T + W["msg_b1"])
    msg = z @ W["msg_w2"].T + W["msg_b2"]
    score = msg @ W["ptr_head"]
    reach = h @ W["reach_head"][:-1] + W["reach_head"][-1] > 0
    next_hop = np.full(n, -1)
    best = np.full(n, -np.inf)
    for e in range(len(start)):  # first maximal edge wins ties
        if score[e] > best[start[e]]:
            best[start[e]], next_hop[start[e]] = score[e], end[e]
    out = {"reachable": reach, "next_hop": next_hop}
    if trace:
        out.update(states=states, edge_hidden=z, messages=msg, pointer_scores=score)
    return out


def route(W, graph):
    """Decode a path from the source, or [] when the network says unreachable or loops."""
    out = forward(W, graph)
    node = graph["source"]
    if not out["reachable"][node]:
        return []
    path = [node]
    while node != graph["goal"]:
        node = int(out["next_hop"][node])
        if node < 0 or node in path:
            return None  # broken pointer chain
        path.append(node)
    return path


def to_json(W):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in W.items()}


def from_json(data):
    W = {k: (np.asarray(v, dtype=float) if k in TENSORS else v) for k, v in data.items()}
    W["edge_fields"] = list(W["edge_fields"])
    check(W)
    return W


def copy(W):
    return from_json(json.loads(json.dumps(to_json(W))))


def n_params(W):
    return int(sum(W[k].size for k in TENSORS))


# --- Constructed checkpoints ------------------------------------------------
BIG = 1e6  # goal value; valid states are BIG minus a path cost


def checkpoint_a(d=8, H=16, H2=16):
    """Bellman-Ford in max form, s = BIG - dist, plus distractor channels and units."""
    W = {"edge_fields": ["cost"],
         "node_in": np.zeros((d, 2)), "msg_w1": np.zeros((H, d + 1)), "msg_b1": np.zeros(H),
         "msg_w2": np.zeros((d, H)), "msg_b2": np.zeros(d), "upd_w1": np.zeros((H2, 2 * d)),
         "upd_b1": np.zeros(H2), "upd_w2": np.zeros((d, H2)), "upd_b2": np.zeros(d),
         "reach_head": np.zeros(d + 1), "ptr_head": np.zeros(d)}
    c = d  # column of the cost input in msg_w1
    W["node_in"][0, 0] = BIG          # h0 = s
    W["node_in"][1, 0] = 1.0          # h1 = is_goal
    W["node_in"][2, 1] = 1.0          # h2 = constant 1
    W["msg_w1"][0, [0, c]] = [1, -1]  # z0 = relu(s_v - cost): the real circuit
    W["msg_w1"][1, c], W["msg_b1"][1] = 1, -5  # z1 = relu(cost - 5): distractor
    W["msg_w1"][2, 1] = 1             # z2 = neighbour is goal: distractor
    W["msg_w2"][0, 0] = 1             # msg0 = z0
    W["msg_w2"][1, 2] = 1             # msg1 = z2
    W["msg_w2"][2, 1] = 0.5           # msg2 = z1 / 2
    W["upd_w1"][0, 0] = 1             # u0 = relu(s)
    W["upd_w1"][1, [0, d]] = [-1, 1]  # u1 = relu(agg0 - s)
    W["upd_w1"][2, 1] = 1             # u2 = relu(is_goal)
    W["upd_w1"][3, 2] = 1             # u3 = relu(1)
    W["upd_w1"][4, d + 1] = 1         # u4 = relu(agg1)
    W["upd_w2"][0, [0, 1]] = 1        # s' = s + relu(agg0 - s)
    W["upd_w2"][1, 2] = 1
    W["upd_w2"][2, 3] = 1
    W["upd_w2"][3, 4] = 1
    W["reach_head"][0], W["reach_head"][-1] = 1, -0.5
    W["ptr_head"][0] = 1
    check(W)
    return W


def disguise(W, seed):
    """Same function, different internals: mix the node state, permute and rescale units."""
    rng = np.random.default_rng(seed)
    W = copy(W)
    d, H, H2 = W["node_in"].shape[0], W["msg_b1"].shape[0], W["upd_b1"].shape[0]
    Q = rng.normal(size=(d, d)) + 3 * np.eye(d)  # node state h -> Q h
    Qi = np.linalg.inv(Q)
    pm, sm = rng.permutation(d), rng.uniform(0.5, 2.0, d)  # messages: positive scale + permutation
    Pm = np.eye(d)[pm] * sm[pm][:, None]
    Pmi = np.linalg.inv(Pm)
    for key, width in (("msg", H), ("upd", H2)):  # hidden units: positive scale + permutation
        p, s = rng.permutation(width), rng.uniform(0.5, 2.0, width)
        W[f"{key}_w1"] = (W[f"{key}_w1"] * s[:, None])[p]
        W[f"{key}_b1"] = (W[f"{key}_b1"] * s)[p]
        W[f"{key}_w2"] = (W[f"{key}_w2"] / s[None, :])[:, p]
    W["node_in"] = Q @ W["node_in"]
    W["msg_w1"][:, :d] = W["msg_w1"][:, :d] @ Qi
    W["msg_w2"], W["msg_b2"] = Pm @ W["msg_w2"], Pm @ W["msg_b2"]
    W["upd_w1"] = np.concatenate([W["upd_w1"][:, :d] @ Qi, W["upd_w1"][:, d:] @ Pmi], axis=1)
    W["upd_w2"], W["upd_b2"] = Q @ W["upd_w2"], Q @ W["upd_b2"]
    W["reach_head"] = np.concatenate([W["reach_head"][:d] @ Qi, W["reach_head"][d:]])
    W["ptr_head"] = W["ptr_head"] @ Pmi
    check(W)
    return W
