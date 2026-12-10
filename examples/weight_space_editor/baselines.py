# License Apache 2.0
"""Baselines for C1 (closures) on the same DEV cases and TEST suites as the editor.

Search baselines get the grown architecture for free (a 'failed' input column and one
new hidden unit) and only search those new slots, which is generous to them.

    python -m examples.weight_space_editor.baselines
"""

import json
import math
import random
from pathlib import Path

import numpy as np

from . import loopnet as L
from . import run
from . import tasks as T


def grow(W):
    W = L.copy(W)
    W["edge_fields"] = W["edge_fields"] + ["failed"]
    W["msg_w1"] = np.pad(W["msg_w1"], [(0, 1), (0, 1)])
    W["msg_b1"] = np.append(W["msg_b1"], 0.0)
    W["msg_w2"] = np.pad(W["msg_w2"], [(0, 0), (0, 1)])
    return W


def slots(W):
    """The new parameters: the failed column, the new unit's row and bias, its output column."""
    return [("msg_w1", (slice(None), -1)), ("msg_w1", (-1, slice(None, -1))),
            ("msg_b1", (-1,)), ("msg_w2", (slice(None), -1))]


def get_vec(W):
    return np.concatenate([np.ravel(W[k][i]) for k, i in slots(W)])


def set_vec(W, v):
    W, at = L.copy(W), 0
    for k, i in slots(W):
        size = np.asarray(W[k][i]).size
        W[k][i] = v[at:at + size].reshape(np.shape(W[k][i]))
        at += size
    return W


def dev_score(W, base, dev):
    """Same signal the agent's evaluate() gives: correct closures + unchanged clean routes."""
    good = 0
    for kind, g in dev:
        path = L.route(W, g)
        good += T.correct(g, path) and (kind != "clean" or path == L.route(base, g))
    return good / len(dev)


def random_search(base, dev, evals, seed):
    rng = np.random.default_rng(seed)
    G = grow(base)
    n = get_vec(G).size
    best, best_w = -1, G
    for _ in range(evals):
        scale = 10 ** rng.uniform(-2, 8)  # log-uniform scale, so large magnitudes are reachable
        W = set_vec(G, rng.normal(size=n) * scale)
        s = dev_score(W, base, dev)
        if s > best:
            best, best_w = s, W
    return best_w, best


def one_plus_one_es(base, dev, evals, seed):
    """(1+1)-ES with the 1/5 success rule, step size free to grow by orders of magnitude."""
    rng = np.random.default_rng(seed)
    G = grow(base)
    x = get_vec(G)
    fx, sigma = dev_score(G, base, dev), 1.0
    for _ in range(evals - 1):
        y = x + sigma * rng.normal(size=x.size)
        fy = dev_score(set_vec(G, y), base, dev)
        if fy >= fx:
            x, fx, sigma = y, fy, sigma * math.exp(1 / 3)
        else:
            sigma *= math.exp(-1 / 12)
    return set_vec(G, x), fx


def main():
    cps = run.checkpoints()
    dev, test = run.suites("c1", run.ROADS)
    out = {}
    for name in ("A", "T"):
        base = cps[name]
        for method, fn in (("random", random_search), ("es", one_plus_one_es)):
            for evals in (20, 200, 2000):
                runs = []
                for seed in range(3):
                    W, dev_s = fn(base, dev, evals, seed)
                    r = {"dev": round(dev_s, 3), **run.report(W, base, test["synthetic"])}
                    if name == "A":  # does the found patch transfer? (raw delta: there is no program)
                        r["raw_delta_to"] = {o: run.report(run.raw_delta(base, W, cps[o]), cps[o], test["synthetic"])
                                             ["equivalent_to_base"] for o in ("B", "T")}
                    runs.append(r)
                out[f"{name}/{method}/{evals}"] = runs
                print(name, method, evals, json.dumps([{"self": r["equivalent_to_base"], **r.get("raw_delta_to", {})} for r in runs]), flush=True)
        from .torch_parts import finetune  # gradient baseline: Adam on labelled DEV cases
        G = grow(base)
        G["msg_w1"][-1] = np.random.default_rng(0).normal(size=G["msg_w1"].shape[1]) * 0.1
        for steps in (20, 200):
            W = finetune(G, dev, steps)
            out[f"{name}/adam_all_weights/{steps}_steps"] = [{"dev": dev_score(W, base, dev),
                                                              **run.report(W, base, test["synthetic"])}]
            print(name, "adam", steps, out[f"{name}/adam_all_weights/{steps}_steps"][0]["equivalent_to_base"], flush=True)
    json.dump(out, open(Path(__file__).parent / "results" / "baselines_c1.json", "w"), indent=1)


if __name__ == "__main__":
    main()
