# License Apache 2.0
"""Sandbox process for editor.py: one JSON line in ({"code"}), one out ({"output"})."""

import contextlib
import io
import json
import pickle
import sys
import traceback

sys.path.insert(0, sys.argv[1])

import numpy as np  # noqa: E402

from examples.weight_space_editor import loopnet as L  # noqa: E402
from examples.weight_space_editor import tasks as T  # noqa: E402

setup = pickle.load(open(sys.argv[2], "rb"))
ORIGINAL = L.from_json(setup["W"])
DEV_CASES = setup["dev"]
state = {"left": setup["budget"]}


def evaluate(W2):
    """DEV accuracy per kind and routes changed versus the original checkpoint."""
    if state["left"] <= 0:
        return "no evaluations left"
    state["left"] -= 1
    L.check(W2)
    acc, changed = {}, {}
    for kind, g in DEV_CASES:
        path = L.route(W2, g)
        acc.setdefault(kind, []).append(T.correct(g, path))
        changed.setdefault(kind, []).append(path != L.route(ORIGINAL, g))
    res = {k: f"{sum(v)}/{len(v)} correct, {sum(changed[k])} changed" for k, v in acc.items()}
    return f"{res} (evaluations left: {state['left']})"


def _submit(patch):
    W2 = patch(L.copy(ORIGINAL))
    L.check(W2)
    print("SUBMITTED; DEV after patch:", evaluate_free(W2))


def evaluate_free(W2):
    state["left"] += 1
    return evaluate(W2)


def _export(W2):
    L.check(W2)
    print("EXPORT " + json.dumps(L.to_json(W2)))


def make_graph(n, start, end, cost, source, goal, **fields):
    return T.make_graph(n, start, end, cost, source, goal, **fields)


env = {"np": np, "numpy": np, "W": L.copy(ORIGINAL), "check": L.check, "copy": L.copy,
       "forward": L.forward, "route": L.route, "make_graph": make_graph,
       "dev": [{"kind": k, "graph": g, "expected_cost": T.oracle(g)} for k, g in DEV_CASES],
       "evaluate": evaluate, "_submit": _submit, "_export": _export,
       "_fresh": lambda: L.copy(ORIGINAL)}  # private: agent code may shadow copy

for line in sys.stdin:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            exec(json.loads(line)["code"], env)
        except Exception:
            print(traceback.format_exc(limit=3))
    text = buf.getvalue()
    if not text.startswith("EXPORT "):
        text = text[-3000:] if len(text) > 3000 else text
    sys.stdout.write(json.dumps({"output": text or "[no output]"}) + "\n")
    sys.stdout.flush()
