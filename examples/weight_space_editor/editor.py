# License Apache 2.0
"""A live weight-space editor: an LLM inspects a checkpoint in a Python sandbox,
spends a budget of DEV evaluations, and submits a patch *program*.

The program, not the weights, is the deliverable: it is replayed without the
LLM on other checkpoints. TEST cases never enter the sandbox.
"""

import json
import pickle
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import loopnet as L
from . import tasks as T

REPO = Path(__file__).resolve().parents[2]
SERVER = Path(__file__).with_name("sandbox_server.py")
CODE_TIMEOUT = 60  # seconds per executed block

SYSTEM = """You edit the weights of a small neural network directly. There is no gradient training.
You work in a persistent Python sandbox with numpy. Every reply: short reasoning, then exactly one
```python``` block, which is executed; you then see what it printed (clipped to 3000 characters).
When done, reply with one ```submit``` block holding a self-contained `def patch(W):` (imports
inside it) that returns the edited weights.

THE NETWORK. The runner is fixed; only W changes. A graph has n nodes, directed edges u->v, a goal
and a source. Let d = node state width, H = message hidden width, H2 = update hidden width.
  h0[v]   = node_in @ [is_goal(v), 1]
  repeat until h stops changing (at most n loops):
    z[e]    = relu(msg_w1 @ concat(h[v], x[e]) + msg_b1)        for each edge e = u->v
    msg[e]  = msg_w2 @ z[e] + msg_b2
    agg[u]  = elementwise max of 0 and msg[e] over u's outgoing edges (0 if none)
    h[u]    = upd_w2 @ relu(upd_w1 @ concat(h[u], agg[u]) + upd_b1) + upd_b2
  reachable[u] = reach_head[:d] @ h[u] + reach_head[d] > 0
  next_hop[u]  = end of u's outgoing edge with the largest ptr_head @ msg[e] (first one on ties)
The route follows next_hop from the source to the goal; [] means unreachable.
x[e] holds the edge input fields listed in W['edge_fields'], in that order. A field is read from
the edge if the edge has it, otherwise from the query (broadcast to every edge).
W keys: edge_fields (list of str), node_in (d,2), msg_w1 (H, d+len(edge_fields)), msg_b1 (H,),
msg_w2 (d,H), msg_b2 (d,), upd_w1 (H2,2d), upd_b1 (H2,), upd_w2 (d,H2), upd_b2 (d,),
reach_head (d+1,), ptr_head (d,). Shapes may change: you may append input fields (name to
edge_fields plus a matching column at the end of msg_w1) and add hidden units. check(W) validates.
Available inputs: edge fields cost, failed, truck_banned, toll (each 0/1 except cost); query fields\nis_truck, avoid_tolls (0/1).
This checkpoint currently reads: {fields}. It routes correctly by cost on graphs without flags.

REQUIREMENT: {requirement}
Every route where the requirement does not apply must stay exactly the same.

SANDBOX NAMES: W (the checkpoint), check(W), copy(W), forward(W, graph, trace=True) -> dict with
reachable, next_hop, states (node states per loop), edge_hidden (z), messages, pointer_scores;
route(W, graph) -> path list, [] unreachable, None broken; make_graph(n, start, end, cost, source,
goal, failed=[0/1 per edge], truck_banned=[...], toll=[...], is_truck=0/1,\navoid_tolls=0/1); dev: list of dicts with kind, graph,
expected_cost (None = unreachable); evaluate(W2) -> DEV accuracy per kind plus how many routes
changed versus the original, limited to {budget} calls. forward and route are free.

TRANSFER. patch(W) will be run later, without you, on other checkpoints of this architecture with
the same behaviour but different internals (units permuted and rescaled, node state linearly
mixed, or trained by gradient descent). Do not hard-code indices found in this checkpoint. patch may
use numpy, check, copy, forward, route and make_graph, but not evaluate or dev.
You have at most {turns} replies, this one included in the count."""


class Sandbox:
    """A persistent Python process speaking JSON lines; restarted on timeout."""

    def __init__(self, setup):
        self.setup = setup
        self.start()

    def start(self):
        self.proc = subprocess.Popen(
            [sys.executable, "-I", str(SERVER), str(REPO), self.setup],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def run(self, code, timeout=None):
        timeout = timeout or CODE_TIMEOUT
        self.proc.stdin.write(json.dumps({"code": code}) + "\n")
        self.proc.stdin.flush()
        out = []

        def read():
            out.append(self.proc.stdout.readline())

        import threading
        t = threading.Thread(target=read, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive() or not out or not out[0]:
            self.proc.kill()
            self.start()
            return f"[timed out after {timeout}s; the sandbox was restarted and its state was lost]"
        return json.loads(out[0])["output"]

    def close(self):
        self.proc.kill()


def claude_cli(model="haiku"):
    """LLM backend: headless Claude Code with no tools; returns (text, usage)."""
    def call(system, prompt):
        cmd = ["claude", "-p", "--model", model, "--system-prompt", system, "--tools", "",
               "--disable-slash-commands", "--setting-sources", "", "--output-format", "json"]
        res = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=600)
        data = json.loads(res.stdout)
        u = data.get("usage", {})
        return data["result"], {"cost_usd": data.get("total_cost_usd", 0.0),
                                "in": u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
                                + u.get("cache_read_input_tokens", 0),
                                "out": u.get("output_tokens", 0)}
    return call


def codex_cli(model=None, effort="medium"):
    """LLM backend: codex exec in a read-only sandbox, no MCP servers; final message plus usage."""
    def call(system, prompt):
        with tempfile.TemporaryDirectory() as tmp:
            last = Path(tmp) / "last.txt"
            cmd = ["codex", "exec", "--json", "--skip-git-repo-check", "-s", "read-only", "-C", tmp,
                   "-c", f"model_reasoning_effort={effort}", "-c", "mcp_servers={}", "-c", "notify=[]",
                   "--output-last-message", str(last)]
            if model:
                cmd += ["-m", model]
            res = subprocess.run(cmd + ["-"], input=system + "\n\n" + prompt, capture_output=True,
                                 text=True, timeout=900)
            use = [json.loads(x)["usage"] for x in res.stdout.splitlines() if '"usage"' in x]
            return last.read_text(), {"cost_usd": None, "in": sum(u.get("input_tokens", 0) for u in use),
                                      "out": sum(u.get("output_tokens", 0) for u in use)}
    return call


def block(text, tag):
    m = re.findall(rf"```{tag}\s*\n(.*?)```", text, re.S)
    return m[-1] if m else None


def edit(W, dev, requirement, llm, budget=20, turns=12, log=None):
    """Run one editing session. Returns (patch_source or None, transcript dict)."""
    tmp = tempfile.mkdtemp(prefix="wse-")
    setup = str(Path(tmp) / "setup.pkl")
    pickle.dump({"W": L.to_json(W), "dev": dev, "budget": budget}, open(setup, "wb"))
    box = Sandbox(setup)
    system = SYSTEM.format(fields=W["edge_fields"], requirement=requirement, budget=budget, turns=turns)
    history, usage, t0 = [], [], time.time()
    patch_src = None
    try:
        for turn in range(1, turns + 1):
            prompt = "".join(f"\n=== YOUR REPLY {i} ===\n{r}\n=== SANDBOX OUTPUT ===\n{o}\n"
                             for i, (r, o) in enumerate(history, 1))
            prompt += f"\nReply {turn} of {turns}." + (" This is your last reply: submit now." if turn == turns else "")
            reply, use = llm(system, prompt or "Begin.")
            usage.append(use)
            sub = block(reply, "submit")
            if sub:
                out = box.run(sub + "\n_submit(patch)")
                if "SUBMITTED;" in out:
                    patch_src = sub
                    history.append((reply, out))
                    break
                history.append((reply, out + "\n[submission rejected; fix and submit again]"))
                continue
            code = block(reply, "python")
            out = box.run(code) if code else "[no python block found; reply with exactly one python block]"
            history.append((reply, out))
    finally:
        box.close()
    record = {"requirement": requirement, "turns": len(history), "seconds": round(time.time() - t0, 1),
              "cost_usd": sum(u["cost_usd"] or 0 for u in usage),
              "tokens_in": sum(u["in"] or 0 for u in usage), "tokens_out": sum(u["out"] or 0 for u in usage),
              "evals_used": _evals_used(history, budget), "patch": patch_src,
              "transcript": [{"reply": r, "output": o} for r, o in history]}
    if log:
        Path(log).write_text(json.dumps(record, indent=1))
    return patch_src, record


def _evals_used(history, budget):
    left = [int(m) for _, o in history for m in re.findall(r"evaluations left: (\d+)", o)]
    return budget - min(left) if left else 0


def replay(patch_src, W, timeout=120):
    """Run a submitted patch program on another checkpoint, with no DEV data or evaluate()."""
    tmp = tempfile.mkdtemp(prefix="wse-replay-")
    setup = str(Path(tmp) / "setup.pkl")
    pickle.dump({"W": L.to_json(W), "dev": [], "budget": 0}, open(setup, "wb"))
    box = Sandbox(setup)
    try:
        out = box.run(patch_src + "\n_export(patch(_fresh()))", timeout=timeout)
    finally:
        box.close()
    if not out.startswith("EXPORT "):
        raise RuntimeError(out[-2000:])
    return L.from_json(json.loads(out[len("EXPORT "):]))


def transfer_check(patch_src, W, graphs, seeds=(1, 2)):
    """Routes on which the patch disagrees with itself across function-identical disguises of W.

    disguise() changes only the internals, so a patch that relies on this checkpoint's
    indices or magnitudes routes differently on the disguised copy. Routes are compared by
    cost: equal-cost ties may break differently under float noise. Returns the count."""
    def key(g, path):
        cost = T.path_cost(g, path) if path else None
        return path if cost is None else round(cost, 9)

    W2 = replay(patch_src, W)
    mine = [key(g, L.route(W2, g)) for g in graphs]
    return sum(key(g, L.route(replay(patch_src, L.disguise(W, s)), g)) != r
               for s in seeds for g, r in zip(graphs, mine))
