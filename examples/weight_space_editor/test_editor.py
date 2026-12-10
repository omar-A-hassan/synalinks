# License Apache 2.0
"""Zero-token checks: constructed checkpoints match the oracle, and the whole edit ->
submit -> replay pipeline works with a scripted LLM holding a reference patch."""

import unittest

from . import editor, run
from . import loopnet as L
from . import tasks as T

# Reference patch (written by hand, used only to prove the task is solvable): a new
# hidden unit fires on a forbidden edge and drives every message channel far below 0,
# so under max(0, messages) the edge behaves as if deleted, whatever the internals.
REFERENCE = '''```submit
import copy  # shadows the sandbox's copy(); replay must not depend on it


def patch(W):
    import numpy as np
    W = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in W.items()}
    W["edge_fields"] = W["edge_fields"] + ["failed"]
    H, d = W["msg_w1"].shape[0], W["node_in"].shape[0]
    W["msg_w1"] = np.pad(W["msg_w1"], [(0, 1), (0, 1)])
    W["msg_w1"][H, -1] = 1.0
    W["msg_b1"] = np.append(W["msg_b1"], 0.0)
    W["msg_w2"] = np.pad(W["msg_w2"], [(0, 0), (0, 1)])
    W["msg_w2"][:, H] = -1e12
    return W
```'''


def scripted(replies):
    it = iter(replies)
    return lambda system, prompt: (next(it), {"cost_usd": 0, "in": 0, "out": 0})


class EditorTest(unittest.TestCase):
    def test_pipeline_and_transfer(self):
        editor.CODE_TIMEOUT = 3
        cps = run.checkpoints()
        dev = T.c1_cases(101, 6, 6, 10)
        test = T.c1_cases(201, 30, 10, 20)
        llm = scripted(["```python\nprint(evaluate(W))\n```", "```python\nwhile True: pass\n```", REFERENCE])
        patch, rec = editor.edit(cps["A"], dev, run.REQUIREMENTS["c1"], llm, budget=3, turns=4)
        self.assertIsNotNone(patch, rec["transcript"])
        self.assertEqual(rec["evals_used"], 1)
        self.assertIn("timed out", rec["transcript"][1]["output"])
        for name, W in cps.items():
            W2 = editor.replay(patch, W)
            rep = run.report(W2, W, test)["equivalent_to_base"]
            self.assertEqual(rep, {"clean": "30/30", "closure": "30/30"}, name)
        for name in ("A", "B"):
            self.assertEqual(T.score(editor.replay(patch, cps[name]), test),
                             {"clean": "30/30", "closure": "30/30"})


if __name__ == "__main__":
    unittest.main()
