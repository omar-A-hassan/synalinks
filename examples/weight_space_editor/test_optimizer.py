# License Apache 2.0
"""program.fit() with WeightSpaceOptimizer and a scripted LLM: the patch is accepted,
logged, survives save/load, and a patch that breaks old routes is rejected."""

import asyncio
import tempfile
import unittest

import numpy as np

import synalinks

from . import loopnet as L
from . import run
from . import tasks as T
from .optimizer import weights_of, LoopNet, RouteQuery, WeightSpaceOptimizer, answer_of, query_of
from .test_editor import REFERENCE, scripted

BREAKS = REFERENCE.replace('W["msg_b1"] = np.append(W["msg_b1"], 0.0)', 'W["msg_b1"] = np.append(W["msg_b1"], 1.0)')
# Dead on A (pre-activations stay below 1e6), but leaks on a disguised copy whose are larger.
LEAKY = """```submit
def patch(W):
    import numpy as np
    W = copy(W)
    W["msg_w1"] = np.vstack([W["msg_w1"], W["msg_w1"]])
    W["msg_b1"] = np.concatenate([W["msg_b1"], W["msg_b1"] - 1e6])
    W["msg_w2"] = np.hstack([W["msg_w2"], W["msg_w2"]])
    return W
```"""


async def fit(llm):
    cases = T.c1_cases(101, 6, 6, 10)
    x = np.array([query_of(g) for _, g in cases], dtype="object")
    y = np.array([answer_of(g, (lambda p: p)(T.oracle_path(g) or [])) for _, g in cases], dtype="object")
    inputs = synalinks.Input(data_model=RouteQuery)
    program = synalinks.Program(inputs=inputs, outputs=await LoopNet(name="planner")(inputs))
    regression = [g for k, g in T.c1_cases(301, 20, 6, 12) if k == "clean"]
    opt = WeightSpaceOptimizer(requirement=run.REQUIREMENTS["c1"], regression=regression, llm=llm,
                               budget=3, turns=2)
    program.compile(reward=synalinks.rewards.ExactMatch(in_mask=["cost"]), optimizer=opt)
    await program.fit(x=x, y=y, batch_size=len(x), epochs=1, verbose=0)
    return program, opt, cases


class OptimizerTest(unittest.TestCase):
    def test_fit_accepts_and_saves(self):
        program, opt, cases = asyncio.run(fit(scripted([REFERENCE])))
        self.assertTrue(opt.sessions[0]["accepted"])
        var = program.trainable_variables[0]
        self.assertEqual(len(var.get("patches")), 1)
        W = weights_of(var)
        self.assertEqual(T.score(W, cases), {"clean": "6/6", "closure": "6/6"})
        path = tempfile.mktemp(suffix=".json")
        program.save(path)
        loaded = synalinks.Program.load(path)
        self.assertEqual(L.to_json(weights_of(loaded.trainable_variables[0])), L.to_json(W))

    def test_gate_rejects_broken_patch(self):
        program, opt, _ = asyncio.run(fit(scripted([BREAKS])))
        self.assertFalse(opt.sessions[0]["accepted"])
        self.assertEqual(opt.sessions[0]["rejected_by"], "retention gate")
        self.assertEqual(program.trainable_variables[0].get("edge_fields"), ["cost"])

    def test_transfer_check_rejects_internals_dependent_patch(self):
        program, opt, _ = asyncio.run(fit(scripted([LEAKY])))
        self.assertEqual(opt.sessions[0].get("rejected_by"), "transfer check")
        self.assertEqual(program.trainable_variables[0].get("edge_fields"), ["cost"])


if __name__ == "__main__":
    unittest.main()
