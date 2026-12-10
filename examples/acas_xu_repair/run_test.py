# License Apache 2.0
"""The ACAS Xu repair, end to end, with a scripted agent (no LM, no tokens).

The reference patch appends ReLU layers that compute coc' = min(coc, max(others) - eps).
coc can then never be maximal, and the lowest score, which is the advisory, cannot
change. The optimizer accepts the patch on N2_1, and the same program repairs N5_3, the
hardest violating network for the falsifier.
"""

import asyncio
import json
import unittest
from unittest.mock import patch

try:
    from examples.acas_xu_repair import run
except ImportError:  # the `neural` extra (keras, jax) is optional
    run = None

REFERENCE = '''
def patch(network):
    import copy
    net = copy.deepcopy(network)
    config = net["architecture"]["config"]
    layers, eps = config["layers"], 1e-4

    def dense(n_in, units, relu, index):
        """Append a Dense layer of `units` (coefficients over the n_in inputs, bias)."""
        layer = copy.deepcopy(layers[-1])
        name = f"phi2_guard_{index}"
        layer["config"].update(name=name, units=len(units),
                               activation="relu" if relu else "linear")
        layer["build_config"] = {"input_shape": [None, n_in]}
        layers.append(layer)
        prefix = f"{config['name']}/{name}/"
        net["weights"][prefix + "kernel"] = [[u[0][i] for u in units] for i in range(n_in)]
        net["weights"][prefix + "bias"] = [u[1] for u in units]

    def term(n, coefs, bias=0.0):
        row = [0.0] * n
        for i, c in coefs:
            row[i] += c
        return row, bias

    # Layer 1, on the 5 scores s: signed copies of s, plus relu(s1 - s2) and relu(s3 - s4).
    units = []
    for i in range(5):
        units += [term(5, [(i, 1)]), term(5, [(i, -1)])]
    units += [term(5, [(1, 1), (2, -1)]), term(5, [(3, 1), (4, -1)])]
    dense(5, units, True, 1)
    s = [[(2 * i, 1), (2 * i + 1, -1)] for i in range(5)]  # s_i on layer-1 units
    m12, m34 = s[2] + [(10, 1)], s[4] + [(11, 1)]  # max(s1, s2), max(s3, s4)

    # Layer 2: signed copies of s, m12, m34, plus relu(m12 - m34).
    units = []
    for e in s + [m12, m34]:
        units += [term(12, e), term(12, [(i, -c) for i, c in e])]
    units.append(term(12, m12 + [(i, -c) for i, c in m34]))
    dense(12, units, True, 2)
    s = [[(2 * i, 1), (2 * i + 1, -1)] for i in range(5)]
    top = [(12, 1), (13, -1), (14, 1)]  # max(others) = m34 + relu(m12 - m34)

    # Layer 3: signed copies of s, plus t = relu(s0 - max(others) + eps).
    units = []
    for e in s:
        units += [term(15, e), term(15, [(i, -c) for i, c in e])]
    units.append(term(15, s[0] + [(i, -c) for i, c in top], eps))
    dense(15, units, True, 3)

    # Output: coc' = s0 - t, the other scores unchanged.
    out = [term(11, [(0, 1), (1, -1), (10, -1)])]
    out += [term(11, [(2 * i, 1), (2 * i + 1, -1)]) for i in range(1, 5)]
    dense(11, out, False, 4)
    return net
'''


def agent_turn(code):
    call = {
        "id": "c",
        "type": "function",
        "function": {"name": "run_python_code", "arguments": json.dumps({"code": code})},
    }
    return {"choices": [{"message": {"content": "", "tool_calls": [call]}}]}


@unittest.skipIf(run is None, "requires the `neural` extra (keras, jax)")
class RepairTest(unittest.TestCase):
    def test_reference_patch_repairs_n2_1_and_replays_on_n5_3(self):
        code = f"print(evaluate(patch={REFERENCE!r}))\nsubmit(result={{'patch': {REFERENCE!r}}})"
        with patch("litellm.acompletion", side_effect=[agent_turn(code)]):
            optimizer, template, _ = asyncio.run(
                run.repair("ollama/mistral", None, 3, 4, 0)
            )
        report = optimizer.reports[0]
        self.assertTrue(report["accepted"], report.get("reason"))
        self.assertEqual(report["transfer"], "passed")
        for name in ("N2_1", "N5_3"):
            stack = run.original(name)
            weights = [a for W, b, _ in stack for a in (W, b)]
            network = {
                **template,
                "weights": {k: v.tolist() for k, v in zip(template["weights"], weights)},
            }
            child, error = asyncio.run(optimizer.replay(REFERENCE, network))
            self.assertIsNone(error)
            result = run.check(stack, run.acas.dense_stack(child))
            self.assertEqual(result["phi2 counterexamples"], 0, name)
            self.assertEqual(result["fidelity (domain)"], 1.0, name)
