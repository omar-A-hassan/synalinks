# License Apache 2.0
"""Formally verify φ2 on the repaired ACAS Xu networks with Marabou (Katz et al.).

Two steps, because Marabou's wheels stop at Python 3.11:

1. `export` (the Synalinks environment) replays an accepted patch program on every φ2
   network and writes the repaired networks as `.nnet`. A linear hidden layer, such as the
   original output layer that a patch keeps inside the network, is folded into the next
   layer. That is an exact affine composition, so every hidden layer of the file is ReLU,
   as `.nnet` requires.
2. `verify` (any environment with `maraboupy`) asks Marabou, for each network, whether an
   input in the φ2 box has COC >= every other score. This is the unsafe set of the
   VNN-COMP φ2 specification, where ties count as violations. The box is split: a sub-box
   that times out is halved along its widest side, and φ2 is proven when every sub-box is
   UNSAT.

    python examples/acas_xu_repair/verify.py export results/codex_seed1.json out/seed1
    python examples/acas_xu_repair/verify.py verify out/seed1 --timeout 30 --workers 6
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
LO = [0.6, -0.5, -0.5, 0.45, -0.5]  # φ2 box, normalized (see acas.PHI2)
HI = [0.679857769, 0.5, 0.5, 0.5, -0.45]


def fold(stack):
    """Merge every linear hidden layer into the next one."""
    out = []
    for W, b, relu in stack:
        if out and not out[-1][2]:
            W0, b0, _ = out.pop()
            W, b = W0 @ W, b0 @ W + b
        out.append((W, b, relu))
    return out


def save_nnet(stack, path):
    assert all(relu for _, _, relu in stack[:-1]) and not stack[-1][2], "not ReLU-only"
    sizes = [stack[0][0].shape[0]] + [W.shape[1] for W, _, _ in stack]
    n_in = sizes[0]
    lines = [
        "// repaired ACAS Xu network, exported by examples/acas_xu_repair/verify.py",
        f"{len(stack)},{n_in},{sizes[-1]},{max(sizes)},",
        ",".join(map(str, sizes)) + ",",
        "0,",
        ",".join(map(repr, LO)) + ",",
        ",".join(map(repr, HI)) + ",",
        ",".join(["0.0"] * (n_in + 1)) + ",",
        ",".join(["1.0"] * (n_in + 1)) + ",",
    ]
    for W, b, _ in stack:
        lines += [",".join(repr(float(v)) for v in row) + "," for row in W.T]
        lines += [f"{float(v)!r}," for v in b]
    Path(path).write_text("\n".join(lines) + "\n")


async def export(result_path, out_dir):
    import synalinks
    from examples.acas_xu_repair import acas
    from examples.acas_xu_repair import run

    patch = json.loads(Path(result_path).read_text())["patch"]
    optimizer = synalinks.RLMOptimizer()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in acas.PHI2_NETWORKS:
        stack = run.original(name)
        model = acas.to_keras([(W, b) for W, b, _ in stack], run.keras)
        network = synalinks.NeuralNetwork(
            model=model, data_model=run.Scores, max_params=50_000
        ).network
        child, error = await optimizer.replay(patch, network)
        assert error is None, (name, error)
        folded = fold(acas.dense_stack(child))
        # The folded network computes the same scores as the patched one.
        X = np.random.default_rng(0).uniform(*acas.DOMAIN, (10_000, 5))
        assert np.allclose(
            acas.forward(folded, X), acas.forward(acas.dense_stack(child), X), atol=1e-6
        ), name
        save_nnet(folded, out / f"{name}.nnet")
        print(name, [W.shape[1] for W, _, _ in folded], flush=True)


def solve_box(args):
    """Marabou on one sub-box: "unsat", "sat" (with the witness) or "TIMEOUT"."""
    path, lo, hi, timeout = args
    import contextlib
    import io

    from maraboupy import Marabou

    with contextlib.redirect_stdout(io.StringIO()):
        network = Marabou.read_nnet(path)
        x, y = network.inputVars[0].ravel(), network.outputVars[0].ravel()
        for v, a, b in zip(x, lo, hi):
            network.setLowerBound(v, a)
            network.setUpperBound(v, b)
        for i in range(1, 5):  # unsafe: y0 >= y_i, i.e. y_i - y0 <= 0
            network.addInequality([y[i], y[0]], [1.0, -1.0], 0.0)
        options = Marabou.createOptions(timeoutInSeconds=timeout, verbosity=0)
        status, values, _ = network.solve(options=options, verbose=False)
    witness = [values[v] for v in x] if status == "sat" else None
    return status, witness


def halve(lo, hi):
    k = int(np.argmax(np.subtract(hi, lo)))
    mid = (lo[k] + hi[k]) / 2
    return [(lo, hi[:k] + [mid] + hi[k + 1 :]), (lo[:k] + [mid] + lo[k + 1 :], hi)]


def prove(path, timeout, pool, presplit=5):
    """Prove φ2 on one network by input splitting: the box starts as 2**presplit sub-boxes,
    and a sub-box that times out is halved along its widest side. The box is proven when
    every sub-box is UNSAT."""
    boxes, solved = [(LO, HI)], 0
    for _ in range(presplit):
        boxes = [half for box in boxes for half in halve(*box)]
    while boxes:
        results = pool.map(solve_box, [(str(path), lo, hi, timeout) for lo, hi in boxes])
        pending = []
        for (lo, hi), (status, witness) in zip(boxes, results):
            if status == "sat":
                return {"result": "counterexample", "input": witness}
            if status == "unsat":
                solved += 1
                continue
            pending += halve(lo, hi)
        boxes = pending
    return {"result": "proven", "sub-boxes": solved}


def verify(in_dir, timeout, workers):
    from multiprocessing import Pool

    results = {}
    with Pool(workers) as pool:
        for path in sorted(Path(in_dir).glob("N*.nnet")):
            started = time.time()
            results[path.stem] = prove(path, timeout, pool)
            results[path.stem]["seconds"] = round(time.time() - started, 1)
            print(path.stem, json.dumps(results[path.stem]), flush=True)
    (Path(in_dir) / "marabou.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "export":
        import asyncio

        asyncio.run(export(sys.argv[2], sys.argv[3]))
    else:
        args = sys.argv[2:]
        timeout = int(args[args.index("--timeout") + 1]) if "--timeout" in args else 30
        workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 6
        verify(args[0], timeout, workers)
