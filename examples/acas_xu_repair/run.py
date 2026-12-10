# License Apache 2.0
"""Repair ACAS Xu's φ2 violations with one `RLMOptimizer` session, then replay the patch
program on every violating network.

34 of the 36 ACAS Xu networks to which φ2 applies violate it. They are listed in Boetius
et al. (ICML 2023, Table 7), and `acas.falsify` finds exactly those 34. Established repair
methods run per network: they fine-tune or solve against a verifier for each of the 34.
Here the agent edits only N2_1, inside `program.fit()`. Its reward asks for two things on
96 encounters: φ2 holds, and the advisory (the lowest score) is unchanged. The submitted
patch program is then replayed, with no agent and no tokens, on all 34 networks. Each
replayed network is checked in three ways:

- **φ2**: counterexamples found by the falsifier (sampling plus gradient attack). Zero is
  evidence, not a proof.
- **fidelity**: the share of 1,000,000 random encounters over the whole input domain whose
  advisory is unchanged, and the same share within the φ2 region.
- **MAE**: the mean absolute change of the scores.

    python examples/acas_xu_repair/run.py --model codex/default --effort medium
"""

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np

import synalinks
from examples.acas_xu_repair import acas

os.environ.setdefault("KERAS_BACKEND", "numpy")  # its NumPy backend needs jax
import keras  # noqa: E402

HERE = Path(__file__).parent


class Encounter(synalinks.DataModel):
    """An encounter in the networks' normalized input coordinates."""

    rho: float
    theta: float
    psi: float
    v_own: float
    v_int: float


class Scores(synalinks.DataModel):
    """The five advisory scores; the advisory is the lowest."""

    coc: float
    weak_left: float
    weak_right: float
    strong_left: float
    strong_right: float


class Expected(synalinks.DataModel):
    advisory: int
    in_phi2: bool


DESCRIPTION = f"""ACAS Xu collision-avoidance network. Inputs: rho, theta, psi, v_own, \
v_int, normalized. Outputs: the scores of coc, weak_left, weak_right, strong_left, \
strong_right; the advisory is the LOWEST score. Safety property phi2: for inputs in the \
box lo={acas.PHI2[0].round(4).tolist()} hi={acas.PHI2[1].round(4).tolist()}, the coc \
score must never be the maximal score (ties count as maximal). Every advisory must stay \
the same."""


async def phi2_reward(y_true, y_pred):
    """1 if the advisory is unchanged and, inside the φ2 region, coc is not maximal."""
    scores = np.array([y_pred.get(k) for k in acas.ADVISORIES])
    kept = int(np.argmin(scores)) == y_true.get("advisory")
    safe = not y_true.get("in_phi2") or scores[0] < scores[1:].max()
    return float(kept and safe)


def original(name):
    stack = [(W, b, True) for W, b in acas.load(name, HERE / "nnet")]
    stack[-1] = (*stack[-1][:2], False)
    return stack


def dataset(stack, rng, n=96):
    """A third of the encounters are φ2 counterexamples, a third are other φ2-region
    points and a third come from the whole domain. Labels come from the original network."""
    cex = acas.falsify(stack, seed=int(rng.integers(1 << 30)))
    X = np.concatenate(
        [
            cex[rng.choice(len(cex), n // 3)],
            rng.uniform(*acas.PHI2, (n // 3, 5)),
            rng.uniform(*acas.DOMAIN, (n - 2 * (n // 3), 5)),
        ]
    )
    lo, hi = acas.PHI2
    in_phi2 = np.all((X >= lo) & (X <= hi), axis=1)
    advisory = acas.advisories(stack, X)
    x = np.array(
        [Encounter(**dict(zip(Encounter.model_fields, map(float, r)))) for r in X]
    )
    y = np.array(
        [Expected(advisory=int(a), in_phi2=bool(p)) for a, p in zip(advisory, in_phi2)]
    )
    return x, y


def check(stack, patched, seed=0):
    """φ2 counterexamples, advisory fidelity and score MAE of `patched` against `stack`."""
    rng = np.random.default_rng(seed)
    domain = rng.uniform(*acas.DOMAIN, (1_000_000, 5))
    region = rng.uniform(*acas.PHI2, (200_000, 5))
    old, new = acas.forward(stack, domain), acas.forward(patched, domain)
    return {
        "phi2 counterexamples": len(acas.falsify(patched, seed=seed)),
        "fidelity (domain)": round(float(np.mean(old.argmin(1) == new.argmin(1))), 6),
        "fidelity (phi2 region)": round(
            float(
                np.mean(
                    acas.advisories(stack, region) == acas.advisories(patched, region)
                )
            ),
            6,
        ),
        "score MAE": round(float(np.mean(np.abs(old - new))), 6),
    }


async def repair(model, effort, budget, iterations, seed, train_on="N2_1"):
    stack = original(train_on)
    network = synalinks.NeuralNetwork(
        model=acas.to_keras([(W, b) for W, b, _ in stack], keras),
        data_model=Scores,
        description_of_io=DESCRIPTION,
        max_params=50_000,
    ).network
    inputs = synalinks.Input(data_model=Encounter)
    outputs = await synalinks.NeuralNetwork(
        network=network, data_model=Scores, max_params=50_000
    )(inputs)
    program = synalinks.Program(
        inputs=inputs, outputs=outputs, description="ACAS Xu advisory scores"
    )
    optimizer = synalinks.RLMOptimizer(
        language_model=synalinks.language_models.get(model),
        max_evaluations=budget,
        max_iterations=iterations,
        reasoning_effort=effort,
    )
    program.compile(reward=phi2_reward, optimizer=optimizer)
    rng = np.random.default_rng(seed)
    x, y = dataset(stack, rng)
    started = time.time()
    await program.fit(
        x=x, y=y, validation_data=dataset(stack, rng), epochs=1, batch_size=96, verbose=0
    )
    return optimizer, network, time.time() - started


async def replay_all(optimizer, patch, template):
    """Replay `patch` on every φ2 network (zero tokens) and check each result."""
    results = {}
    for name in acas.PHI2_NETWORKS:
        stack = original(name)
        weights = dict(zip(template["weights"], [a for W, b, _ in stack for a in (W, b)]))
        network = {**template, "weights": {k: v.tolist() for k, v in weights.items()}}
        started = time.time()
        child, error = await optimizer.replay(patch, network)
        elapsed = time.time() - started
        patched = acas.dense_stack(child) if child else None
        if patched is None:
            results[name] = {"error": error or "not a Sequential of Dense layers"}
            continue
        results[name] = {"replay seconds": round(elapsed, 2), **check(stack, patched)}
        print(name, json.dumps(results[name]), flush=True)
    return results


async def main(model, effort, budget, iterations, seed, out):
    optimizer, template, seconds = await repair(model, effort, budget, iterations, seed)
    report = optimizer.reports[0]
    result = {
        "model": model,
        "budget": budget,
        "seed": seed,
        "session": {k: v for k, v in report.items() if k != "patch"},
        "session seconds": round(seconds),
        "patch": report.get("patch"),
    }
    print(json.dumps(result["session"], indent=1), flush=True)
    if report.get("patch"):
        result["replay"] = await replay_all(optimizer, report["patch"], template)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort")
    ap.add_argument("--budget", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    asyncio.run(main(a.model, a.effort, a.budget, a.iterations, a.seed, a.out))
