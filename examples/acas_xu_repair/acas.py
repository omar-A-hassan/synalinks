# License Apache 2.0
"""ACAS Xu networks, the φ2 safety property, and a falsifier (no LM, no tokens).

The 45 ACAS Xu networks (Julian et al. 2016) are distributed in the `.nnet` format
(CC BY 4.0) with Reluplex (Katz et al. 2017): 5 inputs, six ReLU layers of 50 units,
5 scores. The advisory is the score with the **lowest** value, among COC (clear of
conflict), weak left, weak right, strong left and strong right.

φ2 (Katz et al. 2017) concerns the networks N_{x,y} with x >= 2. When the intruder is
distant (rho >= 55947.691 ft) and much slower than the ownship (v_own >= 1145 ft/s,
v_int <= 60 ft/s), the COC score must not be the maximal score. Many of those
networks are known to violate it.

The networks take inputs normalized as `(raw - mean) / range`, with the means and ranges
in the file. Here everything is in those network coordinates: the φ2 region becomes a box
(`PHI2`), and the scores are the raw network outputs. The output normalization is a
positive affine map, so the order of the scores is unchanged.
"""

import urllib.request
from pathlib import Path

import numpy as np

URL = "https://raw.githubusercontent.com/guykatzz/ReluplexCav2017/master/nnet/"
NAMES = [f"N{i}_{j}" for i in range(1, 6) for j in range(1, 10)]
PHI2_NETWORKS = [n for n in NAMES if not n.startswith("N1_")]
ADVISORIES = ["coc", "weak_left", "weak_right", "strong_left", "strong_right"]

# Input box of the networks, and the φ2 region, in normalized coordinates. Raw ranges:
# rho [0, 60760], theta and psi [-pi, pi], v_own [100, 1200], v_int [0, 1200]. The means
# and ranges are identical in all 45 files (checked by `load`).
MEAN = np.array([19791.091, 0.0, 0.0, 650.0, 600.0])
RANGE = np.array([60261.0, 6.28318530718, 6.28318530718, 1100.0, 1200.0])
RAW_LO = np.array([0.0, -3.141593, -3.141593, 100.0, 0.0])
RAW_HI = np.array([60760.0, 3.141593, 3.141593, 1200.0, 1200.0])
DOMAIN = ((RAW_LO - MEAN) / RANGE, (RAW_HI - MEAN) / RANGE)
PHI2 = (
    (np.array([55947.691, RAW_LO[1], RAW_LO[2], 1145.0, RAW_LO[4]]) - MEAN) / RANGE,
    (np.array([RAW_HI[0], RAW_HI[1], RAW_HI[2], RAW_HI[3], 60.0]) - MEAN) / RANGE,
)


def load(name, cache):
    """The `[(W, b), ...]` of network `name` (e.g. "N2_1"), downloaded once into `cache`."""
    i, j = name[1:].split("_")
    path = Path(cache) / f"ACASXU_run2a_{i}_{j}_batch_2000.nnet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL + path.name, path)
    lines = [l for l in path.read_text().splitlines() if not l.startswith("//")]
    rows = [[float(v) for v in l.split(",") if v.strip()] for l in lines]
    sizes = [int(v) for v in rows[1]]
    mean, rng = np.array(rows[5][:5]), np.array(rows[6][:5])
    assert np.allclose(mean, MEAN) and np.allclose(rng, RANGE), path
    k, layers = 7, []
    for n_in, n_out in zip(sizes, sizes[1:]):
        W = np.array(rows[k : k + n_out]).T  # stored as (out, in)
        b = np.array(rows[k + n_out : k + 2 * n_out]).ravel()
        layers.append((W, b))
        k += 2 * n_out
    return layers


def to_keras(layers, keras):
    model = keras.Sequential(
        [keras.Input((layers[0][0].shape[0],))]
        + [
            keras.layers.Dense(
                W.shape[1], activation="relu" if i < len(layers) - 1 else None
            )
            for i, (W, _) in enumerate(layers)
        ]
    )
    model.set_weights([a for layer in layers for a in layer])
    return model


def dense_stack(network):
    """`[(W, b, relu?), ...]` of a Sequential of Dense layers in `KerasNetwork` JSON,
    or None if it holds any other layer."""
    stack = []
    for layer in network["architecture"]["config"]["layers"]:
        if layer["class_name"] == "InputLayer":
            continue
        if layer["class_name"] != "Dense":
            return None
        config = layer["config"]
        if config["activation"] not in ("relu", "linear"):
            return None
        prefix = f"{network['architecture']['config']['name']}/{config['name']}/"
        W = np.array(network["weights"][prefix + "kernel"])
        b = np.array(network["weights"].get(prefix + "bias", np.zeros(W.shape[1])))
        stack.append((W, b, config["activation"] == "relu"))
    return stack


def forward(stack, X):
    for W, b, relu in stack:
        X = X @ W + b
        if relu:
            X = np.maximum(X, 0)
    return X


def margin_and_grad(stack, X):
    """`coc - max(others)` per row (> 0 means φ2 violated) and its input gradient."""
    acts, masks = X, []
    for W, b, relu in stack:
        acts = acts @ W + b
        masks.append(acts > 0 if relu else None)
        if relu:
            acts = np.maximum(acts, 0)
    best = 1 + np.argmax(acts[:, 1:], axis=1)
    margin = acts[:, 0] - acts[np.arange(len(X)), best]
    G = np.zeros_like(acts)
    G[:, 0] = 1
    G[np.arange(len(X)), best] -= 1
    for (W, _, _), mask in zip(reversed(stack), reversed(masks)):
        if mask is not None:
            G = G * mask
        G = G @ W.T
    return margin, G


def falsify(stack, seed=0, samples=200000, starts=3000, steps=200):
    """Counterexamples of φ2: uniform samples, then projected gradient ascent on the
    margin from the best starts. Finding none is evidence, not proof."""
    rng = np.random.default_rng(seed)
    lo, hi = PHI2
    X = rng.uniform(lo, hi, (samples, 5))
    margin, _ = margin_and_grad(stack, X)
    found = [X[margin > 0]]
    Z = X[np.argsort(-margin)[:starts]]
    step = (hi - lo) / 20
    for _ in range(steps):
        _, G = margin_and_grad(stack, Z)
        Z = np.clip(Z + step * np.sign(G), lo, hi)
        margin, _ = margin_and_grad(stack, Z)
        found.append(Z[margin > 0])
        step *= 0.95
    return np.concatenate(found)


def advisories(stack, X):
    return np.argmin(forward(stack, X), axis=1)


if __name__ == "__main__":  # survey: which networks violate φ2
    import sys

    cache = sys.argv[1] if len(sys.argv) > 1 else "examples/acas_xu_repair/nnet"
    for name in PHI2_NETWORKS:
        stack = [(W, b, True) for W, b in load(name, cache)]
        stack[-1] = (*stack[-1][:2], False)
        cex = falsify(stack)
        print(name, "violated" if len(cex) else "no counterexample", len(cex))
