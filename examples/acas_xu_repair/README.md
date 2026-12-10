# Repairing ACAS Xu's φ2 violations: one agent session, 34 networks

## The problem

ACAS Xu is a family of 45 neural networks that compress the airborne collision-avoidance
tables of ACAS X for unmanned aircraft (Julian et al. 2016). Each network maps an encounter
to five scores; the advisory is the lowest score. The advisories are Clear of Conflict (COC),
weak left, weak right, strong left and strong right.

Katz et al. (Reluplex, CAV 2017) wrote down safety properties for these networks. Property
**φ2** applies when the intruder is distant (ρ ≥ 55,947.691 ft) and much slower than the
ownship (v_own ≥ 1,145 ft/s, v_int ≤ 60 ft/s). Under those conditions, the COC score must
never be the maximal score. **34 of the 36 networks that φ2 applies to violate it**
(Boetius et al., ICML 2023, Table 7). Every network N_{x,y} with x ≥ 2 violates it, except
N3_3 and N4_2.

Repairing these violations is a standard benchmark for neural-network repair. Established
methods repair each network separately: they fine-tune it or solve for it against a verifier
or falsifier.

- **SpecRepair** (Bauer-Marquart et al. 2022), as improved by Boetius et al. 2023:
  counterexample-guided training, with the ERAN verifier proving the result.
- **PRDNN, REASSURE, CARE, ART, PatchPro**: compared in Chi et al. (arXiv 2404.01642).

## What this example does

1. **The task as a Synalinks program.** A `NeuralNetwork` loads N2_1 from its published
   `.nnet` weights and maps an `Encounter` to `Scores`. A custom reward pays 1 when the
   advisory is unchanged and, inside the φ2 region, COC is not maximal.
2. **One agent session.** `program.fit()` with `RLMOptimizer` runs one session on N2_1. It
   sees 96 encounters: 32 are counterexamples, and the labels are the original advisories.
   The agent has 10 `evaluate` calls. It submits a patch program, and the optimizer accepts
   it only if:
   - the patched network rebuilds in safe mode;
   - every encounter it already handled keeps its reward;
   - the patch gives the same predictions on two reparametrized copies of N2_1.
3. **Replay.** The accepted program is replayed, with no agent and no tokens, on all 36 φ2
   networks.
4. **Checks.** Each repaired network is checked three ways:
   - φ2 counterexamples, with a falsifier: 200,000 samples plus 200 steps of gradient
     ascent from the 3,000 worst;
   - advisory fidelity on 1,000,000 random encounters over the whole input domain, and on
     200,000 within the φ2 region;
   - the mean absolute change of the scores.

Before any repair, the falsifier finds counterexamples on exactly the 34 networks known to
violate φ2, including N5_3, the hardest of them. It finds none on N3_3 and N4_2, which are
the two networks proven safe.

## Results: codex/default, reasoning effort medium, 2 seeds

Both sessions were accepted after 3 of 10 evaluations, in 141 s (seed 0) and 163 s (seed 1),
and both transfer checks passed. Each patch program was then replayed on each network in
about 4 s.

| seed | networks with a φ2 counterexample after replay | lowest advisory fidelity, domain / region | largest score MAE |
|---|---|---|---|
| 0 | **0 / 36** | 0.999999 (N3_4, 1 encounter) / 0.999995 (N3_7, 1 encounter) | < 5e-7 |
| 1 | **0 / 36** | **1.0 / 1.0** on every network | < 5e-7 |

Seed 0 in detail:

| | before | after replay |
|---|---|---|
| networks with a φ2 counterexample | 34 / 36 | **0 / 36** |
| advisory fidelity, whole domain (1M samples) | | **1.0** on 35 networks, 0.999999 on N3_4 (1 encounter) |
| advisory fidelity, φ2 region (200k samples) | | **1.0** on 35 networks, 0.999995 on N3_7 (1 encounter) |
| score MAE | | < 5e-7 |

**What the agent wrote** (`results/codex_seed0.json`):
1. **Gate on the region.** The patch widens every hidden layer with ten units that carry
   the distance to the φ2 box, `relu(lo − x)` and `relu(x − hi)`, through to the output.
2. **Cap COC.** Appended ReLU layers compute the highest and lowest of the four other scores.
   They then lower COC to at most their midpoint, plus 1000 × the distance to the box.
3. **Consequences:**
   - Inside the box, COC is below the highest other score, so φ2 holds by construction.
     The only exception is the measure-zero case where all four other scores are equal.
   - Outside the box, the penalty grows with distance. We measured fidelity on the
     full input domain, including the transition near the box boundary.
   - COC is never lowered below the lowest other score, so the advisory cannot change,
     except on exact ties.
4. **Transfer.** Nothing in the patch depends on N2_1's weights, so it repairs every network.

Seed 1 (`results/codex_seed1.json`) found the same design by a more careful route. It does
not hard-code the gain of 1000. Instead it computes the gain for each network by propagating
interval bounds through that network over the φ2 box. The gate is then large enough by
construction on whichever network the patch is replayed on.

## Verification and limits

- The optimizer writes and replays the patch without gradients. The independent falsifier
  uses gradient ascent to search for violations. Its family-wide result is empirical.
- Marabou found a counterexample on original N2_1 and proved φ2 on the exported seed-1
  N2_1 network across 100 sub-boxes, in 968.4 seconds. The exported ReLU network was checked
  against the Keras model on 10,000 sampled inputs. The all-network proof run was stopped.
  [Verifier result](results/marabou_n2_1_seed1.json)
- Advisory fidelity is sampled. The agent rounded the box constants to four decimals,
  and the repair increases the network by four layers and ten units per hidden layer.
- [SpecRepair](https://arxiv.org/abs/2301.11342) and [PatchPro](https://arxiv.org/abs/2404.01642)
  provide related benchmarks. Their evaluation protocols differ. The contribution here is
  a readable patch program discovered once per seed and replayed without per-network
  optimization.

## Run it

```sh
pip install -e ".[neural]"
python examples/acas_xu_repair/acas.py               # which networks violate φ2 (no LM)
python -m examples.acas_xu_repair.run --model codex/default --effort medium \
    --out examples/acas_xu_repair/results/codex_seed0.json
python -m pytest examples/acas_xu_repair/run_test.py  # scripted agent, no LM
```

The `.nnet` files are downloaded on first use into `nnet/` from the Reluplex repository
(CC BY 4.0).

The optional verifier runs separately. Export with the Synalinks environment and verify
the exported files in a Python 3.11 environment with `maraboupy` and NumPy.

```sh
python -m examples.acas_xu_repair.verify export examples/acas_xu_repair/results/codex_seed1.json out/seed1
python -m examples.acas_xu_repair.verify verify out/seed1 --timeout 30 --workers 2
```
