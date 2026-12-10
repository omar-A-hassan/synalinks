# Weight-space editor: an LLM adds capabilities to a neural network, one patch at a time

An LLM agent edits the weights of a small looped neural network in a Python sandbox. It has
no gradients and a fixed budget of DEV evaluations. It submits a **patch program** rather
than a set of weights. Each patch adds a routing rule. A retention gate rejects any patch
that changes old behaviour. The same program is then replayed, without the LLM, on two
other checkpoints, one of them trained by gradient descent.

Everything below ran on an 8 GB MacBook (CPU). The editor was Claude Haiku 5.5, run
headless, in 15 live sessions costing **$0.33** in total (753K input and 427K output tokens).
One cross-check session used codex (gpt-6.2-sol, reasoning effort medium): 78K input and
3K output tokens.

## Setup

**Network** (`loopnet.py`). This is a generic message-passing block, looped until it
reaches a fixed point. Per edge, a 1-hidden-layer ReLU MLP produces a message. Each node
takes the elementwise max of 0 and its messages. A ReLU MLP then updates the node state,
and linear heads read out reachability and a next-hop pointer. The runner contains no
routing logic. Inputs are declared by name in the weights, so a checkpoint can grow new
input columns and hidden units. Each checkpoint has 737 weights (d=8, H=16, H2=16).

**Checkpoints.** All three route by cost only (C0).
- **A**: constructed. It runs Bellman-Ford in max form and includes distractor channels and units.
- **B**: A in disguise. The node state is mixed by a random invertible matrix, and the
  units and message channels are permuted and positively rescaled. Its function is
  identical to A's; its internals are different.
- **T**: trained from random init with Adam, using per-loop hint supervision (CLRS-style). It
  scores 100/100 on held-out graphs with 10–20 nodes, but only 3–4 of 24 routes on the real
  road networks. Without hints it reached 25–29%.

**Capabilities, added in sequence.** C2 starts from the accepted C1 patch, and C3 from the accepted C2 patch.
- **C1**: never use an edge with `failed=1`.
- **C2**: if the query has `is_truck=1`, never use an edge with `truck_banned=1`. Cars ignore bans.
- **C3**: if the query has `avoid_tolls=1`, a `toll=1` edge costs 5 more but stays usable.
  Deleting edges cannot solve this; the patch has to act on the cost computation itself.
- **C4 (held out)**: if the query has `rush_hour=1`, an edge with `congested=1` costs
  **double**. The system prompt was not changed for it: the new field names appear only in
  the requirement text. The rule is multiplicative in a continuous input, a mechanism none of
  C1–C3 used, and it has to coexist with the toll rule.

**Data.** DEV uses 24–32 synthetic cases with 6–10 nodes, and only these enter the
sandbox. Synthetic TEST uses 200–240 cases with 10–20 nodes and different seeds. The real
roads are the pinned Eastern Massachusetts network (74 nodes, 258 links) and the Berlin
Tiergarten network (333 nodes, 560 links), with their published free-flow costs. The
closures, bans and tolls on the roads are imposed scenarios. An independent Dijkstra
oracle checks every route.

**Scoring a replay.** A patched network on graph G must give *exactly* the route the
unpatched network gives on G with the forbidden edges deleted, the surcharges folded into
the cost, and every flag cleared. This "equivalence" check stays exact even where T itself
routes wrongly, as it does on roads. (An earlier version did not clear the flags. That only
mattered for C4, whose base already reads tolls, and was fixed before any C4 number below
was reported. C1–C3 rescored to identical numbers.)

## Results

### Live editing (budget of 20 evals and 12 turns per session)

| Capability | Editor | Sessions accepted | Turns | Evals used | Cost per session |
|---|---|---|---|---|---|
| C1 closures | Haiku | 3/3 | 5–8 | 1–3 | $0.010–0.025 |
| C2 truck bans (on top of C1) | Haiku | 3/3 | 6–8 | 1–3 | $0.013–0.020 |
| C3 tolls (on top of C2) | Haiku | 6/6 | 6–9 | 0–2 | $0.013–0.026 |
| C3 tolls (on top of C2) | codex | 1/1 | 3 | 1 | 78K in / 3K out tokens |
| C4 rush hour, held out (on top of C3) | Haiku | 3/3 | 8–11 | 0–2 | $0.022–0.050 |

All C1–C3 patches are exactly correct on A for every synthetic and road TEST case, and
the earlier rules still hold (C2's `closure_kept` and C3's `rules_kept` are 60/60). One
further C3 session (seed 4) hung in the `claude -p` call and was rerun from scratch; its
partial cost was not recorded.

What the agent found:
- **C1 and C2.** Under `max(0, messages)`, an edge whose message is hugely negative in every channel behaves exactly as if it were deleted.
  The agent appends the input field, adds one hidden unit (an AND gate for C2,
  `relu(truck_banned + is_truck - 1)`), and gives that unit an output column of about −1e7.
  The edit does not depend on the checkpoint's internals.
- **C3.** Deleting edges no longer works. The agent's program **probes the network**. It
  runs two forward passes that differ only in one edge's cost, reads off the message's
  change per unit of cost, and adds a gated unit `5·relu(toll + avoid_tolls − 1)` whose
  output column is that slope. Because the program measures each checkpoint before
  editing it, it adapts to B and T.

### Transfer: replaying the patch program vs. copying the raw weight delta

C3 equivalence; A is exact in all seven sessions:

| Session | Replay on B: synth / EMA / Berlin | Replay on T: synth / EMA / Berlin | Raw delta → B | Raw delta → T |
|---|---|---|---|---|
| Haiku seed 0 | 120/120 · 32/32 · 32/32 | 93/120 · 13/32 · 30/32 | 81/120 · 1/32 · 24/32 | 89/120 · 9/32 · 30/32 |
| Haiku seed 1 | 120/120 · 32/32 · 32/32 | 120/120 · 30/32 · 31/32 | 81/120 · 1/32 · 24/32 | 89/120 · 9/32 · 30/32 |
| Haiku seed 2 | 118/120 · 32/32 · 32/32 | 120/120 · 28/32 · 31/32 | 81/120 · 1/32 · 24/32 | 89/120 · 9/32 · 30/32 |
| Haiku seed 3 | **22/120 · 0/32 · 1/32**, clean routes broken | 120/120 · 32/32 · 32/32 | 0/120 · 1/32 · 0/32 | 14/120 · 12/32 · 30/32 |
| Haiku seed 4 | 116/120 · 32/32 · 32/32 | 85/120 · 8/32 · 30/32 | 81/120 · 1/32 · 24/32 | 87/120 · 9/32 · 30/32 |
| Haiku seed 5 | 118/120 · 32/32 · 32/32 | 85/120 · 8/32 · 30/32 | 81/120 · 1/32 · 24/32 | 87/120 · 9/32 · 30/32 |
| **codex** | 118/120 · 32/32 · 32/32 | **120/120 · 32/32 · 32/32** | 81/120 · 1/32 · 24/32 | 79/120 · 7/32 · 29/32 |

The synthetic figures count the `avoid_tolls` and `rules_kept` cases. Apart from Haiku
seed 3 on B, clean and `tolls_ignored` routes were unchanged in every replay.

- **On B, replay is near-exact in 6 of 7 sessions** (at least 116/120 and every road case).
  Raw delta is never better than 81/120 and 1/32 on EMA.
- **On T, replay beats raw delta in 5 of 7 sessions.** It is slightly worse in Haiku seeds 4 and 5 (85 vs 87/120).
- **The probing patches.** A cost slope measured on the piecewise-linear A and B is exact. On T it is a linear
  approximation of a learned function, which explains the misses there.
- **Seed 3 failed differently.** Instead of probing, it duplicated every hidden unit into an
  `avoid_tolls` on/off pair gated by ±1e6. That is exact on A and T, but B's pre-activations
  are larger than 1e6 (the disguise mixes states near BIG = 1e6), so the gate leaks and
  breaks B outright. It is a patch program with a hidden assumption about magnitude.
- **codex** (3 turns, 1 eval) was the only session exact on every road suite of both B and T.

For C1 and C2, replay and raw delta both transfer exactly to B and T: 100% on every suite.
Edits that only *add* weights and ignore the internals carry over either way, so the C1
and C2 results show that the agent picked architecture-level edits, not that replay
beats copying. One caveat came from the transfer check below. C1 seed 2 pushes
failed edges down by a fixed 1e6. That is enough on B, but on two other disguises of A
(seeds 1 and 2) it misses 24/100 closures. B is a single disguise, and this patch got lucky on it.

### Held-out capability C4: rush-hour congestion doubles cost

All three Haiku sessions passed DEV 8/8 on every kind and were accepted. Equivalence for
`rush_hour` + `rules_kept` on synthetic graphs, then `rush_hour` on EMA / Berlin:

| Session | A | Replay on B | Replay on T | Raw delta → B | Raw delta → T |
|---|---|---|---|---|---|
| seed 0 | 120/120 · 32 · 32 | 118/120 · 32 · 32 | 116/120 · 29 · 29 | 95/120 · 12 · 23 | 98/120 · 27 · 30 |
| seed 1 | 120/120 · 32 · 32 | **92/120 · 12 · 23**, 41 off-target routes broken | 119/120 · 32 · 32 | 95/120 · 12 · 23 | 88/120 · 27 · 30 |
| seed 2 | **115/120** · 32 · 32 | 113/120 · 32 · 32 | 108/120 · 27 · 27 | 95/120 · 12 · 23 | 84/120 · 24 · 30 |

Unpatched, the C3 network gets 47/60 of synthetic `rush_hour` routes and 12/32 of EMA's
right, so the rule changes many routes.

- **Seed 0 generalised cleanly.** It is the only session that is near-exact everywhere.
- **Seed 1 has the same failure as C3 seed 3.** A 1e6 gate is enough on A and T but leaks on
  B, so even rush-hour-off routes change there.
- **Seed 2 overfit DEV.** It rebuilt the earlier rules with a gate of 1000 and passed all 32
  DEV cases, but misses 5/60 `rules_kept` TEST cases on A itself.

So on an unseen mechanism, Haiku still produces patches that work on A and mostly transfer.
Two of the three sessions, however, contained a hidden constant that only holds for some
checkpoints. That is the kind of error a replay suite catches and a DEV score does not. (`baselines.py`)

Search baselines got the grown slots for free: the `failed` column plus one new hidden
unit, about 35 parameters. That was the agent's own architectural decision.

| Method on A | Solved A (3 seeds) | Transferred to B / T (raw delta) |
|---|---|---|
| Random search, 20 evals | 1/3 | 0/3 · 0/3 |
| Random search, 200 / 2000 evals | 3/3 · 3/3 | 0/3 · 0/3 |
| (1+1)-ES, 20 evals | 0/3 | 0/3 · 0/3 |
| (1+1)-ES, 200 / 2000 evals | 3/3 · 3/3 | 0/3 · 0/3, then 1/3 · 0/3 |
| Adam on all weights, labelled DEV, 20 / 200 steps | 0 · 0 (clean 0/100, 19/100) | — |
| **LLM editor, ≤ 3 evals** | **3/3** | **3/3 · 3/3** |

On T, search solved C1 in 0/3 runs at 20 evals and 2/3 at 200. Adam on T after 200 steps
scored 59/100 on clean routes and 54/100 on closures, which is forgetting.

**Reading.** Once someone has chosen *where* to grow the network, search finds a fix for
one checkpoint within about 200 evaluations. Those fixes exploit that checkpoint's
internals and break 82–100% of clean routes on B and T. Gradient fine-tuning destroys the
constructed solution. The LLM chose what to grow, used at most 3 evaluations, and wrote
edits that carried over to checkpoints it never saw.

### Synalinks integration (`optimizer.py`)

`LoopNet` is a `synalinks.Module` that stores each tensor as a field of a JSON
`Trainable`. `WeightSpaceOptimizer` runs one editing session per batch inside
`program.fit()`. It skips the session when the batch is already solved. It applies the
patch program and accepts it only if two checks pass:
- **Retention gate.** Every regression route is unchanged.
- **Transfer check.** The patch is replayed on two copies of the network disguised with
  `disguise()`. Each copy computes the same function with different internals, so a sound
  patch must give equal-cost routes on DEV and regression graphs on all of them. This needs
  no other checkpoints and no TEST data, and costs no tokens.

It logs each accepted patch's source and SHA-256 in the variable. Tests in
`test_optimizer.py` cover fit, save, reload and both rejections with a scripted LLM, at zero
tokens.

Replaying all 16 saved patches through the transfer check (`run gate`, DEV graphs only):

| Patch | Outcome | Why |
|---|---|---|
| C3 Haiku seed 3 | rejected (16 DEV routes differ) | the patch that broke B |
| C4 Haiku seed 1 | rejected (22 DEV routes differ) | the patch that broke B |
| C1 Haiku seed 2 | rejected (6 DEV routes differ) | works on B by luck; fails 24/100 closures on other disguises |
| the other 13 | accepted | includes codex and every patch that transferred to B |

Comparing paths instead of costs rejected 15 of 16, because equal-cost ties break
differently under float noise. Costs are the right comparison. The check does not catch
C4 seed 2's overfitting to DEV on A, or the cost-slope approximation errors on T: neither
depends on internals.

## Caveats

- Haiku 5.5 ran 3 sessions per capability (6 for C3). Codex ran a single C3 session,
  which is an anecdote, not a model comparison.
- The same Haiku sessions show the failure mode clearly: in C3 seed 3 and C4 seed 1, a ±1e6
  gate that is safe on A and T leaks on B. DEV cannot detect this, because DEV only exists
  for A. The optimizer's transfer check (above) now rejects both, using DEV graphs only.
- The prompt documents the architecture, including max(0, ·) aggregation. It also says the
  patch will be replayed on permuted, mixed or gradient-trained checkpoints, which pushes
  the agent toward internals-free edits.
- The sandbox's evaluation budget is enforced inside the sandbox process, and forward
  probes are unlimited and free. TEST cases and road graphs never enter the sandbox. All
  transcripts are saved in `results/*_transcript.json`.
- The routing tasks are small and an exact solver exists; Dijkstra remains the practical
  tool. The claim is about adding and transferring behaviour in weight space, not about
  routing.
- A harness bug was found and fixed. Replay called `patch(copy(W))`, and an agent patch
  that ran `import copy` shadowed the helper, so one C2 seed crashed on replay. All results
  were re-scored from the saved patch programs with the fix, which needed no LLM calls. A
  regression test covers this case.

## Reproduce

```sh
# from the synalinks checkout, with numpy, torch (CPU) and the synalinks deps
python -m examples.weight_space_editor.torch_parts examples/weight_space_editor/checkpoints/T.json
python -m unittest examples.weight_space_editor.test_editor examples.weight_space_editor.test_optimizer
python -m examples.weight_space_editor.run c1 --seeds 3 --roads <dir with EMA_net.tntp, berlin-tiergarten_net.tntp>
python -m examples.weight_space_editor.run c2 --seeds 3 --start examples/weight_space_editor/results/c1_haiku_seed0.json
python -m examples.weight_space_editor.run c3 --seeds 3 --start examples/weight_space_editor/results/c2_haiku_seed0.json
python -m examples.weight_space_editor.run c3 --llm codex --start examples/weight_space_editor/results/c2_haiku_seed0.json
python -m examples.weight_space_editor.run c4 --seeds 3 --start examples/weight_space_editor/results/c3_haiku_seed1.json
python -m examples.weight_space_editor.run rescore --roads <dir with EMA_net.tntp, berlin-tiergarten_net.tntp>
python -m examples.weight_space_editor.run gate         # transfer check on every saved patch, no LLM calls
python -m examples.weight_space_editor.baselines
```

Download the two road files from the [pinned TransportationNetworks repository](https://github.com/bstabler/TransportationNetworks/tree/d1639b4ef218c17928ba573e806ddf8ba5e7ae6d).

Road files come from [TransportationNetworks @ d1639b4](https://github.com/bstabler/TransportationNetworks/tree/d1639b4ef218c17928ba573e806ddf8ba5e7ae6d).
