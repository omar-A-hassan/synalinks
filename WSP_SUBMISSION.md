# A weight patch you can replay

This Synalinks hackathon entry adds a Keras `NeuralNetwork` module with JSON
network state and an `RLMOptimizer` that edits it inside `program.fit()`.
An agent submits Python that transforms a checkpoint. The host enforces an
evaluation budget and checks validity, sampled behavior retention, and replay
on function-equivalent versions of the original checkpoint.

## Headline experiment

Two live Codex sessions each worked on one published ACAS Xu benchmark network
and used three evaluations. Each patch was then replayed across all 36 networks
covered by property φ2, without additional model calls. A falsifier found
counterexamples in 34 original networks and none after either patch. Advisory
agreement was measured on sampled inputs. Marabou proved the property for one
exported repaired network. [ACAS Xu experiment](examples/acas_xu_repair/README.md)

## A short reproducible guide

The guide adds a decision rule to a small Keras network and replays the patch on
an independently trained checkpoint. Two of three live runs met the reported
criteria, including a pilot run that predates them. The guide records the failed
run and compares with matched-budget random search and gradient fine-tuning.
Its scripted test runs without model calls.
[Guide and results](examples/weight_space_programming/README.md)

## Routing study

The research appendix covers live editing of a looped network, including
closures, truck restrictions, tolls, and rush-hour costs. It includes replay
failures as well as successes. The transfer check rejected three patches that
depended on the source checkpoint's internal representation.
[Routing study and transcripts](examples/weight_space_editor/RESULTS.md)
