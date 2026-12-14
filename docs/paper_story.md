# HCD paper story

**Homotopy-Guided Parallel Diffusion with Contingent Barrier Shielding**

> Can a frozen diffusion planner handle unfamiliar driving situations better by exploring and preserving distinct feasible maneuvers at inference time, while retaining the safety, progress, and comfort of its ordinary driving?

The central question is about generalization without retraining. The paper asks how much each of three factors contributes to that goal — stochastic exploration, explicit structure over maneuvers, and diffusion conditioned on that structure.

## Motivation and failure mode

Imagine a car approaching a blocked lane. Its planner samples trajectories that differ in speed, curvature, and stopping distance. Every one ends behind the obstruction. If a safe bypass exists, the car may remain stuck even though its samples look diverse. If oncoming traffic closes the gap, waiting may be exactly the right decision.

This example separates **geometric diversity**, the spread of sampled trajectories, from **functional maneuver coverage**, the range of distinct, task-relevant actions the planner can feasibly take. The failure of interest occurs when a useful alternative is available in the scene yet absent from the planner's choices. We call this loss of coverage *maneuver collapse*.

## Hypothesis and proposed causal explanation

**Working hypothesis.** Under distribution shift, a frozen planner may concentrate its samples around familiar behavior. Increasing sampling variability can widen the spread within that behavior while leaving a necessary alternative unexplored.

One possible mechanism is **asymmetric responsiveness during denoising**. A change in timing may persist while an equally large displacement across the road fades. A trajectory initially headed around an obstruction could then return to the blocked lane. If every candidate loses the bypass, selection alone cannot recover it.

The same resistance to lateral displacement could help the car stay in its lane during routine driving. The scientific question is when that tendency suppresses a useful alternative. A directional response gap alone establishes neither the cause of a closed-loop failure nor the origin of the learned preference in training.

## Characterization and causal tests

| Question | Evidence that distinguishes the explanations |
| --- | --- |
| Does more sampling recover the missing maneuver? | Compare geometric spread with coverage of independently assessed feasible maneuvers as sampling effort and noise vary. |
| Does denoising erase an alternative? | From the same scene and trajectory state, compare matched longitudinal and lateral interventions. Track both the immediate response and whether the final trajectory still realizes the intended maneuver. |
| Does that loss matter for driving? | Where a bypass is feasible and needed, test whether preserving it restores the candidate and improves closed-loop execution. Include scenes where waiting is appropriate. |

Trace each failure from the availability of a route through generation, shielding, selection, and execution. If the planner retains a feasible bypass but repeatedly abandons it during replanning, the explanation must address that later decision. If a response gap persists without predicting lost maneuvers, narrow the claim to a property of the studied planner.

## Methodological contribution

HCD uses road structure to express **which alternatives to explore**, the frozen motion prior to shape **how to carry them out**, and interaction-aware assessment to decide **when to act**.

1. **Homotopy-guided corridors** distinguish spatial alternatives such as passing an obstruction on different sides. Yielding can also be a distinct behavior even when it follows the same spatial path. The scope is a set of relevant alternatives, without a claim of exhaustive topological enumeration.
2. **Parallel guided diffusion and maneuver consistency** aim to preserve the defining spatial choice while allowing the learned planner to adapt timing and motion to surrounding traffic.
3. **Contingent barrier shielding and selection** assess each proposal under its associated interaction forecast and uncertainty, favoring nominal driving when it remains appropriate. The shield mitigates risk without offering a formal safety guarantee.

The proposed contribution lies in connecting maneuver preservation to the learned planner's freedom to adapt its motion. Its value depends on whether conditioning improves on executing the same geometric alternatives directly.

## Empirical contribution and standards of evidence

**Generalization is the primary test.** Use interPlan to assess closed-loop performance under unfamiliar obstructions, pedestrian interactions, and lane changes in traffic. Report both overall and task-specific outcomes. Use nuPlan Val14 to assess ordinary driving and reactive Test14-hard to assess difficult interactions. Judge preservation against explicit tolerances for safety, progress, and comfort. Similar aggregate scores can conceal a loss on any one of them.

**Attribution requires controlled comparisons.** Compare random sampling, simple geometric alternatives, direct corridor execution, and corridor-conditioned diffusion under comparable budgets. Isolate shielding and account for differences in forecasts and selection before attributing gains to diffusion. Compare with published planners under compatible evaluation protocols. Assess uncertainty across independent source scenes or logs and reserve unseen cases for generalization claims.

**The decisive question** is whether HCD helps a frozen planner discover, retain, and execute a needed maneuver while preserving ordinary driving. A gain from geometry alone supports structured exploration. A further gain from conditioning supports the role of diffusion. Evidence that preserving a lost maneuver changes the driving outcome supports the causal explanation. Each claim stands on its own evidence.
