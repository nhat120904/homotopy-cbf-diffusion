# Preserving Maneuver Choices in a Frozen Diffusion Planner

**HCD combines homotopy-guided diffusion with control barrier function (CBF) shielding.** The central idea is to preserve a spatial choice during generation, let the learned planner shape the motion within that choice, and check whether the resulting maneuver is still feasible before acting.

## 1. Motivation

A parked vehicle blocks the lane. The planner samples trajectories with different speeds and stopping distances, yet every trajectory ends behind the vehicle. If the adjacent lane is clear, the planner has missed a useful bypass. If an oncoming car occupies that lane, waiting may be the best decision. A useful planner must keep the option to pass available without committing to it prematurely.

The practical goal is to improve closed-loop driving in unfamiliar situations without retraining the planner. Any gain must be weighed against its cost in ordinary driving, including unnecessary interventions, reduced progress, and passenger discomfort.

## 2. Research gap

Sampling can produce many distinct trajectories that realize the same behavior. Geometric planning can propose a different passing side, but a reference path alone leaves the timing of the interaction unresolved. A local safety filter can correct a proposed trajectory, yet it has limited scope to recover an alternative that disappeared during generation.

This leaves an attribution problem. When a structured planner succeeds, how much came from proposing a different route around the obstacle, how much from the learned motion prior, and how much from safety filtering and selection?

## 3. Research question

> When a feasible maneuver is missing from a frozen planner’s samples, can preserving its spatial identity through denoising improve closed-loop execution, and what does that intervention cost when ordinary driving already works?

## 4. Hypothesis

**Geometric diversity can grow while functional coverage stalls.** We define coverage by whether the candidate set contains a trajectory that realizes an independently specified maneuver and satisfies the relevant feasibility checks. A wider lateral spread alone says little about whether any trajectory passes the obstruction.

**Directional responsiveness may explain part of this gap.** In the frozen planner under study, equally sized perturbations along and across the road may survive denoising to different degrees. If a lateral change fades while a longitudinal change persists, the planner may retain a different speed profile yet lose the intended passing side. This predicts where a spatial consistency constraint should help. It also predicts limited benefit when the missing decision concerns timing or yielding.

## 5. Investigation and causal test

Measure the response to matched directional perturbations from the same state and denoising history. Then test whether weak lateral retention predicts loss of a specific feasible bypass. Assess feasibility independently of the planner’s own corridor labels. Distinguish scenes where passing is useful from those where waiting is appropriate.

The decisive intervention toggles passing-side preservation while holding the proposed corridors, initial noise, forecasts used for comparison, shield, and selection policy fixed. Track the same maneuver through generation, filtering, selection, and execution across replanning cycles. Compare paired closed-loop outcomes over the full predefined scene groups.

A restored candidate that is repeatedly rejected points to a downstream decision problem. A selected bypass that never clears the obstacle exposes an execution problem. An absent geometric route points to a proposal problem. These cases bound how much failure can be attributed to denoising.

## 6. Method

1. **Homotopy-guided exploration** uses road and obstacle geometry to propose distinct ways around a blockage. The defining property is the side on which a trajectory passes a relevant obstacle. Waiting and proceeding can share a spatial path. The method makes no claim to enumerate all homotopy classes.
2. **Parallel diffusion with passing-side consistency** conditions the frozen planner on those alternatives. When denoising erases a proposed bypass, a targeted correction aims to restore its spatial identity while retaining the learned longitudinal motion.
3. **CBF shielding and selection** assess candidate trajectories against road boundaries and nearby traffic, correct local violations, and decide whether to depart from the nominal plan. A candidate can lose its defining maneuver during correction, so coverage is measured again after shielding. The contribution of branch-specific traffic forecasts is a separate empirical question. The shield offers no unconditional safety guarantee.

## 7. Validation

| Question | Comparison | Evidence |
|---|---|---|
| How competitive is the complete planner? | Published planners under compatible evaluation protocols, including a strong rule-based planner and a diffusion-based alternative | Closed-loop task completion, benchmark score, safety metrics, comfort, progress, and latency |
| Does explicit structure help beyond more sampling? | The same frozen checkpoint with native guidance, random sampling, and structured proposals | Feasible maneuver coverage and execution at comparable inference cost |
| Does the learned prior add value beyond geometry? | Direct corridor execution, simple offsets, and guided diffusion with shared forecast inputs and identical downstream rules | Paired changes in completed maneuvers, comfort, and safety |
| Does preserving a passing side matter? | Identical guided proposals with and without consistency correction | Recovery of lost alternatives and changes in closed-loop outcomes |
| What does the shield contribute? | Hold risk evaluation and selection fixed while toggling trajectory correction, then vary forecast sharing separately | Violations avoided, viable alternatives lost, interventions, and comfort |

Use interPlan as the primary test of unfamiliar maneuvers. Report the benchmark aggregate alongside task-specific results and sensitivity to repeated variants of the same source recording. Use nuPlan to quantify ordinary driving and difficult interactions under reactive and non-reactive traffic. Identify overlap across splits and distinguish development scenes from unseen recordings. Separate reproduced results from published reference numbers.

## 8. Scientific contribution

The intended contribution is an account of **when a frozen planner loses a useful maneuver and when preserving it changes driving behavior**. HCD connects that question to a training-free intervention that separates spatial exploration, learned motion generation, and local safety correction.

Evidence for directional asymmetry supports a characterization of the studied planner. Evidence that preserving a passing side recovers feasible candidates supports a generation claim. A closed-loop benefit requires those candidates to change what the vehicle successfully executes. Where a simpler geometric alternative works as well or better, the result defines the limits of learned conditioning.
