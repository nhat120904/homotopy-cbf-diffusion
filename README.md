# Homotopy-Guided Parallel Diffusion with Contingent Barrier Shielding (`HCD`)

Training-free test-time planning wrapper built on top of a frozen `Diffusion-Planner` (ICLR 2025 Oral, ~11M parameters), evaluated on closed-loop Out-of-Distribution (`interPlan`) and in-distribution (`nuPlan`) driving benchmarks.

## Architecture (`v3-principled`)

1. **Structured 4-Corridor Generator (`hcd/homotopy/corridors.py`)**
   - Constructs up to $K=4$ distinct maneuver references (`nominal`, `yield_keep`, `left_corridor`, `right_corridor`) using HD-map lane connectivity (`outgoing_edges`, `adjacent_edges`, `mission_goal`), obstacle blockage detection, and drivable-area union polygons.
   - *Scope note:* this is a structured 4-branch corridor generator inspired by homotopy-class planning, not a general H-signature / visibility-graph homotopy enumerator.
2. **Batched Reference-Guided Diffusion & Passing-Side Consistency Check (`hcd/diffusion/homotopy_sampler.py`)**
   - Runs the frozen `Diffusion-Planner` encoder **once** and denoises all $K=4$ joint `(ego, neighbors)` branches in a single batched DPM-Solver++ pass.
   - Branch 0 stays unconditional ($\lambda_0 = 0$) to preserve nominal driving; neighbor channels remain unguided so DiT cross-attention models interactive reactions.
   - In the final unguided step ($t < t_{\text{off}}$), a passing-side consistency check (HCDP) verifies whether unguided predictions stay on the same side of static obstacles (`side_pred * side_ref > 0`) and anchors detected flips back toward the guided reference.
3. **Contingent Barrier-Regularized Shield & Event-Triggered Gate (`hcd/safety/contingent_cbf.py`, `hcd/diffusion/hcd_planner.py`)**
   - Applies a soft exact-penalty B-spline lateral QP and longitudinal braking filter uniformly across candidate branches, using CV + branch-coupled neighbor predictions with cross-branch spread inflation (`nbr_ens_std`), 3-disk static obstacles, and 4-corner drivable-area margins, with a fast pass-through when all barrier margins are already positive.
   - An event-triggered supervisory gate executes unmodified Branch 0 by default unless safety, route disconnection, roadblock structure, or stall triggers fire, in which case all $K=4$ shielded branches are ranked by a multi-criteria selector.

## Current Dev Status (`v3-principled`)

> **Dev-only metrics (not yet verified on Held-out Test):** The numbers below were measured on the `InterPlan10-80` and `Val14-90` Dev subsets (`b2475cd`). Generalization remains unverified until running the frozen 9-column Held-out Test suite (`Val14` full, `Test14-hard`, `Test14-random`, `InterPlan-Full 335`).

| Planner | `Val14-90` (Dev, Coll) | `InterPlan10-80` (Dev) | `LT-50` | `Traffic-30` | `Comf%` (IP-80) |
|---|---:|---:|---:|---:|---:|
| `dp_uncond` (frozen backbone) | **92.54** (`2/90`) | 24.71 | — | — | 55.0% |
| `dp_corridor_direct_cbf` (ablation) | — | 48.21 | **52.37** | 41.28 | 46.2% |
| **`hcd_full` (`v3-principled`)** | **92.46** (`2/90`) | **50.46** | 48.56 | **53.64** | **63.7%** |

*Honest Dev note:* on `InterPlan10-80`, `v3-principled` beats `dp_uncond` (`+25.75 [+17.10, +34.50]`), ties `dp_uncond` on `Val14-90` (`-0.07 [-2.71, +2.88]`), and outperforms `dp_corridor_direct_cbf` significantly on `Comfort` (`+17.5% [+6.2, +28.8]`) and on `Traffic-30`, while the overall `InterPlan10-80` score gap over `dp_corridor_direct_cbf` (`+2.25 [-5.69, +10.11]`) is within noise and `LT-50` trails `dp_corridor_direct_cbf` (`48.56` vs `52.37`). Several supervisory gate thresholds were tuned on Dev.

## Quick Commands

```bash
# Unit tests (10 tests)
PYTHONPATH=. pytest -v tests/

# Dev OOD benchmark: InterPlan10-80 (8 OOD types x 10 scenarios)
python scripts/run_interplan_kill_test.py \
  --planners hcd_full --scenario-filter interplan10 --per-type 10 --workers 4 \
  --output-dir outputs/interplan80_v3_clean

# Official nuPlan closed-loop splits (val14 | test14_hard | test14_random; nonreactive | reactive)
python scripts/run_nuplan_official_split.py \
  --split val14 --mode nonreactive --planners dp_uncond hcd_full --max-scenarios 90 --workers 4

# Summarize the full 9-column paper table from output directories
python scripts/summarize_paper_table.py --help
```
