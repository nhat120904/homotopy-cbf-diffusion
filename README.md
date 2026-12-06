# Homotopy-Guided Parallel Diffusion with Contingent Multi-Agent CBF-QP Shielding (`HCD`)

Training-free test-time safe planning framework for frozen `Diffusion-Planner` (ICLR 2025 Oral) on closed-loop Out-of-Distribution (`interPlan`, IROS 2024) and nominal (`nuPlan`) driving benchmarks.

## Architecture (3 Synergistic Layers, Zero Retraining)

1. **Topological Homotopy Corridor Extractor (`hcd/homotopy/corridors.py`)**
   - Builds $K=4$ topologically distinct corridors (`nominal`, `yield_keep`, `left_corridor`, `right_corridor`) from HD-map lane connectivity (`outgoing_edges`, `adjacent_edges`, `mission_goal`), obstacle blockage detection, and cached drivable-area union polygons.
2. **Analytic `logSNR`-Calibrated Early-Time Posterior Guidance (`hcd/diffusion/homotopy_sampler.py`)**
   - Runs the frozen encoder **once** and denoises all $K=4$ joint `(ego, neighbors)` branches in a single batched DPM-Solver++ pass with zero extra NFE and zero PyTorch autograd overhead.
   - Branch 0 remains strictly unconditional (`lambda_0 = 0`), preserving nominal driving; neighbor channels remain unguided so DiT cross-attention models interactive reactions; final polishing step runs unguided on the learned kinematic manifold.
3. **Contingent Multi-Agent + Static + 4-Corner Drivable-Area CBF-QP Shield (`hcd/safety/contingent_cbf.py`)**
   - Combines finite-difference Constant-Velocity contingency, branch-coupled diffusion predictions, and **cross-branch neighbor ensemble uncertainty inflation** (`nbr_ens_std`), plus 3-disk static obstacles and exact 4-corner drivable-area compliance.
   - Zero-intervention fast path when candidate is already safe; smooth B-spline Lateral CBF-QP + Longitudinal Contingent Braking CBF; TTC-aware minimum-intervention mode selector.

## Quick Commands

```bash
# Unit tests (5/5)
pytest -v tests/test_homotopy_cbf.py

# 16-scenario stratified interPlan ablation benchmark
python scripts/run_interplan_kill_test.py \
  --planners idm dp_uncond dp_guided dp_best_of_4 hcd_no_cbf dp_single_cbf hcd_no_homotopy hcd_full \
  --per-type 2 --workers 3 --output-dir outputs/interplan_kill_test_16

# Full 80-scenario official interPlan benchmark (1-GPU Colab or CPU)
DEVICE=cuda WORKERS=4 bash scripts/run_full_interplan80.sh

# Nominal nuPlan closed-loop no-regression check
python scripts/run_nuplan_nominal_check.py --planners dp_uncond hcd_full --mode reactive --workers 3
```
