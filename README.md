# Homotopy-CBF-Diffusion (`hcd`)

**Homotopy-Guided Parallel Diffusion & Contingent Multi-Agent CBF-QP Shielding for OOD Closed-Loop Autonomous Driving**

## Motivation & Core Hypothesis
Pretrained generative driving planners (`Diffusion-Planner`, ICLR 2025 Oral) achieve strong performance (~92–95) on nominal `nuPlan Val14` but suffer severe degradation on interactive out-of-distribution (OOD) closed-loop scenarios (`interPlan`, IROS 2024: construction zones, crashed cars requiring oncoming-lane overtaking, jaywalking pedestrians, dense traffic lane changes).

Inspection of official `Diffusion-Planner` guidance (`collision.py`) reveals four structural bottlenecks:
1. Guidance is disabled for the first 90% of denoising (`t >= 0.1`), after the topological mode (homotopy class) is already locked in.
2. Longitudinal acceleration/braking guidance gradients are multiplied by zero (`* 0`), restricting guidance to lateral nudging only.
3. No drivable-area boundary constraint is enforced.
4. Safety is evaluated on a single deterministic neighbor sample (`B=1`), ignoring multi-agent contingency.

Recent late-2026 baselines (`PlanNudge` Nov 2026, `SafeFlowMatcher` ICLR 2026, `ASAP` Nov 2026, `ECO` 2026) still apply **single-mode local adjustments** and cannot escape OOD topological deadlocks.

## Research Protocol (Problem-First)
- **Stage 0 (Kill-Test):** Benchmark `IDM`, `Diffusion-Planner (uncond)`, `Diffusion-Planner (official GuidanceWrapper)`, and `Best-of-K Diffusion-Planner` on official `interPlan` (`interplan10`, 8 OOD categories) to diagnose exact failure anatomy & Outcome A (mode selection gap) vs Outcome B (OOD mode collapse).
- **Stage 1 (Method):** Homotopy Corridor Extraction (`hcd/homotopy/`) → Early-Time Homotopy-Guided Batched Diffusion (`hcd/diffusion/`) → Contingent Multi-Agent CBF-QP Shield & Feasibility-Driven Mode Selection (`hcd/safety/`).
- **Stage 2 (Ablations & Validation):** Head-to-head on full 80-scenario `interPlan` (`interplan10`) + no-regression verification on nominal `nuPlan mini` (`CLS-NR` & `CLS-R`), explicitly ablating against `Best-of-K`, `Single-Mode CBF-QP`, and `Official GuidanceWrapper`.

## Quickstart
```bash
pip install --no-deps -e .
python scripts/run_interplan_kill_test.py --per-type 2 --workers 3
```
