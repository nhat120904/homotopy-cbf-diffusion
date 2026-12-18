"""Stage-0 Problem-First Kill-Test on official interPlan (IROS 2024) OOD Closed-Loop Benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hcd.eval.interplan_runner import run_interplan_benchmark


def main() -> None:
    ap = argparse.ArgumentParser(description="Official interPlan Kill-Test (IDM, DP uncond, DP guided, Best-of-6)")
    ap.add_argument("--data-root", type=Path, default=Path.home() / "nuplan_workspace/dataset/interplan_db")
    ap.add_argument("--maps-root", type=Path, default=Path.home() / "nuplan_workspace/dataset/maps/nuplan-maps-v1.0")
    ap.add_argument("--ckpt-dir", type=Path, default=Path.home() / "nuplan_workspace/checkpoints/diffusion_planner")
    ap.add_argument("--planners", nargs="+", default=["idm", "dp_uncond", "dp_guided", "dp_best_of_6"])
    ap.add_argument("--scenario-filter", default="interplan10", help="interplan10 (80) or benchmark_scenarios (335)")
    ap.add_argument("--per-type", type=int, default=3, help="Scenarios per OOD category (10 for interplan10, 1000 for full 335)")
    ap.add_argument("--scenario-names", nargs="+", help="Exact subset of the chosen filter, overriding --per-type")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--simulation-seed", type=int, help="Seed simulator RNGs on every rollout, leaving planner noise unchanged")
    ap.add_argument(
        "--planner-seed",
        type=int,
        help="Diffusion noise seed of HCD-family planners (default: their built-in 42); independent of --simulation-seed",
    )
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/interplan_kill_test_24"))
    args = ap.parse_args()

    df = run_interplan_benchmark(
        data_root=args.data_root,
        maps_root=args.maps_root,
        ckpt_dir=args.ckpt_dir,
        output_dir=args.output_dir,
        planners=args.planners,
        per_type=args.per_type,
        scenario_names=args.scenario_names,
        scenario_filter=args.scenario_filter,
        workers=args.workers,
        simulation_seed=args.simulation_seed,
        planner_seed=args.planner_seed,
        device=args.device,
    )

    print("\n================ OFFICIAL INTERPLAN KILL-TEST SCORE TABLE ================")
    piv = df.pivot_table(index="scenario_type", columns="planner", values="score", aggfunc="mean").round(1)
    piv.loc["OVERALL_MEAN"] = df.groupby("planner")["score"].mean().round(2)
    cols_ord = [p for p in args.planners if p in piv.columns]
    print(piv[cols_ord].to_string())

    for p in ("dp_uncond", "dp_guided", "dp_best_of_6"):
        if p in df["planner"].values:
            sub = df[df["planner"] == p]
            mcols = [
                c
                for c in [
                    "score",
                    "no_ego_at_fault_collisions",
                    "drivable_area_compliance",
                    "ego_is_making_progress",
                    "ego_sorts_stopped_vehicle",
                    "ego_sorts_construction_zone",
                    "ego_sorts_jaywalking_pedestrian",
                    "lane_changes_to_goal",
                    "ego_progress_along_expert_route",
                    "ego_is_comfortable",
                    "diag_end_std_4s",
                    "diag_lat_spread_4s",
                    "diag_frac_coll",
                    "diag_any_safe",
                ]
                if c in sub.columns
            ]
            print(f"\n================ FAILURE ANATOMY: {p} ================")
            print(sub.groupby("scenario_type")[mcols].mean().round(2).to_string())


if __name__ == "__main__":
    main()
