"""Trace passing options and selection in the interPlan10 crashed-car scenes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from shapely import Point, line_locate_point, points

from hcd.diffusion import hcd_planner as planner
from hcd.eval import interplan_runner as runner
from hcd.homotopy.corridors import ego_to_global
from scripts.measure_corridor_coverage import blocker, side


def trace(task):
    from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import AgentBehavior, ModifiedAgent
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.planning.simulation.observation.idm.utils import path_to_linestring
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner

    name, variant, output = task
    extract = planner.extract_homotopy_corridors
    shield = planner.shield_trajectory_cbf_qp
    run = SimulationRunner.run
    corridor_set = None
    intruding_disk = None
    expert_path = None
    rows = []
    tick = 0
    branch = 0

    def capture_run(sim_runner):
        nonlocal expert_path
        scenario = runner._WORKER["scenarios"][name]
        expert_path = path_to_linestring([state.waypoint for state in scenario.get_expert_ego_trajectory()])
        vehicles = scenario.initial_tracked_objects.tracked_objects.get_tracked_objects_of_type(TrackedObjectType.VEHICLE)
        stopped = [
            vehicle for vehicle in vehicles
            if isinstance(vehicle, ModifiedAgent) and vehicle.behavior == AgentBehavior.STOPPED
        ]
        stations = [expert_path.project(Point(v.center.x, v.center.y)) for v in stopped]
        target = dict(scene=name, n_stopped=len(stations), expert_length=expert_path.length,
                      last_stopped_station=max(stations), required_progress=max(stations) / expert_path.length)
        outcome = run(sim_runner)
        pd.DataFrame([target]).to_csv(output / f"{variant}_{name}_target.csv", index=False)
        return outcome

    def capture_corridors(**kwargs):
        nonlocal corridor_set, tick, branch
        corridor_set = extract(**kwargs)
        branch = 0
        tick += 1
        return corridor_set

    def capture_shield(**kwargs):
        nonlocal branch, intruding_disk
        result = shield(**kwargs)
        ego = kwargs["ego_state"]
        pose = (ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading)
        nominal = corridor_set[0]
        lane = nominal.centerline_ego
        c = corridor_set[branch]
        if branch == 0:
            intruding_disk = blocker(lane, kwargs["obstacles"].static_disks)
        raw = kwargs["traj_ego"]
        filtered = result.trajectory_ego
        # 0.1, 1, 4 and 8 s plus the current pose. Station is a geometric
        # diagnostic on the expert path, independent of the planner's reward.
        anchors = np.vstack(([0., 0.], c.reference_ego[39, :2], raw[39, :2],
                             filtered[[0, 9, 39, -1], :2]))
        station, ref4, pre4, post01, post1, post4, post8 = line_locate_point(
            expert_path, points(ego_to_global(anchors, pose)))
        rows.append(dict(
            tick=tick - 1, branch=branch, ego_x=pose[0], ego_y=pose[1],
            ego_speed=ego.dynamic_car_state.speed, valid=c.valid,
            blocked=nominal.blocked_ahead, goal_connected=c.is_goal_connected,
            blocker=intruding_disk is not None,
            ref_side=side(c.reference_ego, lane, intruding_disk),
            pre_side=side(raw, lane, intruding_disk),
            post_side=side(filtered, lane, intruding_disk),
            station=station, ref4=ref4, pre4=pre4, post01=post01,
            post1=post1, post4=post4, post8=post8, static=result.max_static_viol,
            dynamic=result.max_dyn_viol, road=result.max_dac_viol, braked=result.braking_applied,
            intervention=result.intervention_l2,
            min_dynamic_clearance=result.min_dyn_clearance,
        ))
        branch += 1
        return result

    with patch.object(SimulationRunner, "run", capture_run), \
         patch.object(planner, "extract_homotopy_corridors", capture_corridors), \
         patch.object(planner, "shield_trajectory_cbf_qp", capture_shield):
        summary = runner._eval_one_task((name, variant))
    if summary["error"]:
        raise RuntimeError(f"{name}: {summary['error']}")
    diagnostics = pd.DataFrame(runner._WORKER["planners"][variant].diagnostics)
    diagnostics.index.name = "tick"
    frame = pd.DataFrame(rows)
    if len(diagnostics) != tick or not frame.groupby("tick").branch.nunique().eq(4).all():
        raise RuntimeError(f"Incomplete trace for {name}")
    fields = ["selected_mode", "sup_active", "evt_safety", "evt_route", "evt_structure", "evt_deadlock", "hcdp_triggers"]
    frame = frame.join(diagnostics[fields], on="tick", validate="many_to_one")
    frame["selected"] = frame.branch == frame.selected_mode
    frame["filter_pass"] = frame[["static", "dynamic", "road"]].sum(axis=1) <= 1e-4
    frame.to_csv(output / f"{variant}_{name}_trace.csv", index=False)
    pd.DataFrame([summary]).to_csv(output / f"{variant}_{name}_score.csv", index=False)
    return name, summary["score"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("outputs/review80/interplan_hcd_full.csv"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.home() / "nuplan_workspace")
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--variant", default="hcd_full", choices=["hcd_full", "hcd_no_hcdp"])
    args = parser.parse_args()
    manifest = pd.read_csv(args.manifest)
    crashes = manifest.loc[manifest.scenario_type.eq("avoid_crashed_cars"), "scenario_name"]
    if len(crashes) != 10 or not crashes.is_unique:
        raise ValueError("Expected the ten interPlan10 crashed-car scenarios")
    args.out.mkdir(parents=True, exist_ok=True)
    initargs = (str(args.root / "dataset/interplan_db"), str(args.root / "dataset/maps/nuplan-maps-v1.0"),
                str(args.root / "checkpoints/diffusion_planner"), str(args.out / "m_tmp"), "interplan10", "cpu", 42)
    tasks = [(name, args.variant, args.out) for name in crashes
             if not (args.out / f"{args.variant}_{name}_score.csv").exists()]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=runner._init_worker, initargs=initargs) as pool:
        for name, score in pool.map(trace, tasks):
            print(name, score, flush=True)


if __name__ == "__main__":
    main()
