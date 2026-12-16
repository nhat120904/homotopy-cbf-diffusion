"""Replay only the Check 1 development cohort and export plot inputs."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from shapely.geometry import mapping

from interplan.planning.simulation.interplan_simulation import Simulation as InterplanSimulation
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.simulation import Simulation

from hcd.eval import interplan_runner as runner
from scripts import probe_checks_123 as check

SIMULATION_SEED = 42
PLOT_STEP = 7
AMPLITUDE_M = 2.0
MANIFEST = Path("outputs/interplan80_dhcd_A1/interplan_hcd_full.csv")
WORKSPACE = Path.home() / "nuplan_workspace"


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def scene_geometry(scenario, ego, observation, radius):
    layers = [
        SemanticMapLayer.LANE,
        SemanticMapLayer.LANE_CONNECTOR,
        SemanticMapLayer.INTERSECTION,
        SemanticMapLayer.CROSSWALK,
    ]
    map_api = scenario.map_api
    center = Point2D(ego.rear_axle.x, ego.rear_axle.y)
    objects = map_api.get_proximal_map_objects(center, radius, layers)
    polygons = {
        layer.name: [mapping(obj.polygon) for obj in sorted(objects[layer], key=lambda obj: str(obj.id))]
        for layer in layers
    }
    boundaries = {}
    for lane in objects[SemanticMapLayer.LANE]:
        for boundary in (lane.left_boundary, lane.right_boundary):
            boundaries[str(boundary.id)] = mapping(boundary.linestring)

    agents = []
    for agent in observation.tracked_objects:
        center_xy = agent.box.center
        if np.hypot(center_xy.x - center.x, center_xy.y - center.y) <= radius:
            agents.append({
                "type": agent.tracked_object_type.name,
                "token": str(agent.track_token),
                "box_world": list(agent.box.geometry.exterior.coords),
                "center_world": [center_xy.x, center_xy.y, center_xy.heading],
            })
    return {
        "map_name": map_api.map_name,
        "map_query_radius_m": radius,
        "ego_rear_axle_world": [center.x, center.y, ego.rear_axle.heading],
        "ego_box_world": list(ego.car_footprint.geometry.exterior.coords),
        "tracked_objects": agents,
        "map_polygons_world": polygons,
        "lane_boundaries_world": [boundaries[key] for key in sorted(boundaries)],
    }


def init_workers(workspace, temporary_dir):
    torch.set_num_threads(1)
    data = workspace / "dataset"
    maps = data / "maps/nuplan-maps-v1.0"
    ckpt = workspace / "checkpoints/diffusion_planner"
    runner._init_worker(
        str(data / "interplan_db"), str(maps), str(ckpt), temporary_dir,
        "interplan10", "cpu", SIMULATION_SEED,
    )
    check._init_val_worker(str(data / "nuplan_val14_90_dbs"), str(maps), str(ckpt), "cpu")


def replay(job):
    domain, item, output = job
    is_ip = domain == "interPlan"
    sim_class = InterplanSimulation if is_ip else Simulation
    read_input = sim_class.get_planner_input
    live = {}
    snapshots = []
    records = []

    def observe(sim):
        result = read_input(sim)
        live.update(sim=sim, planner_input=result)
        return result

    def capture(sample_kw, shield_kw_b0, _guided, _neighbors, _shield, _pre, meta, verify_mirror=False):
        tick = meta["tick"]
        ego, obs = live["planner_input"].history.current_state
        sim = live["sim"]
        scenario = sim.scenario
        assert live["planner_input"].iteration.index == tick
        assert ego is shield_kw_b0["ego_state"]

        base = check._run_base_dpm_exact(sample_kw, verify_mirror=True)
        nominal = base["base_ego_phys"]
        delta, moving = check._build_4dirs_on_base(nominal, sample_kw["corridors"][0].centerline_ego, AMPLITUDE_M)
        normalized_delta = (delta / base["ego_std"][None, None, :2]).astype(np.float32)
        normalized_norm = np.linalg.norm(normalized_delta.reshape(len(check.DIRS), -1), axis=1)
        np.testing.assert_allclose(normalized_norm, normalized_norm[0], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(delta, axis=-1).max(axis=-1), AMPLITUDE_M, atol=1e-6)

        nbr_valid = shield_kw_b0["nbr_valid"][:len(base["base_nbr_phys"])]
        nbr_distance = np.linalg.norm(base["base_nbr_phys"][:, 0, :2], axis=-1)
        near_nbr = nbr_valid & (nbr_distance >= 0.25) & (nbr_distance <= 25.0)
        trajectories = {}
        _, _, initial_solver_state, context, _ = check._make_b0_inputs(sample_kw)
        for step in check.INTERVENTION_STEPS:
            stats = check._run_directional_batch(
                sample_kw, base, delta, step, "state_alpha", False, near_nbr,
                trajectory_capture=trajectories if step == PLOT_STEP else None,
            )
            records.extend({**meta, **row, "moving": int(moving)} for row in stats)
            if step == PLOT_STEP:
                step_stats = stats

        final = trajectories["final_ego_xycs"]
        eta = np.sum((final[..., :2] - nominal[None, :, :2]) * delta, axis=(1, 2))
        eta /= np.sum(delta**2, axis=(1, 2)) + 1e-12
        np.testing.assert_allclose(eta, [row["eta_par_fin"] for row in step_stats], rtol=0, atol=1e-12)
        clean_offset = nominal[None, :, :2] + delta
        time_s = float(base["timesteps"][PLOT_STEP].item())
        saved_state, solver_history, solver_times = base["saved"][PLOT_STEP]
        radius = float(np.linalg.norm(np.concatenate([clean_offset[:, :40], final[:, :40, :2]]), axis=-1).max()) + 23.0
        geom = scene_geometry(scenario, ego, obs, radius)
        planner_cache = runner._WORKER if is_ip else check._VAL_W
        prediction_dt = float(planner_cache["planners"]["hcd_full"]._step_interval)
        sim_tick = live["planner_input"].iteration
        stamp = f"{domain}_{meta['scenario_name']}_{tick:02d}"
        arrays_file = output / f"{stamp}.npz"
        np.savez_compressed(
            arrays_file,
            time_s=np.arange(1, nominal.shape[0] + 1) * prediction_dt,
            base_ego_xycs=nominal,
            base_neighbor_xycs=base["base_nbr_phys"],
            neighbor_valid=nbr_valid,
            delta_xy_m=delta,
            delta_xy_normalized=normalized_delta,
            clean_offset_xy_m=clean_offset,
            final_ego_xycs=final,
        )
        snapshot = {
            **meta, **geom, "scene_token": scenario.token, "simulation_seed": SIMULATION_SEED,
            "simulation_time_us": sim_tick.time_point.time_us,
            "prediction_dt_s": prediction_dt,
            "diffusion_seed": int(sample_kw["seed"]), "solver": "DPM-Solver++",
            "solver_order": 2, "solver_steps": 10, "solver_time_spacing": "logSNR",
            "intervention_step": PLOT_STEP, "diffusion_time": time_s,
            "alpha_t": float(base["ns"].marginal_alpha(base["timesteps"][PLOT_STEP:PLOT_STEP + 1]).item()),
            "amplitude_m": AMPLITUDE_M, "injection_mode": "state_alpha", "xy_only": True,
            "guidance": "uncond", "ego_xy_normalizer_std_m": base["ego_std"][:2].tolist(),
            "clean_normalized_l2": normalized_norm.tolist(),
            "initial_solver_state_sha256": digest(initial_solver_state),
            "step_solver_state_sha256": digest(saved_state),
            "step_solver_history_sha256": [digest(state) for state in solver_history],
            "step_solver_history_times": [float(value.item()) for value in solver_times],
            "encoder_context_sha256": digest(context["cross_c"]),
            "route_context_sha256": digest(context["route_lanes"]),
            "verified_baseline_solver_match_atol": 1e-5,
            "directions_in_array_order": list(check.DIRS),
            "retention": [{
                key: stat[key] for key in ("direction", "eta_par_fin", "eta_perp_fin", "norm_rat_fin")
            } for stat in step_stats],
            "arrays": arrays_file.name,
        }
        snapshot_path = arrays_file.with_suffix(".json")
        snapshot_path.write_text(json.dumps(snapshot, indent=2, allow_nan=False) + "\n")
        snapshots.append(snapshot_path.name)
        return [], []

    with patch.object(sim_class, "get_planner_input", observe), patch.object(check, "_eval_snapshot_check13", capture):
        if is_ip:
            check._ip_check13_worker(item)
        else:
            check._run_val_check13_worker(item)
    expected = check.IP_TICKS if is_ip else check.VAL_TICKS
    assert len(snapshots) == len(expected), (item, snapshots)
    return snapshots, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--out", type=Path, default=Path("outputs/asymmetric_responsiveness/replay"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ip_scenes = check._select_16_interplan(MANIFEST)
    assert len(ip_scenes) == 16 and len(check.VAL14_SCENARIOS) == 8
    jobs = [
        ("interPlan", (name, idx), args.out) for idx, name in enumerate(ip_scenes)
    ] + [("Val14", item, args.out) for item in check.VAL14_SCENARIOS]
    all_stats = []
    all_snapshots = []
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    with TemporaryDirectory(prefix="hcd_asymmetric_dev_") as temp, concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=init_workers, initargs=(args.workspace, temp),
    ) as pool:
        for done in concurrent.futures.as_completed([pool.submit(replay, job) for job in jobs]):
            snapshots, records = done.result()
            all_stats.extend(records)
            all_snapshots.extend(snapshots)
            print(f"{len(all_snapshots):>2}/96 snapshots | {snapshots[0]}", flush=True)
    pd.DataFrame(all_stats).sort_values(["domain", "scenario_name", "tick", "step_s", "direction"]).to_csv(
        args.out / "check1_snapshot_statistics.csv", index=False,
    )
    provenance = {
        "hcd_git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "diffusion_planner_git_revision": subprocess.check_output(
            ["git", "-C", str(args.workspace / "Diffusion-Planner"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "simulation_seed": SIMULATION_SEED,
        "snapshots": sorted(all_snapshots),
    }
    model_path = args.workspace / "checkpoints/diffusion_planner/model.pth"
    provenance["checkpoint_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    (args.out / "replay_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
