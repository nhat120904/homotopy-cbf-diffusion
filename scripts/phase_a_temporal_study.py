"""Phase A causal diagnostics: 30-static failure taxonomy (A1), paired Full-XY vs Lat-Only (Sec 7),
and matched online temporal maneuver counterfactuals CF0/CF1/CF2 (A2).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import hashlib
import multiprocessing as mp
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import pandas as pd
from hydra.utils import instantiate
from shapely import Point, line_locate_point, points
from shapely.ops import unary_union

from hcd.diffusion import hcd_planner as planner
from hcd.diffusion import homotopy_sampler as hs_mod
from hcd.eval import interplan_runner as runner
from hcd.homotopy.corridors import _frenet_project, ego_to_global, global_to_ego
from hcd.safety.contingent_cbf import EGO_DISK_RADIUS

STATIC_TYPES = (
    "approaching_construction_zone",
    "avoid_crashed_cars",
    "overtake_parked_vehicle",
)
CONTROL_TYPES = ("jaywalking_pedestrian",)


def _seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _pose_digest(ego_state: Any) -> str:
    arr = np.array(
        [
            ego_state.rear_axle.x,
            ego_state.rear_axle.y,
            ego_state.rear_axle.heading,
            ego_state.dynamic_car_state.speed,
        ],
        dtype=np.float64,
    )
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _extract_target_and_route(scenario: Any) -> Tuple[Any, float, float, Any]:
    from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import AgentBehavior, ModifiedAgent
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.planning.simulation.observation.idm.utils import path_to_linestring

    expert_path = path_to_linestring([state.waypoint for state in scenario.get_expert_ego_trajectory()])
    stype = scenario.scenario_type
    if stype == "approaching_construction_zone":
        objs = []
        for tp in (TrackedObjectType.TRAFFIC_CONE, TrackedObjectType.BARRIER, TrackedObjectType.CZONE_SIGN):
            objs.extend(scenario.initial_tracked_objects.tracked_objects.get_tracked_objects_of_type(tp))
        stations = [expert_path.project(Point(o.center.x, o.center.y)) for o in objs]
    elif stype in ("avoid_crashed_cars", "overtake_parked_vehicle"):
        vehs = scenario.initial_tracked_objects.tracked_objects.get_tracked_objects_of_type(TrackedObjectType.VEHICLE)
        stopped = [v for v in vehs if isinstance(v, ModifiedAgent) and v.behavior == AgentBehavior.STOPPED]
        stations = [expert_path.project(Point(v.center.x, v.center.y)) for v in stopped]
    else:
        stations = []
    target_s = float(max(stations)) if stations else float(expert_path.length * 0.5)
    req_prog = target_s / max(float(expert_path.length), 1e-6)

    polys = []
    map_api = scenario.map_api
    for rb_id in scenario.get_route_roadblock_ids():
        obj = map_api.get_map_object(rb_id, SemanticMapLayer.ROADBLOCK)
        if obj is None:
            obj = map_api.get_map_object(rb_id, SemanticMapLayer.ROADBLOCK_CONNECTOR)
        if obj is not None and obj.polygon is not None:
            polys.append(obj.polygon)
    route_union = unary_union(polys) if polys else None
    return expert_path, target_s, req_prog, route_union


def _intruding_cluster_ego(lane: np.ndarray, static_disks: np.ndarray) -> Optional[np.ndarray]:
    """Return intruding static obstacle cluster `(Nc, 3)` in current ego frame ahead of rear axle."""
    if len(lane) < 2 or len(static_disks) == 0:
        return None
    s0 = float(_frenet_project(np.zeros((1, 2)), lane)[0][0])
    s, d = _frenet_project(static_disks[:, :2], lane)
    cand = (s > s0 - 1.5) & (s <= 72.0) & (np.abs(d) < EGO_DISK_RADIUS + static_disks[:, 2])
    if not np.any(cand):
        return None
    cand_disks = static_disks[cand]
    cand_s = s[cand]
    j_min = int(np.argmin(cand_s - cand_disks[:, 2]))
    seed_xy = cand_disks[j_min, :2]
    # Group nearby static disks within 18m longitudinally / 4m laterally around lane blockage
    same_cluster = (np.abs(cand_s - cand_s[j_min]) <= 18.0) | (
        np.linalg.norm(cand_disks[:, :2] - seed_xy[None, :], axis=-1) <= 6.0
    )
    return cand_disks[same_cluster].copy()


def _cluster_passing_side(
    traj_ego: np.ndarray,
    lane: np.ndarray,
    cluster_ego: Optional[np.ndarray],
    horizon: int = 60,
) -> int:
    """Return +1 (left), -1 (right), or 0 (unreached / ambiguous / inside obstacle)."""
    if cluster_ego is None or len(cluster_ego) == 0 or len(lane) < 2:
        return 0
    s_obs, d_obs = _frenet_project(cluster_ego[:, :2], lane)
    r_obs = cluster_ego[:, 2]
    H = min(int(horizon), traj_ego.shape[0])
    s_tr, d_tr = _frenet_project(np.vstack(([0.0, 0.0], traj_ego[:H, :2])), lane)
    s_tr_mono = np.maximum.accumulate(s_tr)
    s0 = float(s_tr[0])
    s_end = float(s_tr_mono[-1])

    # Check primary disks along ego's forward trajectory
    fwd = s_obs >= s0 - 0.5
    if not np.any(fwd):
        return 0
    s_f, d_f, r_f = s_obs[fwd], d_obs[fwd], r_obs[fwd]
    # Must at least reach past nearest blocking disk center
    j_near = int(np.argmin(s_f))
    if s_end < float(s_f[j_near]) + 0.5:
        return 0

    sides = []
    for sd_i, dd_i, rd_i in zip(s_f, d_f, r_f):
        if sd_i > s_end:
            continue
        gap = float(np.interp(sd_i, s_tr_mono, d_tr) - dd_i)
        if abs(gap) < EGO_DISK_RADIUS + float(rd_i) - 0.15:
            return 0
        sides.append(1 if gap > 0 else -1)
    if not sides:
        return 0
    if all(s == sides[0] for s in sides):
        return int(sides[0])
    # Fallback to nearest blocker side when all reached disks cleared
    gap0 = float(np.interp(s_f[j_near], s_tr_mono, d_tr) - d_f[j_near])
    return 1 if gap0 > 0 else -1


def _full_xy_homotopy_project(
    pred_xy_ego: np.ndarray,
    ref_xy_ego: np.ndarray,
    lane_cl_ego: np.ndarray,
    rho_lat: float,
) -> np.ndarray:
    """Full-XY projection: blends both x and y toward ref_xy_ego."""
    del lane_cl_ego
    T = pred_xy_ego.shape[0]
    if T == 0:
        return np.zeros((0, 4), dtype=np.float64)
    w = float(rho_lat)
    xy_new = w * pred_xy_ego[:, :2] + (1.0 - w) * ref_xy_ego[:T, :2]
    ext = np.vstack([np.zeros((1, 2), dtype=np.float64), xy_new])
    dxy = np.diff(ext, axis=0)
    dn = np.hypot(dxy[:, 0], dxy[:, 1])
    cs = np.zeros((T, 2), dtype=np.float64)
    lc, ls = 1.0, 0.0
    for i in range(T):
        if dn[i] > 2e-2:
            lc = float(dxy[i, 0] / dn[i])
            ls = float(dxy[i, 1] / dn[i])
        cs[i, 0] = lc
        cs[i, 1] = ls
    return np.concatenate([xy_new, cs], axis=-1)


def _blend_prev_lateral_into_corridor(
    prev_traj_global: np.ndarray,
    curr_ref_ego: np.ndarray,
    lane_cl_ego: np.ndarray,
    ego_pose: Tuple[float, float, float],
    drivable_cache: Any,
    static_disks: np.ndarray,
    weight_prev: float = 0.65,
) -> Optional[np.ndarray]:
    """Blend unexecuted lateral geometry from prev_traj_global[1:] onto curr_ref_ego preserving speed profile."""
    if prev_traj_global.shape[0] < 10 or curr_ref_ego.shape[0] < 10 or lane_cl_ego.shape[0] < 2:
        return None
    prev_ego = global_to_ego(prev_traj_global[1:, :2], ego_pose)
    T = curr_ref_ego.shape[0]
    s_prev, d_prev = _frenet_project(prev_ego, lane_cl_ego)
    s_ref, d_ref = _frenet_project(curr_ref_ego[:T, :2], lane_cl_ego)
    if float(s_prev[-1]) < 4.0:
        return None
    s_prev_mono = np.maximum.accumulate(s_prev)
    d_prev_interp = np.interp(np.minimum(s_ref, s_prev_mono[-1]), s_prev_mono, d_prev)
    tail_decay = np.exp(-np.maximum(0.0, s_ref - float(s_prev_mono[-1])) / 8.0)
    w_t = float(weight_prev) * tail_decay
    d_blend = (1.0 - w_t) * d_ref + w_t * d_prev_interp

    diffs = np.diff(lane_cl_ego, axis=0)
    seg_len = np.maximum(np.hypot(diffs[:, 0], diffs[:, 1]), 1e-6)
    s_cl = np.concatenate([[0.0], np.cumsum(seg_len)])
    tang = np.vstack([diffs / seg_len[:, None], (diffs[-1] / seg_len[-1])[None, :]])
    cx = (
        np.interp(s_ref, s_cl, lane_cl_ego[:, 0])
        + np.maximum(0.0, s_ref - s_cl[-1]) * tang[-1, 0]
        + np.minimum(0.0, s_ref - s_cl[0]) * tang[0, 0]
    )
    cy = (
        np.interp(s_ref, s_cl, lane_cl_ego[:, 1])
        + np.maximum(0.0, s_ref - s_cl[-1]) * tang[-1, 1]
        + np.minimum(0.0, s_ref - s_cl[0]) * tang[0, 1]
    )
    tx = np.interp(s_ref, s_cl, tang[:, 0])
    ty = np.interp(s_ref, s_cl, tang[:, 1])
    tn = np.maximum(np.hypot(tx, ty), 1e-6)
    tx /= tn
    ty /= tn
    xy_new = np.stack([cx + d_blend * (-ty), cy + d_blend * tx], axis=-1)

    # Check blended reference safety over first 4s
    H_chk = min(40, T)
    sd = drivable_cache.signed_distances(ego_to_global(xy_new[:H_chk], ego_pose))
    if float(np.min(sd)) < 0.85:
        return None
    if len(static_disks) > 0:
        d_obs = np.linalg.norm(xy_new[:H_chk, None, :] - static_disks[None, :, :2], axis=-1) - (
            static_disks[None, :, 2] + EGO_DISK_RADIUS
        )
        if float(np.min(d_obs)) < -0.15:
            return None

    ext = np.vstack([np.zeros((1, 2), dtype=np.float64), xy_new])
    dxy = np.diff(ext, axis=0)
    dn = np.hypot(dxy[:, 0], dxy[:, 1])
    cs = np.zeros((T, 2), dtype=np.float64)
    lc, ls = 1.0, 0.0
    for i in range(T):
        if dn[i] > 2e-2:
            lc = float(dxy[i, 0] / dn[i])
            ls = float(dxy[i, 1] / dn[i])
        cs[i, 0] = lc
        cs[i, 1] = ls
    return np.concatenate([xy_new, cs], axis=-1)


_W: Dict[str, Any] = {}


def _init_study_worker(
    data_root_s: str,
    maps_root_s: str,
    ckpt_dir_s: str,
    metrics_dir_s: str,
    simulation_seed: int,
) -> None:
    import torch
    from interplan.planning.script.builders.benchmark_metric_builder import build_metrics_engines
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    torch.set_num_threads(1)
    _seed_all(simulation_seed)
    runner._init_worker(
        data_root_s,
        maps_root_s,
        ckpt_dir_s,
        metrics_dir_s,
        "interplan10",
        "cpu",
        simulation_seed,
    )
    cfg = runner.compose_interplan_cfg(
        Path(data_root_s), Path(maps_root_s), Path(metrics_dir_s) / f"w_{os.getpid()}", scenario_filter="interplan10"
    )
    sf = DistributedScenarioFilter(
        cfg=cfg,
        worker=Sequential(),
        node_rank=0,
        num_nodes=1,
        synchronization_path=cfg.output_dir,
        timeout_seconds=cfg.distributed_timeout_seconds,
        distributed_mode=DistributedMode[cfg.distributed_mode],
    )
    scs = sf.get_scenarios()
    runner._WORKER["cfg"] = cfg
    runner._WORKER["scenarios"] = {sc.scenario_name: sc for sc in scs}
    runner._WORKER["engines"] = build_metrics_engines(cfg=cfg, scenarios=scs)
    _W["seed"] = simulation_seed


def _eval_a1_trace_task(task: Tuple[str, str]) -> Dict[str, Any]:
    name, out_trace_dir_s = task
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
    from scripts.measure_corridor_coverage import blocker, side

    sc = runner._WORKER["scenarios"][name]
    expert_path, target_s, req_prog, route_union = _extract_target_and_route(sc)

    extract_orig = planner.extract_homotopy_corridors
    shield_orig = planner.shield_trajectory_cbf_qp
    run_orig = SimulationRunner.run

    corridor_set = None
    intruding_disk = None
    cluster_ego = None
    rows: List[Dict[str, Any]] = []
    tick = 0
    branch = 0

    def capture_run(sim_runner: Any) -> Any:
        return run_orig(sim_runner)

    def capture_corridors(**kw: Any) -> Any:
        nonlocal corridor_set, tick, branch
        corridor_set = extract_orig(**kw)
        branch = 0
        tick += 1
        return corridor_set

    def capture_shield(**kw: Any) -> Any:
        nonlocal branch, intruding_disk, cluster_ego
        res = shield_orig(**kw)
        ego = kw["ego_state"]
        pose = (ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading)
        lane = corridor_set[0].centerline_ego
        c = corridor_set[branch]
        disks = kw["obstacles"].static_disks
        if branch == 0:
            intruding_disk = blocker(lane, disks)
            cluster_ego = _intruding_cluster_ego(lane, disks)
        raw = kw["traj_ego"]
        filt = res.trajectory_ego
        anchors = np.vstack(([0.0, 0.0], c.reference_ego[39, :2], raw[39, :2], filt[[0, 9, 39, -1], :2]))
        station, ref4, pre4, post01, post1, post4, post8 = line_locate_point(
            expert_path, points(ego_to_global(anchors, pose))
        )
        obs_gx, obs_gy, obs_r = np.nan, np.nan, np.nan
        if cluster_ego is not None and len(cluster_ego) > 0:
            cg = ego_to_global(np.mean(cluster_ego[:, :2], axis=0), pose)
            obs_gx, obs_gy = float(cg[0]), float(cg[1])
            obs_r = float(np.max(cluster_ego[:, 2]))
        ego_in_rb = bool(route_union.contains(Point(pose[0], pose[1]))) if route_union is not None else True

        rows.append(
            {
                "tick": tick - 1,
                "branch": branch,
                "ego_x": float(pose[0]),
                "ego_y": float(pose[1]),
                "ego_speed": float(ego.dynamic_car_state.speed),
                "pose_digest": _pose_digest(ego),
                "valid": int(c.valid),
                "blocked": int(corridor_set[0].blocked_ahead),
                "goal_connected": int(c.is_goal_connected),
                "blocker": int(intruding_disk is not None),
                "obs_gx": obs_gx,
                "obs_gy": obs_gy,
                "obs_r": obs_r,
                "ref_side": int(side(c.reference_ego, lane, intruding_disk)),
                "pre_side": int(side(raw, lane, intruding_disk)),
                "post_side": int(side(filt, lane, intruding_disk)),
                "cl_ref_side": int(_cluster_passing_side(c.reference_ego, lane, cluster_ego)),
                "cl_pre_side": int(_cluster_passing_side(raw, lane, cluster_ego)),
                "cl_post_side": int(_cluster_passing_side(filt, lane, cluster_ego)),
                "station": float(station),
                "ref4": float(ref4),
                "pre4": float(pre4),
                "post01": float(post01),
                "post1": float(post1),
                "post4": float(post4),
                "post8": float(post8),
                "static": float(res.max_static_viol),
                "dynamic": float(res.max_dyn_viol),
                "road": float(res.max_dac_viol),
                "braked": float(res.braking_applied),
                "intervention": float(res.intervention_l2),
                "min_dyn_cl": float(res.min_dyn_clearance),
                "ego_in_route_rb": int(ego_in_rb),
            }
        )
        branch += 1
        return res

    with (
        patch.object(SimulationRunner, "run", capture_run),
        patch.object(planner, "extract_homotopy_corridors", capture_corridors),
        patch.object(planner, "shield_trajectory_cbf_qp", capture_shield),
    ):
        summary = runner._eval_one_task((name, "hcd_full"))
    if summary.get("error"):
        raise RuntimeError(f"{name}: {summary['error']}")

    diag_df = pd.DataFrame(runner._WORKER["planners"]["hcd_full"].diagnostics)
    diag_df.index.name = "tick"
    frame = pd.DataFrame(rows)
    fields = ["selected_mode", "sup_active", "evt_safety", "evt_route", "evt_structure", "evt_deadlock", "hcdp_triggers"]
    frame = frame.join(diag_df[fields], on="tick", validate="many_to_one")
    frame["selected"] = frame["branch"] == frame["selected_mode"]
    frame["filter_pass"] = (frame["static"] + frame["dynamic"] + frame["road"]) <= 1e-4
    frame["target_s"] = target_s
    frame["required_progress"] = req_prog
    frame["expert_length"] = float(expert_path.length)
    frame.to_csv(Path(out_trace_dir_s) / f"{name}_trace.csv", index=False)

    # Online semantic-continuation diagnostics for A1
    sel = frame[frame["selected"]].sort_values("tick").reset_index(drop=True)
    tax = _compute_a1_taxonomy_row(name, sc, summary, frame, sel, target_s, req_prog)
    summary["target_s"] = target_s
    summary["required_progress"] = req_prog
    summary["actual_progress"] = float(summary.get("ego_progress_along_expert_route", np.nan))
    summary["max_station"] = float(sel["station"].max())
    summary["in_route_at_end"] = int(sel["ego_in_route_rb"].iloc[-1])
    summary["rejoined_end"] = int(sel["ego_in_route_rb"].iloc[-1])
    summary["src_token"] = name.split("-")[0]
    s_col = (
        "ego_sorts_construction_zone"
        if sc.scenario_type == "approaching_construction_zone"
        else ("ego_sorts_jaywalking_pedestrian" if sc.scenario_type == "jaywalking_pedestrian" else "ego_sorts_stopped_vehicle")
    )
    summary["sorts"] = float(summary.get(s_col, np.nan))
    summary["cont_tot"] = int(tax["cont_ticks"])
    summary["cont_rate"] = tax["cont_rate"]
    summary["abandon_feas_ticks"] = int(tax["F5_ticks"])
    return {"summary": summary, "taxonomy": tax if sc.scenario_type in STATIC_TYPES else None}


def _compute_a1_taxonomy_row(
    name: str,
    sc: Any,
    summary: Dict[str, Any],
    frame: pd.DataFrame,
    sel: pd.DataFrame,
    target_s: float,
    req_prog: float,
) -> Dict[str, Any]:
    pre_df = frame[frame["station"] < target_s]
    pre_sel = sel[sel["station"] < target_s]
    grp = frame.groupby("tick")

    # F1: No geometric path (never valid & ref_side != 0 & ref4 >= target_s while approaching)
    geom_ok = (pre_df["valid"] == 1) & (pre_df["ref_side"] != 0) & (pre_df["ref4"] >= target_s)
    f1 = int(not bool(geom_ok.any()))

    # F2: Diffusion lost passing side before CBF
    f2_pool = pre_df[(pre_df["valid"] == 1) & (pre_df["ref_side"] != 0)]
    f2_hits = f2_pool[(f2_pool["pre_side"] == 0) | (f2_pool["pre_side"] * f2_pool["ref_side"] < 0)]
    f2 = int(len(f2_hits) > 0)
    f2_t0 = int(f2_hits["tick"].min()) if len(f2_hits) > 0 else -1

    # F3: CBF lost passing side or failed filter_pass
    f3_pool = pre_df[pre_df["pre_side"] != 0]
    f3_hits = f3_pool[(f3_pool["post_side"] == 0) | (f3_pool["post_side"] * f3_pool["pre_side"] < 0) | (~f3_pool["filter_pass"])]
    f3 = int(len(f3_hits) > 0)
    f3_t0 = int(f3_hits["tick"].min()) if len(f3_hits) > 0 else -1

    # F4: Feasible post-CBF bypass exists while station < target_s, yet not selected
    cand_ok = (pre_df["valid"] == 1) & pre_df["filter_pass"] & (pre_df["post_side"] != 0) & (pre_df["post4"] >= target_s)
    any_cand_tick = cand_ok.groupby(pre_df["tick"]).any() if len(pre_df) > 0 else pd.Series(dtype=bool)
    sel_ok = (pre_sel["valid"] == 1) & pre_sel["filter_pass"] & (pre_sel["post_side"] != 0) & (pre_sel["post4"] >= target_s)
    sel_ok_tick = pre_sel.set_index("tick")["sup_active"].copy()
    miss_ticks = []
    miss_gate_closed = 0
    miss_sel_rej = 0
    for t_val, has_c in any_cand_tick.items():
        if not has_c:
            continue
        row_s = pre_sel[pre_sel["tick"] == t_val]
        if len(row_s) == 0:
            continue
        rs = row_s.iloc[0]
        if not (rs["valid"] == 1 and rs["filter_pass"] and rs["post_side"] != 0 and rs["post4"] >= target_s):
            miss_ticks.append(int(t_val))
            if rs["sup_active"] == 0:
                miss_gate_closed += 1
            else:
                miss_sel_rej += 1
    f4 = int(len(miss_ticks) > 0)
    f4_t0 = int(min(miss_ticks)) if miss_ticks else -1

    # F5 / F6: Track semantic maneuver (obs_cluster, active_side) after first selected feasible bypass
    active_gx, active_gy, active_side = None, None, 0
    f5_ticks, f6_ticks = [], []
    cont_ok, cont_tot = 0, 0
    for t_val, grp_t in grp:
        rs = grp_t[grp_t["selected"]].iloc[0]
        if rs["station"] >= target_s:
            active_side = 0
            continue
        gx, gy = float(rs["obs_gx"]), float(rs["obs_gy"])
        if active_side != 0:
            # Check same cluster if coordinates available and cluster still close in global frame
            same_cl = (not np.isnan(gx)) and (np.hypot(gx - active_gx, gy - active_gy) <= 12.0)
            if not same_cl:
                active_side = 0
                continue
            cont_tot += 1
            match_feas = grp_t[(grp_t["valid"] == 1) & grp_t["filter_pass"] & (grp_t["cl_post_side"] == active_side)]
            sel_matches = (rs["valid"] == 1) and bool(rs["filter_pass"]) and (int(rs["cl_post_side"]) == active_side)
            if sel_matches:
                cont_ok += 1
            elif len(match_feas) > 0:
                f5_ticks.append(int(t_val))
            else:
                f6_ticks.append(int(t_val))
                active_side = 0
        else:
            if (rs["valid"] == 1) and bool(rs["filter_pass"]) and (int(rs["cl_post_side"]) != 0) and (not np.isnan(gx)):
                active_gx, active_gy = gx, gy
                active_side = int(rs["cl_post_side"])

    max_st = float(sel["station"].max())
    post_target = sel[sel["station"] >= target_s]
    nc = float(summary.get("no_ego_at_fault_collisions", 1.0))
    dac = float(summary.get("drivable_area_compliance", 1.0))
    act_prog = float(summary.get("ego_progress_along_expert_route", 0.0))
    in_rb_after = bool(post_target["ego_in_route_rb"].any()) if len(post_target) > 0 else False
    f7 = int((max_st >= target_s) and ((not in_rb_after) or (act_prog < req_prog and nc == 1.0 and dac == 1.0)))
    f8 = int((nc < 1.0) or (dac < 1.0))

    s_col = "ego_sorts_construction_zone" if sc.scenario_type == "approaching_construction_zone" else "ego_sorts_stopped_vehicle"
    return {
        "scenario_name": name,
        "scenario_type": sc.scenario_type,
        "src_token": name.split("-")[0],
        "log_name": sc.log_name,
        "score": float(summary["score"]),
        "sorts": float(summary.get(s_col, np.nan)),
        "nc": nc,
        "dac": dac,
        "ttc": float(summary.get("time_to_collision_within_bound", np.nan)),
        "prog": act_prog,
        "comf": float(summary.get("ego_is_comfortable", np.nan)),
        "max_station": max_st,
        "target_s": target_s,
        "F1_no_geom": f1,
        "F2_diff_lost": f2,
        "F2_t0": f2_t0,
        "F3_cbf_lost": f3,
        "F3_t0": f3_t0,
        "F4_not_sel": f4,
        "F4a_gate_closed_ticks": miss_gate_closed,
        "F4b_sel_rej_ticks": miss_sel_rej,
        "F4_t0": f4_t0,
        "F5_abandoned_feas": int(len(f5_ticks) > 0),
        "F5_ticks": len(f5_ticks),
        "F5_t0": int(min(f5_ticks)) if f5_ticks else -1,
        "F6_env_inval": int(len(f6_ticks) > 0),
        "F6_ticks": len(f6_ticks),
        "F6_t0": int(min(f6_ticks)) if f6_ticks else -1,
        "F7_no_rejoin": f7,
        "F8_exec_viol": f8,
        "cont_rate": float(cont_ok / cont_tot) if cont_tot > 0 else np.nan,
        "cont_ticks": cont_tot,
    }


def _eval_xy_task(task: Tuple[str, str]) -> Dict[str, Any]:
    name, arm = task
    sc = runner._WORKER["scenarios"][name]
    if arm == "full_xy_proj":
        with patch.object(hs_mod, "_lateral_only_homotopy_project", _full_xy_homotopy_project):
            row = runner._eval_one_task((name, "hcd_full"))
    else:
        row = runner._eval_one_task((name, "hcd_full"))
    if row.get("error"):
        raise RuntimeError(f"{name} ({arm}): {row['error']}")
    s_col = (
        "ego_sorts_construction_zone"
        if sc.scenario_type == "approaching_construction_zone"
        else ("ego_sorts_jaywalking_pedestrian" if sc.scenario_type == "jaywalking_pedestrian" else "ego_sorts_stopped_vehicle")
    )
    row["arm"] = arm
    row["src_token"] = name.split("-")[0]
    row["sorts"] = float(row.get(s_col, np.nan))
    return row


def _eval_cf_task(task: Tuple[str, str, str]) -> Dict[str, Any]:
    name, arm, cf_trace_dir_s = task
    sc = runner._WORKER["scenarios"][name]
    expert_path, target_s, req_prog, route_union = _extract_target_and_route(sc)

    orig_extract = planner.extract_homotopy_corridors
    orig_obstacles = planner.extract_scene_obstacles
    orig_sample = planner.sample_homotopy_parallel_diffusion
    orig_shield = planner.shield_trajectory_cbf_qp
    orig_prog = planner._route_progress_score

    # Mutable per-rollout tracker state
    st: Dict[str, Any] = {
        "tick": -1,
        "corridors": None,
        "obstacles": None,
        "ego_state": None,
        "ego_pose": None,
        "drivable_cache": None,
        "results": [],
        "active": False,
        "cluster_global": None,  # (Nc, 3) in global coordinates
        "active_sigma": 0,
        "prev_traj_global": None,  # (80, 2)
        "activated_tick": None,
        "first_cf_tick": None,
        "cf1_force_match": False,
        "cf1_match_ks": [],
        "cf2_applied": False,
        "tick_logs": [],
        "cont_tot": 0,
        "cont_ok": 0,
        "abandon_feas_ticks": 0,
    }

    pl_name = "hcd_full"
    if pl_name not in runner._WORKER["planners"]:
        runner._WORKER["planners"][pl_name] = runner.build_planner_by_name(
            pl_name, ckpt_dir=runner._WORKER["ckpt_dir"], device=runner._WORKER["device"]
        )
    pl_obj = runner._WORKER["planners"][pl_name]
    orig_hcfg = pl_obj.hcd_cfg

    def _cluster_global_to_ego(cl_g: np.ndarray, pose: Tuple[float, float, float]) -> np.ndarray:
        xy_e = global_to_ego(cl_g[:, :2], pose)
        return np.column_stack([xy_e, cl_g[:, 2]])

    def _refresh_cluster_global(cl_g: np.ndarray, disks_ego: np.ndarray, lane: np.ndarray, pose: Tuple[float, float, float]) -> np.ndarray:
        cur_e = _cluster_global_to_ego(cl_g, pose)
        cur_cand = _intruding_cluster_ego(lane, disks_ego)
        if cur_cand is not None and len(cur_cand) > 0:
            # Merge nearby newly visible cones/vehicles belonging to same physical blockage
            dists = np.min(np.linalg.norm(cur_cand[:, None, :2] - cur_e[None, :, :2], axis=-1), axis=1)
            add = cur_cand[(dists > 0.5) & (dists <= 6.0)]
            if len(add) > 0:
                merged_e = np.vstack([cur_e, add])
                xy_g = ego_to_global(merged_e[:, :2], pose)
                return np.column_stack([xy_g, merged_e[:, 2]])
        return cl_g

    def wrap_extract(**kw: Any) -> Any:
        st["tick"] += 1
        st["results"] = []
        st["cf1_force_match"] = False
        st["cf1_match_ks"] = []
        st["cf2_applied"] = False
        st["ego_state"] = kw["ego_state"]
        ego = kw["ego_state"]
        st["ego_pose"] = (float(ego.rear_axle.x), float(ego.rear_axle.y), float(ego.rear_axle.heading))
        st["drivable_cache"] = kw["drivable_cache"]
        corrs = orig_extract(**kw)
        st["corridors"] = corrs
        return corrs

    def wrap_obstacles(*a: Any, **kw: Any) -> Any:
        obs = orig_obstacles(*a, **kw)
        st["obstacles"] = obs
        return obs

    def wrap_sample(**kw: Any) -> Any:
        # Check completion / release BEFORE diffusion (for CF2) using current state & cluster
        corrs = st["corridors"]
        lane = corrs[0].centerline_ego
        pose = st["ego_pose"]
        disks = st["obstacles"].static_disks
        if st["active"] and st["cluster_global"] is not None:
            st["cluster_global"] = _refresh_cluster_global(st["cluster_global"], disks, lane, pose)
            cl_e = _cluster_global_to_ego(st["cluster_global"], pose)
            s_cl, _ = _frenet_project(cl_e[:, :2], lane)
            s_ego0, d_ego0 = _frenet_project(np.zeros((1, 2)), lane)
            s_far = float(np.max(s_cl + cl_e[:, 2]))
            # Completion / left-behind release (purely online geometry & route connectivity)
            cleared_and_rejoined = (float(s_ego0[0]) > s_far + 4.0) and (abs(float(d_ego0[0])) < 1.2) and bool(corrs[0].is_goal_connected)
            left_far_behind = float(s_ego0[0]) > s_far + 15.0
            if cleared_and_rejoined or left_far_behind:
                st["active"] = False
                st["cluster_global"] = None
                st["active_sigma"] = 0

        if arm == "CF2" and st["active"] and st["prev_traj_global"] is not None:
            sig = int(st["active_sigma"])
            for k in (2, 3):
                c = corrs[k]
                if c.valid and int(c.lane_shift_dir) == sig:
                    blended = _blend_prev_lateral_into_corridor(
                        st["prev_traj_global"],
                        c.reference_ego,
                        lane,
                        pose,
                        st["drivable_cache"],
                        disks,
                    )
                    if blended is not None:
                        corrs[k].reference_ego = blended
                        st["cf2_applied"] = True
                        if st["first_cf_tick"] is None:
                            st["first_cf_tick"] = st["tick"]
                    break
        return orig_sample(**kw)

    def wrap_shield(**kw: Any) -> Any:
        res = orig_shield(**kw)
        st["results"].append(res)
        return res

    def cf_triggers_selection(safety: bool, route: bool, structure: bool, deadlock: bool) -> bool:
        base_trig = orig_hcfg.triggers_selection(safety, route, structure, deadlock)
        if arm != "CF1" or (not st["active"]) or st["cluster_global"] is None:
            return base_trig
        corrs = st["corridors"]
        cl_e = _cluster_global_to_ego(st["cluster_global"], st["ego_pose"])
        lane = corrs[0].centerline_ego
        sig = int(st["active_sigma"])
        match_ks = []
        for k, (c, r) in enumerate(zip(corrs, st["results"])):
            fpass = (r.max_static_viol + r.max_dyn_viol + r.max_dac_viol) <= 1e-4
            if c.valid and fpass and (_cluster_passing_side(r.trajectory_ego, lane, cl_e) == sig):
                match_ks.append(k)
        if len(match_ks) > 0:
            st["cf1_force_match"] = True
            st["cf1_match_ks"] = match_ks
            if st["first_cf_tick"] is None:
                st["first_cf_tick"] = st["tick"]
            return True
        # Environment invalidated -> immediate feasibility-aware release!
        st["active"] = False
        st["cluster_global"] = None
        st["active_sigma"] = 0
        return base_trig

    def wrap_prog(traj_ego: np.ndarray, c: Any) -> float:
        p = orig_prog(traj_ego, c)
        if arm == "CF1" and st["cf1_force_match"]:
            # Find which branch k has this trajectory/corridor
            k_match = next((idx for idx, res in enumerate(st["results"]) if res.trajectory_ego is traj_ego), -1)
            if k_match in st["cf1_match_ks"]:
                return p + 1000.0
            return p - 1000.0
        return p

    class _CfgProxy:
        def __getattr__(self, item: str) -> Any:
            return getattr(orig_hcfg, item)

        def triggers_selection(self, safety: bool, route: bool, structure: bool, deadlock: bool) -> bool:
            return cf_triggers_selection(safety, route, structure, deadlock)

    orig_compute = pl_obj.compute_planner_trajectory

    def wrapped_compute(current_input: Any) -> Any:
        traj_out = orig_compute(current_input)
        best_k = int(pl_obj.diagnostics[-1]["selected_mode"])
        best_res = st["results"][best_k]
        lane = st["corridors"][0].centerline_ego
        pose = st["ego_pose"]
        ego = st["ego_state"]
        fpass_best = (best_res.max_static_viol + best_res.max_dyn_viol + best_res.max_dac_viol) <= 1e-4
        ego_in_rb = bool(route_union.contains(Point(pose[0], pose[1]))) if route_union is not None else True

        cl_now = _intruding_cluster_ego(lane, st["obstacles"].static_disks)
        if st["active"] and st["cluster_global"] is not None:
            cl_e = _cluster_global_to_ego(st["cluster_global"], pose)
            sig = int(st["active_sigma"])
            st["cont_tot"] += 1
            sel_side = _cluster_passing_side(best_res.trajectory_ego, lane, cl_e)
            if st["corridors"][best_k].valid and fpass_best and sel_side == sig:
                st["cont_ok"] += 1
            else:
                any_feas_match = any(
                    c.valid and ((r.max_static_viol + r.max_dyn_viol + r.max_dac_viol) <= 1e-4)
                    and (_cluster_passing_side(r.trajectory_ego, lane, cl_e) == sig)
                    for c, r in zip(st["corridors"], st["results"])
                )
                if any_feas_match:
                    st["abandon_feas_ticks"] += 1
                if arm != "CF1":
                    # Update prev_traj or release if no feasible match
                    if not any_feas_match:
                        st["active"] = False
                        st["cluster_global"] = None
                        st["active_sigma"] = 0

        if not st["active"]:
            if cl_now is not None and len(cl_now) > 0 and st["corridors"][best_k].valid and fpass_best:
                sig_new = _cluster_passing_side(best_res.trajectory_ego, lane, cl_now)
                if sig_new != 0 and best_k in (2, 3):
                    st["active"] = True
                    xy_g = ego_to_global(cl_now[:, :2], pose)
                    st["cluster_global"] = np.column_stack([xy_g, cl_now[:, 2]])
                    st["active_sigma"] = int(sig_new)
                    if st["activated_tick"] is None:
                        st["activated_tick"] = st["tick"]

        if st["active"]:
            st["prev_traj_global"] = ego_to_global(best_res.trajectory_ego[:, :2], pose)
        else:
            st["prev_traj_global"] = None

        st["tick_logs"].append(
            {
                "tick": st["tick"],
                "pose_digest": _pose_digest(ego),
                "selected_mode": best_k,
                "active": int(st["active"]),
                "active_sigma": int(st["active_sigma"]),
                "cf1_force": int(st["cf1_force_match"]),
                "cf2_applied": int(st["cf2_applied"]),
                "ego_in_rb": int(ego_in_rb),
            }
        )
        return traj_out

    try:
        if arm in ("CF1", "CF2"):
            pl_obj.hcd_cfg = _CfgProxy()
        with (
            patch.object(planner, "extract_homotopy_corridors", wrap_extract),
            patch.object(planner, "extract_scene_obstacles", wrap_obstacles),
            patch.object(planner, "sample_homotopy_parallel_diffusion", wrap_sample),
            patch.object(planner, "shield_trajectory_cbf_qp", wrap_shield),
            patch.object(planner, "_route_progress_score", wrap_prog),
            patch.object(pl_obj, "compute_planner_trajectory", wrapped_compute),
        ):
            summary = runner._eval_one_task((name, "hcd_full"))
    finally:
        pl_obj.hcd_cfg = orig_hcfg

    if summary.get("error"):
        raise RuntimeError(f"{name} ({arm}): {summary['error']}")

    tdf = pd.DataFrame(st["tick_logs"])
    tdf.to_csv(Path(cf_trace_dir_s) / f"{arm}_{name}.csv", index=False)

    s_col = "ego_sorts_construction_zone" if sc.scenario_type == "approaching_construction_zone" else (
        "ego_sorts_jaywalking_pedestrian" if sc.scenario_type == "jaywalking_pedestrian" else "ego_sorts_stopped_vehicle"
    )
    summary["arm"] = arm
    summary["src_token"] = name.split("-")[0]
    summary["activated_tick"] = -1 if st["activated_tick"] is None else int(st["activated_tick"])
    summary["first_cf_tick"] = -1 if st["first_cf_tick"] is None else int(st["first_cf_tick"])
    summary["cont_tot"] = st["cont_tot"]
    summary["cont_rate"] = float(st["cont_ok"] / st["cont_tot"]) if st["cont_tot"] > 0 else np.nan
    summary["abandon_feas_ticks"] = st["abandon_feas_ticks"]
    summary["sorts"] = float(summary.get(s_col, np.nan))
    summary["rejoined_end"] = int(tdf["ego_in_rb"].iloc[-1]) if len(tdf) > 0 else 0
    return summary


def _select_scenarios(data_root: Path, maps_root: Path, out_dir: Path, include_controls: bool) -> List[str]:
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    cfg = runner.compose_interplan_cfg(data_root, maps_root, out_dir / "main_tmp", scenario_filter="interplan10")
    sf = DistributedScenarioFilter(
        cfg=cfg,
        worker=Sequential(),
        node_rank=0,
        num_nodes=1,
        synchronization_path=cfg.output_dir,
        timeout_seconds=cfg.distributed_timeout_seconds,
        distributed_mode=DistributedMode[cfg.distributed_mode],
    )
    wanted = set(STATIC_TYPES) | (set(CONTROL_TYPES) if include_controls else set())
    return [sc.scenario_name for sc in sf.get_scenarios() if sc.scenario_type in wanted]


def _run_pool(func: Any, tasks: List[Any], workers: int, data_root: Path, maps_root: Path, ckpt_dir: Path, m_dir: Path, seed: int) -> List[Any]:
    out = []
    mp_ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp_ctx,
        initializer=_init_study_worker,
        initargs=(str(data_root), str(maps_root), str(ckpt_dir), str(m_dir), seed),
    ) as pool:
        futs = [pool.submit(func, t) for t in tasks]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            out.append(fut.result())
            if i % 5 == 0 or i == len(tasks):
                print(f"  done {i}/{len(tasks)}", flush=True)
    return out


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(map(str, cols)) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append("nan" if np.isnan(v) else f"{float(v):.3f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["a1", "xy", "cf"])
    ap.add_argument("--workspace", type=Path, default=Path.home() / "nuplan_workspace")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/phase_a_temporal"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scenarios", nargs="*", default=None)
    args = ap.parse_args()

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = str(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data_root = args.workspace / "dataset/interplan_db"
    maps_root = args.workspace / "dataset/maps/nuplan-maps-v1.0"
    ckpt_dir = args.workspace / "checkpoints/diffusion_planner"

    sc_names = (
        list(args.scenarios)
        if args.scenarios
        else _select_scenarios(data_root, maps_root, args.out_dir, include_controls=True)
    )

    if args.mode == "a1":
        trace_dir = args.out_dir / "trace_a1"
        trace_dir.mkdir(parents=True, exist_ok=True)
        res = _run_pool(
            _eval_a1_trace_task,
            [(n, str(trace_dir)) for n in sc_names],
            args.workers,
            data_root,
            maps_root,
            ckpt_dir,
            args.out_dir / "m_a1",
            args.seed,
        )
        sdf = pd.DataFrame([r["summary"] for r in res]).sort_values("scenario_name")
        tdf_rows = [r["taxonomy"] for r in res if r["taxonomy"] is not None]
        tdf = pd.DataFrame(tdf_rows).sort_values("scenario_name") if tdf_rows else pd.DataFrame()
        sdf.to_csv(args.out_dir / "a1_40_scores.csv", index=False)
        sdf[sdf["scenario_type"].isin(STATIC_TYPES)].to_csv(args.out_dir / "a1_30static_scores.csv", index=False)
        if len(tdf) > 0:
            tdf.to_csv(args.out_dir / "a1_taxonomy.csv", index=False)
            fcols = ["F1_no_geom", "F2_diff_lost", "F3_cbf_lost", "F4_not_sel", "F5_abandoned_feas", "F6_env_inval", "F7_no_rejoin", "F8_exec_viol"]
            by_type = []
            for st, g in tdf.groupby("scenario_type"):
                d = {"scenario_type": st, "n": len(g), "score": g["score"].mean(), "zeros": int((g["score"] == 0).sum())}
                for c in fcols:
                    d[c] = int(g[c].sum())
                d["F4a_gate"] = int((g["F4a_gate_closed_ticks"] > 0).sum())
                d["F4b_sel"] = int((g["F4b_sel_rej_ticks"] > 0).sum())
                by_type.append(d)
            md = [
                "# Phase A1: 30-Static Execution Failure Taxonomy (`hcd_full`, `12d4186`, `seed=42`)",
                "",
                "## Summary by Category",
                "",
                _md_table(pd.DataFrame(by_type)),
                "",
                "## Per-Scenario Taxonomy",
                "",
                _md_table(tdf[["scenario_name", "scenario_type", "src_token", "score", "sorts", "nc", "dac", *fcols, "F5_t0", "F6_t0", "cont_rate"]]),
            ]
            (args.out_dir / "a1_summary.md").write_text("\n".join(md) + "\n")
            print("A1 taxonomy saved:", args.out_dir / "a1_summary.md")
            print(_md_table(pd.DataFrame(by_type)))

    elif args.mode == "xy":
        a1_path = args.out_dir / "a1_40_scores.csv"
        if not a1_path.exists():
            raise FileNotFoundError(f"Run --mode a1 first to generate {a1_path}")
        a1_df = pd.read_csv(a1_path)
        a1_sub = a1_df[a1_df["scenario_name"].isin(sc_names)].copy()
        a1_sub["arm"] = "lat_only"
        print(f"[XY study] Running arm=full_xy_proj across {len(sc_names)} scenarios (reusing shared a1_40_scores)...", flush=True)
        xy_rows = _run_pool(
            _eval_xy_task,
            [(n, "full_xy_proj") for n in sc_names],
            args.workers,
            data_root,
            maps_root,
            ckpt_dir,
            args.out_dir / "m_xy_full_xy_proj",
            args.seed,
        )
        xy_df = pd.DataFrame(xy_rows)
        common_cols = [c for c in ["scenario_name", "scenario_type", "src_token", "log_name", "arm", "score", "sorts", "no_ego_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress_along_expert_route", "ego_is_comfortable"] if c in a1_sub.columns and c in xy_df.columns]
        both = pd.concat([a1_sub[common_cols], xy_df[common_cols]], ignore_index=True).sort_values(["arm", "scenario_name"])
        both.to_csv(args.out_dir / "xy_vs_lat_40.csv", index=False)
        summary_rows = []
        for st, g in both.groupby("scenario_type"):
            p = g.pivot(index="scenario_name", columns="arm", values="score")
            pn = g.pivot(index="scenario_name", columns="arm", values="no_ego_at_fault_collisions")
            pc = g.pivot(index="scenario_name", columns="arm", values="ego_is_comfortable")
            ps = g.pivot(index="scenario_name", columns="arm", values="sorts")
            summary_rows.append({
                "scenario_type": st,
                "lat_score": p["lat_only"].mean(),
                "xy_score": p["full_xy_proj"].mean(),
                "delta": (p["full_xy_proj"] - p["lat_only"]).mean(),
                "lat_nc": pn["lat_only"].mean(),
                "xy_nc": pn["full_xy_proj"].mean(),
                "lat_comf": pc["lat_only"].mean(),
                "xy_comf": pc["full_xy_proj"].mean(),
                "lat_sorts": ps["lat_only"].mean(),
                "xy_sorts": ps["full_xy_proj"].mean(),
            })
        s_tab = pd.DataFrame(summary_rows)
        (args.out_dir / "xy_summary.md").write_text("# Sec 7: Paired Lateral-Only vs Full-XY HCDP\n\n" + _md_table(s_tab) + "\n")
        print(_md_table(s_tab))

    elif args.mode == "cf":
        a1_path = args.out_dir / "a1_40_scores.csv"
        trace_dir = args.out_dir / "trace_a1"
        if not a1_path.exists():
            raise FileNotFoundError(f"Run --mode a1 first to generate {a1_path}")
        cf0_df = pd.read_csv(a1_path)
        cf0_df = cf0_df[cf0_df["scenario_name"].isin(sc_names)].copy()
        cf0_df["arm"] = "CF0"
        cf0_df["activated_tick"] = -1
        cf0_df["first_cf_tick"] = -1

        cf_dir = args.out_dir / "trace_cf"
        cf_dir.mkdir(parents=True, exist_ok=True)
        rows = [cf0_df]
        for arm in ("CF1", "CF2"):
            print(f"[CF study] Running arm={arm} across {len(sc_names)} scenarios...", flush=True)
            rows.append(
                pd.DataFrame(
                    _run_pool(
                        _eval_cf_task,
                        [(n, arm, str(cf_dir)) for n in sc_names],
                        args.workers,
                        data_root,
                        maps_root,
                        ckpt_dir,
                        args.out_dir / f"m_cf_{arm}",
                        args.seed,
                    )
                )
            )
        common_cols = sorted(set.intersection(*(set(r.columns) for r in rows)))
        df = pd.concat([r[common_cols] for r in rows], ignore_index=True).sort_values(["arm", "scenario_name"])
        df.to_csv(args.out_dir / "cf_40_scores.csv", index=False)

        # Verify bit-identical pre-intervention pose digests against CF0 trace_a1
        div_fails = []
        for arm in ("CF1", "CF2"):
            for n in sc_names:
                t0 = pd.read_csv(trace_dir / f"{n}_trace.csv")
                t0 = t0[t0["selected"]].sort_values("tick")
                ta = pd.read_csv(cf_dir / f"{arm}_{n}.csv").sort_values("tick")
                row_a = df[(df["arm"] == arm) & (df["scenario_name"] == n)].iloc[0]
                t_cut = int(row_a["first_cf_tick"])
                if t_cut < 0:
                    ok = (len(t0) == len(ta)) and bool((t0["pose_digest"].values == ta["pose_digest"].values).all())
                else:
                    sub0 = t0[t0["tick"] <= t_cut]
                    suba = ta[ta["tick"] <= t_cut]
                    ok = (len(sub0) == len(suba)) and bool((sub0["pose_digest"].values == suba["pose_digest"].values).all())
                if not ok:
                    div_fails.append((arm, n, t_cut))
        print(f"Pre-intervention bit-identity failures: {len(div_fails)} -> {div_fails[:10]}")

        sum_rows = []
        for st, g in df.groupby("scenario_type"):
            p = g.pivot(index="scenario_name", columns="arm", values="score")
            pn = g.pivot(index="scenario_name", columns="arm", values="no_ego_at_fault_collisions")
            pc = g.pivot(index="scenario_name", columns="arm", values="ego_is_comfortable")
            ps = g.pivot(index="scenario_name", columns="arm", values="sorts")
            pr = g.pivot(index="scenario_name", columns="arm", values="rejoined_end")
            sum_rows.append({
                "scenario_type": st,
                "CF0": p["CF0"].mean(),
                "CF1": p["CF1"].mean(),
                "dCF1": (p["CF1"] - p["CF0"]).mean(),
                "CF2": p["CF2"].mean(),
                "dCF2": (p["CF2"] - p["CF0"]).mean(),
                "CF0_sorts": ps["CF0"].mean(),
                "CF1_sorts": ps["CF1"].mean(),
                "CF2_sorts": ps["CF2"].mean(),
                "CF0_nc": pn["CF0"].mean(),
                "CF1_nc": pn["CF1"].mean(),
                "CF2_nc": pn["CF2"].mean(),
                "CF0_comf": pc["CF0"].mean(),
                "CF1_comf": pc["CF1"].mean(),
                "CF2_comf": pc["CF2"].mean(),
                "CF0_rb": pr["CF0"].mean(),
                "CF1_rb": pr["CF1"].mean(),
                "CF2_rb": pr["CF2"].mean(),
            })
        tab = pd.DataFrame(sum_rows)
        md = [
            f"# Phase A2: Matched Closed-Loop Counterfactuals (Pre-intervention bit-identity fails: {len(div_fails)})",
            "",
            _md_table(tab),
        ]
        (args.out_dir / "cf_summary.md").write_text("\n".join(md) + "\n")
        print(_md_table(tab))


if __name__ == "__main__":
    main()
