"""F-H-C-A-E Step C: Characterize Maneuver Diversity & Denoising Collapse.

Self-contained diagnostic suite (zero edits to `hcd/`) evaluating three mechanisms
across interPlan10 (all 80 scenarios, 8 categories, 7 root logs) plus an offline
failure audit of interPlan-308 and the HCDP closed-loop ablation:

  C1. Scaling K and latent noise sigma on identical closed-loop hcd_full states:
      compares geometric dispersion (spread, std) vs. functional maneuver diversity
      across static-obstruction passing, pedestrian yielding, and goal lane changes.
  C2. Step-by-step DPM-Solver++ denoising trajectory (steps 0..10, t ~ 1.0 -> 0.001):
      records raw unguided DiT predictions x0_raw(t) vs. guided/HCDP outputs x0_out(t)
      to measure lateral maneuver retention (both static bypasses and route lane
      changes) and longitudinal yield retention across every denoising step.
  C3. Proposal-to-execution funnel & offline interPlan-308 failure decomposition:
      tracks Ref -> Raw DiT -> Guided+HCDP -> CBF-Feasible -> Selected -> Persisted
      tick-by-tick, alongside exact multiplicative/weighted killer breakdowns on N=308.
"""
from __future__ import annotations

import argparse
import os
import shutil
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import pandas as pd

from hcd.diffusion import hcd_planner as planner
from hcd.diffusion import homotopy_sampler
from hcd.diffusion.homotopy_sampler import check_homotopy_consistency
from hcd.eval import interplan_runner as runner
from hcd.homotopy.corridors import _frenet_project
from hcd.safety.contingent_cbf import (
    EGO_DISK_RADIUS,
    _build_diffusion_nbr_disks,
    _evaluate_barriers,
)
from scripts.measure_corridor_coverage import WindowComplete, blocker, side

warnings.filterwarnings("ignore")

C1_METHODS = (
    ("rand_k4", 4, 0.5),
    ("rand_k8", 8, 0.5),
    ("rand_k16", 16, 0.5),
    ("noise_1.0_k4", 4, 1.0),
    ("noise_1.0_k8", 8, 1.0),
    ("noise_1.25_k4", 4, 1.25),
    ("noise_1.25_k8", 8, 1.25),
    ("noise_1.5_k4", 4, 1.5),
    ("noise_1.5_k8", 8, 1.5),
    ("guided_raw", 4, 0.5),
    ("guided_hcdp", 4, 0.5),
    ("direct", 4, 0.5),
    ("offset", 4, 0.5),
)

STATIC_TYPES = (
    "approaching_construction_zone",
    "avoid_crashed_cars",
    "nudge_around_parked_vehicle",
    "overtake_parked_vehicle",
)
TRAFFIC_TYPES = (
    "low_traffic_density",
    "medium_traffic_density",
    "high_traffic_density",
)


def _active_ped_min_x(ped_xy: Optional[np.ndarray]) -> Optional[float]:
    if ped_xy is None or len(ped_xy) == 0:
        return None
    mask = (ped_xy[:, 0] >= 0.5) & (ped_xy[:, 0] <= 30.0) & (np.abs(ped_xy[:, 1]) <= 5.5)
    if not np.any(mask):
        return None
    return float(np.min(ped_xy[mask, 0]))


def _ped_yields(path: np.ndarray, ped_x: Optional[float]) -> bool:
    if ped_x is None:
        return False
    h = min(45, len(path))
    return h >= 2 and float(np.max(path[:h, 0])) < (ped_x - 1.5)


def _ped_proceeds(path: np.ndarray, ped_x: Optional[float]) -> bool:
    if ped_x is None:
        return False
    h = min(45, len(path))
    return h >= 2 and float(np.max(path[:h, 0])) >= (ped_x - 0.5)


def _goal_shift_dirs(corridors: List[Any]) -> set[int]:
    if corridors[0].is_goal_connected:
        return set()
    return {
        int(c.lane_shift_dir)
        for c in corridors[2:]
        if c.valid and c.is_goal_connected and int(c.lane_shift_dir) != 0
    }


def _lane_bin(path: np.ndarray, lane: np.ndarray) -> int:
    idx = min(39, len(path) - 1)
    if len(lane) >= 2:
        _, d = _frenet_project(path[idx : idx + 1, :2], lane)
        lat = float(d[0])
    else:
        lat = float(path[idx, 1])
    if lat >= 1.75:
        return 1
    if lat <= -1.75:
        return -1
    return 0


def _evaluate_c1_tick(
    tick: int,
    scenario_name: str,
    kw: Dict[str, Any],
    corridors: List[Any],
    raw_sets: Dict[str, np.ndarray],
    ped_x: Optional[float],
    shield: Any,
) -> List[Dict[str, Any]]:
    ego = kw["ego_state"]
    cfg = kw["cfg"]
    lane = corridors[0].centerline_ego
    base = raw_sets["guided_hcdp"][0]
    brake = planner._retime_trajectory_longitudinal(
        base, float(ego.dynamic_car_state.speed), 2.0, 30, cfg, speed_limit=kw["speed_limit"]
    )
    t_left, t_right = planner.lateral_offsets(base)
    sets = dict(raw_sets)
    sets["offset"] = np.stack([base, brake, t_left, t_right], axis=0)

    pose = (float(ego.rear_axle.x), float(ego.rear_axle.y), float(ego.rear_axle.heading))
    obs = kw["obstacles"]
    target = blocker(lane, obs.static_disks)
    has_blocker = int(target is not None)
    has_ped = int(ped_x is not None)
    goal_dirs = _goal_shift_dirs(corridors)
    goal_lc_needed = int(bool(goal_dirs))
    predictions = _build_diffusion_nbr_disks(
        kw["nbr_traj_k"], kw["nbr_valid"], kw["nbr_lw"], 40, cfg.vehicle_dyn_margin_m
    )

    s_nom4 = (
        float(_frenet_project(base[39:40, :2], lane)[0][0]) if len(lane) >= 2 else float(base[39, 0])
    )
    memo: Dict[bytes, Tuple[np.ndarray, bool]] = {}
    rows: List[Dict[str, Any]] = []

    for method, k_count, sigma in C1_METHODS:
        batch = sets[method]
        assert batch.shape[0] == k_count, f"{method}: expected {k_count}, got {batch.shape[0]}"
        after = []
        feas_flags = []
        raw_pass_set, feas_pass_set = set(), set()
        raw_lane_set, feas_lane_set = set(), set()
        raw_yield_any, feas_yield_any = False, False
        feas_proceed_any = False
        raw_slow_any, feas_slow_any = False, False
        raw_fast_any, feas_fast_any = False, False
        raw_glc_any, feas_glc_any = False, False
        nom_passes, nom_yields, nom_glc = 0, 0, 0

        for idx_b, path in enumerate(batch):
            key = path.tobytes()
            if key not in memo:
                filtered = shield(**dict(kw, traj_ego=path, nbr_ens_std=None)).trajectory_ego
                violations = _evaluate_barriers(
                    filtered, pose, obs, predictions, kw["drivable_cache"], cfg, np.arange(40)
                )[:3]
                accepted = bool(sum(violations) <= 1e-4)
                memo[key] = (filtered, accepted)
            filtered, accepted = memo[key]
            after.append(filtered)
            feas_flags.append(int(accepted))

            r_side = side(path, lane, target) if has_blocker else 0
            f_side = side(filtered, lane, target) if (has_blocker and accepted) else 0
            if r_side != 0:
                raw_pass_set.add(r_side)
            if f_side != 0:
                feas_pass_set.add(f_side)

            r_lbin = _lane_bin(path, lane)
            f_lbin = _lane_bin(filtered, lane)
            raw_lane_set.add(r_lbin)
            if accepted:
                feas_lane_set.add(f_lbin)
            if goal_lc_needed and r_lbin in goal_dirs:
                raw_glc_any = True
            if goal_lc_needed and accepted and f_lbin in goal_dirs:
                feas_glc_any = True

            if has_ped:
                ry = _ped_yields(path, ped_x)
                fy = _ped_yields(filtered, ped_x) if accepted else False
                fp = _ped_proceeds(filtered, ped_x) if accepted else False
                raw_yield_any = raw_yield_any or ry
                feas_yield_any = feas_yield_any or fy
                feas_proceed_any = feas_proceed_any or fp

            if s_nom4 > 3.0:
                sr = (
                    float(_frenet_project(path[39:40, :2], lane)[0][0])
                    if len(lane) >= 2
                    else float(path[39, 0])
                )
                sf = (
                    float(_frenet_project(filtered[39:40, :2], lane)[0][0])
                    if len(lane) >= 2
                    else float(filtered[39, 0])
                )
                if sr < s_nom4 - 2.5:
                    raw_slow_any = True
                else:
                    raw_fast_any = True
                if accepted:
                    if sf < s_nom4 - 2.5:
                        feas_slow_any = True
                    else:
                        feas_fast_any = True

            if idx_b == 0:
                nom_passes = int(f_side != 0)
                nom_yields = int(accepted and _ped_yields(filtered, ped_x)) if has_ped else 0
                nom_glc = int(accepted and goal_lc_needed and f_lbin in goal_dirs)

        after_arr = np.stack(after, axis=0)
        end4 = batch[:, 39, :2]
        if has_ped:
            feas_lon_modes = int(feas_yield_any) + int(feas_proceed_any)
        elif s_nom4 > 3.0:
            feas_lon_modes = int(feas_slow_any) + int(feas_fast_any)
        else:
            feas_lon_modes = 1 if any(feas_flags) else 0

        rows.append(
            {
                "scenario_name": scenario_name,
                "tick": tick,
                "method": method,
                "K": k_count,
                "sigma": sigma,
                "has_blocker": has_blocker,
                "has_ped": has_ped,
                "goal_lc_needed": goal_lc_needed,
                "lat_spread_4s": float(np.ptp(end4[:, 1])),
                "lon_spread_4s": float(np.ptp(end4[:, 0])),
                "end_std_4s": float(np.mean(np.std(end4, axis=0))),
                "filtered_lat_spread_4s": float(np.ptp(after_arr[:, 39, 1])),
                "cbf_feasible_count": int(sum(feas_flags)),
                "cbf_feasible_frac": float(np.mean(feas_flags)),
                "raw_pass_sides": len(raw_pass_set),
                "feasible_pass_sides": len(feas_pass_set),
                "pass_available": int(bool(feas_pass_set)),
                "both_sides_available": int(len(feas_pass_set) >= 2),
                "nominal_passes": nom_passes,
                "raw_has_yield": int(raw_yield_any),
                "feasible_has_yield": int(feas_yield_any),
                "nominal_yields": nom_yields,
                "feasible_lon_modes": feas_lon_modes,
                "raw_lane_modes": len(raw_lane_set),
                "feasible_lane_modes": len(feas_lane_set),
                "raw_goal_lc_avail": int(raw_glc_any),
                "feasible_goal_lc_avail": int(feas_glc_any),
                "nominal_goal_lc": nom_glc,
            }
        )
    return rows


def _extract_c2_rows(
    scenario_name: str,
    tick: int,
    c2_trace: List[Tuple[float, np.ndarray, np.ndarray, int]],
    corridors: List[Any],
    static_disks: np.ndarray,
    ped_xy: Optional[np.ndarray],
) -> List[Dict[str, Any]]:
    lane = corridors[0].centerline_ego
    obs = static_disks if static_disks is not None else np.zeros((0, 3), dtype=np.float64)
    target = blocker(lane, obs)
    has_blocker = int(target is not None)
    ped_x = _active_ped_min_x(ped_xy)
    has_ped = int(ped_x is not None)
    n_steps = len(c2_trace)
    rows: List[Dict[str, Any]] = []

    ref_cache: Dict[int, Tuple[np.ndarray, np.ndarray, float, float, float, int]] = {}
    for k in range(1, len(corridors)):
        ref_xy = corridors[k].reference_ego[:, :2]
        h_lat = min(60, ref_xy.shape[0])
        if len(lane) >= 2:
            s_ref_sub, d_ref_sub = _frenet_project(ref_xy[:h_lat], lane)
            s_ref4, d_ref4 = _frenet_project(ref_xy[39:40], lane)
            s_r4, d_r4 = float(s_ref4[0]), float(d_ref4[0])
        else:
            s_ref_sub, d_ref_sub = ref_xy[:h_lat, 0], ref_xy[:h_lat, 1]
            s_r4, d_r4 = float(ref_xy[39, 0]), float(ref_xy[39, 1])
        rms_tgt = float(np.sqrt(np.mean(d_ref_sub ** 2)))
        s_ref_mono = np.maximum.accumulate(s_ref_sub)
        s_ref_side = side(ref_xy, lane, target) if has_blocker else 0
        ref_cache[k] = (s_ref_mono, d_ref_sub, rms_tgt, s_r4, d_r4, s_ref_side)

    total_triggers = c2_trace[-1][3] if c2_trace else 0
    for step_idx, (t_scalar, raw_phys, out_phys, _) in enumerate(c2_trace):
        is_final = int(step_idx == n_steps - 1)
        nom_xy = raw_phys[0]
        if len(lane) >= 2:
            sn4, dn4 = _frenet_project(nom_xy[39:40], lane)
            s_nom4, d_nom4 = float(sn4[0]), float(dn4[0])
        else:
            s_nom4, d_nom4 = float(nom_xy[39, 0]), float(nom_xy[39, 1])

        for k in range(1, len(corridors)):
            c = corridors[k]
            if c.guidance_strength <= 0.0:
                continue
            s_ref_mono, d_ref_sub, rms_tgt, s_ref4, d_ref4, side_ref = ref_cache[k]
            h_lat = len(d_ref_sub)
            raw_k = raw_phys[k]
            out_k = out_phys[k]

            if len(lane) >= 2:
                s_raw_sub, d_raw_sub = _frenet_project(raw_k[:h_lat], lane)
                s_out_sub, d_out_sub = _frenet_project(out_k[:h_lat], lane)
                sr4, dr4 = _frenet_project(raw_k[39:40], lane)
                so4, do4 = _frenet_project(out_k[39:40], lane)
                s_raw4, d_raw4 = float(sr4[0]), float(dr4[0])
                s_out4, d_out4 = float(so4[0]), float(do4[0])
            else:
                s_raw_sub, d_raw_sub = raw_k[:h_lat, 0], raw_k[:h_lat, 1]
                s_out_sub, d_out_sub = out_k[:h_lat, 0], out_k[:h_lat, 1]
                s_raw4, d_raw4 = float(raw_k[39, 0]), float(raw_k[39, 1])
                s_out4, d_out4 = float(out_k[39, 0]), float(out_k[39, 1])

            if rms_tgt >= 0.5:
                d_tgt_raw = np.interp(s_raw_sub, s_ref_mono, d_ref_sub)
                d_tgt_out = np.interp(s_out_sub, s_ref_mono, d_ref_sub)
                rho_lat_raw = float((d_raw_sub @ d_tgt_raw) / (float(d_tgt_raw @ d_tgt_raw) + 1e-6))
                rho_lat_out = float((d_out_sub @ d_tgt_out) / (float(d_tgt_out @ d_tgt_out) + 1e-6))
            else:
                rho_lat_raw = np.nan
                rho_lat_out = np.nan

            yield_req = int(k == 1 and s_nom4 > 3.0 and (s_nom4 - s_ref4) >= 1.5)
            if yield_req:
                rho_lon_raw = float((s_nom4 - s_raw4) / (s_nom4 - s_ref4))
                rho_lon_out = float((s_nom4 - s_out4) / (s_nom4 - s_ref4))
            else:
                rho_lon_raw = np.nan
                rho_lon_out = np.nan

            is_bypass = int(bool(k >= 2 and c.blocked_ahead and c.valid))
            cons_raw = int(
                check_homotopy_consistency(
                    pred_xy_ego=raw_k,
                    ref_xy_ego=c.reference_ego[:, :2],
                    nom_xy_ego=nom_xy,
                    obstacle_xyr_ego=obs,
                    ped_xy_ego=ped_xy,
                )
            )
            rows.append(
                {
                    "scenario_name": scenario_name,
                    "tick": tick,
                    "step_idx": step_idx,
                    "t_scalar": t_scalar,
                    "is_final_step": is_final,
                    "branch": k,
                    "mode_name": c.mode_name,
                    "valid": int(c.valid),
                    "blocked_ahead": int(c.blocked_ahead),
                    "is_bypass": is_bypass,
                    "goal_connected": int(c.is_goal_connected),
                    "lane_shift_dir": int(c.lane_shift_dir),
                    "has_blocker": has_blocker,
                    "has_ped": has_ped,
                    "guidance_lambda": float(c.guidance_strength),
                    "hcdp_triggers_tick": int(total_triggers),
                    "rms_d_tgt": rms_tgt,
                    "d_ref_4s": d_ref4,
                    "d_nom_4s": d_nom4,
                    "d_raw_4s": d_raw4,
                    "d_out_4s": d_out4,
                    "rho_lat_raw": rho_lat_raw,
                    "rho_lat_out": rho_lat_out,
                    "side_ref": side_ref,
                    "side_raw": side(raw_k, lane, target) if has_blocker else 0,
                    "side_out": side(out_k, lane, target) if has_blocker else 0,
                    "hcdp_consistent_raw": cons_raw,
                    "s_nom_4s": s_nom4,
                    "s_ref_4s": s_ref4,
                    "s_raw_4s": s_raw4,
                    "s_out_4s": s_out4,
                    "yield_requested": yield_req,
                    "rho_lon_raw": rho_lon_raw,
                    "rho_lon_out": rho_lon_out,
                    "ped_yield_ref": int(_ped_yields(c.reference_ego[:, :2], ped_x)) if has_ped else 0,
                    "ped_yield_raw": int(_ped_yields(raw_k, ped_x)) if has_ped else 0,
                    "ped_yield_out": int(_ped_yields(out_k, ped_x)) if has_ped else 0,
                }
            )
    return rows


def replay(task: Tuple[str, Path, int, int, int]) -> Tuple[str, int, int, int]:
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner

    name, out_dir, max_ticks, c1_stride, c2_stride = task
    per_dir = out_dir / "per_scenario"
    per_dir.mkdir(parents=True, exist_ok=True)
    flag_path = per_dir / f"{name}_done.flag"

    sample = planner.sample_homotopy_parallel_diffusion
    shield = planner.shield_trajectory_cbf_qp
    orig_wrapper_forward = homotopy_sampler._HomotopyGuidedDiTWrapper.forward

    last_raw_out: List[Any] = []
    c2_active = False
    c2_trace: List[Tuple[float, np.ndarray, np.ndarray, int]] = []
    tick = -1
    branch_idx = 0
    pending_c1: Optional[Tuple[int, Dict[str, Any], List[Any], Dict[str, np.ndarray], Optional[float]]] = None
    cur_c3_context: Optional[Dict[str, Any]] = None
    c3_branches: List[Tuple[int, np.ndarray, np.ndarray, Any]] = []

    c1_rows: List[Dict[str, Any]] = []
    c2_rows: List[Dict[str, Any]] = []
    c3_rows: List[Dict[str, Any]] = []
    hook_handle = None

    def dit_hook(_mod: Any, _args: Any, output: Any) -> None:
        last_raw_out[:] = [output.detach()]

    def logged_wrapper_forward(self_w: Any, x: Any, t: Any, **kwargs: Any) -> Any:
        out = orig_wrapper_forward(self_w, x, t, **kwargs)
        if c2_active:
            k_dim, p_dim, d_dim = out.shape
            t_plus_1 = d_dim // 4
            raw_4 = last_raw_out[0].reshape(k_dim, p_dim, t_plus_1, 4)
            out_4 = out.reshape(k_dim, p_dim, t_plus_1, 4)
            raw_phys = self_w.state_normalizer.inverse(raw_4)[:, 0, 1:, :2].detach().cpu().numpy().astype(np.float64)
            out_phys = self_w.state_normalizer.inverse(out_4)[:, 0, 1:, :2].detach().cpu().numpy().astype(np.float64)
            t_scalar = float(t.reshape(-1)[0].item())
            c2_trace.append((t_scalar, raw_phys, out_phys, int(self_w.hcdp_triggered_count)))
        return out

    def inspect_sample(**kw: Any) -> Tuple[np.ndarray, np.ndarray, int]:
        nonlocal tick, hook_handle, c2_active, pending_c1, cur_c3_context, branch_idx, latest_raw_final
        tick += 1
        branch_idx = 0
        c3_branches.clear()
        dec = getattr(kw["decoder"], "decoder", kw["decoder"])
        if hook_handle is None:
            hook_handle = dec.dit.register_forward_hook(dit_hook)

        c2_trace.clear()
        c2_active = bool(tick % c2_stride == 0)
        try:
            result = sample(**kw)
        finally:
            c2_active = False

        guided, forecasts, triggers = result
        k_dim, p_dim, d_dim = last_raw_out[0].shape
        raw_final = (
            dec._state_normalizer.inverse(last_raw_out[0].reshape(k_dim, p_dim, d_dim // 4, 4))[:, 0, 1:]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        latest_raw_final = raw_final
        np.testing.assert_allclose(raw_final[0], guided[0], atol=1e-5, rtol=1e-5)

        if tick % c2_stride == 0:
            assert len(c2_trace) == kw.get("diffusion_steps", 10) + 1, (
                f"{name} tick {tick}: expected 11 DPM calls, got {len(c2_trace)}"
            )
            c2_rows.extend(
                _extract_c2_rows(
                    name, tick, c2_trace, kw["corridors"], kw.get("obstacle_xyr_ego"), kw.get("ped_xy_ego")
                )
            )

        ped_x = _active_ped_min_x(kw.get("ped_xy_ego"))
        cur_c3_context = {
            "tick": tick,
            "corridors": kw["corridors"],
            "ped_x": ped_x,
        }

        if tick % c1_stride == 0:
            ctrl = dict(
                kw,
                obstacle_xyr_ego=None,
                ped_xy_ego=None,
                warm_start_alpha=0.0,
                enable_homotopy_guidance=False,
                enable_hcdp=False,
            )
            rand16 = sample(**dict(ctrl, corridors=[kw["corridors"][0]] * 16, high_noise_scale=None))[0]
            n10 = sample(**dict(ctrl, corridors=[kw["corridors"][0]] * 8, high_noise_scale=1.0))[0]
            n125 = sample(**dict(ctrl, corridors=[kw["corridors"][0]] * 8, high_noise_scale=1.25))[0]
            n15 = sample(**dict(ctrl, corridors=[kw["corridors"][0]] * 8, high_noise_scale=1.5))[0]
            for batch in (rand16, n10, n125, n15):
                np.testing.assert_allclose(batch[0], guided[0], atol=1e-5, rtol=1e-5)

            direct = np.stack(
                [guided[0]] + [c.reference_ego[: guided.shape[1]].copy() for c in kw["corridors"][1:]],
                axis=0,
            )
            sets = {
                "rand_k4": rand16[:4],
                "rand_k8": rand16[:8],
                "rand_k16": rand16[:16],
                "noise_1.0_k4": n10[:4],
                "noise_1.0_k8": n10[:8],
                "noise_1.25_k4": n125[:4],
                "noise_1.25_k8": n125[:8],
                "noise_1.5_k4": n15[:4],
                "noise_1.5_k8": n15[:8],
                "guided_raw": raw_final,
                "guided_hcdp": guided,
                "direct": direct,
            }
            pending_c1 = (tick, dict(kw), kw["corridors"], sets, ped_x)
        return result

    def inspect_shield(**kw: Any) -> Any:
        nonlocal branch_idx, pending_c1, cur_c3_context
        original = shield(**kw)
        if cur_c3_context is not None and branch_idx < len(cur_c3_context["corridors"]):
            pass  # tracked below once we access raw & guided per branch

        if pending_c1 is not None and branch_idx == 0:
            c1_tick, _, corridors, sets, ped_x = pending_c1
            pending_c1 = None
            c1_rows.extend(_evaluate_c1_tick(c1_tick, name, kw, corridors, sets, ped_x, shield))

        if cur_c3_context is not None:
            c3_branches.append((branch_idx, sets_raw_lookup(branch_idx), kw["traj_ego"], original))
            branch_idx += 1
            if branch_idx == len(cur_c3_context["corridors"]):
                lane = cur_c3_context["corridors"][0].centerline_ego
                target = blocker(lane, kw["obstacles"].static_disks)
                ped_x = cur_c3_context["ped_x"]
                corridors = cur_c3_context["corridors"]
                goal_dirs = _goal_shift_dirs(corridors)
                goal_lc_needed = int(bool(goal_dirs))
                has_blocker = int(target is not None)
                has_ped = int(ped_x is not None)

                feas_flags = []
                ref_p, raw_p, gui_p, cbf_p = [], [], [], []
                ref_lc, raw_lc, gui_lc, cbf_lc = [], [], [], []
                ref_y, raw_y, gui_y, cbf_y = [], [], [], []
                for k, raw_k, gui_k, res in c3_branches:
                    feas = bool((res.max_static_viol + res.max_dyn_viol + res.max_dac_viol) <= 1e-4)
                    feas_flags.append(feas)
                    ref_k = corridors[k].reference_ego
                    post_k = res.trajectory_ego
                    if has_blocker:
                        ref_p.append(side(ref_k, lane, target) != 0)
                        raw_p.append(side(raw_k, lane, target) != 0)
                        gui_p.append(side(gui_k, lane, target) != 0)
                        cbf_p.append(feas and (side(post_k, lane, target) != 0))
                    if goal_lc_needed:
                        ref_lc.append(_lane_bin(ref_k, lane) in goal_dirs)
                        raw_lc.append(_lane_bin(raw_k, lane) in goal_dirs)
                        gui_lc.append(_lane_bin(gui_k, lane) in goal_dirs)
                        cbf_lc.append(feas and (_lane_bin(post_k, lane) in goal_dirs))
                    if has_ped:
                        ref_y.append(_ped_yields(ref_k, ped_x))
                        raw_y.append(_ped_yields(raw_k, ped_x))
                        gui_y.append(_ped_yields(gui_k, ped_x))
                        cbf_y.append(feas and _ped_yields(post_k, ped_x))

                c3_rows.append(
                    {
                        "scenario_name": name,
                        "tick": cur_c3_context["tick"],
                        "has_blocker": has_blocker,
                        "has_ped": has_ped,
                        "goal_lc_needed": goal_lc_needed,
                        "any_cbf_feasible": int(any(feas_flags)),
                        "ref_pass_avail": int(any(ref_p)) if has_blocker else np.nan,
                        "raw_pass_avail": int(any(raw_p)) if has_blocker else np.nan,
                        "guided_pass_avail": int(any(gui_p)) if has_blocker else np.nan,
                        "cbf_pass_avail": int(any(cbf_p)) if has_blocker else np.nan,
                        "nom_passes_cbf": int(cbf_p[0]) if has_blocker else np.nan,
                        "ref_lc_avail": int(any(ref_lc)) if goal_lc_needed else np.nan,
                        "raw_lc_avail": int(any(raw_lc)) if goal_lc_needed else np.nan,
                        "guided_lc_avail": int(any(gui_lc)) if goal_lc_needed else np.nan,
                        "cbf_lc_avail": int(any(cbf_lc)) if goal_lc_needed else np.nan,
                        "nom_lc_cbf": int(cbf_lc[0]) if goal_lc_needed else np.nan,
                        "ref_yield_avail": int(any(ref_y)) if has_ped else np.nan,
                        "raw_yield_avail": int(any(raw_y)) if has_ped else np.nan,
                        "guided_yield_avail": int(any(gui_y)) if has_ped else np.nan,
                        "cbf_yield_avail": int(any(cbf_y)) if has_ped else np.nan,
                        "nom_yield_cbf": int(cbf_y[0]) if has_ped else np.nan,
                        "_cbf_p": cbf_p,
                        "_cbf_lc": cbf_lc,
                        "_cbf_y": cbf_y,
                        "_feas": feas_flags,
                    }
                )
        return original

    latest_raw_final: Optional[np.ndarray] = None

    def sets_raw_lookup(k: int) -> np.ndarray:
        assert latest_raw_final is not None
        return latest_raw_final[k]

    def window(sim_runner: Any) -> None:
        sim_runner._initialize()
        sim = sim_runner.simulation
        for _ in range(max_ticks):
            if not sim.is_simulation_running():
                break
            sim.propagate(sim_runner.planner.compute_trajectory(sim.get_planner_input()))
        raise WindowComplete

    try:
        with patch.object(homotopy_sampler._HomotopyGuidedDiTWrapper, "forward", logged_wrapper_forward), \
             patch.object(planner, "sample_homotopy_parallel_diffusion", inspect_sample), \
             patch.object(planner, "shield_trajectory_cbf_qp", inspect_shield), \
             patch.object(SimulationRunner, "run", window):
            try:
                runner._eval_one_task((name, "hcd_full"))
            except WindowComplete:
                pass
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    diags = runner._WORKER["planners"]["hcd_full"].diagnostics
    assert len(diags) == len(c3_rows), f"{name}: diags={len(diags)} vs c3_rows={len(c3_rows)}"

    prev_mode = 0
    for i, (row, diag) in enumerate(zip(c3_rows, diags)):
        sel = int(diag["selected_mode"])
        cbf_p = row.pop("_cbf_p")
        cbf_lc = row.pop("_cbf_lc")
        cbf_y = row.pop("_cbf_y")
        feas_flags = row.pop("_feas")
        row["selected_mode"] = sel
        row["sup_active"] = int(diag["sup_active"])
        row["evt_safety"] = int(diag["evt_safety"])
        row["evt_route"] = int(diag["evt_route"])
        row["evt_structure"] = int(diag["evt_structure"])
        row["evt_deadlock"] = int(diag["evt_deadlock"])
        row["hcdp_triggers"] = int(diag["hcdp_triggers"])
        row["blocked_ahead"] = int(diag["blocked_ahead"])
        row["selected_cbf_feasible"] = int(feas_flags[sel])
        row["selected_passes"] = int(cbf_p[sel]) if row["has_blocker"] else np.nan
        row["selected_lc"] = int(cbf_lc[sel]) if row["goal_lc_needed"] else np.nan
        row["selected_yield"] = int(cbf_y[sel]) if row["has_ped"] else np.nan
        need_action = bool(row["has_blocker"] or row["goal_lc_needed"] or row["has_ped"])
        row["mode_switched_to_nom"] = int(i > 0 and prev_mode != 0 and sel == 0 and need_action)
        prev_mode = sel

    c1_df = pd.DataFrame(c1_rows)
    c2_df = pd.DataFrame(c2_rows)
    c3_df = pd.DataFrame(c3_rows)
    assert len(c1_df) > 0 and c1_df.groupby("tick").method.nunique().eq(len(C1_METHODS)).all()
    assert len(c2_df) > 0 and c2_df.groupby("tick").step_idx.nunique().eq(11).all()

    for suffix, df in [("c1", c1_df), ("c2", c2_df), ("c3", c3_df)]:
        p = per_dir / f"{name}_{suffix}.csv"
        tmp = p.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(p)

    tmp_flag = flag_path.with_suffix(".tmp")
    tmp_flag.write_text("ok\n")
    tmp_flag.replace(flag_path)
    return name, len(c1_df), len(c2_df), len(c3_df)


def _lolo_range(df: pd.DataFrame, col: str, group_col: str = "scenario_name") -> Tuple[float, float]:
    """Scenario-equal-weight mean when dropping each root log in turn."""
    sc_means = df.groupby(["log_name", group_col], as_index=False)[col].mean().dropna(subset=[col])
    if sc_means.empty:
        return np.nan, np.nan
    logs = sorted(sc_means["log_name"].unique())
    if len(logs) <= 1:
        val = float(sc_means[col].mean())
        return val, val
    vals = [float(sc_means[sc_means["log_name"] != lg][col].mean()) for lg in logs]
    return float(min(vals)), float(max(vals))


def _offline_308_audit(
    hcd_308_path: Path,
    base_308_path: Path,
    dp_308_path: Path,
    hcdp_ablation_path: Path,
) -> List[str]:
    lines: List[str] = ["## C3b. Offline Exact Failure Audit (`interPlan-308` & `HCDP` Ablation)", ""]
    frames = []
    for p in (hcd_308_path, base_308_path, dp_308_path):
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        lines.append("_Skipped: `interPlan-308` CSVs not found._")
        return lines

    df308 = pd.concat(frames, ignore_index=True)
    mult_cols = [
        "no_ego_at_fault_collisions",
        "drivable_area_compliance",
        "ego_is_making_progress",
        "driving_direction_compliance",
        "ego_sorts_construction_zone",
        "ego_sorts_stopped_vehicle",
        "ego_sorts_jaywalking_pedestrian",
    ]
    weighted_cols = [
        "ego_progress_along_expert_route",
        "time_to_collision_within_bound",
        "lane_changes_to_goal",
        "speed_limit_compliance",
        "ego_is_comfortable",
    ]

    lines.append("### Zero-Score Killer Metric Attribution Across `N = 308` (`driving_direction` < 0.5 counts as half, listed under DDC<1)")
    lines.append("")
    lines.append("| Planner | Mean Score | Zeros (`score==0`) | Coll=0 | DAC=0 | NoProg=0 | SortsFail=0 | DDC<1 | SurvMean |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    order = ["dp_uncond", "dp_single_cbf", "dp_corridor_direct_cbf", "dp_pdm_offset_cbf", "hcd_full"]
    for pl in [p for p in order if p in df308["planner"].unique()]:
        sub = df308[df308["planner"] == pl]
        zeros = sub[sub["score"] == 0.0]
        coll0 = int((sub["no_ego_at_fault_collisions"] < 1.0).sum())
        dac0 = int((sub["drivable_area_compliance"] < 1.0).sum())
        prog0 = int((sub["ego_is_making_progress"] < 1.0).sum())
        sort_cols = [c for c in mult_cols[4:] if c in sub.columns]
        sort0 = int((sub[sort_cols].fillna(1.0) < 1.0).any(axis=1).sum()) if sort_cols else 0
        ddc_lt1 = int((sub["driving_direction_compliance"] < 1.0).sum())
        surv = float(sub[sub["score"] > 0.0]["score"].mean()) if (sub["score"] > 0.0).any() else 0.0
        lines.append(
            f"| `{pl}` | {sub['score'].mean():.2f} | {len(zeros)}/{len(sub)} | {coll0} | {dac0} | {prog0} | {sort0} | {ddc_lt1} | {surv:.2f} |"
        )

    lines.append("")
    lines.append("### `hcd_full` Breakdown by Scenario Category (`N = 308`)")
    lines.append("")
    lines.append("| Scenario Type | N | Mean Score | Zeros | Coll<1 | DAC=0 | NoProg=0 | SortsFail=0 | DDC<1 | RouteProg | TTC | LaneChg |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    h308 = df308[df308["planner"] == "hcd_full"]
    for stype, sub in h308.groupby("scenario_type"):
        sort_cols = [c for c in mult_cols[4:] if c in sub.columns]
        sort0 = int((sub[sort_cols].fillna(1.0) < 1.0).any(axis=1).sum()) if sort_cols else 0
        lines.append(
            f"| `{stype}` | {len(sub)} | {sub['score'].mean():.2f} | "
            f"{int((sub['score']==0).sum())} | "
            f"{int((sub['no_ego_at_fault_collisions']<1.0).sum())} | "
            f"{int((sub['drivable_area_compliance']<1.0).sum())} | "
            f"{int((sub['ego_is_making_progress']<1.0).sum())} | "
            f"{sort0} | "
            f"{int((sub['driving_direction_compliance']<1.0).sum())} | "
            f"{sub['ego_progress_along_expert_route'].mean():.3f} | "
            f"{sub['time_to_collision_within_bound'].mean():.3f} | "
            f"{sub['lane_changes_to_goal'].mean():.3f} |"
        )

    if hcdp_ablation_path.exists():
        hab = pd.read_csv(hcdp_ablation_path)
        piv = hab.pivot(index="scenario_name", columns="planner", values="score")
        meta = hab[hab["planner"] == "hcd_full"][["scenario_name", "scenario_type", "log_name"]]
        piv = piv.join(meta.set_index("scenario_name"))
        if {"hcd_full", "hcd_no_hcdp"}.issubset(piv.columns):
            piv["delta"] = piv["hcd_full"] - piv["hcd_no_hcdp"]
            logs = sorted(piv["log_name"].unique())
            lolo_deltas = [float(piv[piv["log_name"] != lg]["delta"].mean()) for lg in logs]
            lines.extend([
                "",
                "### `HCDP` Closed-Loop Ablation (`interPlan-10`, N=80)",
                "",
                f"- `hcd_full`: **{piv['hcd_full'].mean():.2f}** vs `hcd_no_hcdp`: **{piv['hcd_no_hcdp'].mean():.2f}** "
                f"(delta **{piv['delta'].mean():+.2f}**, LOLO across {len(logs)} logs: `[{min(lolo_deltas):+.2f}, {max(lolo_deltas):+.2f}]`)",
                f"- Rescued zeros (`no_hcdp==0 & full>0`): **{int(((piv['hcd_no_hcdp']==0) & (piv['hcd_full']>0)).sum())}**, "
                f"regressions (`delta < -1.0`): **{int((piv['delta'] < -1.0).sum())}**",
            ])
    return lines


def summarize(
    manifest_path: Path,
    out_dir: Path,
    names: List[str],
    args: argparse.Namespace,
) -> Path:
    manifest = pd.read_csv(manifest_path)
    meta = manifest[manifest["scenario_name"].isin(names)][
        ["scenario_name", "scenario_type", "log_name", "score"]
    ].rename(columns={"score": "closed_loop_score"})
    per_dir = out_dir / "per_scenario"

    c1_all = pd.concat([pd.read_csv(per_dir / f"{n}_c1.csv") for n in names], ignore_index=True).merge(
        meta, on="scenario_name", validate="many_to_one"
    )
    c2_all = pd.concat([pd.read_csv(per_dir / f"{n}_c2.csv") for n in names], ignore_index=True).merge(
        meta, on="scenario_name", validate="many_to_one"
    )
    c3_all = pd.concat([pd.read_csv(per_dir / f"{n}_c3.csv") for n in names], ignore_index=True).merge(
        meta, on="scenario_name", validate="many_to_one"
    )

    c1_all.to_csv(out_dir / "c1_scaling_observations.csv", index=False)
    c2_all.to_csv(out_dir / "c2_denoising_steps.csv", index=False)
    c3_all.to_csv(out_dir / "c3_execution_funnel_ticks.csv", index=False)

    n_sc = meta["scenario_name"].nunique()
    n_logs = meta["log_name"].nunique()
    lines: List[str] = [
        "# Maneuver Diversity & Denoising Collapse Characterization (Step C)",
        "",
        f"- Scenarios covered: **{n_sc}** across **{n_logs}** root logs (`{meta['scenario_type'].nunique()}` categories)",
        f"- C1 observations: **{len(c1_all) // len(C1_METHODS)}** snapshots × {len(C1_METHODS)} methods",
        f"- C2 denoising snapshots: **{c2_all.groupby(['scenario_name', 'tick']).ngroups}** ticks × 11 DPM-Solver++ steps",
        f"- C3 closed-loop ticks traced: **{len(c3_all)}** ticks (`hcd_full` untouched `b6f5aca`)",
        "",
        "## C1. Scaling K and Noise sigma: Geometric Diversity vs. Functional Maneuver Diversity",
        "",
    ]

    regimes = [
        ("Static Obstruction (`has_blocker == 1`)", c1_all[c1_all["has_blocker"] == 1]),
        ("Pedestrian Yield (`has_ped == 1`)", c1_all[c1_all["has_ped"] == 1]),
        ("Goal Lane-Change (`goal_lc_needed == 1`)", c1_all[c1_all["goal_lc_needed"] == 1]),
        (f"All Scenarios (`N={n_sc}`)", c1_all),
    ]
    for title, sub in regimes:
        n_obs = sub.groupby(["scenario_name", "tick"]).ngroups
        n_sc_r = sub["scenario_name"].nunique()
        lines.append(f"### {title} — {n_sc_r} scenarios, {n_obs} snapshots")
        lines.append("")
        if sub.empty:
            lines.append("_No observations in this subset._\n")
            continue
        lines.append(
            "| Method | LatSpread (m) | EndStd (m) | CBF Feas | PassAvail | LOLO PassAvail | FeasSides | FeasYield | FeasLaneModes | FeasGoalLC |"
        )
        lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|")
        sc_method = sub.groupby(["log_name", "scenario_name", "method"], as_index=False)[
            [
                "lat_spread_4s",
                "end_std_4s",
                "cbf_feasible_frac",
                "pass_available",
                "feasible_pass_sides",
                "feasible_has_yield",
                "feasible_lane_modes",
                "feasible_goal_lc_avail",
            ]
        ].mean()
        for method, _, _ in C1_METHODS:
            m_df = sc_method[sc_method["method"] == method]
            lo, hi = _lolo_range(m_df, "pass_available")
            lines.append(
                f"| `{method}` | {m_df['lat_spread_4s'].mean():.2f} | {m_df['end_std_4s'].mean():.2f} | "
                f"{100*m_df['cbf_feasible_frac'].mean():.1f}% | {100*m_df['pass_available'].mean():.1f}% | "
                f"`[{100*lo:.1f}%, {100*hi:.1f}%]` | {m_df['feasible_pass_sides'].mean():.3f} | "
                f"{100*m_df['feasible_has_yield'].mean():.1f}% | {m_df['feasible_lane_modes'].mean():.3f} | "
                f"{100*m_df['feasible_goal_lc_avail'].mean():.1f}% |"
            )
        lines.append("")

    lines.append("## C2. Step-by-Step Denoising Collapse Across DPM-Solver++ (`step 0..10`)")
    lines.append("")
    c2_slices = [
        ("C2a. Lateral Static Bypass (`is_bypass == 1`, `rms_d_tgt >= 1.2`)", c2_all[(c2_all["is_bypass"] == 1) & (c2_all["rms_d_tgt"] >= 1.2)], "lat"),
        ("C2b. Lateral Route / Traffic Lane-Change (`is_bypass == 0`, `branch in {2,3}`, `rms_d_tgt >= 1.2`)", c2_all[(c2_all["is_bypass"] == 0) & (c2_all["branch"].isin([2, 3])) & (c2_all["rms_d_tgt"] >= 1.2)], "lat"),
        ("C2c. Longitudinal Yield (`branch == 1`, `yield_requested == 1`, ALL)", c2_all[(c2_all["branch"] == 1) & (c2_all["yield_requested"] == 1)], "lon"),
        ("C2d. Longitudinal Yield (`branch == 1`, `yield_requested == 1`, Pedestrian/Jaywalking)", c2_all[(c2_all["branch"] == 1) & (c2_all["yield_requested"] == 1) & (c2_all["has_ped"] == 1)], "lon"),
    ]
    for title, sub, kind in c2_slices:
        n_obs = sub.groupby(["scenario_name", "tick", "branch"]).ngroups
        lines.append(f"### {title} — {sub['scenario_name'].nunique()} scenarios, {n_obs} branch-ticks")
        lines.append("")
        if sub.empty:
            lines.append("_No active guidance snapshots in this regime._\n")
            continue
        if kind == "lat":
            lines.append("| Step | Mean t | rho_lat_raw | rho_lat_out | SideMatchRaw | SideMatchOut | HCDP ConsistentRaw |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|")
            for st in range(11):
                s_df = sub[sub["step_idx"] == st]
                side_sub = s_df[(s_df["has_blocker"] == 1) & (s_df["side_ref"] != 0)]
                sm_raw = f"{100*(side_sub['side_raw']==side_sub['side_ref']).mean():.1f}%" if len(side_sub) else "n/a"
                sm_out = f"{100*(side_sub['side_out']==side_sub['side_ref']).mean():.1f}%" if len(side_sub) else "n/a"
                lines.append(
                    f"| {st} | {s_df['t_scalar'].mean():.4f} | {s_df['rho_lat_raw'].mean():.3f} | "
                    f"{s_df['rho_lat_out'].mean():.3f} | {sm_raw} | {sm_out} | "
                    f"{100*s_df['hcdp_consistent_raw'].mean():.1f}% |"
                )
            p9 = sub[sub["step_idx"] == 9].set_index(["scenario_name", "tick", "branch", "log_name"])
            p10 = sub[sub["step_idx"] == 10].set_index(["scenario_name", "tick", "branch", "log_name"])
            joined = p9[["rho_lat_raw", "rho_lat_out", "side_raw", "side_ref"]].join(
                p10[["rho_lat_raw", "rho_lat_out", "side_raw"]], lsuffix="_9", rsuffix="_10"
            ).reset_index()
            sep9 = joined[joined["rho_lat_raw_9"] >= 0.45]
            if not sep9.empty:
                sep9 = sep9.assign(collapsed=(sep9["rho_lat_raw_10"] < 0.45).astype(float))
                lo, hi = _lolo_range(sep9, "collapsed")
                lines.append("")
                lines.append(
                    f"- **Penultimate (`step 9`, t≈0.005) -> Final (`step 10`, t=0.001) Raw DiT Collapse (`rho < 0.45` given `rho_9 >= 0.45`):** "
                    f"**{100*sep9['collapsed'].mean():.1f}%** ({int(sep9['collapsed'].sum())}/{len(sep9)} branch-ticks; "
                    f"LOLO `[ {100*lo:.1f}%, {100*hi:.1f}% ]`), whereas post-HCDP `rho_lat_out` at step 10 = **{joined['rho_lat_out_10'].mean():.3f}**."
                )
        else:
            lines.append("| Step | Mean t | rho_lon_raw | rho_lon_out | YieldRetainRaw (`>=0.45`) | PedYieldRaw | PedYieldOut |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|")
            for st in range(11):
                s_df = sub[sub["step_idx"] == st]
                ped_s = s_df[(s_df["has_ped"] == 1) & (s_df["ped_yield_ref"] == 1)]
                pr = f"{100*ped_s['ped_yield_raw'].mean():.1f}%" if len(ped_s) else "n/a"
                po = f"{100*ped_s['ped_yield_out'].mean():.1f}%" if len(ped_s) else "n/a"
                lines.append(
                    f"| {st} | {s_df['t_scalar'].mean():.4f} | {s_df['rho_lon_raw'].mean():.3f} | "
                    f"{s_df['rho_lon_out'].mean():.3f} | {100*(s_df['rho_lon_raw']>=0.45).mean():.1f}% | {pr} | {po} |"
                )
        lines.append("")

    lines.append("## C3a. Online Proposal-to-Execution Funnel (Ticks `0..100` of `hcd_full`)")
    lines.append("")
    funnel_specs = [
        ("Static Obstruction (`has_blocker == 1`)", c3_all[c3_all["has_blocker"] == 1],
         ["ref_pass_avail", "raw_pass_avail", "guided_pass_avail", "cbf_pass_avail", "selected_passes", "nom_passes_cbf"]),
        ("Goal Lane-Change (`goal_lc_needed == 1`)", c3_all[c3_all["goal_lc_needed"] == 1],
         ["ref_lc_avail", "raw_lc_avail", "guided_lc_avail", "cbf_lc_avail", "selected_lc", "nom_lc_cbf"]),
        ("Pedestrian Yield (`has_ped == 1`)", c3_all[c3_all["has_ped"] == 1],
         ["ref_yield_avail", "raw_yield_avail", "guided_yield_avail", "cbf_yield_avail", "selected_yield", "nom_yield_cbf"]),
    ]
    lines.append("| Regime | Ticks | Ref | Raw DiT | Guided+HCDP | Post-CBF | Selected | NominalOnly | SwitchToNom |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, sub, cols in funnel_specs:
        if sub.empty:
            lines.append(f"| {label} | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        vals = [f"{100*sub[c].mean():.1f}%" for c in cols]
        lines.append(
            f"| {label} | {len(sub)} | {' | '.join(vals)} | {100*sub['mode_switched_to_nom'].mean():.1f}% |"
        )
    lines.append("")
    lines.append("### C3a Per-Category Online Funnel (`has_blocker == 1` or `goal_lc_needed == 1` or `has_ped == 1`)")
    lines.append("")
    lines.append("| Scenario Type | AnySafe | SupActive | HCDP/tick | BlockerTicks | PassCBF | PassSel | LCTicks | LCCBF | LCSel | Mode!=0 | ScoreMean |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for stype, sub in c3_all.groupby("scenario_type"):
        blk = sub[sub["has_blocker"] == 1]
        lcb = sub[sub["goal_lc_needed"] == 1]
        pc = f"{100*blk['cbf_pass_avail'].mean():.1f}%" if len(blk) else "n/a"
        ps = f"{100*blk['selected_passes'].mean():.1f}%" if len(blk) else "n/a"
        lc = f"{100*lcb['cbf_lc_avail'].mean():.1f}%" if len(lcb) else "n/a"
        ls = f"{100*lcb['selected_lc'].mean():.1f}%" if len(lcb) else "n/a"
        lines.append(
            f"| `{stype}` | {100*sub['any_cbf_feasible'].mean():.1f}% | {100*sub['sup_active'].mean():.1f}% | "
            f"{sub['hcdp_triggers'].mean():.2f} | {len(blk)} | {pc} | {ps} | {len(lcb)} | {lc} | {ls} | "
            f"{100*(sub['selected_mode']!=0).mean():.1f}% | {meta[meta['scenario_type']==stype]['closed_loop_score'].mean():.2f} |"
        )
    lines.append("")

    lines.extend(
        _offline_308_audit(
            args.interplan308_hcd, args.interplan308_baselines, args.interplan308_dp, args.hcdp_ablation
        )
    )
    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(lines) + "\n")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("outputs/interplan80_dhcd_A1/interplan_all.csv"))
    parser.add_argument("--interplan308-hcd", type=Path, default=Path("outputs/interplan308_dhcd_A1/interplan_all.csv"))
    parser.add_argument("--interplan308-baselines", type=Path, default=Path("outputs/interplan308_baselines_A1/interplan_all.csv"))
    parser.add_argument("--interplan308-dp", type=Path, default=Path("outputs/interplan308_dp_uncond/interplan_dp_uncond.csv"))
    parser.add_argument("--hcdp-ablation", type=Path, default=Path("outputs/hcdp_ablation/interplan_all.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/characterization"))
    parser.add_argument("--root", type=Path, default=Path.home() / "nuplan_workspace")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-ticks", type=int, default=101)
    parser.add_argument("--c1-stride", type=int, default=10)
    parser.add_argument("--c2-stride", type=int, default=5)
    parser.add_argument("--scenario-names", type=str, default=None)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    if args.scenario_names:
        names = [s.strip() for s in args.scenario_names.split(",") if s.strip()]
    else:
        names = sorted(manifest["scenario_name"].unique().tolist())

    args.output.mkdir(parents=True, exist_ok=True)
    per_dir = args.output / "per_scenario"
    per_dir.mkdir(parents=True, exist_ok=True)

    if not args.summarize_only:
        tasks = [
            (n, args.output, args.max_ticks, args.c1_stride, args.c2_stride)
            for n in names
            if not (per_dir / f"{n}_done.flag").exists()
        ]
        if tasks:
            initargs = (
                str(args.root / "dataset/interplan_db"),
                str(args.root / "dataset/maps/nuplan-maps-v1.0"),
                str(args.root / "checkpoints/diffusion_planner"),
                str(args.output / "m_tmp"),
                "interplan10",
                "cpu",
                42,
            )
            with ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=get_context("spawn"),
                initializer=runner._init_worker,
                initargs=initargs,
            ) as pool:
                for n, n1, n2, n3 in pool.map(replay, tasks):
                    print(f"[done] {n}: c1={n1} c2={n2} c3={n3}", flush=True)
        shutil.rmtree(args.output / "m_tmp", ignore_errors=True)

    summary_path = summarize(args.manifest, args.output, names, args)
    print(f"Summary written to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
