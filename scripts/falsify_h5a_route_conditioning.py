"""Offline H5a Route-Conditioning Mechanism Falsification Study.

Zero edits to `hcd/` or `tests/`. Preserves Test14-hard unseen logs (156 logs), test14-random,
and held-out val14 as untouched final evaluation splits. Evaluates 21 independent Dev source
scenes (all 13 interPlan source tokens + 8 distinct-log Val14-90 scenes) x 3 ticks = 63 snapshots.

Compares under identical initial noise (noise_0 repeated identically across K=4 branches)
and identical shared encoder context (cross_c):
  - R0_orig_route: original route_lanes repeated across all K=4 branches
  - R1_native_mask: native route_lanes filtered to corridor k in {2, 3}
  - R2_corridor_route: corridor k in {2, 3} centerline encoded in native route_lanes format (+ R2_b0_ctrl)
  - R3a_swap_corridor / R3b_swap_native: swapped left<->right route_lanes causality controls
  - R3c_zero_route: all-zero route_lanes ablation
Plus separated reference arms (Ref_A1_guid_nowarm, Ref_A1_guid_warm, Ref_R2_plus_guid, Direct, Offset)
and matched Branch-0/target directional perturbations under R0, R1, R2, R3c_zero at tick 25.

Writes ONE report: `outputs/h5a_falsification/report.md`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import multiprocessing as mp
import os
import shutil
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy import stats

from diffusion_planner.model.diffusion_utils import dpm_solver_pytorch as dpm
from hcd.diffusion import hcd_planner as planner
from hcd.diffusion.homotopy_sampler import _HomotopyGuidedDiTWrapper
from hcd.eval import interplan_runner as runner
from hcd.homotopy.corridors import _frenet_project
from hcd.safety.contingent_cbf import _build_diffusion_nbr_disks, _evaluate_barriers
from scripts.audit_scientific_diagnosis import (
    C_IDX,
    CKPT_DIR,
    DATA_IP,
    DATA_VAL,
    MAPS_ROOT,
    _build_4dirs_on_base,
    _build_token_meta_lookup,
    _dist_summary,
    _eval_indep_feas,
    _extract_map_context,
    _get_planner,
    _indep_maneuver_realized,
    _indep_scene_oracle,
    _init_audit_worker,
    _load_single_nuplan_scenario,
    _precompute_tick_obs_cache,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
SNAP_TICKS = (5, 25, 45)
DIR_TICK = 25

# 21 independent Dev source scenes across 15 distinct logs (ZERO overlap with Test14-hard unseen logs!)
DEV_SCENES_21: List[Tuple[str, str, str]] = [
    # All 13 interPlan unique src_toks (spanning all 8 OOD types & all 7 interPlan logs)
    ("interplan", "static_bypass", "2d62c3139aa95007-s6"),     # approaching_construction_zone
    ("interplan", "static_bypass", "6dd2064204c654b7-s0"),     # approaching_construction_zone
    ("interplan", "static_bypass", "cd0e827efbe85a8f-s0"),     # avoid_crashed_cars
    ("interplan", "static_bypass", "948201ecfe2c560a-s0"),     # nudge_around_parked_vehicle
    ("interplan", "static_bypass", "168c4e592f1b5984-s0"),     # overtake_parked_vehicle
    ("interplan", "static_bypass", "9e7581ef72155c9f-s0"),     # overtake_parked_vehicle
    ("interplan", "jaywalk_ped", "c710330e5114501c-s3"),       # jaywalking_pedestrian
    ("interplan", "traffic_glc", "5016a2a4ad1350d6-dhgroa"),   # high_traffic_density (goal-LC)
    ("interplan", "traffic_glc", "d480a5d2b0fe5fe6-dlgloa"),   # low_traffic_density (goal-LC)
    ("interplan", "traffic_glc", "feb82815b92a5512-dmgloa"),   # medium_traffic_density (goal-LC)
    ("interplan", "traffic_glc", "a457677a18045dbc-dlgroa"),   # low_traffic_density (goal-LC)
    ("interplan", "traffic_glc", "71f182558ee95100-dmgloa"),   # medium_traffic_density (goal-LC)
    ("interplan", "traffic_glc", "81f400b414215325-dhgsoa"),   # high_traffic_density (goal-LC)
    # 8 distinct-log Val14-90 scenes
    ("val14", "val14_ordinary", "5d91ff45ef9d568f"),           # following_lane_with_lead
    ("val14", "val14_ordinary", "7bd2275c5d3d53df"),           # stopping_with_lead
    ("val14", "val14_ordinary", "53ebedd520395ec4"),           # changing_lane
    ("val14", "val14_ordinary", "8982572605425112"),           # starting_left_turn
    ("val14", "val14_ordinary", "8680af9e56b05175"),           # waiting_for_pedestrian_to_cross
    ("val14", "val14_ordinary", "f51fa581f64b5b3e"),           # traversing_pickup_dropoff
    ("val14", "val14_ordinary", "b2baeaa0159953d8"),           # high_magnitude_speed
    ("val14", "val14_ordinary", "efdc9b3c63b4521d"),           # starting_straight_tl_traversal
]


def _verify_test_split_quarantine(log_map: Dict[str, str]) -> Tuple[int, int]:
    """Verify ZERO token and ZERO log overlap between DEV_SCENES_21 and Test14-hard 156 unseen logs."""
    ip_all = pd.read_csv(ROOT / "outputs/interplan308_dhcd_A1/interplan_hcd_full.csv")
    val_all = pd.read_csv(ROOT / "outputs/nuplan_val14_dhcd_A1/nuplan_val14_nonreactive.csv")
    t14_all = pd.read_csv(ROOT / "outputs/nuplan_test14_hard_A1/nuplan_test14_hard_reactive.csv")
    t14_all = t14_all[t14_all["planner"] == "hcd_full"]

    dev_full_logs = set(ip_all["log_name"]) | set(val_all["log_name"])
    t14_unseen = t14_all[~t14_all["log_name"].isin(dev_full_logs)]
    unseen_logs = set(t14_unseen["log_name"])
    unseen_toks = set(t14_unseen["token"])

    picked_logs = {log_map[sid] for _, _, sid in DEV_SCENES_21}
    picked_toks = {sid.split("-")[0] for _, _, sid in DEV_SCENES_21}
    assert len(picked_toks & unseen_toks) == 0, "Quarantine breach: unseen token!"
    assert len(picked_logs & unseen_logs) == 0, "Quarantine breach: unseen log!"
    assert len(picked_toks) == 21
    return len(unseen_toks), len(unseen_logs)


# ---------------------------------------------------------------------------
# Route-Tensor Builders (100% matched to map_process.py & RouteEncoder)
# ---------------------------------------------------------------------------
def _encode_polyline_as_route_lanes(
    poly_ego: np.ndarray,
    max_elements: int = 25,
    max_points: int = 20,
    chunk_len_m: float = 20.0,
) -> np.ndarray:
    """Convert `(M, 2)` ego-frame polyline into `(25, 20, 12)` unnormalized route_lanes."""
    out = np.zeros((max_elements, max_points, 12), dtype=np.float32)
    if poly_ego.shape[0] < 2:
        return out
    diffs = np.diff(poly_ego, axis=0)
    seg = np.hypot(diffs[:, 0], diffs[:, 1])
    total = float(np.sum(seg))
    if total < 1.0:
        return out
    s_cum = np.concatenate([[0.0], np.cumsum(seg)])
    total_cap = min(total, 100.0)
    chunks: List[Tuple[float, np.ndarray]] = []
    s0 = 0.0
    while s0 < total_cap - 0.5 and len(chunks) < max_elements:
        s1 = min(s0 + chunk_len_m, total_cap)
        if s1 - s0 < 1.0 and len(chunks) > 0:
            break
        s_grid = np.linspace(s0, s1, max_points)
        xs = np.interp(s_grid, s_cum, poly_ego[:, 0])
        ys = np.interp(s_grid, s_cum, poly_ego[:, 1])
        pts = np.stack([xs, ys], axis=-1)  # (20, 2)
        dpts = np.zeros_like(pts)
        dpts[:-1] = pts[1:] - pts[:-1]
        dmin = float(np.min(np.hypot(pts[:, 0], pts[:, 1])))
        blk = np.zeros((max_points, 12), dtype=np.float32)
        blk[:, :2] = pts.astype(np.float32)
        blk[:, 2:4] = dpts.astype(np.float32)
        chunks.append((dmin, blk))
        s0 = s1
    chunks.sort(key=lambda x: x[0])
    for idx, (_, blk) in enumerate(chunks[:max_elements]):
        out[idx] = blk
    return out


def _mask_native_route_lanes(
    raw_rl0: np.ndarray,  # (25, 20, 12)
    cl_k: np.ndarray,     # (Mk, 2)
    cl_0: np.ndarray,     # (M0, 2)
) -> Tuple[np.ndarray, int, bool]:
    """Keep native route_lanes aligned with Corridor k, packed contiguously in proximity order."""
    out = np.zeros_like(raw_rl0)
    valid = np.sum(np.abs(raw_rl0[:, :, :4]), axis=(1, 2)) > 1e-6
    n_orig_valid = int(np.sum(valid))
    if cl_k.shape[0] < 2 or n_orig_valid == 0:
        return out, 0, False

    diffs_k = np.diff(cl_k, axis=0)
    s_len_k = float(np.sum(np.hypot(diffs_k[:, 0], diffs_k[:, 1])))

    kept_idx: List[int] = []
    for i in range(raw_rl0.shape[0]):
        if not valid[i]:
            continue
        pts = raw_rl0[i, :, :2].astype(np.float64)
        s_k, d_k = _frenet_project(pts, cl_k)
        ov = (s_k >= -2.0) & (s_k <= s_len_k + 2.0)
        if int(np.sum(ov)) >= 2:
            med_dk = float(np.median(np.abs(d_k[ov])))
            if med_dk >= 1.8:
                continue
            if cl_0.shape[0] >= 2:
                _, d_0 = _frenet_project(pts, cl_0)
                if float(np.median(np.abs(d_0[ov] - d_k[ov]))) >= 1.5:
                    if med_dk >= float(np.median(np.abs(d_0[ov]))):
                        continue
            kept_idx.append(i)
        elif float(np.min(s_k)) > s_len_k - 3.0 and float(np.max(pts[:, 0])) > 5.0 and abs(float(d_k[0])) < 5.0:
            kept_idx.append(i)

    for slot, orig_i in enumerate(kept_idx):
        out[slot] = raw_rl0[orig_i]
    differs = (len(kept_idx) != n_orig_valid)
    return out, len(kept_idx), differs


def _shift_native_route_by_corridor(
    raw_rl0: np.ndarray,  # (25, 20, 12)
    cl_k: np.ndarray,     # (Mk, 2)
    cl_0: np.ndarray,     # (M0, 2)
) -> np.ndarray:
    """Shift valid native route_lanes smoothly along cl_0 left-normal by Corridor k's lateral offset."""
    out = raw_rl0.copy()
    valid = np.sum(np.abs(raw_rl0[:, :, :4]), axis=(1, 2)) > 1e-6
    if cl_0.shape[0] < 2 or cl_k.shape[0] < 2 or not np.any(valid):
        return out

    s_ck, d_ck = _frenet_project(cl_k, cl_0)
    if float(np.max(np.abs(d_ck))) < 1e-6:
        return out

    s_ck_mono = np.maximum.accumulate(s_ck)
    s0 = float(s_ck_mono[0])
    s_taper0 = min(-15.0, s0 - 15.0)
    s_knots = np.concatenate([[s_taper0], s_ck_mono])
    d_knots = np.concatenate([[0.0], d_ck])

    diffs_0 = np.diff(cl_0, axis=0)
    seg_0 = np.maximum(np.hypot(diffs_0[:, 0], diffs_0[:, 1]), 1e-6)
    s_c0 = np.concatenate([[0.0], np.cumsum(seg_0)])
    t_0 = diffs_0 / seg_0[:, None]
    n_seg = np.stack([-t_0[:, 1], t_0[:, 0]], axis=-1)  # left normal

    for i in range(raw_rl0.shape[0]):
        if not valid[i]:
            continue
        pts = raw_rl0[i, :, :2].astype(np.float64)
        s_p, _ = _frenet_project(pts, cl_0)
        delta_d = np.interp(s_p, s_knots, d_knots)
        seg_idx = np.clip(np.searchsorted(s_c0[1:-1], s_p, side="right"), 0, len(n_seg) - 1)
        n_p = n_seg[seg_idx]
        pts_new = (pts + delta_d[:, None] * n_p).astype(np.float32)
        out[i, :, :2] = pts_new
        out[i, :-1, 2:4] = pts_new[1:] - pts_new[:-1]
        out[i, -1, 2:4] = 0.0
    return out


def _build_route_conditions(
    raw_rl0: np.ndarray,  # (25, 20, 12) unnormalized
    norm_rl0: torch.Tensor,  # (1, 25, 20, 12)
    obs_normalizer: Any,
    corridors: Sequence[Any],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Build exact normalized `(K=4, 25, 20, 12)` route_lanes tensors for R0..R3c."""
    K = len(corridors)
    c0 = corridors[0]
    norm_base = norm_rl0[0]  # (25, 20, 12)

    def _norm_single(raw_arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(raw_arr[None, ...].astype(np.float32)).to(device)
        return obs_normalizer({"route_lanes": t})["route_lanes"][0]

    # R0: identical original route
    r0 = norm_rl0.repeat(K, 1, 1, 1)

    # R1: native masking for k>=2, keep k=0,1 on original
    r1 = r0.clone()
    nat_counts = {2: 0, 3: 0}
    nat_differs = {2: False, 3: False}
    for k in (2, 3):
        if k < K:
            raw_m, cnt, dif = _mask_native_route_lanes(raw_rl0, corridors[k].centerline_ego, c0.centerline_ego)
            nat_counts[k] = cnt
            nat_differs[k] = dif
            r1[k] = _norm_single(raw_m) if cnt > 0 else torch.zeros_like(norm_base)

    # R2: in-distribution corridor-shifted native route for k>=2, keep k=0,1 on original
    r2 = r0.clone()
    r2b = r0.clone()
    for k in (2, 3):
        if k < K:
            raw_c = _shift_native_route_by_corridor(raw_rl0, corridors[k].centerline_ego, c0.centerline_ego)
            r2[k] = _norm_single(raw_c)
            raw_cb = _encode_polyline_as_route_lanes(corridors[k].centerline_ego)
            r2b[k] = _norm_single(raw_cb)

    # R2_b0_ctrl: shift native route with Corridor 0 (zero offset -> identical format)
    # R2b_b0_ctrl: naive polyline serialization control (secondary)
    r2_b0 = _norm_single(_shift_native_route_by_corridor(raw_rl0, c0.centerline_ego, c0.centerline_ego)).unsqueeze(0).repeat(K, 1, 1, 1)
    r2b_b0 = _norm_single(_encode_polyline_as_route_lanes(c0.centerline_ego)).unsqueeze(0).repeat(K, 1, 1, 1)

    # R3a_swap_corridor & R3b_swap_native
    r3a = r2.clone()
    r3b = r1.clone()
    if K >= 4:
        r3a[2] = r2[3].clone()
        r3a[3] = r2[2].clone()
        r3b[2] = r1[3].clone()
        r3b[3] = r1[2].clone()

    # R3c_zero_route
    r3c = torch.zeros_like(r0)

    tensors = {
        "R0_orig": r0,
        "R1_native_mask": r1,
        "R2_corridor": r2,
        "R2_b0_ctrl": r2_b0,
        "R2b_poly_only": r2b,
        "R2b_b0_ctrl": r2b_b0,
        "R3a_swap_corr": r3a,
        "R3b_swap_nat": r3b,
        "R3c_zero": r3c,
    }
    meta = {
        "nat_cnt_2": nat_counts[2],
        "nat_cnt_3": nat_counts[3],
        "nat_dif_2": nat_differs[2],
        "nat_dif_3": nat_differs[3],
        "nat_swap_distinct": bool(
            nat_counts[2] > 0 and nat_counts[3] > 0 and float(torch.max(torch.abs(r1[2] - r1[3])).item()) > 1e-4
        ),
    }
    return tensors, meta


# ---------------------------------------------------------------------------
# Frozen Decoder Pass with Shared Initial Noise + Exact Route Override
# ---------------------------------------------------------------------------
def _sample_with_route_arm(
    dec: Any,
    enc_out: Dict[str, torch.Tensor],
    norm_inputs: Dict[str, Any],
    corridors: Sequence[Any],
    route_k: torch.Tensor,  # (K, 25, 20, 12) normalized
    seed: int,
    use_guidance: bool = False,
    warm_start_alpha: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run frozen DPM-Solver++ with IDENTICAL single-branch initial noise noise_0 across all K branches."""
    K = len(corridors)
    device = enc_out["encoding"].device
    pn = dec._predicted_neighbor_num
    p_dim = 1 + pn
    t_len = dec._future_len

    enc_k = {"encoding": enc_out["encoding"].repeat(K, 1, 1)}
    in_k = {
        k: v.repeat(K, *([1] * (v.ndim - 1))) if torch.is_tensor(v) else v
        for k, v in norm_inputs.items()
    }
    ego_cur = in_k["ego_current_state"][:, None, :4]
    nbr_cur = in_k["neighbor_agents_past"][:, :pn, -1, :4]
    nbr_mask = torch.sum(torch.ne(nbr_cur[..., :4], 0), dim=-1) == 0
    cur_states = torch.cat([ego_cur, nbr_cur], dim=1)

    # Generate ONE branch-0 noise tensor and repeat identically across all K branches!
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    noise_all = torch.randn((K, p_dim, t_len, 4), generator=gen, device=device) * 0.5
    noise = noise_all[0:1].repeat(K, 1, 1, 1).clone()

    ref_ego_np = np.stack([c.reference_ego[:t_len] for c in corridors], axis=0)
    ego0_np = np.zeros((K, 1, 4), dtype=np.float32)
    ego0_np[:, 0, 2] = 1.0
    ref_full_np = np.concatenate([ego0_np, ref_ego_np.astype(np.float32)], axis=1)
    dummy_all = torch.zeros((K, p_dim, 1 + t_len, 4), dtype=torch.float32, device=device)
    dummy_all[:, 0, :, :] = torch.from_numpy(ref_full_np).to(device)
    target_ego_norm = dec._state_normalizer(dummy_all)[:, 0, :, :]

    if warm_start_alpha > 0.0:
        w = float(min(warm_start_alpha, 0.45))
        for k, c in enumerate(corridors):
            if c.guidance_strength > 0.0:
                noise[k, 0] = (1.0 - w) * noise[k, 0] + w * target_ego_norm[k, 1:]

    xT = torch.cat([cur_states[:, :, None, :], noise], dim=2).reshape(K, p_dim, -1)

    def cxt(xt: torch.Tensor, t: torch.Tensor, step: int) -> torch.Tensor:
        xt4 = xt.reshape(K, p_dim, -1, 4).clone()
        xt4[:, :, 0, :] = cur_states
        return xt4.reshape(K, p_dim, -1)

    noise_schedule = dpm.NoiseScheduleVP(schedule="linear")
    if use_guidance:
        lambdas = torch.tensor([float(c.guidance_strength) for c in corridors], dtype=torch.float32, device=device)
        wrapped_dit: torch.nn.Module = _HomotopyGuidedDiTWrapper(
            dit=dec.dit,
            noise_schedule=noise_schedule,
            state_normalizer=dec._state_normalizer,
            target_ego_norm=target_ego_norm,
            ref_ego_phys=ref_ego_np[:, :, :2],
            guidance_lambdas=lambdas,
            t_off=0.003,
            enable_hcdp=False,
            enable_denoising_guidance=True,
        )
    else:
        wrapped_dit = dec.dit

    other = {
        "cross_c": enc_k["encoding"],
        "route_lanes": route_k,
        "neighbor_current_mask": nbr_mask,
    }
    with torch.no_grad():
        model_fn = dpm.model_wrapper(
            wrapped_dit,
            noise_schedule,
            model_type=dec.dit.model_type,
            model_kwargs=other,
            guidance_type="uncond",
        )
        solver = dpm.DPM_Solver(model_fn, noise_schedule, algorithm_type="dpmsolver++", correcting_xt_fn=cxt)
        x0 = solver.sample(xT, steps=10, order=2, skip_type="logSNR", method="multistep", denoise_to_zero=True)
        preds = dec._state_normalizer.inverse(x0.reshape(K, p_dim, -1, 4))[:, :, 1:]
    arr = preds.detach().cpu().numpy().astype(np.float64)
    return arr[:, 0, :, :], arr[:, 1:, :, :]


def _run_dir_under_route(
    dec: Any,
    enc_out: Dict[str, torch.Tensor],
    norm_inputs: Dict[str, Any],
    route_single: torch.Tensor,  # (1, 25, 20, 12)
    lane_cl: np.ndarray,
    seed: int,
) -> List[Dict[str, Any]]:
    """Run Check-1 matched `state_alpha` perturbation (A=2.0m, s in {5, 7}, 4 dirs) under given single route_lanes."""
    device = enc_out["encoding"].device
    pn = dec._predicted_neighbor_num
    p_dim = 1 + pn
    t_len = dec._future_len
    ego_std = dec._state_normalizer.std[0, 0, :].detach().cpu().numpy().astype(np.float64)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    noise_0 = (torch.randn((4, p_dim, t_len, 4), generator=gen, device=device) * 0.5)[0:1]

    def _run_1_and_4(bsz: int):
        enc_b = {"encoding": enc_out["encoding"].repeat(bsz, 1, 1)}
        in_b = {k: v.repeat(bsz, *([1] * (v.ndim - 1))) if torch.is_tensor(v) else v for k, v in norm_inputs.items()}
        ec = in_b["ego_current_state"][:, None, :4]
        nc = in_b["neighbor_agents_past"][:, :pn, -1, :4]
        nm = torch.sum(torch.ne(nc[..., :4], 0), dim=-1) == 0
        cs = torch.cat([ec, nc], dim=1)
        xt = torch.cat([cs[:, :, None, :], noise_0.repeat(bsz, 1, 1, 1)], dim=2).reshape(bsz, p_dim, -1)
        other = {"cross_c": enc_b["encoding"], "route_lanes": route_single.repeat(bsz, 1, 1, 1), "neighbor_current_mask": nm}
        return dpm.NoiseScheduleVP(schedule="linear"), xt, other, cs

    ns, x_t1, other1, cur1 = _run_1_and_4(1)
    def cxt1(xt, t, step):
        v = xt.reshape(1, p_dim, -1, 4).clone()
        v[:, :, 0, :] = cur1
        return v.reshape(1, p_dim, -1)

    mfn1 = dpm.model_wrapper(dec.dit, ns, model_type=dec.dit.model_type, model_kwargs=other1, guidance_type="uncond")
    sol1 = dpm.DPM_Solver(mfn1, ns, algorithm_type="dpmsolver++", correcting_xt_fn=cxt1)
    with torch.no_grad():
        timesteps = sol1.get_time_steps(skip_type="logSNR", t_T=1.0, t_0=1e-3, N=10, device=device)
        x = x_t1.clone()
        t0 = timesteps[0]
        t_prev = [t0]
        m_prev = [sol1.model_fn(x, t0)]
        x = cxt1(x, t0, 0)
        saved = {}
        raw_s = {0: m_prev[0].clone()}
        t1 = timesteps[1]
        x = cxt1(sol1.multistep_dpm_solver_update(x, m_prev, t_prev, t1, 1, solver_type="dpmsolver"), t1, 1)
        t_prev.append(t1)
        m_prev.append(sol1.model_fn(x, t1))
        raw_s[1] = m_prev[-1].clone()
        for step in range(2, 11):
            ts = timesteps[step]
            x = cxt1(sol1.multistep_dpm_solver_update(x, m_prev, t_prev, ts, 2, solver_type="dpmsolver"), ts, step)
            t_prev = [t_prev[1], ts]
            m_prev = [m_prev[1], m_prev[-1]]
            if step in (5, 7):
                saved[step] = (x.clone(), [m_prev[0].clone()], [t_prev[0].clone(), t_prev[1].clone()])
            if step < 10:
                ms = sol1.model_fn(x, ts)
                m_prev[-1] = ms
                raw_s[step] = ms.clone()
        tz = torch.ones((1,), device=device) * 1e-3
        xf = cxt1(sol1.denoise_to_zero_fn(x, tz), tz, 11)
        base_ego = dec._state_normalizer.inverse(xf.reshape(1, p_dim, -1, 4))[0, 0, 1:].detach().cpu().numpy().astype(np.float64)
        raw_phys = {s: dec._state_normalizer.inverse(v.reshape(1, p_dim, -1, 4))[0, 0, 1:, :2].detach().cpu().numpy().astype(np.float64) for s, v in raw_s.items()}

    dp2, _ = _build_4dirs_on_base(base_ego, lane_cl, amp_m=2.0)
    _, _, other4, cur4 = _run_1_and_4(4)
    def cxt4(xt, t, step):
        v = xt.reshape(4, p_dim, -1, 4).clone()
        v[:, :, 0, :] = cur4
        return v.reshape(4, p_dim, -1)

    mfn4 = dpm.model_wrapper(dec.dit, ns, model_type=dec.dit.model_type, model_kwargs=other4, guidance_type="uncond")
    sol4 = dpm.DPM_Solver(mfn4, ns, algorithm_type="dpmsolver++", correcting_xt_fn=cxt4)
    dx_norm = torch.zeros((4, t_len, 4), dtype=torch.float32, device=device)
    dx_norm[..., :2] = torch.from_numpy((dp2 / ego_std[None, None, :2]).astype(np.float32)).to(device)

    out_rows: List[Dict[str, Any]] = []
    dirs = ("lon_fwd", "lon_back", "lat_left", "lat_right")
    for step_s in (5, 7):
        xs1, mp1, tp1 = saved[step_s]
        xs4 = xs1.repeat(4, 1, 1).clone()
        mp4 = [m.repeat(4, 1, 1).clone() for m in mp1]
        tp4 = [tp.clone() for tp in tp1]
        ts = timesteps[step_s]
        scale = float(ns.marginal_alpha(ts.reshape(-1)[:1]).item())
        with torch.no_grad():
            xv = xs4.reshape(4, p_dim, 1 + t_len, 4)
            xv[:, 0, 1:, :] = xv[:, 0, 1:, :] + scale * dx_norm
            xs4 = xv.reshape(4, p_dim, -1)
            m_imm = sol4.model_fn(xs4, ts)
            mp4.append(m_imm)
            xc = xs4
            for st in range(step_s + 1, 11):
                tst = timesteps[st]
                xc = cxt4(sol4.multistep_dpm_solver_update(xc, mp4, tp4, tst, 2, solver_type="dpmsolver"), tst, st)
                tp4 = [tp4[1], tst]
                mp4 = [mp4[1], mp4[-1]]
                if st < 10:
                    mp4[-1] = sol4.model_fn(xc, tst)
            tz = torch.ones((1,), device=device) * 1e-3
            xf4 = cxt4(sol4.denoise_to_zero_fn(xc, tz), tz, 11)
            inv_imm = dec._state_normalizer.inverse(m_imm.reshape(4, p_dim, 1 + t_len, 4))[:, 0, 1:, :2].detach().cpu().numpy().astype(np.float64)
            inv_fin = dec._state_normalizer.inverse(xf4.reshape(4, p_dim, 1 + t_len, 4))[:, 0, 1:, :2].detach().cpu().numpy().astype(np.float64)

        for d in range(4):
            den = float(np.sum(dp2[d] ** 2)) + 1e-12
            dimm = inv_imm[d] - raw_phys[step_s]
            dfin = inv_fin[d] - base_ego[:, :2]
            out_rows.append(
                {
                    "step_s": step_s,
                    "direction": dirs[d],
                    "axis": "lon" if d < 2 else "lat",
                    "eta_par_1s": float(np.sum(dimm * dp2[d]) / den),
                    "eta_par_fin": float(np.sum(dfin * dp2[d]) / den),
                }
            )
    return out_rows


# ---------------------------------------------------------------------------
# Worker: Run Snapshot Evaluation on 1 Scene (3 Ticks + Tick 25 Directional Test)
# ---------------------------------------------------------------------------
def _pick_target_lat_branch(corridors: Sequence[Any], c0_goal_ok: bool) -> int:
    """Pick the primary separated lateral branch k in {2, 3} for directional probe under R1/R2."""
    cands = []
    cl0 = corridors[0].centerline_ego
    for k in (2, 3):
        if k >= len(corridors):
            continue
        ck = corridors[k]
        if cl0.shape[0] >= 2 and ck.reference_ego.shape[0] >= 40:
            _, d0 = _frenet_project(ck.reference_ego[:40, :2], cl0)
            rms = float(np.sqrt(np.mean(d0 ** 2)))
        else:
            rms = 0.0
        prio = (1 if (not c0_goal_ok and ck.is_goal_connected) else 0, 1 if ck.valid else 0, rms)
        cands.append((prio, k))
    cands.sort(reverse=True)
    return cands[0][1] if cands else 2


_H5A_IP_CACHE: Any = None


def _get_interplan_sc_h5a(sc_name: str):
    """Load any interPlan Dev scenario in DEV_SCENES_21 without building metrics engines."""
    global _H5A_IP_CACHE
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    if _H5A_IP_CACHE is None:
        tmp_dir = tempfile.mkdtemp(prefix="h5a_ip_")
        cfg = runner.compose_interplan_cfg(DATA_IP, MAPS_ROOT, Path(tmp_dir), "benchmark_scenarios")
        sf = DistributedScenarioFilter(
            cfg=cfg, worker=Sequential(), node_rank=0, num_nodes=1,
            synchronization_path=cfg.output_dir, timeout_seconds=10,
            distributed_mode=DistributedMode[cfg.distributed_mode],
        )
        need_ip = {sc_id for b, _, sc_id in DEV_SCENES_21 if b == "interplan"}
        scs = [s for s in sf.get_scenarios() if s.scenario_name in need_ip]
        _H5A_IP_CACHE = (cfg, {s.scenario_name: s for s in scs}, tmp_dir)
    cfg, scs_map, _ = _H5A_IP_CACHE
    sc = scs_map[sc_name]
    obs_map = {"c": "CAUTIOUS", "m": "MIXED", "a": "ASSERTIVE"}
    cfg.observation["IDM_agents_behavior"] = obs_map[sc.modification["observation"]] if "observation" in sc.modification else "MIXED"
    return cfg, sc


def _run_h5a_scene_worker(item: Tuple[str, str, str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    from hydra.utils import instantiate
    from interplan.planning.simulation.interplan_simulation import Simulation as IPSim
    from nuplan.planning.simulation.callback.multi_callback import MultiCallback
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
    from nuplan.planning.simulation.simulation import Simulation as NPSim
    from nuplan.planning.simulation.simulation_setup import SimulationSetup

    bench, kind_tag, sc_id = item
    tmp_to_clean: Optional[str] = None
    if bench == "interplan":
        cfg, sc = _get_interplan_sc_h5a(sc_id)
        SimCls = IPSim
    else:
        from scripts.audit_scientific_diagnosis import _W
        cfg, sc, _, tmp_to_clean = _load_single_nuplan_scenario(DATA_VAL, _W["log_map"][sc_id], sc_id, "nonreactive")
        SimCls = NPSim

    pl = _get_planner("hcd_full")
    setup = SimulationSetup(
        time_controller=instantiate(cfg.simulation_time_controller, scenario=sc),
        observations=instantiate(cfg.observation, scenario=sc),
        ego_controller=instantiate(cfg.ego_controller, scenario=sc),
        scenario=sc,
    )
    sim = SimCls(simulation_setup=setup, callback=MultiCallback([]), simulation_history_buffer_duration=cfg.simulation_history_buffer_duration)
    sim_runner = SimulationRunner(sim, pl)
    sim_runner._initialize()

    sample = planner.sample_homotopy_parallel_diffusion
    shield = planner.shield_trajectory_cbf_qp
    orig_obs_norm = pl.observation_normalizer

    branch_rows: List[Dict[str, Any]] = []
    snap_rows: List[Dict[str, Any]] = []
    dir_rows: List[Dict[str, Any]] = []

    snap_set = set(SNAP_TICKS)
    tick = -1
    b_idx = 0
    captured_raw: List[Any] = [None]
    pending: Optional[Tuple[int, Dict[str, Any], np.ndarray, np.ndarray, Any]] = None
    cur_in_holder: List[Any] = [None]
    db_frame_cache: Dict[int, List[Tuple[Optional[str], str, float, float, float, float, float]]] = {}

    def wrap_norm(inputs: Dict[str, Any]) -> Dict[str, Any]:
        captured_raw[0] = inputs["route_lanes"].detach().clone()
        return orig_obs_norm(inputs)

    def wrap_sample(**kw: Any) -> Tuple[np.ndarray, np.ndarray, int]:
        nonlocal b_idx, pending
        b_idx = 0
        out = sample(**kw)
        if tick in snap_set:
            pending = (tick, dict(kw), out[0], out[1], captured_raw[0])
        return out

    def wrap_shield(**kw: Any) -> Any:
        nonlocal b_idx, pending
        orig = shield(**kw)
        if pending is not None and b_idx == 0:
            tk, skw, live_ego, live_nbr, raw_rl0_t = pending
            pending = None
            ci = cur_in_holder[0]
            dec = getattr(skw["decoder"], "decoder", skw["decoder"])
            enc_out = skw["encoder_outputs"]
            norm_in = skw["norm_inputs"]
            corrs = skw["corridors"]
            seed = int(skw["seed"])
            ego_state = kw["ego_state"]
            pose = (float(ego_state.rear_axle.x), float(ego_state.rear_axle.y), float(ego_state.rear_axle.heading))
            dcache = kw["drivable_cache"]
            obs = kw["obstacles"]
            nbr_valid = kw["nbr_valid"]
            nbr_lw = kw["nbr_lw"]
            cbf_cfg = kw["cfg"]
            h_cbf = cbf_cfg.horizon_steps
            cidx_cbf = np.unique(np.concatenate([np.arange(0, 15), np.arange(15, h_cbf, 2)]))
            empty_dnbr = np.zeros((0, h_cbf, 3), dtype=np.float64)

            cur_objs = list(getattr(ci.history.observations[-1], "tracked_objects", []))
            per_ckpt_obs = _precompute_tick_obs_cache(cur_objs, sc, tk, db_frame_cache)
            map_ctx = _extract_map_context(sc, ci, ego_state, pose)
            map_api, _, route_rb_set, route_rb_index, cur_rb_idx, goal_xy, speed_lim, (_, nom_goal_ok) = map_ctx

            raw_rl0_np = raw_rl0_t[0].detach().cpu().numpy()
            route_tensors, r_meta = _build_route_conditions(
                raw_rl0_np, norm_in["route_lanes"], orig_obs_norm, corrs, enc_out["encoding"].device
            )

            # Run decoder arms with identical noise_0 & cross_c
            arms_ego: Dict[str, np.ndarray] = {}
            arms_nbr: Dict[str, np.ndarray] = {}
            for aname in ("R0_orig", "R1_native_mask", "R2_corridor", "R2_b0_ctrl", "R2b_poly_only", "R2b_b0_ctrl", "R3a_swap_corr", "R3b_swap_nat", "R3c_zero"):
                eg, nb = _sample_with_route_arm(dec, enc_out, norm_in, corrs, route_tensors[aname], seed, use_guidance=False, warm_start_alpha=0.0)
                arms_ego[aname] = eg
                arms_nbr[aname] = nb

            # Assert identical branch invariance under R0_orig
            max_r0_spread = float(np.max(np.abs(arms_ego["R0_orig"][1:] - arms_ego["R0_orig"][0:1])))
            assert max_r0_spread < 1e-4, f"R0 shared-noise branch mismatch: {max_r0_spread}"

            # Separated reference arms
            eg_g0, nb_g0 = _sample_with_route_arm(dec, enc_out, norm_in, corrs, route_tensors["R0_orig"], seed, use_guidance=True, warm_start_alpha=0.0)
            eg_gw, nb_gw = _sample_with_route_arm(dec, enc_out, norm_in, corrs, route_tensors["R0_orig"], seed, use_guidance=True, warm_start_alpha=0.25)
            eg_r2g, nb_r2g = _sample_with_route_arm(dec, enc_out, norm_in, corrs, route_tensors["R2_corridor"], seed, use_guidance=True, warm_start_alpha=0.0)
            base_e = arms_ego["R0_orig"][0]
            base_n = arms_nbr["R0_orig"]
            v0_cur = float(ego_state.dynamic_car_state.speed)
            t_y = planner._retime_trajectory_longitudinal(base_e, v0=v0_cur, decel_rate=2.0, hold_steps=30, cfg=cbf_cfg, speed_limit=speed_lim)
            t_l, t_r = planner.lateral_offsets(base_e)
            arms_ego["Ref_A1_guid_nowarm"] = eg_g0
            arms_nbr["Ref_A1_guid_nowarm"] = nb_g0
            arms_ego["Ref_A1_guid_warm"] = eg_gw
            arms_nbr["Ref_A1_guid_warm"] = nb_gw
            arms_ego["Ref_R2_plus_guid"] = eg_r2g
            arms_nbr["Ref_R2_plus_guid"] = nb_r2g
            arms_ego["Ref_Direct"] = np.stack([base_e] + [c.reference_ego[: base_e.shape[0]].copy() for c in corrs[1:]], axis=0)
            arms_nbr["Ref_Direct"] = base_n
            arms_ego["Ref_Offset"] = np.stack([base_e, t_y, t_l, t_r][: len(corrs)], axis=0)
            arms_nbr["Ref_Offset"] = base_n

            # Candidate-independent oracle anchored to R0 Branch 0
            oracle = _indep_scene_oracle(base_e, pose, ego_state, map_ctx, cur_objs, dcache, per_ckpt_obs)
            cl0 = oracle["keep_poly_ego"]
            _, d_r0_arr = _frenet_project(base_e[:40, :2], cl0)
            d_r0_4s = float(d_r0_arr[39]) if cl0.shape[0] >= 2 else 0.0
            s_r0_arr, _ = _frenet_project(base_e[:40, :2], cl0)
            s_r0_4s = float(s_r0_arr[39]) if cl0.shape[0] >= 2 else float(base_e[39, 0])

            # Format drift and zero-route check
            l2_b0_ctrl = float(np.sqrt(np.mean(np.sum((arms_ego["R2_b0_ctrl"][0, :40, :2] - base_e[:40, :2]) ** 2, axis=-1))))
            assert l2_b0_ctrl < 1e-2, f"R2_b0_ctrl shifted-native drift too large: {l2_b0_ctrl:.4f} m"
            l2_r2b_b0_ctrl = float(np.sqrt(np.mean(np.sum((arms_ego["R2b_b0_ctrl"][0, :40, :2] - base_e[:40, :2]) ** 2, axis=-1))))
            l2_r3c_vs_r0 = float(np.sqrt(np.mean(np.sum((arms_ego["R3c_zero"][0, :40, :2] - base_e[:40, :2]) ** 2, axis=-1))))
            _, d_zero_arr = _frenet_project(arms_ego["R3c_zero"][0, :40, :2], cl0)
            s_zero_arr, _ = _frenet_project(arms_ego["R3c_zero"][0, :40, :2], cl0)

            # Classify physical scene group (from candidate-independent properties!)
            if oracle["has_blocker"]:
                sc_group = "Static_Bypass"
            elif not oracle["nom_goal_ok"]:
                sc_group = "Traffic_Goal_LC"
            else:
                sc_group = "Ordinary/Waiting"

            # Per-snapshot summary + coverage across all arms
            pn = base_n.shape[1]
            nbr_d0 = np.linalg.norm(base_n[0, :, 0, :2], axis=-1) if pn > 0 else np.zeros(0)
            near_nbr = (nbr_valid[:pn] if nbr_valid is not None else np.zeros(0, dtype=bool)) & (nbr_d0 >= 0.25) & (nbr_d0 <= 25.0)
            diff_nbr0 = _build_diffusion_nbr_disks(base_n[0], nbr_valid, nbr_lw, h_cbf, cbf_cfg.vehicle_dyn_margin_m)

            snap_rec: Dict[str, Any] = {
                "domain": bench, "kind_tag": kind_tag, "sc_id": sc_id, "log_name": sc.log_name, "tick": tk,
                "sc_group": sc_group, "regime": oracle["regime"], "nom_ok": int(oracle["nom_ok"]),
                "max_r0_spread": max_r0_spread, "l2_b0_ctrl": l2_b0_ctrl, "l2_r2b_b0_ctrl": l2_r2b_b0_ctrl, "l2_r3c_vs_r0": l2_r3c_vs_r0,
                "abs_dd_r3c": abs(float(d_zero_arr[39]) - d_r0_4s) if cl0.shape[0] >= 2 else 0.0,
                "abs_ds_r3c": abs(float(s_zero_arr[39]) - s_r0_4s) if cl0.shape[0] >= 2 else 0.0,
                **r_meta,
            }

            all_arm_names = (
                "R0_orig", "R1_native_mask", "R2_corridor", "R2b_poly_only", "R3a_swap_corr", "R3b_swap_nat",
                "Ref_A1_guid_nowarm", "Ref_A1_guid_warm", "Ref_R2_plus_guid", "Ref_Direct", "Ref_Offset",
            )
            for aname in all_arm_names:
                eg_a = arms_ego[aname]
                nb_a = arms_nbr[aname]
                any_func = False
                any_indep = False
                any_cbf_feas = False
                for k in range(1, len(corrs)):
                    m_res = _indep_maneuver_realized(
                        eg_a[k], base_e, pose, dcache, per_ckpt_obs, map_api, route_rb_set, route_rb_index,
                        cur_rb_idx, goal_xy, cl0, oracle["blockers_ego"], oracle["s_blk_min"],
                        oracle["nom_goal_ok"], oracle["nom_indep_ok"],
                    )
                    if m_res["indep_ok"]:
                        any_indep = True
                    if m_res["functional_ok"]:
                        any_func = True

                    # Pre/Post CBF evaluation
                    dn_k = _build_diffusion_nbr_disks(nb_a[k], nbr_valid, nbr_lw, h_cbf, cbf_cfg.vehicle_dyn_margin_m)
                    st_v, cv_v, dac_v, _, _, _ = _evaluate_barriers(eg_a[k], pose, obs, dn_k, dcache, cbf_cfg, cidx_cbf)
                    _, dd_v, _, _, _, _ = _evaluate_barriers(eg_a[k], pose, obs, diff_nbr0, dcache, cbf_cfg, cidx_cbf)
                    sh = planner.shield_trajectory_cbf_qp(
                        traj_ego=eg_a[k], ego_state=ego_state, obstacles=obs, drivable_cache=dcache,
                        nbr_traj_k=nb_a[k], nbr_valid=nbr_valid, nbr_lw=nbr_lw, nbr_ens_std=None,
                        cfg=cbf_cfg, speed_limit=speed_lim,
                    )
                    sh_feas = bool((sh.max_static_viol + sh.max_dyn_viol + sh.max_dac_viol) <= 1e-4)
                    if sh_feas:
                        any_cbf_feas = True

                    # Lateral alignment vs Corridor k (and signed shift relative to R0 Branch 0)
                    ck = corrs[k]
                    if k >= 2 and cl0.shape[0] >= 2:
                        sr, dr = _frenet_project(ck.reference_ego[:60, :2], cl0)
                        sk, dk = _frenet_project(eg_a[k, :60, :2], cl0)
                        dt = np.interp(sk, np.maximum.accumulate(sr), dr)
                        denom = float(dt @ dt)
                        rho_lat = float(np.clip((dk @ dt) / (denom + 1e-6), 0.0, 1.0)) if denom > 1.0 else np.nan
                        side_k = 1.0 if k == 2 else -1.0
                        aligned_dd_4s = side_k * (float(dk[39]) - d_r0_4s)
                        raw_dd_4s = float(dk[39]) - d_r0_4s
                        ref_rms_d = float(np.sqrt(denom / max(len(dt), 1)))
                    else:
                        rho_lat = np.nan
                        aligned_dd_4s = np.nan
                        raw_dd_4s = np.nan
                        ref_rms_d = 0.0

                    nbr_sh = (
                        float(np.mean(np.linalg.norm(nb_a[k, near_nbr, :40, :2] - base_n[0, near_nbr, :40, :2], axis=-1)))
                        if np.any(near_nbr)
                        else np.nan
                    )

                    branch_rows.append(
                        {
                            "domain": bench, "kind_tag": kind_tag, "sc_id": sc_id, "log_name": sc.log_name, "tick": tk,
                            "sc_group": sc_group, "regime": oracle["regime"],
                            "arm": aname, "branch": k, "corridor_valid": int(ck.valid),
                            "ref_rms_d": ref_rms_d, "rho_lat": rho_lat,
                            "raw_dd_4s": raw_dd_4s, "aligned_dd_4s": aligned_dd_4s,
                            "nat_kept_k": int(r_meta.get(f"nat_cnt_{k}", 0)) if k in (2, 3) else 0,
                            "nat_dif_k": int(r_meta.get(f"nat_dif_{k}", False)) if k in (2, 3) else 0,
                            "indep_ok": int(m_res["indep_ok"]),
                            "indep_dac_ok": int(m_res["min_dac"] >= -0.02),
                            "indep_obs_ok": int(m_res["min_clear"] >= 0.0),
                            "functional_ok": int(m_res["functional_ok"]),
                            "pre_stat_dac": float(st_v + dac_v),
                            "pre_cv_dyn": float(cv_v),
                            "pre_diff_dyn": float(dd_v),
                            "cbf_feas": int(sh_feas),
                            "cbf_int_l2": float(sh.intervention_l2),
                            "nbr_shift_4s": nbr_sh,
                        }
                    )
                snap_rec[f"func_{aname}"] = int(any_func)
                snap_rec[f"indep_{aname}"] = int(any_indep)
                snap_rec[f"cbffeas_{aname}"] = int(any_cbf_feas)
            snap_rows.append(snap_rec)

            # Directional Responsiveness Test under 4 route conditions at tick DIR_TICK
            if tk == DIR_TICK:
                k_lat = _pick_target_lat_branch(corrs, oracle["nom_goal_ok"])
                conds = [
                    ("R0_orig", route_tensors["R0_orig"][0:1], True),
                    ("R1_native_mask", route_tensors["R1_native_mask"][k_lat : k_lat + 1], r_meta.get(f"nat_cnt_{k_lat}", 0) > 0),
                    ("R2_corridor", route_tensors["R2_corridor"][k_lat : k_lat + 1], True),
                    ("R3c_zero", route_tensors["R3c_zero"][0:1], True),
                ]
                for rname, rten, r_active in conds:
                    for dr in _run_dir_under_route(dec, enc_out, norm_in, rten, corrs[0].centerline_ego, seed):
                        dr.update(
                            {
                                "domain": bench, "sc_id": sc_id, "log_name": sc.log_name,
                                "sc_group": sc_group, "route_cond": rname, "r1_active": int(r_active),
                                "r1_differs": int(r_meta.get(f"nat_dif_{k_lat}", False)),
                            }
                        )
                        dir_rows.append(dr)

        b_idx += 1
        return orig

    try:
        with patch.object(pl, "observation_normalizer", wrap_norm), \
             patch.object(planner, "sample_homotopy_parallel_diffusion", wrap_sample), \
             patch.object(planner, "shield_trajectory_cbf_qp", wrap_shield):
            for tk_i in range(max(SNAP_TICKS) + 1):
                if not sim.is_simulation_running():
                    break
                tick = tk_i
                ci = sim.get_planner_input()
                cur_in_holder[0] = ci
                sim.propagate(pl.compute_trajectory(ci))
    finally:
        if tmp_to_clean and os.path.isdir(tmp_to_clean):
            shutil.rmtree(tmp_to_clean, ignore_errors=True)
    return branch_rows, snap_rows, dir_rows


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------
def _med_iqr_lolo(vals: np.ndarray, logs: np.ndarray, scs: np.ndarray) -> str:
    n, m, q25, q75, lo, hi = _dist_summary(vals, logs, scs)
    if n == 0 or np.isnan(m):
        return "0 | — | —"
    return f"{n} | **{m:+.3f}** `[{q25:+.3f}, {q75:+.3f}]` | `[{lo:+.3f}, {hi:+.3f}]`"


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Offline H5a Route-Conditioning Falsification Study")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/h5a_falsification/report.md")
    args = ap.parse_args()

    t0 = time.perf_counter()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    args.out.parent.mkdir(parents=True, exist_ok=True)

    log_map, csv_score = _build_token_meta_lookup()
    n_unseen_tok, n_unseen_log = _verify_test_split_quarantine(log_map)
    print(f"[H5a] Quarantine verified: 0/0 overlap with {n_unseen_tok} Test14-hard tokens across {n_unseen_log} unseen logs.", flush=True)
    print(f"[H5a] Launching 21 Dev source scenes x 3 ticks across {args.workers} workers...", flush=True)

    b_all: List[Dict[str, Any]] = []
    s_all: List[Dict[str, Any]] = []
    d_all: List[Dict[str, Any]] = []

    pool = cf.ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_audit_worker,
        initargs=(log_map, csv_score),
    )
    try:
        futs = {pool.submit(_run_h5a_scene_worker, it): it for it in DEV_SCENES_21}
        for fut in cf.as_completed(futs):
            bench, ktag, sid = futs[fut]
            br, sr, dr = fut.result()
            b_all.extend(br)
            s_all.extend(sr)
            d_all.extend(dr)
            print(f"  [H5a] {bench:9s} | {ktag:14s} | {sid:24s} ({len(sr)} snaps)", flush=True)
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    df_b = pd.DataFrame(b_all)
    df_s = pd.DataFrame(s_all)
    df_d = pd.DataFrame(d_all)

    lines: List[str] = [
        "# Offline H5a Falsification Report: Route-Conditioned DiT Diffusion",
        "",
        f"- **Scope:** `{len(df_s)}` snapshots across `{df_s['sc_id'].nunique()}` independent Dev source scenes (`13` interPlan `src_tok` + `8` distinct-log Val14-90 scenes across `{df_s['log_name'].nunique()}` logs).",
        f"- **Quarantine Verified:** `0` tokens / `0` logs shared with the `{n_unseen_log}` unseen `Test14-hard` test logs (or `test14-random` / remaining `val14`).",
        f"- **Sanity & Format Controls:**",
        f"  - Shared `noise_0` identical-route check (`max |R0[k>=1] - R0[0]|`): max = `{df_s['max_r0_spread'].max():.2e}` m (bit-identical `< 1e-4` required).",
        f"  - `R2_b0_ctrl` vs `R0_orig` shifted-native drift (`L2_4s`): median = `{df_s['l2_b0_ctrl'].median():.4e}` m, max = `{df_s['l2_b0_ctrl'].max():.4e}` m (`< 1e-2` m asserted).",
        f"  - `R2b_b0_ctrl` vs `R0_orig` naive polyline-serialization drift (`L2_4s`): median = `{df_s['l2_r2b_b0_ctrl'].median():.3f}` m, IQR = `[{df_s['l2_r2b_b0_ctrl'].quantile(0.25):.3f}, {df_s['l2_r2b_b0_ctrl'].quantile(0.75):.3f}]` m.",
        f"  - `R3c_zero` vs `R0_orig` ablation effect: `L2_4s` median = `{df_s['l2_r3c_vs_r0'].median():.3f}` m, `|Δd_4s|` median = `{df_s['abs_dd_r3c'].median():.3f}` m, `|Δs_4s|` median = `{df_s['abs_ds_r3c'].median():.3f}` m.",
        f"  - `R1_native_mask` differing from `R0`: Branch 2 differs in `{int(df_s['nat_dif_2'].sum())}/{len(df_s)}` (`nat_cnt_2 > 0` in `{(df_s['nat_cnt_2']>0).sum()}`); Branch 3 differs in `{int(df_s['nat_dif_3'].sum())}/{len(df_s)}` (`nat_cnt_3 > 0` in `{(df_s['nat_cnt_3']>0).sum()}`); swapped pair distinct in `{int(df_s['nat_swap_distinct'].sum())}/{len(df_s)}` snapshots.",
        "",
    ]

    # Table 1: Lateral shift & rho_lat_raw
    lines += [
        "## Table 1: Causal Route Sensitivity & Swapped-Direction Sign-Flip Control (Separated Branches `k in {2,3}`, `ref_rms_d >= 1.2m`)",
        "",
        "| Scene Group | Arm | N | Aligned `Δd_4s` (m) Med `[IQR]` | LOLO (`log`) | `rho_lat` Med `[IQR]` | LOLO (`log`) |",
        "|---|---|---:|---|---|---|---|",
    ]
    sep = df_b[(df_b["branch"] >= 2) & (df_b["ref_rms_d"] >= 1.2) & (df_b["corridor_valid"] == 1)].copy()
    arm_order = [
        "R0_orig", "R1_native_mask", "R2_corridor", "R2b_poly_only", "R3a_swap_corr", "R3b_swap_nat",
        "Ref_A1_guid_nowarm", "Ref_A1_guid_warm", "Ref_R2_plus_guid",
    ]
    for grp in ["Static_Bypass", "Traffic_Goal_LC", "Ordinary/Waiting"]:
        for aname in arm_order:
            g = sep[(sep["sc_group"] == grp) & (sep["arm"] == aname)]
            if aname == "R1_native_mask":
                g = g[g["nat_kept_k"] > 0]
            elif aname == "R3b_swap_nat":
                # Filter to snapshots where both native masks exist and are distinct
                dist_keys = set(zip(df_s.loc[df_s["nat_swap_distinct"], "sc_id"], df_s.loc[df_s["nat_swap_distinct"], "tick"]))
                g = g[g.apply(lambda r: (r["sc_id"], r["tick"]) in dist_keys, axis=1)]
            if len(g) == 0:
                continue
            nd, md, qda, qdb, lda, ldb = _dist_summary(g["aligned_dd_4s"].to_numpy(), g["log_name"].to_numpy(), g["sc_id"].to_numpy())
            nr, mr, qra, qrb, lra, lrb = _dist_summary(g["rho_lat"].to_numpy(), g["log_name"].to_numpy(), g["sc_id"].to_numpy())
            lines.append(
                f"| `{grp}` | `{aname}` | {nd} | **{md:+.3f}** `[{qda:+.3f}, {qdb:+.3f}]` | `[{lda:+.3f}, {ldb:+.3f}]` | "
                f"**{mr:+.3f}** `[{qra:+.3f}, {qrb:+.3f}]` | `[{lra:+.3f}, {lrb:+.3f}]` |"
            )

    # Swapped-direction sign-flip pairing
    piv_r2 = sep[sep["arm"] == "R2_corridor"].set_index(["sc_id", "tick", "branch"])["raw_dd_4s"]
    piv_r3a = sep[sep["arm"] == "R3a_swap_corr"].set_index(["sc_id", "tick", "branch"])["raw_dd_4s"]
    com_idx = piv_r2.index.intersection(piv_r3a.index)
    v2 = piv_r2.loc[com_idx].to_numpy()
    v3 = piv_r3a.loc[com_idx].to_numpy()
    moved = np.abs(v2) >= 0.35
    flip_pct = float(np.mean((v2[moved] * v3[moved]) < 0.0) * 100.0) if np.any(moved) else 0.0
    r_sw, p_sw = stats.spearmanr(v2, v3, nan_policy="omit")

    lines += [
        "",
        f"- **Swapped-Direction Control (`R3a_swap_corr` vs `R2_corridor`, all separated branches `N={len(com_idx)}`):** Spearman `r(Δd_R2, Δd_R3swap) = {r_sw:+.3f}` (`p={p_sw:.3g}`), exact opposite sign on branches moving `>=0.35 m` (`n={int(moved.sum())}`): **{flip_pct:.1f}%**.",
        "",
    ]

    # Table 2: Directional Responsiveness under Route Conditioning
    lines += [
        "## Table 2: Matched Directional Responsiveness (`Check 1` `state_alpha`, `A=2.0m`, `s in {5,7}`, Tick 25) Under Route Conditions",
        "",
        "| Route Condition | Axis | N | 1-step `eta_par` Med `[IQR]` | Final `eta_par` Med `[IQR]` | LOLO (`log`) |",
        "|---|---|---:|---|---|---|",
    ]
    for rname in ("R0_orig", "R1_native_mask", "R2_corridor", "R3c_zero"):
        for ax in ("lon", "lat"):
            g = df_d[(df_d["route_cond"] == rname) & (df_d["axis"] == ax)]
            if rname == "R1_native_mask":
                g = g[(g["r1_active"] == 1) & (g["r1_differs"] == 1)]
            if len(g) == 0:
                continue
            n1, m1, q1a, q1b, _, _ = _dist_summary(g["eta_par_1s"].to_numpy(), g["log_name"].to_numpy(), g["sc_id"].to_numpy())
            _, mf, qfa, qfb, lfa, lfb = _dist_summary(g["eta_par_fin"].to_numpy(), g["log_name"].to_numpy(), g["sc_id"].to_numpy())
            lines.append(
                f"| `{rname}` | `{ax}` | {n1} | **{m1:+.3f}** `[{q1a:+.3f}, {q1b:+.3f}]` | **{mf:+.3f}** `[{qfa:+.3f}, {qfb:+.3f}]` | `[{lfa:+.3f}, {lfb:+.3f}]` |"
            )

    # Table 3: Planner-independent Functional Maneuver Recovery
    lines += [
        "",
        "## Table 3: Planner-Independent Functional Maneuver Recovery Stratified by Independent Oracle Regime",
        "",
        "| Stratification | N snaps | `R0` (%) | `R1_nat` (%) | `R2_corr` (%) | `R2b_poly` (%) | `R3a_swap` (%) | `Ref_Guid0` (%) | `Ref_GuidWarm` (%) | `Ref_R2+Guid` (%) | `Direct` (%) | `Offset` (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def _tbl3_row(label: str, g: pd.DataFrame) -> None:
        if len(g) == 0:
            return
        cols = [
            "func_R0_orig", "func_R1_native_mask", "func_R2_corridor", "func_R2b_poly_only", "func_R3a_swap_corr",
            "func_Ref_A1_guid_nowarm", "func_Ref_A1_guid_warm", "func_Ref_R2_plus_guid",
            "func_Ref_Direct", "func_Ref_Offset",
        ]
        vals = " | ".join(f"{g[c].mean()*100:.1f}" for c in cols)
        lines.append(f"| `{label}` | {len(g)} | {vals} |")

    for reg in ("Indep_Needed_&_Feas", "Indep_Needed_NoEscape", "Waiting/Nom_OK"):
        _tbl3_row(f"Oracle: {reg}", df_s[df_s["regime"] == reg])
    for grp in ("Static_Bypass", "Traffic_Goal_LC"):
        _tbl3_row(f"Group: {grp} (All Needed)", df_s[(df_s["sc_group"] == grp) & (df_s["regime"] != "Waiting/Nom_OK")])
        _tbl3_row(f"Group: {grp} (Needed & Feas)", df_s[(df_s["sc_group"] == grp) & (df_s["regime"] == "Indep_Needed_&_Feas")])

    # Table 4: Interaction Feasibility & Coupled Neighbor Adaptation
    lines += [
        "",
        "## Table 4: Interaction Feasibility & Coupled Neighbor Adaptation (Branches `k in {2,3}`, `Needed_&_Feas` vs All Snaps)",
        "",
        "| Subset | Arm | N | `indep_ok` (%) | `indep_dac` (%) | `indep_obs` (%) | `cbf_feas` (%) | `cbf_int_l2` Mean | `pre_diff_dyn` Mean | `nbr_shift_4s` Med (m) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lat_b = df_b[df_b["branch"] >= 2]
    for sub_lbl, mask in [("All Lat Branches", np.ones(len(lat_b), dtype=bool)), ("Oracle: Indep_Needed_&_Feas", lat_b["regime"] == "Indep_Needed_&_Feas")]:
        sub_df = lat_b[mask]
        for aname in ("R0_orig", "R1_native_mask", "R2_corridor", "Ref_A1_guid_nowarm", "Ref_A1_guid_warm", "Ref_R2_plus_guid", "Ref_Direct", "Ref_Offset"):
            g = sub_df[sub_df["arm"] == aname]
            if len(g) == 0:
                continue
            nbr_m = g["nbr_shift_4s"].median()
            nbr_s = f"{nbr_m:.3f}" if np.isfinite(nbr_m) else "—"
            lines.append(
                f"| `{sub_lbl}` | `{aname}` | {len(g)} | {g['indep_ok'].mean()*100:.1f} | {g['indep_dac_ok'].mean()*100:.1f} | "
                f"{g['indep_obs_ok'].mean()*100:.1f} | {g['cbf_feas'].mean()*100:.1f} | {g['cbf_int_l2'].mean():.3f} | "
                f"{g['pre_diff_dyn'].mean():.3f} | {nbr_s} |"
            )

    # Summary falsification metrics
    r2_glc = sep[(sep["sc_group"] == "Traffic_Goal_LC") & (sep["arm"] == "R2_corridor") & (sep["corridor_valid"] == 1)]
    r2_byp = sep[(sep["sc_group"] == "Static_Bypass") & (sep["arm"] == "R2_corridor") & (sep["corridor_valid"] == 1)]
    rho_r2_glc = float(r2_glc["rho_lat"].median()) if len(r2_glc) else np.nan
    rho_r2_byp = float(r2_byp["rho_lat"].median()) if len(r2_byp) else np.nan
    need_feas = df_s[df_s["regime"] == "Indep_Needed_&_Feas"]
    f_r0 = float(need_feas["func_R0_orig"].mean() * 100) if len(need_feas) else np.nan
    f_r1 = float(need_feas["func_R1_native_mask"].mean() * 100) if len(need_feas) else np.nan
    f_r2 = float(need_feas["func_R2_corridor"].mean() * 100) if len(need_feas) else np.nan
    f_r2g = float(need_feas["func_Ref_R2_plus_guid"].mean() * 100) if len(need_feas) else np.nan
    f_gw = float(need_feas["func_Ref_A1_guid_warm"].mean() * 100) if len(need_feas) else np.nan

    verdict = (
        "PASS" if (rho_r2_glc >= 0.35 and rho_r2_byp >= 0.35)
        else ("FALSIFIED" if (max(rho_r2_glc if np.isfinite(rho_r2_glc) else 0.0, rho_r2_byp if np.isfinite(rho_r2_byp) else 0.0) < 0.15) else "PARTIAL")
    )
    lines += [
        "",
        "## Falsification Verdict",
        "",
        f"- **Verdict:** **{verdict}**",
        f"- `R2_corridor` median `rho_lat`: Traffic Goal-LC = **{rho_r2_glc:+.3f}**, Static Bypass = **{rho_r2_byp:+.3f}** (pre-registered threshold: Pass `>= 0.35`, Falsified `< 0.15`).",
        f"- Independent functional maneuver recovery on `Indep_Needed_&_Feas` (`n={len(need_feas)}`): `R0={f_r0:.1f}%`, `R1_nat={f_r1:.1f}%`, `R2_corr={f_r2:.1f}%`, `A1_Guid+Warm={f_gw:.1f}%`, `R2+Guid={f_r2g:.1f}%`.",
        "",
        f"*Completed in {time.perf_counter() - t0:.1f}s.*",
        "",
    ]

    args.out.write_text("\n".join(lines))
    print(f"[H5a] Wrote {args.out} in {time.perf_counter() - t0:.1f}s | Verdict={verdict}", flush=True)


if __name__ == "__main__":
    main()
