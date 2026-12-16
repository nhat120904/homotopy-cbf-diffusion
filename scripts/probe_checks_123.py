"""Pre-design verification Checks 1, 2, and 3 (zero edits to `hcd/` or `tests/`).

Check 1: Intrinsic DiT directional intervention (lon_fwd, lon_back, lat_left, lat_right)
         on identical trajectory, solver state, timestep, and isotropic normalized norm.
Check 2: Paired closed-loop failure attribution on the 3 Val14 + 4 interPlan regressions.
Check 3: Adaptive guidance validity — pure reference deviation vs. Pillar 1+3
         Necessity x Feasibility on 96 live snapshots (+ cross-check on existing 145 probe CSV).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import multiprocessing as mp
import os
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from diffusion_planner.model.diffusion_utils import dpm_solver_pytorch as dpm
from hcd.diffusion import hcd_planner as planner
from hcd.eval import interplan_runner as runner
from hcd.homotopy.corridors import _frenet_project
from hcd.safety.contingent_cbf import (
    _build_diffusion_nbr_disks,
    _evaluate_barriers,
    _recompute_headings,
)
from scripts.probe_diffusion_mechanism import WindowComplete, _exact_select, _lane_frames, _run_arm
from scripts.run_nuplan_official_split import _compute_nuplan_weighted_score

warnings.filterwarnings("ignore")

VAL14_SCENARIOS: List[Tuple[str, str, str, str, float, float]] = [
    # (token, db_file, scenario_type, group, expected_a1_score, expected_alpha_score)
    ("9e63f0fb486955cd", "2021.06.07.17.46.49_veh-35_02607_03120.db", "stopping_with_lead", "regressed", 100.00, 0.00),
    ("bc62496a861c5c6c", "2021.06.07.17.46.49_veh-35_04084_04828.db", "stationary_in_traffic", "regressed", 100.00, 0.00),
    ("0adcd0e658d359a7", "2021.06.07.12.01.13_veh-47_04492_05024.db", "low_magnitude_speed", "regressed", 52.81, 32.78),
    ("ecdd80b34a8f57a1", "2021.06.07.11.59.52_veh-35_00095_00555.db", "high_magnitude_speed", "clean", 96.10, 96.10),
    ("5d91ff45ef9d568f", "2021.06.07.11.59.52_veh-35_00765_01072.db", "following_lane_with_lead", "clean", 93.79, 93.77),
    ("4064de4004385810", "2021.06.07.12.01.13_veh-47_02060_02498.db", "waiting_for_pedestrian_to_cross", "clean", 96.06, 96.18),
    ("53ebedd520395ec4", "2021.06.07.12.42.11_veh-38_04779_06284.db", "changing_lane", "clean", 90.65, 90.74),
    ("e57de37711215456", "2021.06.07.12.42.11_veh-38_00741_01497.db", "high_magnitude_speed", "clean", 99.07, 93.85),
]

INTERPLAN_CHECK2: List[Tuple[str, str, float, float]] = [
    # (scenario_name, variant_b, expected_a1_score, expected_b_score)
    ("d480a5d2b0fe5fe6-dmgloa", "hcd_sched_alpha", 64.58, 0.00),
    ("feb82815b92a5512-dmgrom", "hcd_term_unified", 86.50, 0.00),
    ("7bc92573f75d5a4c-dlgrom", "hcd_term_unified", 60.24, 0.00),
    ("7bc92573f75d5a4c-dmgrom", "hcd_term_unified", 60.03, 0.00),
]

IP_TICKS = (5, 25, 45, 65)
VAL_TICKS = (5, 35, 65, 95)
INTERVENTION_STEPS = (2, 5, 7, 9)
DIRS = ("lon_fwd", "lon_back", "lat_left", "lat_right")


def _select_16_interplan(csv_path: Path) -> List[str]:
    df = pd.read_csv(csv_path)
    out: List[str] = []
    for _, g in df.groupby("scenario_type"):
        seen: Set[str] = set()
        pick: List[str] = []
        for _, r in g.sort_values(["log_name", "scenario_name"]).iterrows():
            if r["log_name"] not in seen and len(pick) < 2:
                pick.append(str(r["scenario_name"]))
                seen.add(str(r["log_name"]))
        for _, r in g.sort_values(["log_name", "scenario_name"]).iterrows():
            if str(r["scenario_name"]) not in pick and len(pick) < 2:
                pick.append(str(r["scenario_name"]))
        out.extend(pick)
    return sorted(out)


def _dist_summary(vals: np.ndarray, logs: Sequence[str], scenes: Sequence[str]) -> Tuple[int, float, float, float, float, float]:
    s = pd.Series(vals, dtype=np.float64)
    mask = s.notna().to_numpy()
    n = int(np.sum(mask))
    if n == 0:
        return 0, np.nan, np.nan, np.nan, np.nan, np.nan
    arr = s[mask].to_numpy()
    df = pd.DataFrame({"v": arr, "log": np.asarray(logs)[mask], "scene": np.asarray(scenes)[mask]})
    sc_med = df.groupby(["log", "scene"], as_index=False)["v"].median()
    ulog = sorted(sc_med["log"].unique())
    if len(ulog) <= 1:
        lm = float(sc_med["v"].median())
        lolo_lo, lolo_hi = lm, lm
    else:
        lolo = [float(sc_med[sc_med["log"] != lg]["v"].median()) for lg in ulog]
        lolo_lo, lolo_hi = min(lolo), max(lolo)
    return n, float(np.median(arr)), float(np.quantile(arr, 0.25)), float(np.quantile(arr, 0.75)), lolo_lo, lolo_hi


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    mask = np.isfinite(scores)
    y = y_true[mask].astype(int)
    s = scores[mask]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((np.sum(ranks[y == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fpr_at_tpr(pos_s: np.ndarray, neg_s: np.ndarray, target_tpr: float) -> float:
    pos = pos_s[np.isfinite(pos_s)]
    neg = neg_s[np.isfinite(neg_s)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    thr = float(np.quantile(pos, 1.0 - target_tpr))
    return float(np.mean(neg >= thr))


# ---------------------------------------------------------------------------
# Check 1 & Check 3 (Snapshot-based, Shared Base DPM-Solver++ Exact Mirror)
# ---------------------------------------------------------------------------
def _make_b0_inputs(sample_kw: Dict[str, Any], bsz: int = 1) -> Tuple[Any, dpm.NoiseScheduleVP, torch.Tensor, Dict[str, Any], torch.Tensor]:
    dec = getattr(sample_kw["decoder"], "decoder", sample_kw["decoder"])
    device = sample_kw["encoder_outputs"]["encoding"].device
    k_orig = len(sample_kw["corridors"])
    enc_1 = {"encoding": sample_kw["encoder_outputs"]["encoding"].repeat(bsz, 1, 1)}
    in_1 = {
        k: v.repeat(bsz, *([1] * (v.ndim - 1))) if torch.is_tensor(v) else v
        for k, v in sample_kw["norm_inputs"].items()
    }
    pn = dec._predicted_neighbor_num
    p_dim = 1 + pn
    t_len = dec._future_len
    ego_cur = in_1["ego_current_state"][:, None, :4]
    nbr_cur = in_1["neighbor_agents_past"][:, :pn, -1, :4]
    nbr_mask = torch.sum(torch.ne(nbr_cur[..., :4], 0), dim=-1) == 0
    cur_states = torch.cat([ego_cur, nbr_cur], dim=1)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(sample_kw["seed"]))
    noise_k = torch.randn((k_orig, p_dim, t_len, 4), generator=gen, device=device) * 0.5
    noise_0 = noise_k[0:1].repeat(bsz, 1, 1, 1)
    x_t = torch.cat([cur_states[:, :, None, :], noise_0], dim=2).reshape(bsz, p_dim, -1)
    other = {"cross_c": enc_1["encoding"], "route_lanes": in_1["route_lanes"], "neighbor_current_mask": nbr_mask}
    return dec, dpm.NoiseScheduleVP(schedule="linear"), x_t, other, cur_states


def _run_base_dpm_exact(sample_kw: Dict[str, Any], verify_mirror: bool = False) -> Dict[str, Any]:
    dec, ns, x_t, other, cur_states = _make_b0_inputs(sample_kw, bsz=1)
    p_dim = cur_states.shape[1]
    ego_std = dec._state_normalizer.std[0, 0, :].detach().cpu().numpy().astype(np.float64)
    np.testing.assert_allclose(ego_std[:2], [20.0, 20.0], atol=1e-5)

    def cxt(xt: torch.Tensor, t: torch.Tensor, step: int) -> torch.Tensor:
        xt4 = xt.reshape(1, p_dim, -1, 4).clone()
        xt4[:, :, 0, :] = cur_states
        return xt4.reshape(1, p_dim, -1)

    model_fn = dpm.model_wrapper(dec.dit, ns, model_type=dec.dit.model_type, model_kwargs=other, guidance_type="uncond")
    solver = dpm.DPM_Solver(model_fn, ns, algorithm_type="dpmsolver++", correcting_xt_fn=cxt)
    with torch.no_grad():
        timesteps = solver.get_time_steps(skip_type="logSNR", t_T=1.0, t_0=1e-3, N=10, device=x_t.device)
        x = x_t.clone()
        t = timesteps[0]
        t_prev = [t]
        m0 = solver.model_fn(x, t)
        m_prev = [m0]
        x = cxt(x, t, 0)
        saved: Dict[int, Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]] = {}
        raw_s: Dict[int, torch.Tensor] = {0: m0.clone()}

        for step in range(1, 2):
            t = timesteps[step]
            x = solver.multistep_dpm_solver_update(x, m_prev, t_prev, t, step, solver_type="dpmsolver")
            x = cxt(x, t, step)
            t_prev.append(t)
            m1 = solver.model_fn(x, t)
            m_prev.append(m1)
            raw_s[step] = m1.clone()

        for step in range(2, 11):
            t = timesteps[step]
            x = solver.multistep_dpm_solver_update(x, m_prev, t_prev, t, 2, solver_type="dpmsolver")
            x = cxt(x, t, step)
            t_prev = [t_prev[1], t]
            m_prev = [m_prev[1], m_prev[-1]]
            if step in INTERVENTION_STEPS:
                saved[step] = (x.clone(), [m_prev[0].clone()], [t_prev[0].clone(), t_prev[1].clone()])
            if step < 10:
                ms = solver.model_fn(x, t)
                m_prev[-1] = ms
                raw_s[step] = ms.clone()

        t_zero = torch.ones((1,), device=x.device) * 1e-3
        x_final = solver.denoise_to_zero_fn(x, t_zero)
        raw_s[10] = x_final.clone()
        x_final = cxt(x_final, t_zero, 11)

        if verify_mirror:
            ref_x0 = solver.sample(x_t.clone(), steps=10, order=2, skip_type="logSNR", method="multistep", denoise_to_zero=True)
            diff = float(torch.max(torch.abs(x_final - ref_x0)).item())
            assert diff < 1e-5, f"DPM mirror mismatch: {diff}"

        inv_final = dec._state_normalizer.inverse(x_final.reshape(1, p_dim, -1, 4))[0]
        base_ego_phys = inv_final[0, 1:].detach().cpu().numpy().astype(np.float64)
        base_nbr_phys = inv_final[1:, 1:].detach().cpu().numpy().astype(np.float64)
        raw_phys = {
            s: dec._state_normalizer.inverse(v.reshape(1, p_dim, -1, 4))[0, 0, 1:, :2].detach().cpu().numpy().astype(np.float64)
            for s, v in raw_s.items()
        }
    return {
        "dec": dec,
        "ns": ns,
        "timesteps": timesteps,
        "base_ego_phys": base_ego_phys,
        "base_nbr_phys": base_nbr_phys,
        "raw_s": raw_s,
        "raw_phys": raw_phys,
        "saved": saved,
        "ego_std": ego_std,
    }


def _build_4dirs_on_base(base_ego_phys: np.ndarray, lane_cl: np.ndarray, amp_m: float) -> Tuple[np.ndarray, bool]:
    disp_4s = float(np.linalg.norm(base_ego_phys[39, :2]))
    moving = disp_4s >= 1.5
    t_len = base_ego_phys.shape[0]
    if moving:
        diffs = np.diff(base_ego_phys[:, :2], axis=0)
        seg = np.hypot(diffs[:, 0], diffs[:, 1])
        t_vec = base_ego_phys[:, 2:4].copy()
        nrm = np.maximum(np.linalg.norm(t_vec, axis=-1, keepdims=True), 1e-6)
        t_vec /= nrm
        good = seg >= 1e-2
        t_seg = np.where(good[:, None], diffs / np.maximum(seg[:, None], 1e-6), t_vec[:-1])
        t_vec[:-1] = t_seg
        t_vec[-1] = t_seg[-1] if np.any(good) else t_vec[-1]
        t_vec /= np.maximum(np.linalg.norm(t_vec, axis=-1, keepdims=True), 1e-6)
        n_vec = np.stack([-t_vec[:, 1], t_vec[:, 0]], axis=-1)
    elif lane_cl is not None and lane_cl.shape[0] >= 2:
        _, _, t_vec, n_vec = _lane_frames(lane_cl, base_ego_phys[:, :2])
    else:
        t_vec = np.tile([1.0, 0.0], (t_len, 1))
        n_vec = np.tile([0.0, 1.0], (t_len, 1))

    u = np.clip((np.arange(t_len, dtype=np.float64) + 1.0) / 40.0, 0.0, 1.0)
    ramp = amp_m * (u ** 3) * (10.0 - 15.0 * u + 6.0 * (u ** 2))
    dp = np.stack(
        [
            ramp[:, None] * t_vec,
            -ramp[:, None] * t_vec,
            ramp[:, None] * n_vec,
            -ramp[:, None] * n_vec,
        ],
        axis=0,
    )
    norms = np.sqrt(np.sum(dp ** 2, axis=(1, 2)))
    assert np.max(np.abs(norms - norms[0])) < 1e-6, f"Matched norm failed: {norms}"
    assert abs(float(np.sum(dp[0] * dp[2]))) < 1e-6, "Lon/Lat not orthogonal"
    return dp, moving


def _run_directional_batch(
    sample_kw: Dict[str, Any],
    base: Dict[str, Any],
    dp: np.ndarray,
    step_s: int,
    inject_mode: str,
    use_hdg: bool,
    near_nbr_mask: np.ndarray,
    *,
    trajectory_capture: Optional[Dict[str, np.ndarray]] = None,
) -> List[Dict[str, Any]]:
    _, _, _, other_4, cur_4 = _make_b0_inputs(sample_kw, bsz=4)
    dec, ns, timesteps = base["dec"], base["ns"], base["timesteps"]
    p_dim = cur_4.shape[1]
    t_len = dp.shape[1]

    def cxt4(xt: torch.Tensor, t: torch.Tensor, step: int) -> torch.Tensor:
        xt4 = xt.reshape(4, p_dim, -1, 4).clone()
        xt4[:, :, 0, :] = cur_4
        return xt4.reshape(4, p_dim, -1)

    model_fn4 = dpm.model_wrapper(dec.dit, ns, model_type=dec.dit.model_type, model_kwargs=other_4, guidance_type="uncond")
    solver4 = dpm.DPM_Solver(model_fn4, ns, algorithm_type="dpmsolver++", correcting_xt_fn=cxt4)

    dx_xy_norm = torch.from_numpy((dp / base["ego_std"][None, None, :2]).astype(np.float32)).to(cur_4.device)
    dx_full_norm = torch.zeros((4, t_len, 4), dtype=torch.float32, device=cur_4.device)
    dx_full_norm[..., :2] = dx_xy_norm
    if use_hdg:
        base_cs = base["base_ego_phys"][:, 2:4]
        for d in range(4):
            pert = _recompute_headings(base["base_ego_phys"][:, :2] + dp[d])
            dx_full_norm[d, :, 2:] = torch.from_numpy(
                ((pert[:, 2:4] - base_cs) / base["ego_std"][None, 2:4]).astype(np.float32)
            ).to(cur_4.device)

    x_s1, m_prev1, t_prev1 = base["saved"][step_s]
    x_s4 = x_s1.repeat(4, 1, 1).clone()
    m_prev4 = [m.repeat(4, 1, 1).clone() for m in m_prev1]
    t_prev4 = [tp.clone() for tp in t_prev1]
    t_s = timesteps[step_s]

    with torch.no_grad():
        if inject_mode in ("state_alpha", "state_fixed"):
            scale = float(ns.marginal_alpha(t_s.reshape(-1)[:1]).item()) if inject_mode == "state_alpha" else 1.0
            x4_view = x_s4.reshape(4, p_dim, 1 + t_len, 4)
            x4_view[:, 0, 1:, :] = x4_view[:, 0, 1:, :] + scale * dx_full_norm
            x_s4 = x4_view.reshape(4, p_dim, -1)
            m_imm = solver4.model_fn(x_s4, t_s)
            m_prev4.append(m_imm)
            next_start = step_s + 1
        elif inject_mode == "x0_inject":
            m_s4 = base["raw_s"][step_s].repeat(4, 1, 1).clone()
            m4_view = m_s4.reshape(4, p_dim, 1 + t_len, 4)
            m4_view[:, 0, 1:, :] = m4_view[:, 0, 1:, :] + dx_full_norm
            m_prev4.append(m4_view.reshape(4, p_dim, -1))
            t_next = timesteps[step_s + 1]
            x_s4 = solver4.multistep_dpm_solver_update(x_s4, m_prev4, t_prev4, t_next, 2, solver_type="dpmsolver")
            x_s4 = cxt4(x_s4, t_next, step_s + 1)
            t_prev4 = [t_prev4[1], t_next]
            m_prev4 = [m_prev4[1], m_prev4[-1]]
            m_imm = solver4.model_fn(x_s4, t_next)
            m_prev4[-1] = m_imm
            next_start = step_s + 2
        else:
            raise ValueError(inject_mode)

        x_cur = x_s4
        for step in range(next_start, 11):
            t_st = timesteps[step]
            x_cur = solver4.multistep_dpm_solver_update(x_cur, m_prev4, t_prev4, t_st, 2, solver_type="dpmsolver")
            x_cur = cxt4(x_cur, t_st, step)
            t_prev4 = [t_prev4[1], t_st]
            m_prev4 = [m_prev4[1], m_prev4[-1]]
            if step < 10:
                m_prev4[-1] = solver4.model_fn(x_cur, t_st)

        t_zero = torch.ones((1,), device=x_cur.device) * 1e-3
        x_fin = solver4.denoise_to_zero_fn(x_cur, t_zero)
        x_fin = cxt4(x_fin, t_zero, 11)

        inv_imm = dec._state_normalizer.inverse(m_imm.reshape(4, p_dim, 1 + t_len, 4))[:, :, 1:, :2].detach().cpu().numpy().astype(np.float64)
        fin_phys = dec._state_normalizer.inverse(x_fin.reshape(4, p_dim, 1 + t_len, 4))[:, :, 1:]
        inv_fin = fin_phys[..., :2].detach().cpu().numpy().astype(np.float64)
        if trajectory_capture is not None:
            trajectory_capture["final_ego_xycs"] = fin_phys[:, 0].detach().cpu().numpy().astype(np.float64)

    imm_ref = base["raw_phys"][step_s + 1 if inject_mode == "x0_inject" else step_s]
    fin_ref = base["base_ego_phys"][:, :2]
    # Orthogonal partner index: 0<->2, 1<->3
    perp_idx = (2, 3, 0, 1)
    rows: List[Dict[str, Any]] = []
    for d in range(4):
        dp_d = dp[d]
        dp_p = dp[perp_idx[d]]
        den_all = float(np.sum(dp_d ** 2)) + 1e-12
        den_04 = float(np.sum(dp_d[:40] ** 2)) + 1e-12
        den_48 = float(np.sum(dp_d[40:] ** 2)) + 1e-12
        dimm = inv_imm[d, 0] - imm_ref
        dfin = inv_fin[d, 0] - fin_ref
        if np.any(near_nbr_mask):
            n_shift_fin = float(np.mean(np.linalg.norm(inv_fin[d, 1:][near_nbr_mask, :40] - base["base_nbr_phys"][near_nbr_mask, :40, :2], axis=-1).mean(axis=-1)))
        else:
            n_shift_fin = np.nan
        rows.append(
            {
                "direction": DIRS[d],
                "axis": "lon" if d < 2 else "lat",
                "step_s": step_s,
                "t_s": float(t_s.item()),
                "inject_mode": inject_mode,
                "use_hdg": int(use_hdg),
                "amp_m": float(np.max(np.linalg.norm(dp_d, axis=-1))),
                "eta_par_1s": float(np.sum(dimm * dp_d) / den_all),
                "eta_perp_1s": float(np.sum(dimm * dp_p) / den_all),
                "norm_rat_1s": float(np.linalg.norm(dimm) / np.sqrt(den_all)),
                "eta_par_1s_04": float(np.sum(dimm[:40] * dp_d[:40]) / den_04),
                "eta_par_fin": float(np.sum(dfin * dp_d) / den_all),
                "eta_perp_fin": float(np.sum(dfin * dp_p) / den_all),
                "norm_rat_fin": float(np.linalg.norm(dfin) / np.sqrt(den_all)),
                "eta_par_fin_04": float(np.sum(dfin[:40] * dp_d[:40]) / den_04),
                "eta_par_fin_48": float(np.sum(dfin[40:] * dp_d[40:]) / den_48),
                "nbr_shift_fin": n_shift_fin,
            }
        )
    return rows


def _eval_snapshot_check13(
    sample_kw: Dict[str, Any],
    shield_kw_b0: Dict[str, Any],
    live_guided: np.ndarray,
    live_nbr: np.ndarray,
    shield_fn: Any,
    pre_state: Tuple[int, int, int, Any],
    meta: Dict[str, Any],
    verify_mirror: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    base = _run_base_dpm_exact(sample_kw, verify_mirror=verify_mirror)
    corridors = sample_kw["corridors"]
    lane_cl = corridors[0].centerline_ego
    nbr_valid = shield_kw_b0["nbr_valid"]
    pn = base["base_nbr_phys"].shape[0]
    nbr_d0 = np.linalg.norm(base["base_nbr_phys"][:, 0, :2], axis=-1) if pn > 0 else np.zeros(0)
    near_mask = (nbr_valid[:pn] if nbr_valid is not None else np.zeros(0, dtype=bool)) & (nbr_d0 >= 0.25) & (nbr_d0 <= 25.0)

    dp2, moving = _build_4dirs_on_base(base["base_ego_phys"], lane_cl, amp_m=2.0)
    dp4, _ = _build_4dirs_on_base(base["base_ego_phys"], lane_cl, amp_m=4.0)

    c1_rows: List[Dict[str, Any]] = []
    configs: List[Tuple[np.ndarray, int, str, bool]] = []
    for s in (2, 5, 7, 9):
        configs.append((dp2, s, "state_alpha", False))
    for s in (2, 5):
        configs.append((dp2, s, "state_fixed", False))
    for s in (5, 7):
        configs.append((dp4, s, "state_alpha", False))
        configs.append((dp2, s, "state_alpha", True))
    for s in (5, 7, 9):
        configs.append((dp2, s, "x0_inject", False))

    for dp_arr, s, imode, uhdg in configs:
        for r in _run_directional_batch(sample_kw, base, dp_arr, s, imode, uhdg, near_mask):
            r.update({**meta, "moving": int(moving)})
            c1_rows.append(r)

    # Check 3: Adaptive guidance validity on all K=4 branches
    arm_unc = _run_arm(sample_kw, "none", (), 0.0, "none")
    unc_ego = arm_unc["ego_final"]
    unc_nbr = arm_unc["nbr_final"]
    a1_ego = live_guided
    a1_nbr = live_nbr

    ego_state = shield_kw_b0["ego_state"]
    cfg = shield_kw_b0["cfg"]
    obs = shield_kw_b0["obstacles"]
    dcache = shield_kw_b0["drivable_cache"]
    nbr_lw = shield_kw_b0["nbr_lw"]
    pose = (float(ego_state.rear_axle.x), float(ego_state.rear_axle.y), float(ego_state.rear_axle.heading))
    h_cbf = cfg.horizon_steps
    cidx = np.unique(np.concatenate([np.arange(0, 15), np.arange(15, h_cbf, 2)]))
    empty_dnbr = np.zeros((0, h_cbf, 3))

    nbr_ens_a1 = np.sqrt(np.sum(np.var(a1_nbr[:, :, :h_cbf, :2], axis=0), axis=-1))
    res_unc = [
        shield_fn(traj_ego=unc_ego[k], ego_state=ego_state, obstacles=obs, drivable_cache=dcache,
                  nbr_traj_k=unc_nbr[k], nbr_valid=nbr_valid, nbr_lw=nbr_lw, nbr_ens_std=None,
                  cfg=cfg, speed_limit=corridors[k].speed_limit)
        for k in range(len(corridors))
    ]
    res_a1 = [
        shield_fn(traj_ego=a1_ego[k], ego_state=ego_state, obstacles=obs, drivable_cache=dcache,
                  nbr_traj_k=a1_nbr[k], nbr_valid=nbr_valid, nbr_lw=nbr_lw, nbr_ens_std=nbr_ens_a1,
                  cfg=cfg, speed_limit=corridors[k].speed_limit)
        for k in range(len(corridors))
    ]
    pre_prev, pre_stall, pre_hold, hcfg = pre_state
    _, scores_a1, _ = _exact_select(corridors, res_a1, a1_ego, ego_state, pre_prev, pre_stall, pre_hold, hcfg)
    _, scores_unc, _ = _exact_select(corridors, res_unc, unc_ego, ego_state, pre_prev, pre_stall, pre_hold, hcfg)

    c0 = corridors[0]
    r0u, r0a = res_unc[0], res_a1[0]
    r0_pre_viol = float(r0u.max_static_viol + r0u.max_dyn_viol + r0u.max_dac_viol)
    nec_p1 = int((not c0.is_goal_connected) or c0.has_static_structure or (c0.blocked_ahead and (not c0.red_light_ahead)))
    nec_p1_r0 = int(bool(nec_p1) or (r0_pre_viol > 1e-4) or r0a.intervened)

    sr0_mono = d0_ref = None
    h_lat = min(60, a1_ego.shape[1])
    if lane_cl.shape[0] >= 2:
        sr_c0 = None
    c3_rows: List[Dict[str, Any]] = []
    for k in range(1, len(corridors)):
        ck = corridors[k]
        ref_xy = ck.reference_ego[:, :2]
        dev_l2_4s = float(np.sqrt(np.mean(np.sum((unc_ego[k, :40, :2] - ref_xy[:40]) ** 2, axis=-1))))
        if lane_cl.shape[0] >= 2:
            sr_k, dr_k = _frenet_project(ref_xy[:h_lat], lane_cl)
            su_k, du_k = _frenet_project(unc_ego[k, :h_lat, :2], lane_cl)
            dt = np.interp(su_k, np.maximum.accumulate(sr_k), dr_k)
            denom = float(dt @ dt)
            rho_lat_u = float(np.clip((du_k @ dt) / (denom + 1e-6), 0.0, 1.0)) if denom > 1.0 else 1.0
            dev_lat_4s = float(np.sqrt(np.mean((du_k[:40] - dt[:40]) ** 2)))
        else:
            rho_lat_u = 1.0
            dev_lat_4s = float(np.sqrt(np.mean((unc_ego[k, :40, 1] - ref_xy[:40, 1]) ** 2)))

        ref_st, ref_cv, ref_dac, ref_mcl, ref_mdcl, _ = _evaluate_barriers(ck.reference_ego, pose, obs, empty_dnbr, dcache, cfg, cidx)
        dnbr_0 = _build_diffusion_nbr_disks(unc_nbr[0], nbr_valid, nbr_lw, h_cbf, cfg.vehicle_dyn_margin_m)
        _, ref_diff_dy, _, _, _, _ = _evaluate_barriers(ck.reference_ego, pose, obs, dnbr_0, dcache, cfg, cidx)
        ref_stat_dac = float(ref_st + ref_dac)
        ref_all_viol = float(ref_st + max(ref_cv, ref_diff_dy) + ref_dac)
        feas_ref = int(ck.valid and ref_stat_dac <= 1e-4)

        ra = res_a1[k]
        post_viol_a1 = float(ra.max_static_viol + ra.max_dyn_viol + ra.max_dac_viol)
        post_feas = int(ck.valid and post_viol_a1 <= 1e-4)
        improves = int((scores_a1[k] > scores_a1[0] + 1e-6) or (ck.is_goal_connected and not c0.is_goal_connected) or (r0a.min_clearance < 0.3 and ra.min_clearance > r0a.min_clearance + 0.5))

        if not nec_p1_r0:
            gt_class = "Neg-A"
        elif post_feas and improves:
            gt_class = "Pos"
        else:
            gt_class = "Neg-B"

        score_p13 = (
            float(nec_p1_r0 and ck.valid) * (
                1.0 / (1.0 + 10.0 * ref_stat_dac + 2.0 * ref_diff_dy)
                + (0.5 if (ck.is_goal_connected and not c0.is_goal_connected) else 0.0)
            )
        )
        c3_rows.append(
            {
                **meta,
                "branch": k,
                "valid": int(ck.valid),
                "is_bypass": int(k >= 2 and ck.blocked_ahead and ck.valid),
                "nec_p1": nec_p1,
                "nec_p1_r0": nec_p1_r0,
                "r0_pre_viol": r0_pre_viol,
                "dev_l2_4s": dev_l2_4s,
                "dev_lat_4s": dev_lat_4s,
                "one_minus_rho": float(1.0 - rho_lat_u),
                "ref_stat_dac": ref_stat_dac,
                "ref_all_viol": ref_all_viol,
                "feas_ref": feas_ref,
                "goal_gain": int(ck.is_goal_connected and not c0.is_goal_connected),
                "post_feas": post_feas,
                "improves": improves,
                "gt_class": gt_class,
                "score_p13": score_p13,
            }
        )
    return c1_rows, c3_rows


# ---------------------------------------------------------------------------
# Workers for InterPlan and Local Val14
# ---------------------------------------------------------------------------
def _ip_check13_worker(task: Tuple[str, int]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner

    sc_name, idx = task
    sample = planner.sample_homotopy_parallel_diffusion
    shield = planner.shield_trajectory_cbf_qp
    tick = -1
    b_idx = 0
    pending: Optional[Tuple[int, Dict[str, Any], np.ndarray, np.ndarray, Tuple[int, int, int, Any]]] = None
    snap_set = set(IP_TICKS)
    c1_all: List[Dict[str, Any]] = []
    c3_all: List[Dict[str, Any]] = []

    def wrap_sample(**kw: Any) -> Tuple[np.ndarray, np.ndarray, int]:
        nonlocal tick, b_idx, pending
        tick += 1
        b_idx = 0
        pl = runner._WORKER["planners"]["hcd_full"]
        pre = (int(pl._prev_mode_idx), int(pl._stall_steps), int(pl._supervisory_hold), pl.hcd_cfg)
        out = sample(**kw)
        if tick in snap_set:
            pending = (tick, dict(kw), out[0], out[1], pre)
        return out

    def wrap_shield(**kw: Any) -> Any:
        nonlocal b_idx, pending
        orig = shield(**kw)
        if pending is not None and b_idx == 0:
            tk, skw, lg, ln, pre = pending
            pending = None
            sc = runner._WORKER["scenarios"][sc_name]
            meta = {"domain": "interPlan", "scenario_name": sc_name, "scenario_type": sc.scenario_type, "log_name": sc.log_name, "tick": tk}
            r1, r3 = _eval_snapshot_check13(skw, dict(kw), lg, ln, shield, pre, meta, verify_mirror=(idx == 0 and tk == IP_TICKS[0]))
            c1_all.extend(r1)
            c3_all.extend(r3)
        b_idx += 1
        return orig

    def window(sim_runner: Any) -> None:
        sim_runner._initialize()
        sim = sim_runner.simulation
        for _ in range(max(IP_TICKS) + 2):
            if not sim.is_simulation_running():
                break
            sim.propagate(sim_runner.planner.compute_trajectory(sim.get_planner_input()))
        raise WindowComplete

    with patch.object(planner, "sample_homotopy_parallel_diffusion", wrap_sample), \
         patch.object(planner, "shield_trajectory_cbf_qp", wrap_shield), \
         patch.object(SimulationRunner, "run", window):
        try:
            runner._eval_one_task((sc_name, "hcd_full"))
        except WindowComplete:
            pass
    return c1_all, c3_all


_VAL_W: Dict[str, Any] = {}


def _init_val_worker(db_dir_s: str, maps_root_s: str, ckpt_dir_s: str, device: str) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    torch.set_num_threads(1)
    _VAL_W["db_dir"] = Path(db_dir_s)
    _VAL_W["maps_root"] = Path(maps_root_s)
    _VAL_W["ckpt_dir"] = Path(ckpt_dir_s)
    _VAL_W["device"] = device
    _VAL_W["planners"] = {}
    _VAL_W["db_cache"] = {}


def _load_val_sc(db_file: str, token: str):
    import nuplan
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.script.builders.metric_builder import build_metrics_engines
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    key = (db_file, token)
    if key not in _VAL_W["db_cache"]:
        db_path = _VAL_W["db_dir"] / db_file
        assert db_path.exists(), f"Missing Val14 DB: {db_path}"
        tmp_dir = tempfile.mkdtemp(prefix="val_chk_")
        GlobalHydra.instance().clear()
        nuplan_root = Path(nuplan.__file__).resolve().parent
        cfg_dir = str(nuplan_root / "planning" / "script" / "config" / "simulation")
        os.environ["NUPLAN_DATA_ROOT"] = str(db_path.parent)
        os.environ["NUPLAN_MAPS_ROOT"] = str(_VAL_W["maps_root"])
        overrides = [
            "+simulation=closed_loop_nonreactive_agents",
            "scenario_builder=nuplan",
            "scenario_filter=all_scenarios",
            f'scenario_filter.scenario_tokens=["{token}"]',
            "scenario_filter.remove_invalid_goals=true",
            "scenario_filter.shuffle=false",
            "worker=sequential",
            f"output_dir={tmp_dir}",
            f"scenario_builder.data_root={str(db_path.parent)}",
            f"scenario_builder.map_root={str(_VAL_W['maps_root'].resolve())}",
            f"scenario_builder.db_files=[{str(db_path)}]",
        ]
        with initialize_config_dir(version_base="1.1", config_dir=cfg_dir):
            cfg = compose(config_name="default_simulation", overrides=overrides)
        sf = DistributedScenarioFilter(
            cfg=cfg, worker=Sequential(), node_rank=0, num_nodes=1,
            synchronization_path=cfg.output_dir, timeout_seconds=cfg.distributed_timeout_seconds,
            distributed_mode=DistributedMode[cfg.distributed_mode],
        )
        scs = sf.get_scenarios()
        engines = build_metrics_engines(cfg=cfg, scenarios=scs) if scs else {}
        _VAL_W["db_cache"][key] = (cfg, {sc.token.lower(): sc for sc in scs}, engines, tmp_dir)
    return _VAL_W["db_cache"][key]


def _run_val_check13_worker(item: Tuple[str, str, str, str, float, float]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from hydra.utils import instantiate
    from nuplan.planning.simulation.callback.multi_callback import MultiCallback
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
    from nuplan.planning.simulation.simulation import Simulation
    from nuplan.planning.simulation.simulation_setup import SimulationSetup

    tok, db_file, sc_type, grp, _, _ = item
    cfg, sc_map, _, _ = _load_val_sc(db_file, tok)
    sc = sc_map[tok.lower()]
    if "hcd_full" not in _VAL_W["planners"]:
        _VAL_W["planners"]["hcd_full"] = runner.build_planner_by_name("hcd_full", _VAL_W["ckpt_dir"], _VAL_W["device"])
    pl = _VAL_W["planners"]["hcd_full"]

    sample = planner.sample_homotopy_parallel_diffusion
    shield = planner.shield_trajectory_cbf_qp
    tick = -1
    b_idx = 0
    pending: Optional[Tuple[int, Dict[str, Any], np.ndarray, np.ndarray, Tuple[int, int, int, Any]]] = None
    snap_set = set(VAL_TICKS)
    c1_all: List[Dict[str, Any]] = []
    c3_all: List[Dict[str, Any]] = []

    def wrap_sample(**kw: Any) -> Tuple[np.ndarray, np.ndarray, int]:
        nonlocal tick, b_idx, pending
        tick += 1
        b_idx = 0
        pre = (int(pl._prev_mode_idx), int(pl._stall_steps), int(pl._supervisory_hold), pl.hcd_cfg)
        out = sample(**kw)
        if tick in snap_set:
            pending = (tick, dict(kw), out[0], out[1], pre)
        return out

    def wrap_shield(**kw: Any) -> Any:
        nonlocal b_idx, pending
        orig = shield(**kw)
        if pending is not None and b_idx == 0:
            tk, skw, lg, ln, pre = pending
            pending = None
            meta = {"domain": "Val14", "scenario_name": f"{tok}_{grp}", "scenario_type": sc_type, "log_name": db_file[:-3], "tick": tk}
            r1, r3 = _eval_snapshot_check13(skw, dict(kw), lg, ln, shield, pre, meta, verify_mirror=False)
            c1_all.extend(r1)
            c3_all.extend(r3)
        b_idx += 1
        return orig

    runner._seed_simulation(42)
    setup = SimulationSetup(
        time_controller=instantiate(cfg.simulation_time_controller, scenario=sc),
        observations=instantiate(cfg.observation, scenario=sc),
        ego_controller=instantiate(cfg.ego_controller, scenario=sc),
        scenario=sc,
    )
    sim = Simulation(simulation_setup=setup, callback=MultiCallback([]), simulation_history_buffer_duration=cfg.simulation_history_buffer_duration)
    sim_runner = SimulationRunner(sim, pl)

    def window(_sr: Any) -> None:
        _sr._initialize()
        for _ in range(max(VAL_TICKS) + 2):
            if not sim.is_simulation_running():
                break
            sim.propagate(pl.compute_trajectory(sim.get_planner_input()))
        raise WindowComplete

    with patch.object(planner, "sample_homotopy_parallel_diffusion", wrap_sample), \
         patch.object(planner, "shield_trajectory_cbf_qp", wrap_shield), \
         patch.object(SimulationRunner, "run", window):
        try:
            sim_runner.run()
        except WindowComplete:
            pass
    return c1_all, c3_all


# ---------------------------------------------------------------------------
# Check 2: Paired Closed-Loop Trace Attribution
# ---------------------------------------------------------------------------
def _trace_closed_loop(sim: Any, pl: Any, sim_fn: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    sample = planner.sample_homotopy_parallel_diffusion
    shield = planner.shield_trajectory_cbf_qp
    traces: List[Dict[str, Any]] = []
    cur_t: Dict[str, Any] = {}
    b_idx = 0

    def wrap_sample(**kw: Any) -> Tuple[np.ndarray, np.ndarray, int]:
        nonlocal b_idx, cur_t
        b_idx = 0
        out = sample(**kw)
        ego_trajs, nbr_trajs, hcdp_cnt = out
        nbr_ens_std = np.sqrt(np.sum(np.var(nbr_trajs[:, :, :45, :2], axis=0), axis=-1))
        d0 = np.linalg.norm(nbr_trajs[0, :, 0, :2], axis=-1) if nbr_trajs.shape[1] > 0 else np.zeros(0)
        near = (d0 >= 0.25) & (d0 <= 25.0)
        corrs = kw["corridors"]
        cur_t = {
            "hcdp_cnt": int(hcdp_cnt),
            "nbr_std_mean": float(np.mean(nbr_ens_std[near, :40])) if np.any(near) else 0.0,
            "nbr_std_max": float(np.max(nbr_ens_std[near, :40])) if np.any(near) else 0.0,
            "b0_e4": (float(ego_trajs[0, 39, 0]), float(ego_trajs[0, 39, 1])),
            "b_valid": [int(c.valid) for c in corrs],
            "b_goal": [int(c.is_goal_connected) for c in corrs],
            "red": int(corrs[0].red_light_ahead),
            "struct": int(corrs[0].has_static_structure),
            "cbf": [],
            "min_agent_dist": np.nan,
        }
        return out

    def wrap_shield(**kw: Any) -> Any:
        nonlocal b_idx
        res = shield(**kw)
        if b_idx == 0:
            obs = kw["obstacles"]
            d_min = np.inf
            if obs.dyn_init_xy.shape[0] > 0:
                d_dyn = np.linalg.norm(obs.dyn_init_xy, axis=-1) - np.where(obs.dyn_is_ped, 0.4, 1.5)
                d_min = min(d_min, float(np.min(d_dyn)))
            if obs.static_disks.shape[0] > 0:
                d_st = np.linalg.norm(obs.static_disks[:, :2], axis=-1) - obs.static_disks[:, 2]
                d_min = min(d_min, float(np.min(d_st)))
            cur_t["min_agent_dist"] = float(d_min) if np.isfinite(d_min) else 99.9
        cur_t["cbf"].append(
            {
                "int": int(res.intervened),
                "l2": float(res.intervention_l2),
                "brk": float(res.braking_applied),
                "st": float(res.max_static_viol),
                "dy": float(res.max_dyn_viol),
                "dac": float(res.max_dac_viol),
                "mcl": float(res.min_clearance),
                "mdcl": float(res.min_dyn_clearance),
                "e4": (float(res.trajectory_ego[39, 0]), float(res.trajectory_ego[39, 1])),
            }
        )
        b_idx += 1
        return res

    with patch.object(planner, "sample_homotopy_parallel_diffusion", wrap_sample), \
         patch.object(planner, "shield_trajectory_cbf_qp", wrap_shield):
        # Record per-tick alignment via planner.diagnostics + ego state after each compute_planner_trajectory
        orig_compute = pl.compute_planner_trajectory

        def wrap_compute(cur_in: Any) -> Any:
            ego = cur_in.history.ego_states[-1]
            tk = len(traces)
            traj = orig_compute(cur_in)
            diag = dict(pl.diagnostics[-1])
            row = {
                "tick": tk,
                "x": float(ego.rear_axle.x),
                "y": float(ego.rear_axle.y),
                "v": float(ego.dynamic_car_state.speed),
                "sel": int(diag["selected_mode"]),
                "sup": int(diag["sup_active"]),
                "esaf": int(diag["evt_safety"]),
                "ert": int(diag["evt_route"]),
                "est": int(diag["evt_structure"]),
                "edlk": int(diag["evt_deadlock"]),
                "blk": int(diag["blocked_ahead"]),
                "c0_goal": int(cur_t["b_goal"][0]),
                "c0_red": int(cur_t["red"]),
                "hcdp": int(cur_t["hcdp_cnt"]),
                "nbr_std_max": float(cur_t["nbr_std_max"]),
                "nbr_std_mean": float(cur_t["nbr_std_mean"]),
                "r0_int": cur_t["cbf"][0]["int"],
                "r0_l2": cur_t["cbf"][0]["l2"],
                "r0_brk": cur_t["cbf"][0]["brk"],
                "r0_dy": cur_t["cbf"][0]["dy"],
                "r0_dac": cur_t["cbf"][0]["dac"],
                "r0_mdcl": cur_t["cbf"][0]["mdcl"],
                "rk_int": int(diag["cbf_intervened"]),
                "rk_l2": float(diag["cbf_int_l2"]),
                "rk_dac": cur_t["cbf"][int(diag["selected_mode"])]["dac"],
                "rk_st": cur_t["cbf"][int(diag["selected_mode"])]["st"],
                "rk_dy": cur_t["cbf"][int(diag["selected_mode"])]["dy"],
                "rk_e4x": cur_t["cbf"][int(diag["selected_mode"])]["e4"][0],
                "rk_e4y": cur_t["cbf"][int(diag["selected_mode"])]["e4"][1],
                "b_val": "".join(str(x) for x in cur_t["b_valid"]),
                "b_goal": "".join(str(x) for x in cur_t["b_goal"]),
                "min_dist": float(cur_t["min_agent_dist"]),
            }
            traces.append(row)
            return traj

        with patch.object(pl, "compute_planner_trajectory", wrap_compute):
            metrics = sim_fn()
    return traces, metrics


def _check2_val_worker(task: Tuple[str, str, str, str, float, float]) -> Dict[str, Any]:
    from hydra.utils import instantiate
    from nuplan.planning.simulation.callback.multi_callback import MultiCallback
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
    from nuplan.planning.simulation.simulation import Simulation
    from nuplan.planning.simulation.simulation_setup import SimulationSetup

    tok, db_file, sc_type, _, exp_a1, exp_var = task
    cfg, sc_map, engines, _ = _load_val_sc(db_file, tok)
    sc = sc_map[tok.lower()]
    res_pair: Dict[str, Any] = {}
    for pname, exp in [("hcd_full", exp_a1), ("hcd_sched_alpha", exp_var)]:
        if pname not in _VAL_W["planners"]:
            _VAL_W["planners"][pname] = runner.build_planner_by_name(pname, _VAL_W["ckpt_dir"], _VAL_W["device"])
        pl = _VAL_W["planners"][pname]
        runner._seed_simulation(42)
        setup = SimulationSetup(
            time_controller=instantiate(cfg.simulation_time_controller, scenario=sc),
            observations=instantiate(cfg.observation, scenario=sc),
            ego_controller=instantiate(cfg.ego_controller, scenario=sc),
            scenario=sc,
        )
        sim = Simulation(simulation_setup=setup, callback=MultiCallback([]), simulation_history_buffer_duration=cfg.simulation_history_buffer_duration)
        sr = SimulationRunner(sim, pl)

        def run_fn() -> Dict[str, Any]:
            rep = sr.run()
            assert rep.succeeded, rep.error_message
            mres = engines[sc.scenario_type].compute_metric_results(history=sim.history, scenario=sc)
            sc_dict = {m: float(st.metric_score) for m, sl in mres.items() for st in (sl or [])[:1] if getattr(st, "metric_score", None) is not None}
            sc_dict["score"] = _compute_nuplan_weighted_score(sc_dict)
            return sc_dict

        traces, mets = _trace_closed_loop(sim, pl, run_fn)
        assert abs(mets["score"] - exp) < 0.5, f"Val14 {tok}/{pname}: got {mets['score']:.2f}, expected {exp:.2f}"
        res_pair[pname] = {"traces": traces, "metrics": mets}
    return {"label": f"Val14 `{tok}` ({sc_type})", "var_b": "hcd_sched_alpha", **res_pair}


def _check2_ip_worker(task: Tuple[str, str, float, float]) -> Dict[str, Any]:
    from hydra.utils import instantiate
    from interplan.planning.script.builders.benchmark_metric_builder import build_metrics_engines
    from interplan.planning.simulation.interplan_simulation import Simulation
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.simulation.callback.multi_callback import MultiCallback
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
    from nuplan.planning.simulation.simulation_setup import SimulationSetup
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    sc_name, var_b, exp_a1, exp_b = task
    if runner._WORKER["cfg"] is None:
        cfg = runner.compose_interplan_cfg(runner._WORKER["data_root"], runner._WORKER["maps_root"], runner._WORKER["metrics_dir"], "interplan10")
        sf = DistributedScenarioFilter(
            cfg=cfg, worker=Sequential(), node_rank=0, num_nodes=1,
            synchronization_path=cfg.output_dir, timeout_seconds=cfg.distributed_timeout_seconds,
            distributed_mode=DistributedMode[cfg.distributed_mode],
        )
        scs = sf.get_scenarios()
        runner._WORKER["cfg"] = cfg
        runner._WORKER["scenarios"] = {s.scenario_name: s for s in scs}
        runner._WORKER["engines"] = build_metrics_engines(cfg=cfg, scenarios=scs)

    cfg = runner._WORKER["cfg"]
    sc = runner._WORKER["scenarios"][sc_name]
    eng = runner._WORKER["engines"][sc.scenario_type]
    obs_map = {"c": "CAUTIOUS", "m": "MIXED", "a": "ASSERTIVE"}
    cfg.observation["IDM_agents_behavior"] = obs_map[sc.modification["observation"]] if "observation" in sc.modification else "MIXED"

    res_pair: Dict[str, Any] = {}
    for pname, exp in [("hcd_full", exp_a1), (var_b, exp_b)]:
        if pname not in runner._WORKER["planners"]:
            runner._WORKER["planners"][pname] = runner.build_planner_by_name(pname, runner._WORKER["ckpt_dir"], runner._WORKER["device"])
        pl = runner._WORKER["planners"][pname]
        runner._seed_simulation(42)
        setup = SimulationSetup(
            time_controller=instantiate(cfg.simulation_time_controller, scenario=sc),
            observations=instantiate(cfg.observation, scenario=sc),
            ego_controller=instantiate(cfg.ego_controller, scenario=sc),
            scenario=sc,
        )
        sim = Simulation(simulation_setup=setup, callback=MultiCallback([]), simulation_history_buffer_duration=cfg.simulation_history_buffer_duration)
        sr = SimulationRunner(sim, pl)

        def run_fn() -> Dict[str, Any]:
            rep = sr.run()
            assert rep.succeeded, rep.error_message
            mres = eng.compute_metric_results(history=sim.history, scenario=sc)
            sc_dict = {m: float(st.metric_score) for m, sl in mres.items() for st in (sl or [])[:1] if getattr(st, "metric_score", None) is not None}
            sc_dict["score"] = runner.compute_interplan_score(sc.scenario_type, sc_dict)
            return sc_dict

        traces, mets = _trace_closed_loop(sim, pl, run_fn)
        assert abs(mets["score"] - exp) < 0.5, f"iP {sc_name}/{pname}: got {mets['score']:.2f}, expected {exp:.2f}"
        res_pair[pname] = {"traces": traces, "metrics": mets}
    return {"label": f"interPlan `{sc_name}` ({sc.scenario_type})", "var_b": var_b, **res_pair}


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------
def _fmt_stat(n: int, med: float, q25: float, q75: float, lo: float, hi: float) -> str:
    if n == 0 or np.isnan(med):
        return "0 | — | — | —"
    return f"{n} | **{med:+.3f}** `[{q25:+.3f}, {q75:+.3f}]` | `[{lo:+.3f}, {hi:+.3f}]`"


def _render_check1(df1: pd.DataFrame, lines: List[str]) -> None:
    lines += [
        "## Check 1: Intrinsic DiT Directional Responsiveness (Same Trajectory Branch 0, Same State, Isotropic Norm)",
        "",
        f"- Snapshots: **{df1.groupby(['scenario_name', 'tick']).ngroups}** (`16` interPlan × 4 ticks + `8` Val14 × 4 ticks), verified DPM-Solver++ custom loop match `< 1e-5` and isotropic normalizer `std_x == std_y == 20.0`.",
        "",
    ]
    def _tbl(sub: pd.DataFrame, title: str, by_cols: List[str]) -> None:
        lines.append(f"### {title}")
        lines.append("")
        hdr = " | ".join(by_cols)
        lines.append(f"| {hdr} | N | 1-step `eta_par` Med `[IQR]` | LOLO | Final(10) `eta_par` Med `[IQR]` | LOLO | 1s `eta_perp` Med | Fin `eta_perp` Med | Fin norm ratio |")
        lines.append("|" + "---|" * (len(by_cols) + 8))
        for keys, g in sub.groupby(by_cols, sort=False):
            ktup = keys if isinstance(keys, tuple) else (keys,)
            kstr = " | ".join(f"`{k}`" for k in ktup)
            n1, m1, q1a, q1b, l1a, l1b = _dist_summary(g["eta_par_1s"].to_numpy(), g["log_name"].to_numpy(), g["scenario_name"].to_numpy())
            _, mf, qfa, qfb, lfa, lfb = _dist_summary(g["eta_par_fin"].to_numpy(), g["log_name"].to_numpy(), g["scenario_name"].to_numpy())
            p1 = float(g["eta_perp_1s"].median())
            pf = float(g["eta_perp_fin"].median())
            nr = float(g["norm_rat_fin"].median())
            lines.append(
                f"| {kstr} | {n1} | **{m1:+.3f}** `[{q1a:+.3f}, {q1b:+.3f}]` | `[{l1a:+.3f}, {l1b:+.3f}]` | "
                f"**{mf:+.3f}** `[{qfa:+.3f}, {qfb:+.3f}]` | `[{lfa:+.3f}, {lfb:+.3f}]` | {p1:+.3f} | {pf:+.3f} | {nr:.3f} |"
            )
        lines.append("")

    _tbl(df1[(df1["inject_mode"] == "state_alpha") & (df1["use_hdg"] == 0) & (df1["amp_m"] < 3.0)],
         "1A. `state_alpha` (xy_only, A=2.0m, matched `alpha_t * dx0`) by Step & Direction", ["step_s", "direction"])
    _tbl(df1[(df1["inject_mode"] == "state_fixed") & (df1["use_hdg"] == 0)],
         "1B. `state_fixed` (xy_only, A=2.0m directly in `x_t` without `alpha_t` scaling) by Step & Direction", ["step_s", "direction"])
    _tbl(df1[(df1["inject_mode"] == "state_alpha") & (df1["step_s"].isin([5, 7]))],
         "1C/1D. Sensitivity at `s in {5, 7}`: `A=2m vs 4m` and `xy_only vs xy_plus_hdg`", ["amp_m", "use_hdg", "step_s", "axis"])
    _tbl(df1[df1["inject_mode"] == "x0_inject"],
         "1E. `x0_inject` (modify `model_prev[-1]`, next-step & step-10 unguided continuation)", ["step_s", "direction"])
    _tbl(df1[(df1["inject_mode"] == "state_alpha") & (df1["use_hdg"] == 0) & (df1["amp_m"] < 3.0) & (df1["step_s"].isin([5, 7]))],
         "1F. Domain & Motion Stratification (`s in {5, 7}`, `state_alpha`, `A=2m`)", ["domain", "moving", "axis"])


def _render_check2(items: List[Dict[str, Any]], lines: List[str]) -> None:
    lines += ["## Check 2: Paired Closed-Loop Failure Attribution (`hcd_full` vs. Regressed Variants)", ""]
    for it in items:
        vb = it["var_b"]
        da, db = it["hcd_full"], it[vb]
        ta, tb = pd.DataFrame(da["traces"]), pd.DataFrame(db["traces"])
        ma, mb = da["metrics"], db["metrics"]
        mkeys = [k for k in ("no_ego_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_is_comfortable", "ego_progress_along_expert_route") if k in ma]
        lines.append(f"### {it['label']} — `hcd_full` **{ma['score']:.2f}** vs `{vb}` **{mb['score']:.2f}**")
        lines.append("")
        lines.append(
            "- Metrics A1 vs Var: " + ", ".join(f"`{k[:10]}`={ma[k]:.2f}→{mb[k]:.2f}" for k in mkeys)
            + f" | Ticks: {len(ta)} vs {len(tb)}"
        )
        n = min(len(ta), len(tb))
        m_a, m_b = ta.iloc[:n], tb.iloc[:n]
        e4_gap = np.hypot(m_a["rk_e4x"] - m_b["rk_e4x"], m_a["rk_e4y"] - m_b["rk_e4y"])
        pose_gap = np.hypot(m_a["x"] - m_b["x"], m_a["y"] - m_b["y"])
        plan_div = np.where((m_a["sel"].to_numpy() != m_b["sel"].to_numpy()) | (e4_gap.to_numpy() > 0.10) | (m_a["r0_int"].to_numpy() != m_b["r0_int"].to_numpy()))[0]
        pose_div = np.where(pose_gap.to_numpy() > 0.25)[0]
        t_dp = int(plan_div[0]) if len(plan_div) else -1
        t_dx = int(pose_div[0]) if len(pose_div) else -1
        fail_cands = np.where((tb["rk_dac"].to_numpy() > 0.05) | (tb["rk_dy"].to_numpy() > 0.05) | (tb["min_dist"].to_numpy() < 0.8))[0]
        t_fail = int(tb["min_dist"].idxmin()) if mb.get("no_ego_at_fault_collisions", 1.0) < 1.0 else (int(fail_cands[0]) if len(fail_cands) else int(tb["rk_dac"].idxmax()))
        lines.append(
            f"- First plan divergence `t_div_plan = {t_dp}`, first pose divergence `t_div_pose = {t_dx}`, key failure/hazard tick `t_fail = {t_fail}` "
            f"(min_dist={tb['min_dist'].min():.2f}m, max_rk_dac={tb['rk_dac'].max():.2f}m, A1 vs Var `nbr_std_max` med={ta['nbr_std_max'].median():.2f}→{tb['nbr_std_max'].median():.2f} max={tb['nbr_std_max'].max():.2f})."
        )
        lines.append("")
        lines.append("| tick | A1 `sel`/`sup`/`esaf`/`blk` | Var `sel`/`sup`/`esaf`/`blk` | A1 `v`/`r0_int`/`rk_l2` | Var `v`/`r0_int`/`rk_l2` | Var `nbr_std` max | Var `hcdp` | Var `rk_dac`/`rk_dy` | Var `min_dist` | `pose_gap` |")
        lines.append("|---:|---|---|---|---:|---:|---:|---|---:|---:|")
        show_ticks = sorted(set(list(range(max(0, t_dp - 1), min(n, t_dp + 6))) + list(range(max(0, t_fail - 3), min(n, t_fail + 2)))))[:14]
        for tk in show_ticks:
            ra = ta.iloc[tk]
            rb = tb.iloc[tk]
            pg = float(np.hypot(ra["x"] - rb["x"], ra["y"] - rb["y"]))
            lines.append(
                f"| {tk} | `{ra['sel']}/{ra['sup']}/{ra['esaf']}/{ra['blk']}` | `{rb['sel']}/{rb['sup']}/{rb['esaf']}/{rb['blk']}` | "
                f"{ra['v']:.1f}/{ra['r0_int']}/{ra['r0_l2']:.2f}→{ra['rk_l2']:.2f} | {rb['v']:.1f}/{rb['r0_int']}/{rb['r0_l2']:.2f}→{rb['rk_l2']:.2f} | "
                f"{rb['nbr_std_max']:.2f} | {rb['hcdp']} | {rb['rk_dac']:.2f}/{rb['rk_dy']:.2f} | {rb['min_dist']:.2f} | {pg:.2f} |"
            )
        lines.append("")


def _render_check3(df3: pd.DataFrame, q3_existing: pd.DataFrame, lines: List[str]) -> None:
    lines += [
        "## Check 3: Adaptive Guidance Validity (Pure Deviation vs. Pillar 1+3 Necessity × Feasibility)",
        "",
        f"- Live branch-snapshot pairs (`k in 1..3`, 96 snapshots across 16 interPlan + 8 Val14): **{len(df3)}** (`Pos={int((df3['gt_class']=='Pos').sum())}`, `Neg-A (Nom OK)={int((df3['gt_class']=='Neg-A').sum())}`, `Neg-B (Branch Infeas)={int((df3['gt_class']=='Neg-B').sum())}`)",
        "",
        "### Distribution Across Ground-Truth Classes (Medians `[IQR]`)",
        "",
        "| Signal | `Pos` (Needed & Feas) | `Neg-A` (Nominal Already OK) | `Neg-B` (Branch Infeasible) | AUROC `Pos vs Neg-A` | AUROC `Pos vs All Neg` | FPR(Neg-A) @85%TPR | FPR(Neg-B) @85%TPR |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    y_vs_a = (df3["gt_class"] == "Pos").to_numpy()
    sub_va = df3[df3["gt_class"].isin(["Pos", "Neg-A"])]
    pos_df = df3[df3["gt_class"] == "Pos"]
    na_df = df3[df3["gt_class"] == "Neg-A"]
    nb_df = df3[df3["gt_class"] == "Neg-B"]
    for sig in ("dev_l2_4s", "dev_lat_4s", "one_minus_rho", "score_p13"):
        p_v, a_v, b_v = pos_df[sig].to_numpy(), na_df[sig].to_numpy(), nb_df[sig].to_numpy()
        auc_a = _auroc((sub_va["gt_class"] == "Pos").to_numpy(), sub_va[sig].to_numpy())
        auc_all = _auroc(y_vs_a, df3[sig].to_numpy())
        fp_a = _fpr_at_tpr(p_v, a_v, 0.85)
        fp_b = _fpr_at_tpr(p_v, b_v, 0.85)
        lines.append(
            f"| `{sig}` | **{np.nanmedian(p_v):.3f}** `[{np.nanquantile(p_v,0.25):.3f}, {np.nanquantile(p_v,0.75):.3f}]` | "
            f"{np.nanmedian(a_v):.3f} `[{np.nanquantile(a_v,0.25):.3f}, {np.nanquantile(a_v,0.75):.3f}]` | "
            f"{np.nanmedian(b_v):.3f} `[{np.nanquantile(b_v,0.25):.3f}, {np.nanquantile(b_v,0.75):.3f}]` | "
            f"**{auc_a:.3f}** | **{auc_all:.3f}** | {100*fp_a:.1f}% | {100*fp_b:.1f}% |"
        )
    lines.append("")
    # Complementary summary on existing 145-snapshot probe CSV
    unc = q3_existing[q3_existing["arm"] == "uncond_init"].copy()
    if not unc.empty:
        unc["neg_a"] = 1 - unc["sup_active_live"].astype(int)
        lines += [
            f"### Cross-Check on Existing 145-Snapshot InterPlan Probe (`outputs/mechanism_probe/q3_pipeline_h4.csv`, `uncond_init` `N={len(unc)}` branch-ticks)",
            f"- `sup_active_live == 0` (Nominal OK ticks): `{int(unc['neg_a'].sum())}/{len(unc)}` (`{100*unc['neg_a'].mean():.1f}%`); `valid == 0` or `cbf_feasible == 0` among `sup==1`: `{int(((unc['sup_active_live']==1) & ((unc['valid']==0) | (unc['cbf_feasible']==0))).sum())}`.",
            "",
        ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=Path, default=Path("outputs/mechanism_probe/checks_123_report.md"))
    parser.add_argument("--only", type=str, default="1,2,3")
    args = parser.parse_args()

    t0 = time.perf_counter()
    only = {x.strip() for x in args.only.split(",")}
    ws = Path("/Users/nhatcuong/nuplan_workspace")
    ip_data = ws / "dataset/interplan_db"
    val_db_dir = ws / "dataset/nuplan_val14_90_dbs"
    maps_root = ws / "dataset/maps/nuplan-maps-v1.0"
    ckpt_dir = ws / "checkpoints/diffusion_planner"

    mp_ctx = mp.get_context("spawn")
    c1_rows: List[Dict[str, Any]] = []
    c3_rows: List[Dict[str, Any]] = []
    c2_items: List[Dict[str, Any]] = []

    if "1" in only or "3" in only:
        ip_16 = _select_16_interplan(Path("outputs/interplan80_dhcd_A1/interplan_hcd_full.csv"))
        with cf.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp_ctx,
            initializer=runner._init_worker,
            initargs=(str(ip_data), str(maps_root), str(ckpt_dir), str(args.out.parent / "_tmp_ip"), "interplan10", args.device, 42),
        ) as pool:
            for r1, r3 in pool.map(_ip_check13_worker, [(n, i) for i, n in enumerate(ip_16)]):
                c1_rows.extend(r1)
                c3_rows.extend(r3)
        print(f"[Checks 1&3] interPlan 16 done in {time.perf_counter()-t0:.1f}s ({len(c1_rows)} c1, {len(c3_rows)} c3)", flush=True)

        t1 = time.perf_counter()
        with cf.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp_ctx,
            initializer=_init_val_worker,
            initargs=(str(val_db_dir), str(maps_root), str(ckpt_dir), args.device),
        ) as pool:
            for r1, r3 in pool.map(_run_val_check13_worker, VAL14_SCENARIOS):
                c1_rows.extend(r1)
                c3_rows.extend(r3)
        print(f"[Checks 1&3] Val14 8 done in {time.perf_counter()-t1:.1f}s ({len(c1_rows)} c1, {len(c3_rows)} c3)", flush=True)

    if "2" in only:
        t2 = time.perf_counter()
        with cf.ProcessPoolExecutor(
            max_workers=min(args.workers, 3), mp_context=mp_ctx,
            initializer=_init_val_worker,
            initargs=(str(val_db_dir), str(maps_root), str(ckpt_dir), args.device),
        ) as pool:
            c2_items.extend(pool.map(_check2_val_worker, [v for v in VAL14_SCENARIOS if v[3] == "regressed"]))
        with cf.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp_ctx,
            initializer=runner._init_worker,
            initargs=(str(ip_data), str(maps_root), str(ckpt_dir), str(args.out.parent / "_tmp_ip2"), "interplan10", args.device, 42),
        ) as pool:
            c2_items.extend(pool.map(_check2_ip_worker, INTERPLAN_CHECK2))
        print(f"[Check 2] 7 paired closed-loop replays done in {time.perf_counter()-t2:.1f}s", flush=True)

    lines = [
        "# Pre-Design Verification Report: Checks 1, 2, and 3",
        "",
        f"Generated in {time.perf_counter()-t0:.1f}s with zero edits to `hcd/` or `tests/`.",
        "",
    ]
    if c1_rows:
        _render_check1(pd.DataFrame(c1_rows), lines)
    if c2_items:
        _render_check2(c2_items, lines)
    if c3_rows:
        q3_ex = pd.read_csv("outputs/mechanism_probe/q3_pipeline_h4.csv")
        _render_check3(pd.DataFrame(c3_rows), q3_ex, lines)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    import shutil
    for tmp_sub in ("_tmp_ip", "_tmp_ip2"):
        shutil.rmtree(args.out.parent / tmp_sub, ignore_errors=True)
    print(f"Wrote {args.out} ({len(lines)} lines) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
