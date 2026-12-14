"""Phase 2 Controlled Mechanistic Probe (Multi-Token, Validity-Verified).

Zero edits to `hcd/`. Evaluates 29 stratified interPlan scenarios (15 LT across 7
tokens/5 logs + 14 pure Traffic Goal-LC across all 7 source tokens/6 logs) across
18 counterfactual arms sharing identical frozen `(encoder_outputs, norm_inputs, corridors,
obstacles, step_seed, xT)` to test H1-H4 and compare isolated Phase 3 mechanisms.
"""
from __future__ import annotations

import argparse
import dataclasses
import shutil
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from diffusion_planner.model.diffusion_utils import dpm_solver_pytorch as dpm
from hcd.diffusion import hcd_planner as planner
from hcd.diffusion.homotopy_sampler import _lateral_only_homotopy_project, check_homotopy_consistency
from hcd.eval import interplan_runner as runner
from hcd.homotopy.corridors import _frenet_project
from hcd.safety.contingent_cbf import _build_diffusion_nbr_disks, _evaluate_barriers
from scripts.measure_corridor_coverage import WindowComplete, blocker, side

warnings.filterwarnings("ignore")

SNAP_TICKS = (5, 20, 35, 50, 65)
MAX_TICKS = 67

# (arm_name, mode, active_steps, const_gamma, hcdp_mode)
ARMS: Tuple[Tuple[str, str, Tuple[int, ...], float, str], ...] = (
    ("uncond_init", "none", (), 0.0, "none"),
    ("a1_no_hcdp", "a1", tuple(range(10)), 0.0, "none"),
    ("p3_sched_alpha", "alpha", tuple(range(10)), 0.0, "a1"),
    ("q1_early", "const", (0, 1, 2), 0.65, "none"),
    ("q1_mid_hi", "const", (3, 4, 5), 0.65, "none"),
    ("q1_mid_lo", "const", (5, 6, 7), 0.65, "none"),
    ("q1_late", "const", (7, 8, 9), 0.65, "none"),
    ("q2_cut2", "a1", (0, 1, 2), 0.0, "none"),
    ("q2_cut4", "a1", (0, 1, 2, 3, 4), 0.0, "none"),
    ("q2_cut6", "a1", (0, 1, 2, 3, 4, 5, 6), 0.0, "none"),
    ("q2_cut8", "a1", (0, 1, 2, 3, 4, 5, 6, 7, 8), 0.0, "none"),
    ("q2_imp2", "const", (2,), 0.85, "none"),
    ("q2_imp5", "const", (5,), 0.85, "none"),
    ("q2_imp7", "const", (7,), 0.85, "none"),
    ("q2_imp9", "const", (9,), 0.85, "none"),
    ("q2_const50", "const", tuple(range(10)), 0.50, "none"),
    ("q2_const80", "const", tuple(range(10)), 0.80, "none"),
    ("q2_const95", "const", tuple(range(10)), 0.95, "none"),
)


def select_stratified_scenarios(manifest_path: Path) -> List[str]:
    """Select 15 LT (3/type, round-robin logs) + 14 Traffic Goal-LC (2/token across all 7 tokens)."""
    m = pd.read_csv(manifest_path).copy()
    m["token"] = m["scenario_name"].str[:16]
    picked: List[str] = []

    lt = m[~m["scenario_type"].str.endswith("traffic_density")]
    for _, sub in lt.groupby("scenario_type"):
        sub = sub.sort_values(["log_name", "scenario_name"])
        seen_logs: Set[str] = set()
        chosen: List[str] = []
        for _, r in sub.iterrows():
            if r["log_name"] not in seen_logs and len(chosen) < 3:
                chosen.append(str(r["scenario_name"]))
                seen_logs.add(str(r["log_name"]))
        for _, r in sub.iterrows():
            if str(r["scenario_name"]) not in chosen and len(chosen) < 3:
                chosen.append(str(r["scenario_name"]))
        picked.extend(chosen)

    tr_rt = m[m["scenario_type"].str.endswith("traffic_density") & (m["diag_evt_route"] > 0.05)]
    for _, sub in tr_rt.groupby("token"):
        sub = sub.sort_values(["scenario_type", "scenario_name"])
        seen_types: Set[str] = set()
        chosen = []
        for _, r in sub.iterrows():
            if r["scenario_type"] not in seen_types and len(chosen) < 2:
                chosen.append(str(r["scenario_name"]))
                seen_types.add(str(r["scenario_type"]))
        for _, r in sub.iterrows():
            if str(r["scenario_name"]) not in chosen and len(chosen) < 2:
                chosen.append(str(r["scenario_name"]))
        picked.extend(chosen)
    return sorted(picked)


class _ProbeWrapper(torch.nn.Module):
    """Instrumented guidance wrapper recording exact pre/post-guidance states at all 11 steps."""

    def __init__(
        self,
        dit: torch.nn.Module,
        noise_schedule: dpm.NoiseScheduleVP,
        state_normalizer: Any,
        target_ego_norm: torch.Tensor,
        ref_ego_phys: np.ndarray,
        lambdas: torch.Tensor,
        schedule_mode: str,
        active_steps: Set[int],
        const_gamma: float,
        hcdp_mode: str = "none",
        obstacle_xyr_ego: Optional[np.ndarray] = None,
        ped_xy_ego: Optional[np.ndarray] = None,
        corridors: Optional[List[Any]] = None,
        t_off: float = 0.003,
        pos_only_weight: float = 0.85,
    ) -> None:
        super().__init__()
        self.dit = dit
        self.model_type = dit.model_type
        self.noise_schedule = noise_schedule
        self.state_normalizer = state_normalizer
        self.target_ego_norm = target_ego_norm
        self.ref_ego_phys = ref_ego_phys
        self.lambdas = lambdas
        self.schedule_mode = schedule_mode
        self.active_steps = set(active_steps)
        self.const_gamma = float(const_gamma)
        self.hcdp_mode = hcdp_mode
        self.obstacle_xyr_ego = obstacle_xyr_ego
        self.ped_xy_ego = ped_xy_ego
        self.corridors = corridors or []
        self.lane_cl_ego = self.corridors[0].centerline_ego if self.corridors else None
        self.t_off = float(t_off)
        self.pos_only_weight = float(pos_only_weight)
        self.step_idx = 0
        self.records: List[Dict[str, Any]] = []

    def _apply_terminal_hcdp(
        self, x_4: torch.Tensor, out_4: torch.Tensor, out_phys: np.ndarray, mode: str
    ) -> torch.Tensor:
        if mode == "none":
            return out_4
        out_4 = out_4.clone()
        k_dim, p_dim, t_plus_1, _ = out_4.shape
        lam = self.lambdas.to(out_4.device)
        ego_tgt = self.target_ego_norm[:, 1:, :].to(out_4.device)
        nom_phys = out_phys[0]
        for k in range(k_dim):
            lk = float(lam[k].item())
            if lk <= 0.0:
                continue
            c = self.corridors[k]
            consistent = check_homotopy_consistency(
                pred_xy_ego=out_phys[k],
                ref_xy_ego=self.ref_ego_phys[k],
                nom_xy_ego=nom_phys,
                obstacle_xyr_ego=self.obstacle_xyr_ego,
                ped_xy_ego=self.ped_xy_ego,
            )
            in_lat_scope = (k >= 2 and c.valid) if mode == "unified" else (k >= 2 and c.blocked_ahead and c.valid)
            is_bypass = bool(in_lat_scope and self.lane_cl_ego is not None and self.lane_cl_ego.shape[0] >= 2)
            if is_bypass:
                h_lat = min(60, out_phys.shape[1], self.ref_ego_phys.shape[1])
                s_ref, d_ref = _frenet_project(self.ref_ego_phys[k, :h_lat], self.lane_cl_ego)
                s_pred, d_pred = _frenet_project(out_phys[k, :h_lat], self.lane_cl_ego)
                d_tgt = np.interp(s_pred, np.maximum.accumulate(s_ref), d_ref)
                denom = float(d_tgt @ d_tgt)
                rms_tgt = float(np.sqrt(denom / max(len(d_tgt), 1)))
                rho_lat = float(np.clip((d_pred @ d_tgt) / (denom + 1e-6), 0.0, 1.0)) if denom > 1.0 else 1.0
                if (not consistent) or (rms_tgt >= 1.2 and rho_lat < 0.45):
                    proj = _lateral_only_homotopy_project(
                        out_phys[k], self.ref_ego_phys[k], self.lane_cl_ego, rho_lat=min(rho_lat, 0.35)
                    )
                    dummy_1 = torch.zeros((1, p_dim, t_plus_1, 4), dtype=out_4.dtype, device=out_4.device)
                    dummy_1[0, 0, 0, 2] = 1.0
                    dummy_1[0, 0, 1:, :] = torch.from_numpy(proj.astype(np.float32)).to(out_4.device)
                    out_4[k, 0, 1:, :] = self.state_normalizer(dummy_1)[0, 0, 1:, :]
            elif not consistent:
                w_hold = lk / (lk + 2.5)
                ego_anc = 0.65 * x_4[k, 0, 1:, :] + 0.35 * ego_tgt[k]
                out_4[k, 0, 1:, :2] = (1.0 - w_hold) * out_4[k, 0, 1:, :2] + w_hold * ego_anc[:, :2]
                out_4[k, 0, 1:, 2:] = (1.0 - w_hold * 0.7) * out_4[k, 0, 1:, 2:] + (w_hold * 0.7) * ego_anc[:, 2:]
        return out_4

    def forward(self, x: torch.Tensor, t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        out = self.dit(x, t, **kwargs)
        k_dim, p_dim, d_dim = out.shape
        t_plus_1 = d_dim // 4
        t_val = t[:1]
        alpha_t = float(self.noise_schedule.marginal_alpha(t_val).item())
        sigma_t = float(self.noise_schedule.marginal_std(t_val).item())
        t_scalar = float(t_val.item())

        x_4 = x.reshape(k_dim, p_dim, t_plus_1, 4)
        out_4 = out.reshape(k_dim, p_dim, t_plus_1, 4).clone()
        x_in_norm = x_4[:, 0, 1:, :2].detach().cpu().numpy().astype(np.float64)
        raw_phys = self.state_normalizer.inverse(out_4)[:, 0, 1:, :2].detach().cpu().numpy().astype(np.float64)

        idx = self.step_idx
        self.step_idx += 1

        if t_scalar < self.t_off:
            out_4 = self._apply_terminal_hcdp(x_4, out_4, raw_phys, self.hcdp_mode)
        elif self.schedule_mode != "none" and idx in self.active_steps:
            lam = self.lambdas.to(out.device)
            if self.schedule_mode == "a1":
                sig_sqrt = float(np.sqrt(max(sigma_t, 1e-6)))
                gamma = (lam * sig_sqrt) / (lam * sig_sqrt + 1.0)
            elif self.schedule_mode == "alpha":
                gamma = (lam * alpha_t) / (lam * alpha_t + 1.0)
            elif self.schedule_mode == "const":
                gamma = torch.where(lam > 0.0, torch.full_like(lam, self.const_gamma), torch.zeros_like(lam))
            else:
                raise ValueError(f"Unknown schedule_mode: {self.schedule_mode}")
            g = gamma.view(k_dim, 1, 1)
            ego_tgt = self.target_ego_norm[:, 1:, :].to(out.device)
            out_4[:, 0, 1:, :2] = (1.0 - g) * out_4[:, 0, 1:, :2] + g * ego_tgt[..., :2]
            g_hdg = g * self.pos_only_weight
            out_4[:, 0, 1:, 2:] = (1.0 - g_hdg) * out_4[:, 0, 1:, 2:] + g_hdg * ego_tgt[..., 2:]

        out_phys = self.state_normalizer.inverse(out_4)[:, 0, 1:, :2].detach().cpu().numpy().astype(np.float64)
        self.records.append(
            {
                "step_idx": idx,
                "t_scalar": t_scalar,
                "alpha_t": alpha_t,
                "sigma_t": sigma_t,
                "x_in_norm": x_in_norm,
                "raw_phys": raw_phys,
                "out_phys": out_phys,
            }
        )
        return out_4.reshape(k_dim, p_dim, d_dim)


def _run_arm(
    kw: Dict[str, Any],
    schedule_mode: str,
    active_steps: Tuple[int, ...],
    const_gamma: float,
    hcdp_mode: str,
) -> Dict[str, Any]:
    dec = getattr(kw["decoder"], "decoder", kw["decoder"])
    corridors = kw["corridors"]
    k_dim = len(corridors)
    device = kw["encoder_outputs"]["encoding"].device

    enc_k = {"encoding": kw["encoder_outputs"]["encoding"].repeat(k_dim, 1, 1)}
    in_k = {
        k: v.repeat(k_dim, *([1] * (v.ndim - 1))) if torch.is_tensor(v) else v
        for k, v in kw["norm_inputs"].items()
    }
    ego_current = in_k["ego_current_state"][:, None, :4]
    pn = dec._predicted_neighbor_num
    neighbors_current = in_k["neighbor_agents_past"][:, :pn, -1, :4]
    neighbor_current_mask = torch.sum(torch.ne(neighbors_current[..., :4], 0), dim=-1) == 0
    current_states = torch.cat([ego_current, neighbors_current], dim=1)
    p_dim = 1 + pn
    t_len = dec._future_len

    ref_ego_np = np.stack([c.reference_ego[:t_len] for c in corridors], axis=0)
    ego0_np = np.zeros((k_dim, 1, 4), dtype=np.float32)
    ego0_np[:, 0, 2] = 1.0
    ref_full_np = np.concatenate([ego0_np, ref_ego_np.astype(np.float32)], axis=1)
    dummy_all = torch.zeros((k_dim, p_dim, 1 + t_len, 4), dtype=torch.float32, device=device)
    dummy_all[:, 0, :, :] = torch.from_numpy(ref_full_np).to(device)
    target_ego_norm = dec._state_normalizer(dummy_all)[:, 0, :, :]

    seed = kw.get("seed")
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        noise = torch.randn((k_dim, p_dim, t_len, 4), generator=gen, device=device) * 0.5
    else:
        noise = torch.randn((k_dim, p_dim, t_len, 4), device=device) * 0.5

    warm_alpha = float(kw.get("warm_start_alpha", 0.25))
    for k, c in enumerate(corridors):
        if c.guidance_strength > 0.0 and warm_alpha > 0.0:
            w = float(min(warm_alpha, 0.45))
            noise[k, 0] = (1.0 - w) * noise[k, 0] + w * target_ego_norm[k, 1:]

    x_t = torch.cat([current_states[:, :, None, :], noise], dim=2).reshape(k_dim, p_dim, -1)

    def initial_state_constraint(xt: torch.Tensor, t: torch.Tensor, step: int) -> torch.Tensor:
        xt = xt.reshape(k_dim, p_dim, -1, 4)
        xt[:, :, 0, :] = current_states
        return xt.reshape(k_dim, p_dim, -1)

    noise_schedule = dpm.NoiseScheduleVP(schedule="linear")
    lambdas = torch.tensor([float(c.guidance_strength) for c in corridors], dtype=torch.float32, device=device)
    wrapper = _ProbeWrapper(
        dit=dec.dit,
        noise_schedule=noise_schedule,
        state_normalizer=dec._state_normalizer,
        target_ego_norm=target_ego_norm,
        ref_ego_phys=ref_ego_np[:, :, :2],
        lambdas=lambdas,
        schedule_mode=schedule_mode,
        active_steps=set(active_steps),
        const_gamma=const_gamma,
        hcdp_mode=hcdp_mode,
        obstacle_xyr_ego=kw.get("obstacle_xyr_ego"),
        ped_xy_ego=kw.get("ped_xy_ego"),
        corridors=corridors,
    )
    other_params = {
        "cross_c": enc_k["encoding"],
        "route_lanes": in_k["route_lanes"],
        "neighbor_current_mask": neighbor_current_mask,
    }
    with torch.no_grad():
        model_fn = dpm.model_wrapper(
            wrapper,
            noise_schedule,
            model_type=dec.dit.model_type,
            model_kwargs=other_params,
            guidance_type="uncond",
        )
        solver = dpm.DPM_Solver(
            model_fn,
            noise_schedule,
            algorithm_type="dpmsolver++",
            correcting_xt_fn=initial_state_constraint,
        )
        x0 = solver.sample(
            x_t,
            steps=int(kw.get("diffusion_steps", 10)),
            order=2,
            skip_type="logSNR",
            method="multistep",
            denoise_to_zero=True,
        )
        preds = dec._state_normalizer.inverse(x0.reshape(k_dim, p_dim, -1, 4))[:, :, 1:]

    preds_np = preds.detach().cpu().numpy().astype(np.float64)
    ego_std = dec._state_normalizer.std[0, 0, :2].detach().cpu().numpy().astype(np.float64)
    assert len(wrapper.records) == 11, f"Expected 11 DPM steps, got {len(wrapper.records)}"
    return {
        "records": wrapper.records,
        "ego_final": preds_np[:, 0, :, :],
        "nbr_final": preds_np[:, 1:, :, :],
        "ego_std_xy": ego_std,
    }


def _active_ped_min_x(ped_xy: Optional[np.ndarray]) -> Optional[float]:
    if ped_xy is None or len(ped_xy) == 0:
        return None
    mask = (ped_xy[:, 0] >= 0.5) & (ped_xy[:, 0] <= 30.0) & (np.abs(ped_xy[:, 1]) <= 5.5)
    return float(np.min(ped_xy[mask, 0])) if np.any(mask) else None


def _lane_frames(lane: np.ndarray, pts_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if lane.shape[0] < 2:
        n = len(pts_xy)
        return pts_xy[:, 0], pts_xy[:, 1], np.tile([1.0, 0.0], (n, 1)), np.tile([0.0, 1.0], (n, 1))
    s, d = _frenet_project(pts_xy, lane)
    diffs = np.diff(lane, axis=0)
    seg = np.maximum(np.hypot(diffs[:, 0], diffs[:, 1]), 1e-6)
    s_cl = np.concatenate([[0.0], np.cumsum(seg)])
    tang = np.vstack([diffs / seg[:, None], (diffs[-1] / seg[-1])[None, :]])
    tx = np.interp(s, s_cl, tang[:, 0])
    ty = np.interp(s, s_cl, tang[:, 1])
    nrm = np.maximum(np.hypot(tx, ty), 1e-6)
    tx /= nrm
    ty /= nrm
    return s, d, np.stack([tx, ty], axis=-1), np.stack([-ty, tx], axis=-1)


def _lane_bin(path: np.ndarray, lane: np.ndarray) -> int:
    idx = min(39, len(path) - 1)
    lat = float(_frenet_project(path[idx : idx + 1, :2], lane)[1][0]) if len(lane) >= 2 else float(path[idx, 1])
    if lat >= 1.75:
        return 1
    if lat <= -1.75:
        return -1
    return 0


def _goal_lc_functional(path: np.ndarray, lane: np.ndarray, corridor: Any, goal_dirs: Set[int]) -> bool:
    if not goal_dirs or _lane_bin(path, lane) not in goal_dirs:
        return False
    tgt_cl = corridor.centerline_ego
    if tgt_cl.shape[0] < 2 or path.shape[1] < 4:
        return True
    idx = min(39, len(path) - 1)
    _, _, t_vec, _ = _lane_frames(tgt_cl, path[idx : idx + 1, :2])
    dot = float(np.clip(path[idx, 2] * t_vec[0, 0] + path[idx, 3] * t_vec[0, 1], -1.0, 1.0))
    return float(np.arccos(dot)) < np.deg2rad(25.0)


def _is_functional_maneuver(
    path: np.ndarray,
    k: int,
    corridors: List[Any],
    target: Optional[Tuple[float, float, float]],
    ped_x: Optional[float],
    goal_dirs: Set[int],
    is_traffic_type: bool,
) -> Tuple[int, str]:
    lane = corridors[0].centerline_ego
    if target is not None:
        return int(side(path, lane, target) != 0), "static"
    if is_traffic_type and (not corridors[0].blocked_ahead) and (not corridors[0].has_static_structure) and goal_dirs:
        return int(_goal_lc_functional(path, lane, corridors[k], goal_dirs)), "goal_lc"
    if ped_x is not None:
        h = min(45, len(path))
        return int(h >= 2 and float(np.max(path[:h, 0])) < (ped_x - 1.5)), "ped_yield"
    return 0, "other"


def _exact_select(
    corridors: List[Any],
    results: List[Any],
    ego_trajs: np.ndarray,
    ego_state: Any,
    pre_prev_mode: int,
    pre_stall_steps: int,
    pre_sup_hold: int,
    hcfg: Any,
) -> Tuple[int, np.ndarray, int]:
    """Replicate `hcd_planner.py` lines 360-445 selection logic verbatim."""
    c0, r0 = corridors[0], results[0]
    nom_blocked = c0.blocked_ahead
    nom_goal_ok = c0.is_goal_connected
    v0_cur = float(ego_state.dynamic_car_state.speed)
    b0_prog_4s = float(np.linalg.norm(ego_trajs[0, 39, :2]))
    stall_steps = pre_stall_steps
    if nom_blocked and (not c0.red_light_ahead) and (v0_cur < 0.6) and (b0_prog_4s < 4.0):
        stall_steps += 1
    elif (v0_cur > 1.0) or (b0_prog_4s > 6.0) or (not nom_blocked) or c0.red_light_ahead:
        stall_steps = 0

    evt_safety = bool(r0.intervened or ((r0.max_static_viol + r0.max_dyn_viol + r0.max_dac_viol) > 1e-4))
    evt_route = not nom_goal_ok
    evt_structure = bool(c0.has_static_structure)
    evt_deadlock = bool(nom_blocked and (not c0.red_light_ahead) and (stall_steps >= hcfg.stall_trigger_steps))
    evt_any = evt_safety or evt_route or evt_structure or evt_deadlock
    sup_active = (not hcfg.enable_supervisory_gate) or evt_any or (pre_sup_hold > 0 and pre_prev_mode != 0)
    k_dim = len(corridors)
    scores = np.zeros(k_dim, dtype=np.float64)
    if not sup_active:
        return 0, scores, 0

    for k in range(k_dim):
        c, r = corridors[k], results[k]
        prog = planner._route_progress_score(r.trajectory_ego, c)
        s = (
            -hcfg.w_coll * (r.max_static_viol + r.max_dyn_viol)
            - hcfg.w_dac * r.max_dac_viol
            + hcfg.w_prog * prog
            - hcfg.w_int * r.intervention_l2
            - hcfg.w_lat_shift * max(0.0, r.lat_shift_max - 0.5)
        )
        if r.min_dyn_clearance < 0.75:
            s -= hcfg.w_dyn_ttc * (0.75 - max(0.0, r.min_dyn_clearance))
        s -= hcfg.w_brake * r.braking_applied
        if c.is_goal_connected:
            s += hcfg.w_goal_lane
        if k == 0 and (not nom_blocked) and nom_goal_ok:
            s += hcfg.w_nominal_prior
        if c.is_oncoming_overtake and (not nom_blocked):
            s -= hcfg.w_oncoming * 3.0
        elif c.is_oncoming_overtake:
            s -= 0.4
        if not c.valid:
            s -= 8.0
        if k == pre_prev_mode:
            s += hcfg.w_hysteresis
        scores[k] = s
    return int(np.argmax(scores)), scores, int(sup_active)


def _probe_snapshot(
    name: str,
    scenario_type: str,
    tick: int,
    sample_kw: Dict[str, Any],
    shield_kw_b0: Dict[str, Any],
    live_guided: np.ndarray,
    live_nbr: np.ndarray,
    shield: Any,
    pre_state: Tuple[int, int, int, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    corridors = sample_kw["corridors"]
    lane = corridors[0].centerline_ego
    obs = shield_kw_b0["obstacles"]
    target = blocker(lane, obs.static_disks)
    ped_xy = sample_kw.get("ped_xy_ego")
    ped_x = _active_ped_min_x(ped_xy)
    is_traffic_type = str(scenario_type).endswith("traffic_density")
    goal_dirs = {
        int(c.lane_shift_dir)
        for c in corridors[2:]
        if (not corridors[0].is_goal_connected) and c.valid and c.is_goal_connected and int(c.lane_shift_dir) != 0
    }
    goal_lc_needed = int(bool(goal_dirs))
    has_blocker = int(target is not None)
    has_ped = int(ped_x is not None)

    arm_outputs: Dict[str, Dict[str, Any]] = {}
    for arm_name, mode, steps, gamma, hcdp_mode in ARMS:
        arm_outputs[arm_name] = _run_arm(sample_kw, mode, steps, gamma, hcdp_mode)

    # Exact counterfactual solver prefix verification
    for s_cut in (2, 4, 6, 8):
        rec_cut = arm_outputs[f"q2_cut{s_cut}"]["records"][s_cut]
        rec_a1 = arm_outputs["a1_no_hcdp"]["records"][s_cut]
        np.testing.assert_allclose(rec_cut["x_in_norm"], rec_a1["x_in_norm"], atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(rec_cut["out_phys"], rec_a1["out_phys"], atol=1e-4, rtol=1e-4)

    # Construct exact live a1_full and isolated p3_term_unified via exact step-10 wrapper
    np.testing.assert_allclose(arm_outputs["a1_no_hcdp"]["ego_final"][0], live_guided[0], atol=1e-4, rtol=1e-4)
    rec_p3_term = _run_arm(sample_kw, "a1", tuple(range(10)), 0.0, "unified")
    np.testing.assert_allclose(rec_p3_term["records"][9]["out_phys"], arm_outputs["a1_no_hcdp"]["records"][9]["out_phys"], atol=1e-4)
    rec_a1_full = {
        "records": arm_outputs["a1_no_hcdp"]["records"],
        "ego_final": live_guided.copy(),
        "nbr_final": live_nbr.copy(),
    }

    uncond_rec = arm_outputs["uncond_init"]["records"]
    uncond_b0_s10 = uncond_rec[-1]["raw_phys"][0]
    s_nom4 = float(_frenet_project(uncond_b0_s10[39:40], lane)[0][0]) if lane.shape[0] >= 2 else float(uncond_b0_s10[39, 0])

    h_lat = 60
    ref_proj: Dict[int, Tuple[np.ndarray, np.ndarray, float, float]] = {}
    for k in range(1, len(corridors)):
        ref_xy = corridors[k].reference_ego[:, :2]
        if lane.shape[0] >= 2:
            sr, dr = _frenet_project(ref_xy[:h_lat], lane)
            sr4 = float(_frenet_project(ref_xy[39:40], lane)[0][0])
        else:
            sr, dr = ref_xy[:h_lat, 0], ref_xy[:h_lat, 1]
            sr4 = float(ref_xy[39, 0])
        ref_proj[k] = (np.maximum.accumulate(sr), dr, float(np.sqrt(np.mean(dr ** 2))), sr4)

    ego_std_xy = arm_outputs["uncond_init"]["ego_std_xy"]
    uncond_metrics: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for st in range(11):
        u_raw = uncond_rec[st]["raw_phys"]
        u_out = uncond_rec[st]["out_phys"]
        for k in range(1, len(corridors)):
            sr_mono, dr_sub, rms_tgt, sr4 = ref_proj[k]
            su_sub, du_sub, t_sub, n_sub = _lane_frames(lane, u_raw[k, :h_lat])
            su4 = float(_frenet_project(u_raw[k, 39:40], lane)[0][0]) if lane.shape[0] >= 2 else float(u_raw[k, 39, 0])
            if rms_tgt >= 0.5:
                dt_u = np.interp(su_sub, sr_mono, dr_sub)
                den_u = float(dt_u @ dt_u) + 1e-6
                rho_r_u = float((du_sub @ dt_u) / den_u)
                so_sub, do_sub, _, _ = _lane_frames(lane, u_out[k, :h_lat])
                dt_ou = np.interp(so_sub, sr_mono, dr_sub)
                rho_o_u = float((do_sub @ dt_ou) / (float(dt_ou @ dt_ou) + 1e-6))
            else:
                dt_u, den_u, rho_r_u, rho_o_u = dr_sub, 1.0, np.nan, np.nan
            yr = int(k == 1 and s_nom4 > 3.0 and (s_nom4 - sr4) >= 1.5)
            uncond_metrics[(st, k)] = {
                "t_sub": t_sub,
                "n_sub": n_sub,
                "dt_u": dt_u,
                "den_u": den_u,
                "rho_r_u": rho_r_u,
                "rho_o_u": rho_o_u,
                "rho_lon_u": float((s_nom4 - su4) / (s_nom4 - sr4)) if yr else np.nan,
                "x_in_norm_k": uncond_rec[st]["x_in_norm"][k, :h_lat],
            }

    q12_rows: List[Dict[str, Any]] = []
    all_q12_arms = list(ARMS) + [("p3_term_unified", "a1", tuple(range(10)), 0.0, "unified")]
    arm_map = dict(arm_outputs)
    arm_map["p3_term_unified"] = rec_p3_term
    for arm_name, _, _, _, _ in all_q12_arms:
        recs = arm_map[arm_name]["records"]
        for rec in recs:
            st = rec["step_idx"]
            alpha_t = rec["alpha_t"]
            for k in range(1, len(corridors)):
                c = corridors[k]
                if c.guidance_strength <= 0.0:
                    continue
                sr_mono, dr_sub, rms_tgt, sr4 = ref_proj[k]
                um = uncond_metrics[(st, k)]
                raw_k, out_k = rec["raw_phys"][k], rec["out_phys"][k]
                if lane.shape[0] >= 2:
                    s_rk, d_rk = _frenet_project(raw_k[:h_lat], lane)
                    s_ok, d_ok = _frenet_project(out_k[:h_lat], lane)
                    s_r4 = float(_frenet_project(raw_k[39:40], lane)[0][0])
                    s_o4 = float(_frenet_project(out_k[39:40], lane)[0][0])
                else:
                    s_rk, d_rk = raw_k[:h_lat, 0], raw_k[:h_lat, 1]
                    s_ok, d_ok = out_k[:h_lat, 0], out_k[:h_lat, 1]
                    s_r4, s_o4 = float(raw_k[39, 0]), float(out_k[39, 0])

                dx_in_phys = ((rec["x_in_norm"][k, :h_lat] - um["x_in_norm_k"]) / max(alpha_t, 1e-4)) * ego_std_xy[None, :]
                delta_d_in = np.sum(dx_in_phys * um["n_sub"], axis=-1)
                delta_s_in_4s = float(np.sum(dx_in_phys[39] * um["t_sub"][39]))

                if rms_tgt >= 0.5:
                    dt_r = np.interp(s_rk, sr_mono, dr_sub)
                    dt_o = np.interp(s_ok, sr_mono, dr_sub)
                    rho_lat_raw = float((d_rk @ dt_r) / (float(dt_r @ dt_r) + 1e-6))
                    rho_lat_out = float((d_ok @ dt_o) / (float(dt_o @ dt_o) + 1e-6))
                    d_lat_in = float((delta_d_in @ um["dt_u"]) / um["den_u"])
                    d_lat_raw = rho_lat_raw - um["rho_r_u"]
                    d_lat_out = rho_lat_out - um["rho_o_u"]
                    eta_lat_obs = float(d_lat_raw / d_lat_in) if abs(d_lat_in) >= 0.15 else np.nan
                else:
                    rho_lat_raw = rho_lat_out = d_lat_in = d_lat_raw = d_lat_out = eta_lat_obs = np.nan

                yr = int(k == 1 and s_nom4 > 3.0 and (s_nom4 - sr4) >= 1.5)
                if yr:
                    rho_lon_raw = float((s_nom4 - s_r4) / (s_nom4 - sr4))
                    rho_lon_out = float((s_nom4 - s_o4) / (s_nom4 - sr4))
                    d_lon_in = float(-delta_s_in_4s / (s_nom4 - sr4))
                    d_lon_raw = rho_lon_raw - um["rho_lon_u"]
                    d_lon_out = rho_lon_out - um["rho_lon_u"]
                    eta_lon_obs = float(d_lon_raw / d_lon_in) if abs(d_lon_in) >= 0.15 else np.nan
                else:
                    rho_lon_raw = rho_lon_out = d_lon_in = d_lon_raw = d_lon_out = eta_lon_obs = np.nan

                is_bypass = int(k >= 2 and c.blocked_ahead and c.valid)
                is_traffic_goal_lc = int(
                    is_traffic_type
                    and (not c.blocked_ahead)
                    and (not c.has_static_structure)
                    and k >= 2
                    and goal_lc_needed
                    and c.valid
                    and int(c.lane_shift_dir) in goal_dirs
                )
                func_raw, _ = _is_functional_maneuver(raw_k, k, corridors, target, ped_x, goal_dirs, is_traffic_type)
                func_out, _ = _is_functional_maneuver(out_k, k, corridors, target, ped_x, goal_dirs, is_traffic_type)

                q12_rows.append(
                    {
                        "scenario_name": name,
                        "tick": tick,
                        "arm": arm_name,
                        "step_idx": st,
                        "t_scalar": rec["t_scalar"],
                        "alpha_t": alpha_t,
                        "sigma_t": rec["sigma_t"],
                        "branch": k,
                        "valid": int(c.valid),
                        "is_bypass": is_bypass,
                        "is_traffic_goal_lc": is_traffic_goal_lc,
                        "yield_requested": yr,
                        "has_blocker": has_blocker,
                        "has_ped": has_ped,
                        "rms_d_tgt": rms_tgt,
                        "rho_lat_raw": rho_lat_raw,
                        "rho_lat_out": rho_lat_out,
                        "delta_rho_lat_in": d_lat_in,
                        "delta_rho_lat_raw": d_lat_raw,
                        "delta_rho_lat_out": d_lat_out,
                        "eta_lat_obs": eta_lat_obs,
                        "rho_lon_raw": rho_lon_raw,
                        "rho_lon_out": rho_lon_out,
                        "delta_rho_lon_in": d_lon_in,
                        "delta_rho_lon_raw": d_lon_raw,
                        "delta_rho_lon_out": d_lon_out,
                        "eta_lon_obs": eta_lon_obs,
                        "func_raw": func_raw,
                        "func_out": func_out,
                    }
                )

    # Q3 & H4 (same-branch, same-noise counterfactual comparison)
    ego_state = shield_kw_b0["ego_state"]
    cfg = shield_kw_b0["cfg"]
    pose = (float(ego_state.rear_axle.x), float(ego_state.rear_axle.y), float(ego_state.rear_axle.heading))
    h_cbf = cfg.horizon_steps
    cidx = np.unique(np.concatenate([np.arange(0, 15), np.arange(15, h_cbf, 2)]))
    nbr_valid = shield_kw_b0["nbr_valid"]
    nbr_lw = shield_kw_b0["nbr_lw"]
    nbr_past_init = np.linalg.norm(live_nbr[0, :, 0, :2], axis=-1) if live_nbr.shape[1] > 0 else np.zeros(0)
    near_mask = (
        (nbr_valid[: live_nbr.shape[1]] if nbr_valid is not None else np.zeros(0, dtype=bool))
        & (nbr_past_init >= 0.25)
        & (nbr_past_init <= 25.0)
    )
    obs_no_cv = dataclasses.replace(
        obs,
        dyn_cv_disks=np.zeros((0, h_cbf, 3)),
        dyn_is_ped=np.zeros(0, dtype=bool),
        dyn_is_behind=np.zeros(0, dtype=bool),
        dyn_is_oncoming=np.zeros(0, dtype=bool),
        dyn_init_xy=np.zeros((0, 2)),
        dyn_init_vxy=np.zeros((0, 2)),
    )
    empty_dnbr = np.zeros((0, h_cbf, 3))
    uncond_nbr = arm_outputs["uncond_init"]["nbr_final"]
    pre_prev_mode, pre_stall_steps, pre_sup_hold, hcfg = pre_state

    q3_arms = [
        ("uncond_init", arm_outputs["uncond_init"]),
        ("a1_no_hcdp", arm_outputs["a1_no_hcdp"]),
        ("a1_full", rec_a1_full),
        ("p3_sched_alpha", arm_outputs["p3_sched_alpha"]),
        ("p3_term_unified", rec_p3_term),
        ("q2_const95", arm_outputs["q2_const95"]),
    ]
    q3_rows: List[Dict[str, Any]] = []
    for arm_name, aout in q3_arms:
        ego_trajs = aout["ego_final"]
        nbr_trajs = aout["nbr_final"]
        raw_s10 = arm_outputs["a1_no_hcdp"]["records"][-1]["raw_phys"] if arm_name == "a1_full" else aout["records"][-1]["raw_phys"]
        raw_s10_4 = np.concatenate([raw_s10, ego_trajs[:, :, 2:4]], axis=-1)
        guided_s9_4 = np.concatenate([aout["records"][-2]["out_phys"], ego_trajs[:, :, 2:4]], axis=-1)
        nbr_ens_std = np.sqrt(np.sum(np.var(nbr_trajs[:, :, :h_cbf, :2], axis=0), axis=-1))

        res_list = [
            shield(
                traj_ego=ego_trajs[k],
                ego_state=ego_state,
                obstacles=obs,
                drivable_cache=shield_kw_b0["drivable_cache"],
                nbr_traj_k=nbr_trajs[k],
                nbr_valid=nbr_valid,
                nbr_lw=nbr_lw,
                nbr_ens_std=nbr_ens_std,
                cfg=cfg,
                speed_limit=corridors[k].speed_limit,
            )
            for k in range(len(corridors))
        ]
        best_k, scores, sup_active_exact = _exact_select(
            corridors, res_list, ego_trajs, ego_state, pre_prev_mode, pre_stall_steps, pre_sup_hold, hcfg
        )

        for k in range(1, len(corridors)):
            c = corridors[k]
            res = res_list[k]
            dnbr_own = _build_diffusion_nbr_disks(nbr_trajs[k], nbr_valid, nbr_lw, h_cbf, cfg.vehicle_dyn_margin_m)
            dnbr_ens = _build_diffusion_nbr_disks(nbr_trajs[k], nbr_valid, nbr_lw, h_cbf, cfg.vehicle_dyn_margin_m, nbr_ens_std=nbr_ens_std)
            dnbr_uncond_k = _build_diffusion_nbr_disks(uncond_nbr[k], nbr_valid, nbr_lw, h_cbf, cfg.vehicle_dyn_margin_m)

            pre_stat, pre_cv, pre_dac, _, _, _ = _evaluate_barriers(ego_trajs[k], pose, obs, empty_dnbr, shield_kw_b0["drivable_cache"], cfg, cidx)
            _, pre_diff_own, _, _, _, _ = _evaluate_barriers(ego_trajs[k], pose, obs_no_cv, dnbr_own, shield_kw_b0["drivable_cache"], cfg, cidx)
            _, pre_diff_ens, _, _, _, _ = _evaluate_barriers(ego_trajs[k], pose, obs_no_cv, dnbr_ens, shield_kw_b0["drivable_cache"], cfg, cidx)
            _, pre_diff_uncond_k, _, _, _, _ = _evaluate_barriers(ego_trajs[k], pose, obs_no_cv, dnbr_uncond_k, shield_kw_b0["drivable_cache"], cfg, cidx)

            if np.any(near_mask):
                # Same-branch k, same-noise epsilon_k causal neighbor displacement relative to uncond_init[k]
                disp = np.linalg.norm(nbr_trajs[k, near_mask, :40, :2] - uncond_nbr[k, near_mask, :40, :2], axis=-1).mean(axis=-1)
                nbr_shift_mean = float(np.mean(disp))
                nbr_shift_max = float(np.max(disp))
            else:
                nbr_shift_mean = nbr_shift_max = np.nan

            f_ref, regime = _is_functional_maneuver(c.reference_ego, k, corridors, target, ped_x, goal_dirs, is_traffic_type)
            f_raw, _ = _is_functional_maneuver(raw_s10_4[k], k, corridors, target, ped_x, goal_dirs, is_traffic_type)
            f_g9, _ = _is_functional_maneuver(guided_s9_4[k], k, corridors, target, ped_x, goal_dirs, is_traffic_type)
            f_hcdp, _ = _is_functional_maneuver(ego_trajs[k], k, corridors, target, ped_x, goal_dirs, is_traffic_type)
            f_cbf, _ = _is_functional_maneuver(res.trajectory_ego, k, corridors, target, ped_x, goal_dirs, is_traffic_type)
            cbf_feas = int((res.max_static_viol + res.max_dyn_viol + res.max_dac_viol) <= 1e-4)

            is_bypass = int(k >= 2 and c.blocked_ahead and c.valid)
            is_traffic_goal_lc = int(
                is_traffic_type
                and (not c.blocked_ahead)
                and (not c.has_static_structure)
                and k >= 2
                and goal_lc_needed
                and c.valid
                and int(c.lane_shift_dir) in goal_dirs
            )

            def _abs_d4(tr: np.ndarray) -> float:
                return float(abs(_frenet_project(tr[39:40, :2], lane)[1][0])) if lane.shape[0] >= 2 else float(abs(tr[39, 1]))

            q3_rows.append(
                {
                    "scenario_name": name,
                    "tick": tick,
                    "arm": arm_name,
                    "branch": k,
                    "regime": regime,
                    "valid": int(c.valid),
                    "is_bypass": is_bypass,
                    "is_traffic_goal_lc": is_traffic_goal_lc,
                    "abs_d4_raw": _abs_d4(raw_s10_4[k]),
                    "abs_d4_hcdp": _abs_d4(ego_trajs[k]),
                    "abs_d4_cbf": _abs_d4(res.trajectory_ego),
                    "func_ref": f_ref,
                    "func_raw": f_raw,
                    "func_guided9": f_g9,
                    "func_hcdp": f_hcdp,
                    "func_cbf": int(cbf_feas and bool(f_cbf)),
                    "cbf_feasible": cbf_feas,
                    "selected": int(k == best_k),
                    "selected_exact": best_k,
                    "sup_active_exact": sup_active_exact,
                    "near_nbr_count": int(np.sum(near_mask)),
                    "nbr_shift_mean_4s": nbr_shift_mean,
                    "nbr_shift_max_4s": nbr_shift_max,
                    "pre_stat_viol": pre_stat,
                    "pre_cv_dyn_viol": pre_cv,
                    "pre_diff_own_viol": pre_diff_own,
                    "pre_diff_ens_viol": pre_diff_ens,
                    "pre_diff_uncond_k_viol": pre_diff_uncond_k,
                    "pre_dac_viol": pre_dac,
                    "post_stat_viol": res.max_static_viol,
                    "post_dyn_viol": res.max_dyn_viol,
                    "post_dac_viol": res.max_dac_viol,
                    "intervention_l2": res.intervention_l2,
                    "braking_applied": res.braking_applied,
                    "selector_gap": float(scores[k] - np.max(scores)),
                }
            )
    return q12_rows, q3_rows


def replay(task: Tuple[str, Path]) -> Tuple[str, int, int]:
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner

    name, out_dir = task
    per_dir = out_dir / "per_scenario"
    per_dir.mkdir(parents=True, exist_ok=True)
    flag_path = per_dir / f"{name}_done.flag"

    sample = planner.sample_homotopy_parallel_diffusion
    shield = planner.shield_trajectory_cbf_qp
    tick = -1
    branch_idx = 0
    pending: Optional[Tuple[int, Dict[str, Any], np.ndarray, np.ndarray, Tuple[int, int, int, Any]]] = None
    snap_set = set(SNAP_TICKS)
    q12_all: List[Dict[str, Any]] = []
    q3_all: List[Dict[str, Any]] = []

    def inspect_sample(**kw: Any) -> Tuple[np.ndarray, np.ndarray, int]:
        nonlocal tick, branch_idx, pending
        tick += 1
        branch_idx = 0
        pl = runner._WORKER["planners"]["hcd_full"]
        pre_state = (int(pl._prev_mode_idx), int(pl._stall_steps), int(pl._supervisory_hold), pl.hcd_cfg)
        res = sample(**kw)
        if tick in snap_set:
            pending = (tick, dict(kw), res[0], res[1], pre_state)
        return res

    def inspect_shield(**kw: Any) -> Any:
        nonlocal branch_idx, pending
        original = shield(**kw)
        if pending is not None and branch_idx == 0:
            s_tick, s_kw, live_guided, live_nbr, pre_state = pending
            pending = None
            sc_type = runner._WORKER["scenarios"][name].scenario_type
            q12, q3 = _probe_snapshot(name, sc_type, s_tick, s_kw, dict(kw), live_guided, live_nbr, shield, pre_state)
            q12_all.extend(q12)
            q3_all.extend(q3)
        branch_idx += 1
        return original

    def window(sim_runner: Any) -> None:
        sim_runner._initialize()
        sim = sim_runner.simulation
        for _ in range(MAX_TICKS):
            if not sim.is_simulation_running():
                break
            sim.propagate(sim_runner.planner.compute_trajectory(sim.get_planner_input()))
        raise WindowComplete

    with patch.object(planner, "sample_homotopy_parallel_diffusion", inspect_sample), \
         patch.object(planner, "shield_trajectory_cbf_qp", inspect_shield), \
         patch.object(SimulationRunner, "run", window):
        try:
            runner._eval_one_task((name, "hcd_full"))
        except WindowComplete:
            pass

    diags = runner._WORKER["planners"]["hcd_full"].diagnostics
    assert len(q12_all) > 0 and len(q3_all) > 0, f"{name}: no probe rows recorded"
    for row in q3_all:
        t = int(row["tick"])
        sel_live = int(diags[t]["selected_mode"])
        sup_live = int(diags[t]["sup_active"])
        row["selected_live"] = sel_live
        row["sup_active_live"] = sup_live
        if row["arm"] == "a1_full":
            assert row["selected_exact"] == sel_live, f"{name} tick {t}: exact={row['selected_exact']} != live={sel_live}"
            assert row["sup_active_exact"] == sup_live, f"{name} tick {t}: sup exact={row['sup_active_exact']} != live={sup_live}"

    for suffix, rows in [("q12", q12_all), ("q3", q3_all)]:
        p = per_dir / f"{name}_{suffix}.csv"
        tmp = p.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(p)
    tmp_flag = flag_path.with_suffix(".tmp")
    tmp_flag.write_text("ok\n")
    tmp_flag.replace(flag_path)
    return name, len(q12_all), len(q3_all)


def _dist_stats(sub: pd.DataFrame, col: str) -> Tuple[int, float, float, float, float, float]:
    """Return `(n, median, q25, q75, lolo_min_of_scene_medians, lolo_max_of_scene_medians)`."""
    valid = sub.dropna(subset=[col])
    n = len(valid)
    if n == 0:
        return 0, np.nan, np.nan, np.nan, np.nan, np.nan
    med = float(valid[col].median())
    q25 = float(valid[col].quantile(0.25))
    q75 = float(valid[col].quantile(0.75))
    sc_med = valid.groupby(["log_name", "scenario_name"], as_index=False)[col].median()
    logs = sorted(sc_med["log_name"].unique())
    if len(logs) <= 1:
        v = float(sc_med[col].median())
        return n, med, q25, q75, v, v
    lolo = [float(sc_med[sc_med["log_name"] != lg][col].median()) for lg in logs]
    return n, med, q25, q75, float(min(lolo)), float(max(lolo))


def summarize(manifest_path: Path, out_dir: Path, names: List[str]) -> Path:
    meta = pd.read_csv(manifest_path)
    meta = meta[meta["scenario_name"].isin(names)][["scenario_name", "scenario_type", "log_name", "score"]].copy()
    meta["token"] = meta["scenario_name"].str[:16]
    per_dir = out_dir / "per_scenario"
    q12 = pd.concat([pd.read_csv(per_dir / f"{n}_q12.csv") for n in names], ignore_index=True).merge(
        meta, on="scenario_name", validate="many_to_one"
    )
    q3 = pd.concat([pd.read_csv(per_dir / f"{n}_q3.csv") for n in names], ignore_index=True).merge(
        meta, on="scenario_name", validate="many_to_one"
    )
    q12.to_csv(out_dir / "q1_q2_steps.csv", index=False)
    q3.to_csv(out_dir / "q3_pipeline_h4.csv", index=False)

    tr_meta = meta[meta["scenario_type"].str.endswith("traffic_density")]
    lt_meta = meta[~meta["scenario_type"].str.endswith("traffic_density")]
    lines = [
        "# Phase 2 Mechanistic Probe Report (Multi-Token & Validity-Verified)",
        "",
        f"- Total scenarios: **{len(meta)}** (`8` categories, **{meta['token'].nunique()}** distinct source tokens, **{meta['log_name'].nunique()}** root logs)",
        f"- LT scenarios: **{len(lt_meta)}** (`{lt_meta['token'].nunique()}` tokens, `{lt_meta['log_name'].nunique()}` logs)",
        f"- Pure Traffic Goal-LC scenarios: **{len(tr_meta)}** (**`{tr_meta['token'].nunique()}` distinct tokens across `{tr_meta['log_name'].nunique()}` logs**; zero overlap with construction!)",
        f"- Snapshots: **{q12.groupby(['scenario_name', 'tick']).ngroups}** frozen states × **19** arms × 11 DPM steps (exact live `selected_mode` & `sup_active` verified `100%` on all `a1_full` rows)",
        "",
    ]

    regimes = [
        ("Static Bypass (`is_bypass == 1 & rms_d_tgt >= 1.2`)", q12[(q12["is_bypass"] == 1) & (q12["rms_d_tgt"] >= 1.2)], "lat"),
        ("Pure Traffic Goal-LC (`is_traffic_goal_lc == 1 & rms_d_tgt >= 1.2`)", q12[(q12["is_traffic_goal_lc"] == 1) & (q12["rms_d_tgt"] >= 1.2)], "lat"),
        ("Longitudinal Yield (`branch == 1 & yield_requested == 1`)", q12[(q12["branch"] == 1) & (q12["yield_requested"] == 1)], "lon"),
    ]

    # Q1
    lines.append("## Q1. Stage Formation Timing (Matched Budget: 3 × 0.65 = 1.95) & Schedule Comparison")
    lines.append("")
    q1_arms = ("uncond_init", "q1_early", "q1_mid_hi", "q1_mid_lo", "q1_late", "a1_no_hcdp", "p3_sched_alpha")
    for title, sub, kind in regimes:
        n_bt = sub.groupby(["scenario_name", "tick", "branch"]).ngroups
        lines.append(f"### {title} — {sub['scenario_name'].nunique()} scenes ({sub['token'].nunique()} tokens, {sub['log_name'].nunique()} logs), {n_bt} branch-ticks")
        lines.append("")
        if sub.empty:
            lines.append("_No active branch-ticks._\n")
            continue
        lines.append("| Arm | Steps | Peak `rho_out` | Step-9 `rho_out` | Step-10 `delta_rho_in` | Step-10 `rho_raw` (med `[IQR]`) | LOLO Medians | FuncRaw(10) |")
        lines.append("|---|---|---:|---:|---:|---|---|---:|")
        rho_r = "rho_lat_raw" if kind == "lat" else "rho_lon_raw"
        rho_o = "rho_lat_out" if kind == "lat" else "rho_lon_out"
        d_in = "delta_rho_lat_in" if kind == "lat" else "delta_rho_lon_in"
        for arm in q1_arms:
            sa = sub[sub["arm"] == arm]
            pk = float(sa.groupby("step_idx")[rho_o].mean().max())
            s9_o = float(sa[sa["step_idx"] == 9][rho_o].mean())
            s10 = sa[sa["step_idx"] == 10]
            _, med, q25, q75, lo, hi = _dist_stats(s10, rho_r)
            steps_lbl = dict((a[0], str(a[2])) for a in ARMS).get(arm, "(0..9)")
            lines.append(
                f"| `{arm}` | `{steps_lbl}` | {pk:.3f} | {s9_o:.3f} | {s10[d_in].median():+.3f} | "
                f"**{med:.3f}** `[{q25:.3f}, {q75:.3f}]` | `[{lo:.3f}, {hi:.3f}]` | {100*s10['func_raw'].mean():.1f}% |"
            )
        lines.append("")

    # Q2 Distributional Contraction Analysis by Scenario Group
    lines.append("## Q2. Distributional Contraction `eta_obs = delta_raw / delta_in` (`|delta_in| >= 0.15`, Per-Scenario Group)")
    lines.append("")
    lines.append("### Single-Step Impulse Contraction & Step-10 Retention (Medians + IQR + LOLO)")
    lines.append("")
    lines.append("| Regime | Impulse Step `s` | N (`|d_in|>=0.15`) | `eta(s+1)` Med `[IQR]` | LOLO Medians | Step-10 Retain `d_raw(10)/d_out(s)` Med `[IQR]` |")
    lines.append("|---|---:|---:|---|---|---|")
    for label, sub, kind in regimes:
        eta_col = "eta_lat_obs" if kind == "lat" else "eta_lon_obs"
        do_col = "delta_rho_lat_out" if kind == "lat" else "delta_rho_lon_out"
        dr_col = "delta_rho_lat_raw" if kind == "lat" else "delta_rho_lon_raw"
        for s_imp in (2, 5, 7, 9):
            si = sub[sub["arm"] == f"q2_imp{s_imp}"].copy()
            sn = si[si["step_idx"] == s_imp + 1]
            n_v, med, q25, q75, lo, hi = _dist_stats(sn, eta_col)
            ss = si[si["step_idx"] == s_imp].set_index(["scenario_name", "tick", "branch"])
            s10 = si[si["step_idx"] == 10].set_index(["scenario_name", "tick", "branch"])
            j = ss[[do_col, "log_name"]].join(s10[[dr_col]]).reset_index()
            j["ret10"] = np.where(j[do_col].abs() >= 0.15, j[dr_col] / j[do_col], np.nan)
            _, rmed, rq25, rq75, _, _ = _dist_stats(j, "ret10")
            lines.append(
                f"| {label.split(' (`')[0]} | `{s_imp}` (t={sn['t_scalar'].mean():.3f}) | {n_v} | "
                f"**{med:.3f}** `[{q25:.3f}, {q75:.3f}]` | `[{lo:.3f}, {hi:.3f}]` | **{100*rmed:.1f}%** `[{100*rq25:.1f}%, {100*rq75:.1f}%]` |"
            )
    lines.append("")

    lines.append("### Constant-Guidance Step-10 DiT Contraction (`q2_const95`, Zero Attenuation) by Detailed Scenario Group")
    lines.append("")
    lines.append("| Scenario Group | Scenes / Logs | N (`|d_in|>=0.15`) | Step-9 `rho_out` Med | Step-10 `d_in` Med | Step-10 `rho_raw` Med `[IQR]` | `eta_obs(10)` Med `[IQR]` | LOLO `eta(10)` Meds | FuncG9 -> FuncRaw(10) |")
    lines.append("|---|---|---:|---:|---:|---|---|---|---|---|")
    groups = [
        ("approaching_construction_zone", q12[(q12["scenario_type"] == "approaching_construction_zone") & (q12["is_bypass"] == 1) & (q12["rms_d_tgt"] >= 1.2)], "lat"),
        ("avoid_crashed_cars", q12[(q12["scenario_type"] == "avoid_crashed_cars") & (q12["is_bypass"] == 1) & (q12["rms_d_tgt"] >= 1.2)], "lat"),
        ("nudge_around_parked_vehicle", q12[(q12["scenario_type"] == "nudge_around_parked_vehicle") & (q12["is_bypass"] == 1) & (q12["rms_d_tgt"] >= 1.2)], "lat"),
        ("overtake_parked_vehicle", q12[(q12["scenario_type"] == "overtake_parked_vehicle") & (q12["is_bypass"] == 1) & (q12["rms_d_tgt"] >= 1.2)], "lat"),
        ("pure_traffic_goal_lc (7 tokens)", q12[(q12["is_traffic_goal_lc"] == 1) & (q12["rms_d_tgt"] >= 1.2)], "lat"),
        ("longitudinal_yield (all)", q12[(q12["branch"] == 1) & (q12["yield_requested"] == 1)], "lon"),
    ]
    for gname, sub, kind in groups:
        sa = sub[sub["arm"] == "q2_const95"]
        s9 = sa[sa["step_idx"] == 9]
        s10 = sa[sa["step_idx"] == 10]
        rho_o = "rho_lat_out" if kind == "lat" else "rho_lon_out"
        rho_r = "rho_lat_raw" if kind == "lat" else "rho_lon_raw"
        d_in = "delta_rho_lat_in" if kind == "lat" else "delta_rho_lon_in"
        eta_c = "eta_lat_obs" if kind == "lat" else "eta_lon_obs"
        n_v, emed, eq25, eq75, elo, ehi = _dist_stats(s10, eta_c)
        _, rmed, rq25, rq75, _, _ = _dist_stats(s10, rho_r)
        lines.append(
            f"| `{gname}` | {sub['scenario_name'].nunique()} / {sub['log_name'].nunique()} | {n_v} | "
            f"{s9[rho_o].median():.3f} | {s10[d_in].median():+.3f} | {rmed:.3f} `[{rq25:.3f}, {rq75:.3f}]` | "
            f"**{emed:.3f}** `[{eq25:.3f}, {eq75:.3f}]` | `[{elo:.3f}, {ehi:.3f}]` | "
            f"{100*s9['func_out'].mean():.1f}% -> {100*s10['func_raw'].mean():.1f}% |"
        )
    lines.append("")

    # Q3 & H4
    lines.append("## Q3 & H4. End-to-End Funnel & Paired Same-Branch Counterfactual Neighbor Adaptation")
    lines.append("")
    q3_slices = [
        ("Static Bypass", q3[q3["is_bypass"] == 1]),
        ("Pure Traffic Goal-LC", q3[q3["is_traffic_goal_lc"] == 1]),
        ("Pedestrian Yield", q3[q3["regime"] == "ped_yield"]),
    ]
    lines.append("### Stage-by-Stage Funnel (`uncond_init` vs `a1_no_hcdp` vs `a1_full` vs isolated Phase 3 `p3_sched_alpha` / `p3_term_unified`)")
    lines.append("")
    lines.append("| Subset | Arm | Branches | `FuncRef` | `FuncRaw(10)` | `FuncG9` | `FuncHCDP(10)` | `Func+CBF` | `Selected` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for title, sub in q3_slices:
        if sub.empty:
            continue
        for arm in ("uncond_init", "a1_no_hcdp", "a1_full", "p3_sched_alpha", "p3_term_unified", "q2_const95"):
            sa = sub[sub["arm"] == arm]
            lines.append(
                f"| {title} | `{arm}` | {len(sa)} | {100*sa['func_ref'].mean():.1f}% | "
                f"{100*sa['func_raw'].mean():.1f}% | {100*sa['func_guided9'].mean():.1f}% | "
                f"{100*sa['func_hcdp'].mean():.1f}% | **{100*sa['func_cbf'].mean():.1f}%** | {100*sa['selected'].mean():.1f}% |"
            )
    lines.append("")

    lines.append("### H4 Paired Same-Branch Counterfactual Neighbor Shift (`nbr_arm[k] - nbr_uncond[k]` on `<=25m` near neighbors)")
    lines.append("")
    lines.append("| Subset | Arm | Branch-Ticks (near>0) | `nbr_shift` Med / Max (m) | On `func_hcdp`: Feas | `Diff_Own` Viol | `Diff_Uncond_k` Viol | `CV_Dyn` Viol | `Static` Viol | `DAC` Viol |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for title, sub in q3_slices:
        if sub.empty:
            continue
        for arm in ("uncond_init", "a1_full", "p3_sched_alpha", "p3_term_unified"):
            sa = sub[sub["arm"] == arm]
            near = sa[sa["near_nbr_count"] > 0]
            fh = sa[sa["func_hcdp"] == 1]
            sh_med = near["nbr_shift_mean_4s"].median() if len(near) else np.nan
            sh_max = near["nbr_shift_max_4s"].max() if len(near) else np.nan
            if fh.empty:
                lines.append(f"| {title} | `{arm}` | {len(near)} | {sh_med:.3f} / {sh_max:.3f} | 0 | n/a | n/a | n/a | n/a | n/a |")
            else:
                lines.append(
                    f"| {title} | `{arm}` | {len(near)} | {sh_med:.3f} / {sh_max:.3f} | "
                    f"{100*fh['cbf_feasible'].mean():.1f}% ({len(fh)}) | "
                    f"{100*(fh['pre_diff_own_viol']>1e-4).mean():.1f}% | "
                    f"{100*(fh['pre_diff_uncond_k_viol']>1e-4).mean():.1f}% | "
                    f"{100*(fh['pre_cv_dyn_viol']>1e-4).mean():.1f}% | "
                    f"{100*(fh['pre_stat_viol']>1e-4).mean():.1f}% | "
                    f"{100*(fh['pre_dac_viol']>1e-4).mean():.1f}% |"
                )

    rp = out_dir / "report.md"
    rp.write_text("\n".join(lines) + "\n")
    return rp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("outputs/interplan308_dhcd_A1/interplan_all.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/mechanism_probe"))
    parser.add_argument("--root", type=Path, default=Path.home() / "nuplan_workspace")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scenario-names", type=str, default=None)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    names = (
        [s.strip() for s in args.scenario_names.split(",") if s.strip()]
        if args.scenario_names
        else select_stratified_scenarios(args.manifest)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    per_dir = args.output / "per_scenario"
    per_dir.mkdir(parents=True, exist_ok=True)

    if not args.summarize_only:
        tasks = [(n, args.output) for n in names if not (per_dir / f"{n}_done.flag").exists()]
        if tasks:
            initargs = (
                str(args.root / "dataset/interplan_db"),
                str(args.root / "dataset/maps/nuplan-maps-v1.0"),
                str(args.root / "checkpoints/diffusion_planner"),
                str(args.output / "m_tmp"),
                "benchmark_scenarios",
                "cpu",
                42,
            )
            with ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=get_context("spawn"),
                initializer=runner._init_worker,
                initargs=initargs,
            ) as pool:
                for n, n1, n2 in pool.map(replay, tasks):
                    print(f"[done] {n}: q12={n1} q3={n2}", flush=True)
        shutil.rmtree(args.output / "m_tmp", ignore_errors=True)

    rp = summarize(args.manifest, args.output, names)
    print(f"Report written to {rp}", flush=True)


if __name__ == "__main__":
    main()
