"""Unified HCDPlanner (Homotopy-Guided Parallel Diffusion + Contingent Multi-Agent CBF-QP)
and clean ablations (`dp_single_cbf`, `hcd_no_cbf`, `hcd_no_homotopy`, `hcd_full`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from diffusion_planner.planner.planner import DiffusionPlanner
from diffusion_planner.utils.config import Config
from nuplan.planning.simulation.planner.ml_planner.transform_utils import (
    transform_predictions_to_states,
)
from nuplan.planning.simulation.trajectory.interpolated_trajectory import (
    InterpolatedTrajectory,
)
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from hcd.diffusion.homotopy_sampler import sample_homotopy_parallel_diffusion
from hcd.homotopy.corridors import (
    DrivableAreaCache,
    HomotopyCorridor,
    extract_homotopy_corridors,
)
from hcd.safety.contingent_cbf import (
    CBFConfig,
    CBFShieldResult,
    _recompute_headings,
    _retime_trajectory_longitudinal,
    extract_scene_obstacles,
    shield_trajectory_cbf_qp,
)


def lateral_offsets(base_ego: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct smooth quintic lateral offset branches (+-2.8m) from a nominal DP trajectory."""
    cs = base_ego[:, 2:4]
    cs = cs / np.maximum(np.linalg.norm(cs, axis=-1, keepdims=True), 1e-6)
    left_n = np.stack([-cs[:, 1], cs[:, 0]], axis=-1)
    s_est = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(base_ego[:, 0]), np.diff(base_ego[:, 1])))])
    u = np.clip(s_est / 18.0, 0.0, 1.0)
    ramp = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
    t_left = _recompute_headings(base_ego[:, :2] + (2.8 * ramp)[:, None] * left_n)
    t_right = _recompute_headings(base_ego[:, :2] - (2.8 * ramp)[:, None] * left_n)
    return t_left, t_right


@dataclass
class HCDConfig:
    """Configuration for Homotopy-Guided Parallel Diffusion + Contingent CBF-QP."""

    mode_variant: str = "hcd_full"
    enable_homotopy: bool = True
    enable_hcdp: bool = True
    enable_cbf: bool = True
    enable_supervisory_gate: bool = True
    stall_trigger_steps: int = 20  # 2.0 s @ 10 Hz sustained stall -> deadlock event
    single_mode_only: bool = False
    share_nominal_neighbors: bool = False
    random_k_samples: Optional[int] = None
    high_noise_scale: Optional[float] = None
    posthoc_proposal_mode: Optional[str] = None  # None | "pdm_offset" | "corridor_direct"
    t_off: float = 0.003
    diffusion_steps: int = 10
    warm_start_alpha: float = 0.25
    base_seed: int = 42
    # Mode selection scoring weights
    w_coll: float = 260.0
    w_dac: float = 200.0
    w_prog: float = 1.15
    w_goal_lane: float = 8.0
    w_int: float = 2.0
    w_lat_shift: float = 3.0
    w_dyn_ttc: float = 16.0
    w_brake: float = 0.85
    w_oncoming: float = 4.0
    w_hysteresis: float = 1.2
    w_nominal_prior: float = 1.4
    enable_deadlock_trigger: bool = False

    def triggers_selection(self, safety: bool, route: bool, structure: bool, deadlock: bool) -> bool:
        return safety or route or structure or (self.enable_deadlock_trigger and deadlock)


def _corridor_endpoint_distance(p_end: np.ndarray, corridor: HomotopyCorridor) -> float:
    """Minimum Euclidean distance from 4s endpoint to a corridor's centerline or reference."""
    pts = corridor.centerline_ego if corridor.centerline_ego.shape[0] > 0 else corridor.reference_ego[:, :2]
    if pts.shape[0] == 0:
        return float("inf")
    return float(np.sqrt(np.min(np.sum((pts - p_end[None, :]) ** 2, axis=-1))))


def _match_realized_corridor(traj_ego: np.ndarray, corridors: List[HomotopyCorridor]) -> HomotopyCorridor:
    """Assign an unordered random trajectory to its realized valid spatial corridor without slot bias."""
    p_end = traj_ego[min(39, traj_ego.shape[0] - 1), :2]
    c0 = corridors[0]
    d0 = _corridor_endpoint_distance(p_end, c0)
    best = c0
    best_dist = float("inf")
    for c in corridors[1:]:
        if not c.valid or (c.lane_shift_dir == 0 and c.mode_name not in ("left_corridor", "right_corridor")):
            continue
        d_c = _corridor_endpoint_distance(p_end, c)
        if d_c < 1.8 and d_c < d0 - 0.5 and d_c < best_dist:
            best = c
            best_dist = d_c
    return best


def _route_progress_score(traj_ego: np.ndarray, corridor: HomotopyCorridor) -> float:
    """Measure smooth forward progress along the corridor (0..4.0s) projected onto route direction."""
    p_end = traj_ego[39, :2]
    p_mid = traj_ego[19, :2]
    cl = corridor.centerline_ego
    if cl.shape[0] >= 2:
        d2 = np.sum((cl - p_end[None, :]) ** 2, axis=-1)
        idx = int(np.argmin(d2))
        diffs = np.diff(cl[: idx + 1], axis=0)
        s_end = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1]))) if diffs.shape[0] > 0 else 0.0
        lat_err = float(np.sqrt(d2[idx]))
        return s_end - 0.35 * max(0.0, lat_err - 1.2)
    return float(max(0.0, p_end[0]) + 0.3 * max(0.0, p_mid[0]))


def build_hcd_planner(
    ckpt_dir: Path,
    variant: str = "hcd_full",
    device: str = "cpu",
    cbf_cfg: Optional[CBFConfig] = None,
) -> Any:
    """Build the full planner or one of its experimental controls."""
    if variant == "dp_single_cbf":
        hcfg = HCDConfig(
            mode_variant=variant,
            enable_homotopy=False,
            enable_cbf=True,
            single_mode_only=True,
        )
    elif variant == "hcd_no_cbf":
        hcfg = HCDConfig(
            mode_variant=variant,
            enable_homotopy=True,
            enable_cbf=False,
            single_mode_only=False,
        )
    elif variant == "hcd_no_homotopy":
        hcfg = HCDConfig(
            mode_variant=variant,
            enable_homotopy=False,
            enable_cbf=True,
            single_mode_only=False,
        )
    elif variant in ("hcd_full", "hcd_no_hcdp", "hcd_no_deadlock", "hcd_with_deadlock"):
        hcfg = HCDConfig(
            mode_variant=variant,
            enable_homotopy=True,
            enable_hcdp=variant != "hcd_no_hcdp",
            enable_deadlock_trigger=variant == "hcd_with_deadlock",
            enable_cbf=True,
            single_mode_only=False,
        )
    elif variant == "hcd_shared_nbr":
        hcfg = HCDConfig(
            mode_variant=variant,
            enable_homotopy=True,
            enable_hcdp=True,
            enable_cbf=True,
            single_mode_only=False,
            share_nominal_neighbors=True,
        )
    elif variant in ("dp_random_k4_cbf", "dp_random_k16_cbf"):
        k_rand = 4 if variant == "dp_random_k4_cbf" else 16
        hcfg = HCDConfig(
            mode_variant=variant,
            enable_homotopy=False,
            enable_hcdp=False,
            enable_cbf=True,
            single_mode_only=False,
            warm_start_alpha=0.0,
            random_k_samples=k_rand,
        )
    elif variant == "dp_high_noise_cbf":
        # B1 Ablation 1: Unguided K=4 with inflated latent noise temperature (sigma=1.25 on k>=1) + exact same Shield & Selector
        hcfg = HCDConfig(
            mode_variant=variant,
            enable_homotopy=False,
            enable_cbf=True,
            single_mode_only=False,
            high_noise_scale=1.25,
        )
    elif variant == "dp_pdm_offset_cbf":
        # B1 Ablation 2: 1-sample Diffusion-Planner + PDM-style post-hoc lateral/speed offsets (+-2.8m, brake) + exact same Shield & Selector
        hcfg = HCDConfig(
            mode_variant=variant,
            enable_homotopy=False,
            enable_cbf=True,
            single_mode_only=False,
            posthoc_proposal_mode="pdm_offset",
        )
    elif variant == "dp_corridor_direct_cbf":
        # B1 Ablation 3 (Steelman): Branch 0 = Diffusion-Planner, Branches 1..3 = raw HD-map corridor references (NO diffusion denoising!) + exact same Shield & Selector
        hcfg = HCDConfig(
            mode_variant=variant,
            enable_homotopy=False,
            enable_cbf=True,
            single_mode_only=False,
            posthoc_proposal_mode="corridor_direct",
        )
    else:
        raise ValueError(f"Unknown HCD variant: {variant}")

    scfg = cbf_cfg if cbf_cfg is not None else CBFConfig()

    class HCDDiffusionPlanner(DiffusionPlanner):
        def __init__(self, *args, hcd_cfg: HCDConfig, cbf_cfg: CBFConfig, **kwargs):
            super().__init__(*args, **kwargs)
            self._weights_loaded = False
            self.hcd_cfg = hcd_cfg
            self.cbf_cfg = cbf_cfg
            self._drivable_cache = DrivableAreaCache()
            self._prev_mode_idx: int = 0
            self._step_idx: int = 0
            self._stall_steps: int = 0
            self._supervisory_hold: int = 0
            self.diagnostics: List[Dict[str, float]] = []

        def name(self) -> str:
            return self.hcd_cfg.mode_variant

        def initialize(self, initialization) -> None:
            self._drivable_cache.reset()
            self._prev_mode_idx = 0
            self._step_idx = 0
            self._stall_steps = 0
            self._supervisory_hold = 0
            self.diagnostics.clear()
            if not self._weights_loaded:
                super().initialize(initialization)
                self._weights_loaded = True
            else:
                self._map_api = initialization.map_api
                self._route_roadblock_ids = initialization.route_roadblock_ids
                self._initialization = initialization

        def summary_diagnostics(self) -> Dict[str, float]:
            if not self.diagnostics:
                return {}
            keys = self.diagnostics[0].keys()
            return {f"diag_{k}": float(np.mean([d[k] for d in self.diagnostics])) for k in keys}

        def compute_planner_trajectory(self, current_input):
            ego_state = current_input.history.ego_states[-1]
            ego_pose = (
                float(ego_state.rear_axle.x),
                float(ego_state.rear_axle.y),
                float(ego_state.rear_axle.heading),
            )
            obs = current_input.history.observations[-1]
            tracked_objects = list(getattr(obs, "tracked_objects", []))
            mission_goal = getattr(self._initialization, "mission_goal", None)

            # 1. Extract Topological Homotopy Corridors (and update cached drivable area)
            tl_data = list(getattr(current_input, "traffic_light_data", []) or [])
            corridors = extract_homotopy_corridors(
                ego_state=ego_state,
                map_api=self._map_api,
                route_roadblock_ids=self._route_roadblock_ids,
                mission_goal=mission_goal,
                tracked_objects=tracked_objects,
                drivable_cache=self._drivable_cache,
                horizon_steps=int(round(self._future_horizon / self._step_interval)),
                traffic_light_data=tl_data,
            )
            if self.hcd_cfg.single_mode_only:
                corridors = corridors[:1]

            # 2. Extract Unified Scene Obstacles (used for both topological HCDP check & Contingent CBF-QP)
            obstacles = extract_scene_obstacles(
                tracked_objects,
                ego_pose,
                self.cbf_cfg,
                observation_history=current_input.history.observations,
            )

            # 3. Run Frozen Diffusion-Planner Encoder ONCE & Parallel Guided Decoder (deterministic seed)
            step_seed = self.hcd_cfg.base_seed + self._step_idx * 1009
            self._step_idx += 1
            with torch.no_grad():
                inputs = self.planner_input_to_model_inputs(current_input)
                norm_inputs = self.observation_normalizer(inputs)
                enc_out = self._planner.encoder(norm_inputs)
                if self.hcd_cfg.posthoc_proposal_mode is not None:
                    # B1 post-hoc baselines: run frozen Diffusion-Planner ONCE (K=1), then synthesize K=4 candidates
                    ego0_arr, nbr0_arr, hcdp_triggers = sample_homotopy_parallel_diffusion(
                        decoder=self._planner.decoder,
                        encoder_outputs=enc_out,
                        norm_inputs=norm_inputs,
                        corridors=corridors[:1],
                        obstacle_xyr_ego=None,
                        t_off=self.hcd_cfg.t_off,
                        diffusion_steps=self.hcd_cfg.diffusion_steps,
                        warm_start_alpha=0.0,
                        enable_homotopy_guidance=False,
                        seed=step_seed,
                    )
                    base_ego = ego0_arr[0]  # (80, 4)
                    K = len(corridors)
                    nbr_trajs = np.repeat(nbr0_arr, K, axis=0)
                    if self.hcd_cfg.posthoc_proposal_mode == "corridor_direct":
                        # Branch 0 = unconditional DP; Branches 1..3 = raw HD-map corridor references directly
                        ego_trajs = np.stack(
                            [base_ego] + [c.reference_ego[: base_ego.shape[0]].copy() for c in corridors[1:]],
                            axis=0,
                        )
                    else:
                        # PDM-style post-hoc lateral/braking offsets on top of nominal DP trajectory
                        v0_cur = float(ego_state.dynamic_car_state.speed)
                        t_yield = _retime_trajectory_longitudinal(
                            base_ego, v0=v0_cur, decel_rate=2.0, hold_steps=30, cfg=self.cbf_cfg, speed_limit=corridors[0].speed_limit
                        )
                        t_left, t_right = lateral_offsets(base_ego)
                        ego_trajs = np.stack([base_ego, t_yield, t_left, t_right][:K], axis=0)
                elif self.hcd_cfg.random_k_samples is not None:
                    sampler_corridors = [corridors[0]] * int(self.hcd_cfg.random_k_samples)
                    ego_trajs, nbr_trajs, hcdp_triggers = sample_homotopy_parallel_diffusion(
                        decoder=self._planner.decoder,
                        encoder_outputs=enc_out,
                        norm_inputs=norm_inputs,
                        corridors=sampler_corridors,
                        obstacle_xyr_ego=None,
                        ped_xy_ego=None,
                        t_off=self.hcd_cfg.t_off,
                        diffusion_steps=self.hcd_cfg.diffusion_steps,
                        warm_start_alpha=0.0,
                        enable_homotopy_guidance=False,
                        enable_hcdp=False,
                        seed=step_seed,
                        high_noise_scale=self.hcd_cfg.high_noise_scale,
                    )
                else:
                    ped_xy = (
                        obstacles.dyn_init_xy[obstacles.dyn_is_ped]
                        if obstacles.dyn_init_xy.shape[0] > 0 and np.any(obstacles.dyn_is_ped)
                        else None
                    )
                    ego_trajs, nbr_trajs, hcdp_triggers = sample_homotopy_parallel_diffusion(
                        decoder=self._planner.decoder,
                        encoder_outputs=enc_out,
                        norm_inputs=norm_inputs,
                        corridors=corridors,
                        obstacle_xyr_ego=obstacles.static_disks,
                        ped_xy_ego=ped_xy,
                        t_off=self.hcd_cfg.t_off,
                        diffusion_steps=self.hcd_cfg.diffusion_steps,
                        warm_start_alpha=self.hcd_cfg.warm_start_alpha,
                        enable_homotopy_guidance=self.hcd_cfg.enable_homotopy,
                        enable_hcdp=self.hcd_cfg.enable_hcdp,
                        seed=step_seed,
                        high_noise_scale=self.hcd_cfg.high_noise_scale,
                    )
                    if self.hcd_cfg.share_nominal_neighbors and len(nbr_trajs) > 1:
                        nbr_trajs = np.repeat(nbr_trajs[:1], len(nbr_trajs), axis=0)

            K = int(ego_trajs.shape[0])
            Pn = nbr_trajs.shape[1]
            nbr_past = inputs["neighbor_agents_past"][0, :Pn, -1].detach().cpu().numpy()
            nbr_valid = np.sum(np.abs(nbr_past[:, :4]) > 1e-6, axis=-1) > 0
            # neighbor_agents_past columns [6, 7] are [width, length] -> pass [length, width]
            nbr_lw = nbr_past[:, [7, 6]] if nbr_past.shape[1] >= 8 else None

            # 4. Compute Cross-Branch Neighbor Ensemble Dispersion (for Contingent Uncertainty Tube)
            if K > 1:
                H_cbf = self.cbf_cfg.horizon_steps
                nbr_ens_std = np.sqrt(
                    np.sum(np.var(nbr_trajs[:, :, :H_cbf, :2], axis=0), axis=-1)
                )
            else:
                nbr_ens_std = None

            # Apply Contingent CBF-QP Shield per Branch
            results: List[CBFShieldResult] = []
            for k in range(K):
                if self.hcd_cfg.enable_cbf:
                    res = shield_trajectory_cbf_qp(
                        traj_ego=ego_trajs[k],
                        ego_state=ego_state,
                        obstacles=obstacles,
                        drivable_cache=self._drivable_cache,
                        nbr_traj_k=nbr_trajs[k],
                        nbr_valid=nbr_valid,
                        nbr_lw=nbr_lw,
                        nbr_ens_std=nbr_ens_std,
                        cfg=self.cbf_cfg,
                        speed_limit=(
                            corridors[0].speed_limit
                            if self.hcd_cfg.random_k_samples is not None
                            else corridors[k].speed_limit
                        ),
                    )
                else:
                    # Evaluate barriers for mode selection WITHOUT modifying the trajectory
                    from hcd.safety.contingent_cbf import (
                        _build_diffusion_nbr_disks,
                        _evaluate_barriers,
                    )

                    H = self.cbf_cfg.horizon_steps
                    cidx = np.unique(np.concatenate([np.arange(0, 15), np.arange(15, H, 2)]))
                    dnbr = _build_diffusion_nbr_disks(
                        nbr_trajs[k], nbr_valid, nbr_lw, H, self.cbf_cfg.vehicle_dyn_margin_m
                    )
                    st_v, dy_v, dac_v, min_cl, min_dcl, _ = _evaluate_barriers(
                        ego_trajs[k], ego_pose, obstacles, dnbr, self._drivable_cache, self.cbf_cfg, cidx
                    )
                    res = CBFShieldResult(
                        trajectory_ego=ego_trajs[k].copy(),
                        intervened=False,
                        intervention_l2=0.0,
                        max_static_viol=st_v,
                        max_dyn_viol=dy_v,
                        max_dac_viol=dac_v,
                        min_clearance=min_cl,
                        min_dyn_clearance=min_dcl,
                        braking_applied=0.0,
                        lat_shift_max=0.0,
                    )
                results.append(res)

            # 4. Event-Triggered Supervisory Gate + v2.1 Feasibility/TTC/Progress Mode Selection
            c0 = corridors[0]
            r0 = results[0]
            nom_blocked = c0.blocked_ahead
            nom_goal_ok = c0.is_goal_connected
            v0_cur = float(ego_state.dynamic_car_state.speed)

            # Track sustained deadlock behind a stopped vehicle under green/unregulated flow
            # Only count when ego is truly near-stopped AND nominal DP itself predicts stalling (<4m in 4s)
            b0_prog_4s = float(np.linalg.norm(ego_trajs[0, 39, :2]))
            if nom_blocked and (not c0.red_light_ahead) and (v0_cur < 0.6) and (b0_prog_4s < 4.0):
                self._stall_steps += 1
            elif (v0_cur > 1.0) or (b0_prog_4s > 6.0) or (not nom_blocked) or c0.red_light_ahead:
                self._stall_steps = 0

            # Core objective, scenario-agnostic supervisory triggers (plus optional deadlock ablation, off by default):
            #   (1) Safety violation / shield intervention on nominal Branch 0
            #   (2) Route-topology disconnection (must change lane to reach goal)
            #   (3) Physical unmodeled roadblock structure (cones / barriers / czone signs)
            #   (4) Optional opt-in stall deadlock trigger (>= stall_trigger_steps) under non-red light
            evt_safety = bool(
                r0.intervened or ((r0.max_static_viol + r0.max_dyn_viol + r0.max_dac_viol) > 1e-4)
            )
            evt_route = not nom_goal_ok
            evt_structure = bool(c0.has_static_structure)
            evt_deadlock = bool(
                nom_blocked
                and (not c0.red_light_ahead)
                and (self._stall_steps >= self.hcd_cfg.stall_trigger_steps)
            )
            # Log the same stall predicate in both arms. Only its ability to
            # open the selector or refresh the hold is ablated.
            evt_any = self.hcd_cfg.triggers_selection(evt_safety, evt_route, evt_structure, evt_deadlock)

            supervisory_active = (
                (not self.hcd_cfg.enable_supervisory_gate)
                or evt_any
                or (self._supervisory_hold > 0 and self._prev_mode_idx != 0)
            )

            if not supervisory_active:
                best_k = 0
                self._supervisory_hold = 0
            else:
                scores = np.zeros(K, dtype=np.float64)
                for k in range(K):
                    c = (
                        _match_realized_corridor(results[k].trajectory_ego, corridors)
                        if self.hcd_cfg.random_k_samples is not None
                        else corridors[k]
                    )
                    r = results[k]
                    coll_viol = r.max_static_viol + r.max_dyn_viol
                    prog = _route_progress_score(r.trajectory_ego, c)

                    s = 0.0
                    s -= self.hcd_cfg.w_coll * coll_viol
                    s -= self.hcd_cfg.w_dac * r.max_dac_viol
                    s += self.hcd_cfg.w_prog * prog
                    s -= self.hcd_cfg.w_int * r.intervention_l2
                    s -= self.hcd_cfg.w_lat_shift * max(0.0, r.lat_shift_max - 0.5)
                    # Penalize tight dynamic gaps (protects TTC during lane changes & overtakes!)
                    if r.min_dyn_clearance < 0.75:
                        s -= self.hcd_cfg.w_dyn_ttc * (0.75 - max(0.0, r.min_dyn_clearance))
                    s -= self.hcd_cfg.w_brake * r.braking_applied

                    # Goal-lane connectivity bonus (drives required lane changes smoothly)
                    if c.is_goal_connected:
                        s += self.hcd_cfg.w_goal_lane
                    # Preserve nominal learned prior when nominal lane is clear & goal-connected
                    if k == 0 and (not nom_blocked) and nom_goal_ok:
                        s += self.hcd_cfg.w_nominal_prior
                    # Avoid unnecessary oncoming-lane excursions when current lane is clear
                    if c.is_oncoming_overtake and (not nom_blocked):
                        s -= self.hcd_cfg.w_oncoming * 3.0
                    elif c.is_oncoming_overtake:
                        s -= 0.4
                    # Penalize invalid bypass corridors
                    if not c.valid:
                        s -= 8.0
                    # Hysteresis to prevent frame-to-frame mode oscillation
                    if k == self._prev_mode_idx:
                        s += self.hcd_cfg.w_hysteresis

                    scores[k] = s

                best_k = int(np.argmax(scores))
                if evt_any and best_k != 0:
                    self._supervisory_hold = 15  # 1.5s smooth maneuver completion hold
                elif best_k == 0:
                    self._supervisory_hold = 0
                elif self._supervisory_hold > 0:
                    self._supervisory_hold -= 1

            self._prev_mode_idx = best_k
            best_res = results[best_k]

            # Record compact scientific diagnostics
            end_xy = ego_trajs[:, 39, :2]
            lat_spread = float(np.max(end_xy[:, 1]) - np.min(end_xy[:, 1])) if K > 1 else 0.0
            end_std = float(np.mean(np.std(end_xy, axis=0))) if K > 1 else 0.0
            self.diagnostics.append(
                {
                    "lat_spread_4s": lat_spread,
                    "end_std_4s": end_std,
                    "selected_mode": float(best_k),
                    "sup_active": float(supervisory_active),
                    "evt_safety": float(evt_safety),
                    "evt_route": float(evt_route),
                    "evt_structure": float(evt_structure),
                    "evt_deadlock": float(evt_deadlock),
                    "cbf_intervened": float(best_res.intervened),
                    "cbf_int_l2": float(best_res.intervention_l2),
                    "cbf_braked": float(best_res.braking_applied > 0.0),
                    "blocked_ahead": float(nom_blocked),
                    "hcdp_triggers": float(hcdp_triggers),
                    "any_safe": float(
                        any(
                            (r.max_static_viol + r.max_dyn_viol + r.max_dac_viol) <= 1e-4
                            for r in results
                        )
                    ),
                }
            )

            # Convert [x, y, cos, sin] -> [x, y, heading] -> nuPlan InterpolatedTrajectory
            best_traj = best_res.trajectory_ego
            headings = np.arctan2(best_traj[:, 3], best_traj[:, 2])
            pred_xyh = np.concatenate([best_traj[:, :2], headings[:, None]], axis=-1)
            states = transform_predictions_to_states(
                pred_xyh,
                current_input.history.ego_states,
                self._future_horizon,
                self._step_interval,
            )
            return InterpolatedTrajectory(states)

    cfg = Config(args_file=str(ckpt_dir / "args.json"), guidance_fn=None)
    cfg.device = device
    return HCDDiffusionPlanner(
        config=cfg,
        ckpt_path=str(ckpt_dir / "model.pth"),
        past_trajectory_sampling=TrajectorySampling(num_poses=20, time_horizon=2.0),
        future_trajectory_sampling=TrajectorySampling(num_poses=80, time_horizon=8.0),
        enable_ema=True,
        device=device,
        hcd_cfg=hcfg,
        cbf_cfg=scfg,
    )
