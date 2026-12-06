"""Frozen Diffusion-Planner, Official GuidanceWrapper, SafeIDM, and Best-of-K baseline planners.

All Diffusion wrappers cache `model.pth` across scenarios so multi-scenario closed-loop
evaluation runs fast on both Mac CPU and single-GPU Colab CUDA.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _ego_xy_to_global(xy_ego: np.ndarray, ego_pose: Tuple[float, float, float]) -> np.ndarray:
    """Transform `(..., 2)` ego-frame coordinates into global `(x, y)`."""
    ex, ey, eh = ego_pose
    c, s = float(np.cos(eh)), float(np.sin(eh))
    x = xy_ego[..., 0] * c - xy_ego[..., 1] * s + ex
    y = xy_ego[..., 0] * s + xy_ego[..., 1] * c + ey
    return np.stack([x, y], axis=-1)


def build_safe_idm_planner() -> Any:
    """Official nuPlan IDMPlanner with visited-set bounded BFS (O(V+E), never hangs)."""
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner

    class SafeIDMPlanner(IDMPlanner):
        def _breadth_first_search(self, ego_state):
            starting_edge = self._get_starting_edge(ego_state)
            offset = (
                1
                if len(self._route_roadblocks) > 1
                and starting_edge.get_roadblock_id() == self._route_roadblocks[1].id
                else 0
            )
            max_depth = min(len(self._route_roadblocks[offset:]), 8)
            target_rb = self._route_roadblocks[
                min(offset + max_depth - 1, len(self._route_roadblocks) - 1)
            ]
            cand_set = set(self._candidate_lane_edge_ids)
            queue = deque([(starting_edge, 1)])
            parent = {starting_edge.id: None}
            visited = {starting_edge.id}
            edge_by_id = {starting_edge.id: starting_edge}
            best_edge = starting_edge
            best_depth = 1
            found = False
            while queue:
                cur, depth = queue.popleft()
                if cur.get_roadblock_id() == target_rb.id:
                    best_edge = cur
                    found = True
                    break
                if depth >= max_depth:
                    continue
                for nxt in cur.outgoing_edges:
                    if nxt.id in cand_set and nxt.id not in visited:
                        visited.add(nxt.id)
                        parent[nxt.id] = cur.id
                        edge_by_id[nxt.id] = nxt
                        if depth + 1 > best_depth:
                            best_depth = depth + 1
                            best_edge = nxt
                        queue.append((nxt, depth + 1))
            path = []
            cur_id = best_edge.id
            while cur_id is not None:
                path.append(edge_by_id[cur_id])
                cur_id = parent[cur_id]
            path.reverse()
            return path, found

    return SafeIDMPlanner(
        target_velocity=10.0,
        min_gap_to_lead_agent=1.0,
        headway_time=1.5,
        accel_max=1.0,
        decel_max=3.0,
        planned_trajectory_samples=16,
        planned_trajectory_sample_interval=0.5,
        occupancy_map_radius=40.0,
    )


def build_cached_diffusion_planner(
    ckpt_dir: Path,
    guided: bool = False,
    device: str = "cpu",
) -> Any:
    """Official Diffusion-Planner (ICLR 2025 Oral) with 1-time checkpoint caching."""
    import torch
    from diffusion_planner.planner.planner import DiffusionPlanner
    from diffusion_planner.utils.config import Config
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    guidance_fn = None
    if guided:
        from diffusion_planner.model.guidance.guidance_wrapper import GuidanceWrapper

        guidance_fn = GuidanceWrapper()

    class CachedDiffusionPlanner(DiffusionPlanner):
        def __init__(self, *args, use_no_grad: bool = True, base_seed: int = 42, **kwargs):
            super().__init__(*args, **kwargs)
            self._weights_loaded = False
            self._use_no_grad = use_no_grad
            self._base_seed = int(base_seed)
            self._step_idx = 0

        def name(self) -> str:
            return "diffusion_planner_guided" if not self._use_no_grad else "diffusion_planner"

        def initialize(self, initialization) -> None:
            self._step_idx = 0
            if not self._weights_loaded:
                super().initialize(initialization)
                self._weights_loaded = True
            else:
                self._map_api = initialization.map_api
                self._route_roadblock_ids = initialization.route_roadblock_ids
                self._initialization = initialization

        def compute_planner_trajectory(self, current_input):
            torch.manual_seed(self._base_seed + self._step_idx * 1009)
            self._step_idx += 1
            if self._use_no_grad:
                with torch.no_grad():
                    return super().compute_planner_trajectory(current_input)
            return super().compute_planner_trajectory(current_input)

    cfg = Config(args_file=str(ckpt_dir / "args.json"), guidance_fn=guidance_fn)
    cfg.device = device
    return CachedDiffusionPlanner(
        config=cfg,
        ckpt_path=str(ckpt_dir / "model.pth"),
        past_trajectory_sampling=TrajectorySampling(num_poses=20, time_horizon=2.0),
        future_trajectory_sampling=TrajectorySampling(num_poses=80, time_horizon=8.0),
        enable_ema=True,
        device=device,
        use_no_grad=not guided,
    )


def build_best_of_k_diffusion_planner(
    ckpt_dir: Path,
    num_samples: int = 6,
    device: str = "cpu",
    seed: int = 42,
) -> Any:
    """Simple hard baseline: sample K joint (ego, neighbors) modes in 1 batched pass & pick safest/highest-progress.

    Also records per-step mode diversity diagnostics (`ego_endpoint_std_m`, `ego_lat_spread_m`,
    `frac_colliding_modes`, `frac_offroad_modes`) to directly diagnose Outcome A (mode selection
    gap) vs Outcome B (OOD mode collapse).
    """
    import torch
    from diffusion_planner.planner.planner import DiffusionPlanner
    from diffusion_planner.utils.config import Config
    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.planning.simulation.planner.ml_planner.transform_utils import (
        transform_predictions_to_states,
    )
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    class BestOfKDiffusionPlanner(DiffusionPlanner):
        def __init__(self, *args, k_samples: int = 6, base_seed: int = 42, **kwargs):
            super().__init__(*args, **kwargs)
            self._weights_loaded = False
            self.k_samples = int(k_samples)
            self.base_seed = int(base_seed)
            self._step_idx = 0
            self.diagnostics: List[Dict[str, float]] = []

        def name(self) -> str:
            return f"diffusion_planner_best_of_{self.k_samples}"

        def initialize(self, initialization) -> None:
            self.diagnostics.clear()
            self._step_idx = 0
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
            K = self.k_samples
            torch.manual_seed(self.base_seed + self._step_idx * 1009)
            self._step_idx += 1
            with torch.no_grad():
                inputs = self.planner_input_to_model_inputs(current_input)
                norm_inputs = self.observation_normalizer(inputs)
                enc_out = self._planner.encoder(norm_inputs)

                enc_k = {"encoding": enc_out["encoding"].repeat(K, 1, 1)}
                in_k = {
                    k: v.repeat(K, *([1] * (v.ndim - 1))) if torch.is_tensor(v) else v
                    for k, v in norm_inputs.items()
                }
                dec_out = self._planner.decoder(enc_k, in_k)
                preds = dec_out["prediction"].detach().cpu().numpy().astype(np.float64)  # (K, 1+Pn, 80, 4)

            ego_trajs = preds[:, 0, :, :]  # (K, 80, 4) [x, y, cos, sin]
            nbr_trajs = preds[:, 1:, :, :2]  # (K, Pn, 80, 2)
            # Valid neighbor mask from raw unnormalized inputs
            nbr_past = inputs["neighbor_agents_past"][0, : nbr_trajs.shape[1], -1, :4].detach().cpu().numpy()
            nbr_valid = np.sum(np.abs(nbr_past) > 1e-6, axis=-1) > 0  # (Pn,)

            # Also grab current observed static/dynamic objects for immediate collision check
            ego_state = current_input.history.ego_states[-1]
            ego_pose = (
                float(ego_state.rear_axle.x),
                float(ego_state.rear_axle.y),
                float(ego_state.rear_axle.heading),
            )
            obs = current_input.history.observations[-1]
            static_xy_ego = []
            c_inv, s_inv = float(np.cos(-ego_pose[2])), float(np.sin(-ego_pose[2]))
            for obj in getattr(obs, "tracked_objects", []):
                dx = float(obj.center.x) - ego_pose[0]
                dy = float(obj.center.y) - ego_pose[1]
                rx = dx * c_inv - dy * s_inv
                ry = dx * s_inv + dy * c_inv
                if -5.0 <= rx <= 45.0 and abs(ry) <= 15.0:
                    v = getattr(obj, "velocity", None)
                    speed = float(np.hypot(v.x, v.y)) if v is not None else 0.0
                    if speed < 0.5:  # stationary/parked/crashed/cone obstacle
                        static_xy_ego.append([rx, ry, 0.5 * float(obj.box.length), 0.5 * float(obj.box.width)])
            static_arr = np.asarray(static_xy_ego, dtype=np.float64) if static_xy_ego else np.zeros((0, 4))

            # Score each candidate k on horizon t = 0..49 (5.0s, subsampled every 2 steps for speed)
            t_idx = np.arange(0, 50, 2)
            scores = np.zeros(K, dtype=np.float64)
            coll_flags = np.zeros(K, dtype=np.float64)
            offroad_flags = np.zeros(K, dtype=np.float64)

            for k in range(K):
                exy = ego_trajs[k, t_idx, :2]  # (25, 2)
                min_clear = 10.0

                # 1. Dynamic neighbor clearance against predicted trajectories
                if np.any(nbr_valid):
                    nxy = nbr_trajs[k, nbr_valid][:, t_idx, :]  # (Nv, 25, 2)
                    dists = np.linalg.norm(nxy - exy[None, :, :], axis=-1)
                    # Ignore origin-padded zero predictions
                    non_zero = np.linalg.norm(nxy, axis=-1) > 0.2
                    if np.any(non_zero):
                        min_clear = min(min_clear, float(np.min(dists[non_zero])) - 2.6)

                # 2. Stationary obstacle clearance (crashed cars / parked cars / construction)
                if len(static_arr) > 0:
                    d_stat = np.linalg.norm(exy[:, None, :] - static_arr[None, :, :2], axis=-1)
                    rad = np.maximum(static_arr[:, 2], static_arr[:, 3]) + 1.3
                    min_stat = float(np.min(d_stat - rad[None, :]))
                    min_clear = min(min_clear, min_stat)

                is_coll = 1.0 if min_clear < 0.25 else 0.0
                coll_flags[k] = is_coll

                # 3. Drivable area compliance check (5 probe points along 5s trajectory)
                g_pts = _ego_xy_to_global(exy[[2, 6, 12, 18, 24]], ego_pose)
                in_road = 0
                for pt in g_pts:
                    if self._map_api.is_in_layer(Point2D(float(pt[0]), float(pt[1])), SemanticMapLayer.DRIVABLE_AREA):
                        in_road += 1
                offroad_frac = 1.0 - in_road / float(len(g_pts))
                offroad_flags[k] = 1.0 if offroad_frac > 0.0 else 0.0

                # 4. Longitudinal progress (capped)
                prog = float(np.clip(ego_trajs[k, 49, 0], 0.0, 40.0)) / 40.0
                scores[k] = prog - 5.0 * is_coll - 3.0 * offroad_frac + 0.15 * min(min_clear, 2.0)

            best_k = int(np.argmax(scores))

            # Diversity diagnostics
            end_4s = ego_trajs[:, 39, :2]
            end_std = float(np.sqrt(np.var(end_4s, axis=0).sum()))
            lat_spread = float(np.ptp(end_4s[:, 1]))
            self.diagnostics.append(
                {
                    "end_std_4s": end_std,
                    "lat_spread_4s": lat_spread,
                    "frac_coll": float(coll_flags.mean()),
                    "frac_offroad": float(offroad_flags.mean()),
                    "any_safe": float(np.any((coll_flags == 0) & (offroad_flags == 0))),
                    "best_score": float(scores[best_k]),
                }
            )

            best_pred = ego_trajs[best_k]
            heading = np.arctan2(best_pred[:, 3], best_pred[:, 2])[..., None]
            traj_se2 = np.concatenate([best_pred[:, :2], heading], axis=-1)
            states = transform_predictions_to_states(
                traj_se2,
                current_input.history.ego_states,
                self._future_horizon,
                self._step_interval,
            )
            return InterpolatedTrajectory(trajectory=states)

    cfg = Config(args_file=str(ckpt_dir / "args.json"), guidance_fn=None)
    cfg.device = device
    return BestOfKDiffusionPlanner(
        config=cfg,
        ckpt_path=str(ckpt_dir / "model.pth"),
        past_trajectory_sampling=TrajectorySampling(num_poses=20, time_horizon=2.0),
        future_trajectory_sampling=TrajectorySampling(num_poses=80, time_horizon=8.0),
        enable_ema=True,
        device=device,
        k_samples=num_samples,
        base_seed=seed,
    )
