"""Contingent Multi-Agent + Static-Obstacle + Drivable-Area Discrete-Time CBF-QP Shield.

Provides a fast, smooth, kinematically consistent safety shield over candidate diffusion
trajectories using:
  1. 3-disk Chrysler Pacifica footprint decomposition (matches true OBB within ~0.15 m).
  2. Dual-contingency dynamic barriers:
       - Contingency A: constant-velocity rollout of ALL observed dynamic agents
         (vehicles, pedestrians, bicycles) within 60 m.
       - Contingency B: coupled interactive neighbor trajectories from the diffusion branch.
  3. Exact multi-disk static barriers (traffic cones, barriers, parked & crashed vehicles).
  4. Exact drivable-area polygon signed-distance CBF from cached HD-map union polygons.
  5. Two-stage coupled Lateral B-Spline CBF-QP + Longitudinal Contingent Braking CBF:
       - Zero-intervention fast path whenever the candidate already satisfies all barriers.
       - Smooth lateral CBF-QP repairs cone/vehicle edge clips and off-road corner cuts.
       - Smooth longitudinal braking CBF prevents collisions with crossing pedestrians,
         blocked lanes, and oncoming vehicles while preserving comfort (`ego_is_comfortable`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from hcd.homotopy.corridors import DrivableAreaCache, ego_to_global

# Chrysler Pacifica exact rear-axle-anchored 3-disk & 4-corner geometry
EGO_DISK_OFFSETS = np.array([0.02, 1.46, 2.90], dtype=np.float64)  # m ahead of rear axle
EGO_DISK_RADIUS = 1.15  # m (Pacifica half-width = 1.1485 m)
EGO_CORNERS_LOCAL = np.array(
    [
        [4.05, 1.15],   # front-left
        [4.05, -1.15],  # front-right
        [-1.13, 1.15],  # rear-left
        [-1.13, -1.15], # rear-right
    ],
    dtype=np.float64,
)


@dataclass
class CBFConfig:
    """Hyperparameters for the Contingent Multi-Agent + Static + Drivable-Area CBF-QP Shield."""

    horizon_steps: int = 40  # 4.0 s @ 10 Hz
    dt: float = 0.1
    # Safety margins (meters beyond physical contact)
    static_margin_m: float = 0.24
    cone_margin_m: float = 0.30
    vehicle_dyn_margin_m: float = 0.38
    ped_margin_m: float = 0.72
    dac_corner_margin_m: float = 0.02  # keeps all 4 Pacifica corners inside drivable polygon without narrow-road squeeze
    dac_gamma: float = 0.35  # discrete-time CBF decay rate for drivable area invariance
    obs_gamma: float = 0.45  # discrete-time CBF decay rate for obstacle avoidance
    dac_lqr_alat_gain: float = 0.045  # curvature/lateral-accel margin for closed-loop LQR tracking error
    dac_lqr_speed_gain: float = 0.005  # speed coupling when turning onto drivable edge
    dac_lqr_margin_cap_m: float = 0.11
    ens_uncertainty_gain: float = 0.25  # multi-branch neighbor dispersion -> contingency tube inflation
    ens_uncertainty_cap_m: float = 0.35
    # Lateral B-spline QP parameters
    n_lat_knots: int = 8
    max_lat_shift_m: float = 2.6
    lat_smooth_weight: float = 3.5
    lat_effort_weight: float = 1.0
    slack_penalty: float = 1800.0
    sqp_iters: int = 4
    # Longitudinal braking CBF parameters
    a_comf_decel: float = 2.6
    a_max_decel: float = 5.2
    a_max_accel: float = 1.8
    # Trigger threshold (skip QP when all barriers >= trigger_margin_m)
    trigger_margin_m: float = 0.02


@dataclass
class SceneObstacles:
    """Precomputed obstacle disks in ego frame at the current planning step."""

    # Static disks: (Ns, 3) -> [x, y, radius_with_margin]
    static_disks: np.ndarray
    # Dynamic CV disks over H steps: (Nd, H, 3) -> [x, y, radius_with_margin]
    dyn_cv_disks: np.ndarray
    # Flags per dynamic disk
    dyn_is_ped: np.ndarray  # (Nd,) bool
    dyn_is_behind: np.ndarray  # (Nd,) bool (trailing vehicle strictly behind ego)
    dyn_is_oncoming: np.ndarray  # (Nd,) bool (heading opposite ego)
    # Initial positions/velocities in ego frame for fast filtering
    dyn_init_xy: np.ndarray  # (Nd, 2)
    dyn_init_vxy: np.ndarray  # (Nd, 2)


@dataclass
class CBFShieldResult:
    """Output of shielding a single candidate trajectory."""

    trajectory_ego: np.ndarray  # (80, 4) [x, y, cos_h, sin_h]
    intervened: bool
    intervention_l2: float  # mean L2 displacement over horizon_steps
    max_static_viol: float  # >0 means remaining collision penetration
    max_dyn_viol: float  # >0 means remaining dynamic collision penetration
    max_dac_viol: float  # >0 means remaining off-road penetration
    min_clearance: float  # minimum signed barrier over horizon
    min_dyn_clearance: float  # minimum signed barrier to dynamic agents (TTC proxy)
    braking_applied: float  # longitudinal speed reduction metric
    lat_shift_max: float  # max abs lateral correction applied


def extract_scene_obstacles(
    tracked_objects: Sequence[Any],
    ego_pose: Tuple[float, float, float],
    cfg: CBFConfig,
    observation_history: Optional[Sequence[Any]] = None,
) -> SceneObstacles:
    """Extract multi-disk static & dynamic constant-velocity obstacles in ego frame.

    Uses finite-difference velocity estimation from `observation_history` whenever an
    observed agent reports near-zero velocity (e.g., scripted/interpolated pedestrians),
    ensuring accurate constant-velocity contingency rollouts.
    """
    ex, ey, eh = ego_pose
    c_inv, s_inv = float(np.cos(-eh)), float(np.sin(-eh))
    H = cfg.horizon_steps
    ts = (np.arange(1, H + 1, dtype=np.float64) * cfg.dt)[:, None]  # (H, 1)

    # Build lookup of past object positions (0.3s ago) by track_token for finite-difference velocity
    past_pos: dict = {}
    dt_hist = 0.0
    if observation_history is not None and len(observation_history) >= 3:
        back = min(4, len(observation_history) - 1)
        dt_hist = float(back) * cfg.dt
        prev_obs = observation_history[-1 - back]
        for pobj in getattr(prev_obs, "tracked_objects", []):
            tok = getattr(pobj, "track_token", None)
            if tok is not None:
                past_pos[tok] = (float(pobj.center.x), float(pobj.center.y))

    static_list: List[List[float]] = []
    dyn_trajs: List[np.ndarray] = []
    dyn_ped: List[bool] = []
    dyn_behind: List[bool] = []
    dyn_oncoming: List[bool] = []
    dyn_xy0: List[List[float]] = []
    dyn_vxy0: List[List[float]] = []

    for obj in tracked_objects:
        tname = obj.tracked_object_type.name
        dx = float(obj.center.x) - ex
        dy = float(obj.center.y) - ey
        rx = dx * c_inv - dy * s_inv
        ry = dx * s_inv + dy * c_inv
        if rx < -12.0 or rx > 65.0 or abs(ry) > 26.0:
            continue

        half_l = 0.5 * float(obj.box.length)
        half_w = 0.5 * float(obj.box.width)
        oh = float(obj.center.heading) - eh
        co, so = float(np.cos(oh)), float(np.sin(oh))

        v_obj = getattr(obj, "velocity", None)
        if v_obj is not None:
            vx_g, vy_g = float(v_obj.x), float(v_obj.y)
        else:
            vx_g, vy_g = 0.0, 0.0

        # Finite-difference fallback when simulator/tracker reports zero velocity on moving objects
        if np.hypot(vx_g, vy_g) < 0.15 and dt_hist > 1e-3:
            tok = getattr(obj, "track_token", None)
            if tok is not None and tok in past_pos:
                px_prev, py_prev = past_pos[tok]
                fd_vx = (float(obj.center.x) - px_prev) / dt_hist
                fd_vy = (float(obj.center.y) - py_prev) / dt_hist
                if 0.12 <= np.hypot(fd_vx, fd_vy) <= 18.0:
                    vx_g, vy_g = fd_vx, fd_vy

        vx = vx_g * c_inv - vy_g * s_inv
        vy = vx_g * s_inv + vy_g * c_inv
        spd = float(np.hypot(vx, vy))

        is_static_type = tname in ("TRAFFIC_CONE", "BARRIER", "CZONE_SIGN", "GENERIC_OBJECT")
        is_ped = tname in ("PEDESTRIAN", "BICYCLE")

        if is_static_type:
            rad = max(half_l, half_w) + cfg.cone_margin_m
            static_list.append([rx, ry, rad])
            continue

        if tname == "VEHICLE" and spd < 0.45:
            # Stationary / parked / crashed vehicle -> 3-disk static representation
            disk_r = half_w + cfg.static_margin_m
            off_max = max(0.0, half_l - half_w * 0.85)
            for off in (-off_max, 0.0, off_max):
                static_list.append([rx + off * co, ry + off * so, disk_r])
            continue

        if is_ped:
            if spd < 0.20:
                # Stationary pedestrian (e.g., construction worker inside cones): static obstacle with clean clearance
                rad = max(half_l, half_w, 0.35) + 0.42
                static_list.append([rx, ry, rad])
            else:
                # Moving/crossing pedestrian: generous dynamic contingent rollout (triggers early braking, not swerving)
                rad = max(half_l, half_w, 0.35) + cfg.ped_margin_m
                t_eff = np.minimum(ts, 3.6)
                traj = np.zeros((H, 3), dtype=np.float64)
                traj[:, 0] = rx + vx * t_eff[:, 0]
                traj[:, 1] = ry + vy * t_eff[:, 0]
                traj[:, 2] = rad + 0.06 * t_eff[:, 0]
                dyn_trajs.append(traj)
                dyn_ped.append(True)
                dyn_behind.append(rx < -1.5)
                dyn_oncoming.append(False)
                dyn_xy0.append([rx, ry])
                dyn_vxy0.append([vx, vy])
            continue

        if tname == "VEHICLE":
            # Moving vehicle -> 3-disk CV rollout
            # Only exclude trailing cars strictly behind in ego's OWN lane (never blind-spot adjacent-lane cars!)
            is_behind = (rx + half_l < -1.0) and (abs(ry) < 1.8) and (vx >= -0.5)
            is_oncoming = (np.cos(oh) < -0.5) and (rx > 0.0)
            disk_r = half_w + cfg.vehicle_dyn_margin_m
            off_max = max(0.0, half_l - half_w * 0.85)
            # Use 3 disks for nearby/ahead vehicles, 1 center disk for distant ones
            offs = (-off_max, 0.0, off_max) if (abs(rx) < 35.0 and abs(ry) < 12.0) else (0.0,)
            for off in offs:
                bx0 = rx + off * co
                by0 = ry + off * so
                traj = np.zeros((H, 3), dtype=np.float64)
                traj[:, 0] = bx0 + vx * ts[:, 0]
                traj[:, 1] = by0 + vy * ts[:, 0]
                traj[:, 2] = disk_r
                dyn_trajs.append(traj)
                dyn_ped.append(False)
                dyn_behind.append(is_behind)
                dyn_oncoming.append(is_oncoming)
                dyn_xy0.append([bx0, by0])
                dyn_vxy0.append([vx, vy])

    static_arr = np.asarray(static_list, dtype=np.float64) if static_list else np.zeros((0, 3), dtype=np.float64)
    if dyn_trajs:
        dyn_arr = np.stack(dyn_trajs, axis=0)
        dyn_ped_arr = np.asarray(dyn_ped, dtype=bool)
        dyn_beh_arr = np.asarray(dyn_behind, dtype=bool)
        dyn_onc_arr = np.asarray(dyn_oncoming, dtype=bool)
        dyn_xy0_arr = np.asarray(dyn_xy0, dtype=np.float64)
        dyn_vxy0_arr = np.asarray(dyn_vxy0, dtype=np.float64)
    else:
        dyn_arr = np.zeros((0, H, 3), dtype=np.float64)
        dyn_ped_arr = np.zeros(0, dtype=bool)
        dyn_beh_arr = np.zeros(0, dtype=bool)
        dyn_onc_arr = np.zeros(0, dtype=bool)
        dyn_xy0_arr = np.zeros((0, 2), dtype=np.float64)
        dyn_vxy0_arr = np.zeros((0, 2), dtype=np.float64)

    return SceneObstacles(
        static_disks=static_arr,
        dyn_cv_disks=dyn_arr,
        dyn_is_ped=dyn_ped_arr,
        dyn_is_behind=dyn_beh_arr,
        dyn_is_oncoming=dyn_onc_arr,
        dyn_init_xy=dyn_xy0_arr,
        dyn_init_vxy=dyn_vxy0_arr,
    )


def _ego_disks_from_traj(traj_ego: np.ndarray) -> np.ndarray:
    """Compute `(T, 3, 2)` ego 3-disk centers in ego frame from `(T, 4)` `[x, y, cos, sin]`."""
    xy = traj_ego[:, :2]  # (T, 2)
    cs = traj_ego[:, 2:4]
    norms = np.maximum(np.linalg.norm(cs, axis=-1, keepdims=True), 1e-6)
    cs = cs / norms  # (T, 2)
    return xy[:, None, :] + EGO_DISK_OFFSETS[None, :, None] * cs[:, None, :]


def _recompute_headings(xy: np.ndarray, init_cs: Tuple[float, float] = (1.0, 0.0)) -> np.ndarray:
    """Recompute smooth unit `(cos, sin)` headings along `(T, 2)` trajectory."""
    T = xy.shape[0]
    ext = np.vstack([np.array([[0.0, 0.0]]), xy])
    d = np.diff(ext, axis=0)
    norms = np.hypot(d[:, 0], d[:, 1])
    cs = np.zeros((T, 2), dtype=np.float64)
    lc, ls = init_cs
    for i in range(T):
        if norms[i] > 2e-2:
            lc = float(d[i, 0] / norms[i])
            ls = float(d[i, 1] / norms[i])
        cs[i, 0] = lc
        cs[i, 1] = ls
    return np.concatenate([xy, cs], axis=-1)


def _build_lateral_basis(H: int, n_knots: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build smooth raised-cosine basis `B: (H, M)` with zero value & zero slope at t=0, plus 2nd-diff matrix `D2`."""
    t = np.linspace(0.0, 1.0, H)
    # Envelope starting cleanly at 0 with zero slope at t=0
    env = np.minimum(1.0, (t / 0.10) ** 1.5)
    centers = np.linspace(0.08, 1.0, n_knots)
    width = 1.35 / max(n_knots - 1, 1)
    B = np.zeros((H, n_knots), dtype=np.float64)
    for m, c in enumerate(centers):
        u = np.clip((t - c) / width, -1.0, 1.0)
        B[:, m] = 0.5 * (1.0 + np.cos(np.pi * u))
    row_sum = np.maximum(B.sum(axis=1, keepdims=True), 1e-6)
    B = (B / row_sum) * env[:, None]
    # Second finite difference operator on trajectory samples
    D2 = np.zeros((max(H - 2, 1), H), dtype=np.float64)
    for i in range(H - 2):
        D2[i, i] = 1.0
        D2[i, i + 1] = -2.0
        D2[i, i + 2] = 1.0
    return B, D2


def _solve_small_qp_box_ineq(
    Q: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    slack_penalty: float = 12000.0,
) -> np.ndarray:
    """Fast exact-penalty smooth convex QP solver via L-BFGS-B for small `n <= 12` variables.

    Minimizes: 0.5 * z^T Q z + 0.5 * W * sum(max(0, A z - b)^2)  s.t. lb <= z <= ub.
    Always feasible, C^1 objective with exact analytic gradient, ~0.3 ms on CPU!
    """
    from scipy.optimize import minimize

    n = Q.shape[0]
    z0 = np.zeros(n, dtype=np.float64)
    if A.shape[0] == 0:
        return z0

    def fun_and_grad(z: np.ndarray) -> Tuple[float, np.ndarray]:
        Qz = Q @ z
        f = 0.5 * float(z @ Qz)
        g = Qz.copy()
        viol = A @ z - b
        pos = viol > 0.0
        if np.any(pos):
            vp = viol[pos]
            f += 0.5 * slack_penalty * float(vp @ vp)
            g += slack_penalty * (A[pos].T @ vp)
        return f, g

    bounds = list(zip(lb.tolist(), ub.tolist()))
    res = minimize(
        fun_and_grad,
        z0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 80, "ftol": 1e-10, "gtol": 1e-6},
    )
    return res.x


def _build_diffusion_nbr_disks(
    nbr_traj_k: Optional[np.ndarray],
    nbr_valid: Optional[np.ndarray],
    nbr_lw: Optional[np.ndarray],
    H: int,
    margin_m: float,
    nbr_ens_std: Optional[np.ndarray] = None,
    ens_gain: float = 0.25,
    ens_cap: float = 0.35,
) -> np.ndarray:
    """Convert diffusion branch k's coupled neighbor predictions `(Pn, T, 4)` into `(Nv, H, 3)` disks,
    inflating barrier radius by cross-branch ensemble uncertainty `nbr_ens_std` (Pn, H)."""
    if nbr_traj_k is None or nbr_valid is None or not np.any(nbr_valid):
        return np.zeros((0, H, 3), dtype=np.float64)
    idxs = np.where(nbr_valid)[0]
    disks: List[np.ndarray] = []
    for idx in idxs:
        xy = nbr_traj_k[idx, :H, :2]
        # Skip origin-padded dummy predictions or same-lane trailing neighbors behind ego
        if float(np.linalg.norm(xy[0])) < 0.25:
            continue
        if xy[0, 0] < -1.5 and abs(xy[0, 1]) < 1.8:
            continue
        if nbr_lw is not None and idx < nbr_lw.shape[0]:
            half_w = float(np.clip(0.5 * nbr_lw[idx, 1], 0.4, 1.35))
        else:
            half_w = 0.95
        arr = np.zeros((H, 3), dtype=np.float64)
        arr[:, :2] = xy
        extra = 0.0
        if nbr_ens_std is not None and idx < nbr_ens_std.shape[0]:
            extra = np.minimum(ens_cap, ens_gain * nbr_ens_std[idx, :H])
        arr[:, 2] = half_w + margin_m + extra
        disks.append(arr)
    return np.stack(disks, axis=0) if disks else np.zeros((0, H, 3), dtype=np.float64)


def _evaluate_barriers(
    traj_ego: np.ndarray,
    ego_pose: Tuple[float, float, float],
    obstacles: SceneObstacles,
    diff_nbr_disks: np.ndarray,
    drivable_cache: DrivableAreaCache,
    cfg: CBFConfig,
    check_indices: np.ndarray,
) -> Tuple[float, float, float, float, float, List[Tuple[int, np.ndarray, float]]]:
    """Evaluate exact static, dynamic-contingent, and 4-corner drivable-area barriers.

    Returns:
      max_stat_viol, max_dyn_viol, max_dac_viol, min_clear, min_dyn_clear,
      active_lat_constraints: list of `(t_idx, unit_push_dir_ego_2d, deficit_m)`
    """
    H = cfg.horizon_steps
    sub = traj_ego[:H]
    disks = _ego_disks_from_traj(sub)  # (H, 3, 2)
    max_stat_viol = 0.0
    max_dyn_viol = 0.0
    max_dac_viol = 0.0
    min_clear = 10.0
    min_dyn_clear = 10.0
    active_constraints: List[Tuple[int, np.ndarray, float]] = []

    c_inv, s_inv = float(np.cos(-ego_pose[2])), float(np.sin(-ego_pose[2]))

    # 1. Static multi-disk obstacles
    if obstacles.static_disks.shape[0] > 0:
        s_xy = obstacles.static_disks[:, :2]  # (Ns, 2)
        s_r = obstacles.static_disks[:, 2]  # (Ns,)
        for t in check_indices:
            for d_i in range(3):
                diff = disks[t, d_i][None, :] - s_xy  # (Ns, 2)
                dist = np.hypot(diff[:, 0], diff[:, 1])
                h = dist - (EGO_DISK_RADIUS + s_r)
                j_min = int(np.argmin(h))
                h_min = float(h[j_min])
                if h_min < min_clear:
                    min_clear = h_min
                if h_min < 0.0:
                    max_stat_viol = max(max_stat_viol, -h_min)
                if h_min < 0.25:
                    nrm = max(float(dist[j_min]), 1e-4)
                    push = diff[j_min] / nrm
                    active_constraints.append((int(t), push, max(0.0, 0.12 - h_min)))

    # 2. Dynamic contingent obstacles (CV rollout + diffusion coupled predictions)
    if obstacles.dyn_cv_disks.shape[0] > 0:
        active_dyn = ~obstacles.dyn_is_behind
        if np.any(active_dyn):
            d_sub = obstacles.dyn_cv_disks[active_dyn]  # (Na, H, 3)
            d_is_ped = obstacles.dyn_is_ped[active_dyn]
            for t in check_indices:
                o_xy = d_sub[:, t, :2]
                o_r = d_sub[:, t, 2]
                for d_i in range(3):
                    diff = disks[t, d_i][None, :] - o_xy
                    dist = np.hypot(diff[:, 0], diff[:, 1])
                    h = dist - (EGO_DISK_RADIUS + o_r)
                    j_min = int(np.argmin(h))
                    h_min = float(h[j_min])
                    if h_min < min_clear:
                        min_clear = h_min
                    if h_min < min_dyn_clear:
                        min_dyn_clear = h_min
                    if h_min < 0.0:
                        max_dyn_viol = max(max_dyn_viol, -h_min)
                    # Do NOT laterally swerve around crossing pedestrians: reserve them for smooth braking CBF!
                    if h_min < 0.25 and (not bool(d_is_ped[j_min])):
                        nrm = max(float(dist[j_min]), 1e-4)
                        push = diff[j_min] / nrm
                        active_constraints.append((int(t), push, max(0.0, 0.12 - h_min)))

    if diff_nbr_disks.shape[0] > 0:
        for t in check_indices:
            o_xy = diff_nbr_disks[:, t, :2]
            o_r = diff_nbr_disks[:, t, 2]
            for d_i in (0, 2):  # rear & front disk for speed
                diff = disks[t, d_i][None, :] - o_xy
                dist = np.hypot(diff[:, 0], diff[:, 1])
                h = dist - (EGO_DISK_RADIUS + o_r)
                j_min = int(np.argmin(h))
                h_min = float(h[j_min])
                if h_min < min_clear:
                    min_clear = h_min
                if h_min < min_dyn_clear:
                    min_dyn_clear = h_min
                if h_min < 0.0:
                    max_dyn_viol = max(max_dyn_viol, -h_min)
                if h_min < 0.20:
                    nrm = max(float(dist[j_min]), 1e-4)
                    push = diff[j_min] / nrm
                    active_constraints.append((int(t), push, max(0.0, 0.10 - h_min)))

    # 3. Curvature-Aware Discrete-Time Drivable-Area Polygon CBF (matches nuPlan DAC + LQR curve tracking error!)
    cs_all = sub[:, 2:4]
    cs_all = cs_all / np.maximum(np.linalg.norm(cs_all, axis=-1, keepdims=True), 1e-6)
    a_lat = np.zeros(H, dtype=np.float64)
    v_mag = np.zeros(H, dtype=np.float64)
    if H >= 3:
        pts_ext = np.vstack([np.zeros((1, 2), dtype=np.float64), sub[:, :2]])
        vel = np.diff(pts_ext, axis=0) / cfg.dt
        v_mag = np.hypot(vel[:, 0], vel[:, 1])
        acc = np.zeros((H, 2), dtype=np.float64)
        acc[2:] = np.diff(vel[1:], axis=0) / cfg.dt
        acc[1] = acc[2]
        acc[0] = acc[1]
        left_n_sub = np.stack([-cs_all[:, 1], cs_all[:, 0]], axis=-1)
        a_lat_raw = np.abs(np.sum(acc * left_n_sub, axis=-1))
        a_lat = np.convolve(np.pad(a_lat_raw, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")

    h_dac_prev: Optional[float] = None
    t_prev: Optional[int] = None
    for t in check_indices:
        cx_t, cy_t = float(sub[t, 0]), float(sub[t, 1])
        ct, st = float(cs_all[t, 0]), float(cs_all[t, 1])
        turn_factor = min(1.0, float(a_lat[t]) / 0.35)
        m_road_t = cfg.dac_corner_margin_m + min(
            cfg.dac_lqr_margin_cap_m,
            (cfg.dac_lqr_alat_gain * float(a_lat[t]) + cfg.dac_lqr_speed_gain * float(v_mag[t])) * turn_factor,
        )
        dt_steps = max(1, int(t) - t_prev) if t_prev is not None else 1
        dac_decay = (1.0 - cfg.dac_gamma) ** dt_steps
        h_dac_step = 10.0
        for c_i in range(4):
            lx, ly = float(EGO_CORNERS_LOCAL[c_i, 0]), float(EGO_CORNERS_LOCAL[c_i, 1])
            px_e = cx_t + lx * ct - ly * st
            py_e = cy_t + lx * st + ly * ct
            pg = ego_to_global(np.array([px_e, py_e], dtype=np.float64), ego_pose)
            sd = drivable_cache.signed_distance(float(pg[0]), float(pg[1]))
            h_dac = sd - m_road_t
            if h_dac < h_dac_step:
                h_dac_step = h_dac
            if h_dac < min_clear:
                min_clear = h_dac
            if h_dac < 0.0:
                max_dac_viol = max(max_dac_viol, -h_dac)
            if h_dac < 0.12:
                sd2, n_g = drivable_cache.signed_distance_and_inward_normal(float(pg[0]), float(pg[1]))
                if np.hypot(n_g[0], n_g[1]) > 1e-4:
                    nx = n_g[0] * c_inv - n_g[1] * s_inv
                    ny = n_g[0] * s_inv + n_g[1] * c_inv
                    h_cur2 = sd2 - m_road_t
                    def_buf = max(0.0, 0.08 - h_cur2)
                    def_cbf = max(0.0, dac_decay * h_dac_prev - h_cur2 + 0.02) if h_dac_prev is not None else 0.0
                    deficit = max(def_buf, def_cbf)
                    if deficit > 1e-4:
                        active_constraints.append((int(t), np.array([nx, ny], dtype=np.float64), deficit))
        h_dac_prev = h_dac_step
        t_prev = int(t)

    return max_stat_viol, max_dyn_viol, max_dac_viol, min_clear, min_dyn_clear, active_constraints


def _retime_trajectory_longitudinal(
    traj_ego: np.ndarray,
    v0: float,
    decel_rate: float,
    hold_steps: int,
    cfg: CBFConfig,
    speed_limit: float = 12.0,
) -> np.ndarray:
    """Resample geometric path `traj_ego` (80, 4) with smooth braking `decel_rate` then gentle resume."""
    T = traj_ego.shape[0]
    pts = np.vstack([np.array([[0.0, 0.0]]), traj_ego[:, :2]])
    diffs = np.diff(pts, axis=0)
    seg = np.hypot(diffs[:, 0], diffs[:, 1])
    s_path = np.concatenate([[0.0], np.cumsum(seg)])
    # Original per-step speed profile along path
    v_orig = seg / cfg.dt
    if s_path[-1] < 0.15:
        return traj_ego.copy()

    s_new = np.zeros(T, dtype=np.float64)
    v_cur = max(0.0, float(v0))
    s_cur = 0.0
    for i in range(T):
        v_ref = min(float(v_orig[min(i, T - 1)]), speed_limit)
        if i < hold_steps:
            # Brake smoothly at decel_rate (clamped so we don't reverse)
            v_cur = max(0.0, v_cur - decel_rate * cfg.dt)
        else:
            # Smoothly recover toward original speed profile
            dv = v_ref - v_cur
            a = float(np.clip(dv / cfg.dt, -cfg.a_comf_decel, cfg.a_max_accel))
            v_cur = max(0.0, v_cur + a * cfg.dt)
        s_cur = min(s_cur + v_cur * cfg.dt, float(s_path[-1]))
        s_new[i] = s_cur

    xs = np.interp(s_new, s_path, pts[:, 0])
    ys = np.interp(s_new, s_path, pts[:, 1])
    xy_new = np.stack([xs, ys], axis=-1)
    # Preserve heading even when stopped by interpolating original headings along s
    cs_orig = np.vstack([np.array([[1.0, 0.0]]), traj_ego[:, 2:4]])
    c_new = np.interp(s_new, s_path, cs_orig[:, 0])
    s_h_new = np.interp(s_new, s_path, cs_orig[:, 1])
    nrm = np.maximum(np.hypot(c_new, s_h_new), 1e-6)
    return np.stack([xy_new[:, 0], xy_new[:, 1], c_new / nrm, s_h_new / nrm], axis=-1)


def shield_trajectory_cbf_qp(
    traj_ego: np.ndarray,
    ego_state: Any,
    obstacles: SceneObstacles,
    drivable_cache: DrivableAreaCache,
    nbr_traj_k: Optional[np.ndarray] = None,
    nbr_valid: Optional[np.ndarray] = None,
    nbr_lw: Optional[np.ndarray] = None,
    nbr_ens_std: Optional[np.ndarray] = None,
    cfg: Optional[CBFConfig] = None,
    speed_limit: float = 12.0,
) -> CBFShieldResult:
    """Apply Two-Stage Contingent Multi-Agent + Static + Drivable-Area CBF-QP Shield."""
    if cfg is None:
        cfg = CBFConfig()

    ego_pose = (
        float(ego_state.rear_axle.x),
        float(ego_state.rear_axle.y),
        float(ego_state.rear_axle.heading),
    )
    v0 = float(ego_state.dynamic_car_state.speed)
    H = min(cfg.horizon_steps, traj_ego.shape[0])
    T_total = traj_ego.shape[0]

    # Dense checkpoints in first 2.0s, every 0.2s from 2.0s to 4.0s
    check_idx = np.unique(np.concatenate([np.arange(0, min(20, H)), np.arange(20, H, 2)]))
    diff_nbr_disks = _build_diffusion_nbr_disks(
        nbr_traj_k,
        nbr_valid,
        nbr_lw,
        H,
        cfg.vehicle_dyn_margin_m,
        nbr_ens_std=nbr_ens_std,
        ens_gain=cfg.ens_uncertainty_gain,
        ens_cap=cfg.ens_uncertainty_cap_m,
    )

    # Fast-path barrier evaluation
    st_v, dy_v, dac_v, min_cl, min_dyn_cl, active_c = _evaluate_barriers(
        traj_ego, ego_pose, obstacles, diff_nbr_disks, drivable_cache, cfg, check_idx
    )
    if max(st_v, dy_v, dac_v) <= 0.0 and min_cl >= cfg.trigger_margin_m:
        return CBFShieldResult(
            trajectory_ego=traj_ego.copy(),
            intervened=False,
            intervention_l2=0.0,
            max_static_viol=0.0,
            max_dyn_viol=0.0,
            max_dac_viol=0.0,
            min_clearance=min_cl,
            min_dyn_clearance=min_dyn_cl,
            braking_applied=0.0,
            lat_shift_max=0.0,
        )

    cur_traj = traj_ego.copy()
    lat_shift_max = 0.0

    # ------------------------------------------------------------------
    # Stage 1: Smooth Lateral B-Spline CBF-QP (fixes cones, side clips, DAC)
    # ------------------------------------------------------------------
    B, D2 = _build_lateral_basis(H, cfg.n_lat_knots)
    Q = cfg.lat_effort_weight * (B.T @ B) + cfg.lat_smooth_weight * ((D2 @ B).T @ (D2 @ B))
    Q += 1e-3 * np.eye(cfg.n_lat_knots)
    lb = -np.full(cfg.n_lat_knots, cfg.max_lat_shift_m)
    ub = np.full(cfg.n_lat_knots, cfg.max_lat_shift_m)

    best_lat_traj = cur_traj.copy()
    best_lat_viol = st_v + dy_v + 1.5 * dac_v

    for _it in range(cfg.sqp_iters):
        if not active_c:
            break
        # Compute left normals along cur_traj[:H]
        cs = cur_traj[:H, 2:4]
        nrm = np.maximum(np.linalg.norm(cs, axis=-1, keepdims=True), 1e-6)
        cs = cs / nrm
        left_n = np.stack([-cs[:, 1], cs[:, 0]], axis=-1)  # (H, 2)

        A_rows = []
        b_rows = []
        for t_i, push_dir, deficit in active_c:
            # Linearized barrier increase: (push_dir . left_n[t_i]) * (B_eff @ z) >= deficit
            proj = float(np.dot(push_dir, left_n[t_i]))
            if abs(proj) < 0.12:
                continue  # purely longitudinal obstacle -> handled by Stage 2 braking CBF!
            # Couple slight lookahead (t_i + 2) so front-corner constraints lift heading smoothly
            t_next = min(t_i + 2, H - 1)
            b_row = 0.6 * B[t_i] + 0.4 * B[t_next]
            # Formulate as A z <= b:  -(proj * b_row) z <= -deficit
            A_rows.append(-(proj * b_row))
            b_rows.append(-float(deficit))

        if not A_rows:
            break

        A_mat = np.asarray(A_rows, dtype=np.float64)
        b_vec = np.asarray(b_rows, dtype=np.float64)
        z_opt = _solve_small_qp_box_ineq(Q, A_mat, b_vec, lb, ub, slack_penalty=cfg.slack_penalty)
        d_shift = B @ z_opt  # (H,)
        if float(np.max(np.abs(d_shift))) < 1e-3:
            break

        cand_xy = cur_traj[:, :2].copy()
        cand_xy[:H] = cand_xy[:H] + d_shift[:, None] * left_n
        # Smoothly decay lateral offset over tail [H..T_total]
        if T_total > H:
            tail_len = T_total - H
            tail_decay = np.linspace(1.0, 0.0, tail_len)
            tail_n = left_n[-1]
            cand_xy[H:] = cand_xy[H:] + (d_shift[-1] * tail_decay)[:, None] * tail_n[None, :]
        cand_traj = _recompute_headings(cand_xy)

        c_st, c_dy, c_dac, c_cl, c_dcl, c_act = _evaluate_barriers(
            cand_traj, ego_pose, obstacles, diff_nbr_disks, drivable_cache, cfg, check_idx
        )
        c_viol = c_st + c_dy + 1.5 * c_dac
        if c_viol < best_lat_viol - 1e-3:
            best_lat_viol = c_viol
            best_lat_traj = cand_traj
            cur_traj = cand_traj
            st_v, dy_v, dac_v, min_cl, min_dyn_cl, active_c = c_st, c_dy, c_dac, c_cl, c_dcl, c_act
            lat_shift_max = max(lat_shift_max, float(np.max(np.abs(d_shift))))
            if max(st_v, dy_v, dac_v) <= 0.0:
                break
        else:
            break

    cur_traj = best_lat_traj

    # ------------------------------------------------------------------
    # Stage 2: Smooth Longitudinal Contingent Braking CBF
    # (critical for jaywalking pedestrians, oncoming cars, blocked lanes)
    # ------------------------------------------------------------------
    braking_applied = 0.0
    if max(st_v, dy_v) > 0.0:
        best_traj = cur_traj
        best_score = (st_v + dy_v, dac_v, 0.0)
        # Search progressively stronger smooth braking profiles; pick least-invasive safe one!
        # Grid covers comfortable early yielding -> comfortable stop -> emergency stop
        candidates_brake = [
            (0.8, 22),
            (1.4, 28),
            (2.0, 32),
            (2.6, 36),
            (3.4, 40),
            (4.4, 44),
            (5.5, 48),
        ]
        for decel, hold in candidates_brake:
            b_traj = _retime_trajectory_longitudinal(
                cur_traj, v0=v0, decel_rate=decel, hold_steps=hold, cfg=cfg, speed_limit=speed_limit
            )
            b_st, b_dy, b_dac, b_cl, b_dcl, _ = _evaluate_barriers(
                b_traj, ego_pose, obstacles, diff_nbr_disks, drivable_cache, cfg, check_idx
            )
            coll_v = b_st + b_dy
            score = (coll_v, b_dac, decel)
            if score < best_score:
                best_score = score
                best_traj = b_traj
                st_v, dy_v, dac_v, min_cl, min_dyn_cl = b_st, b_dy, b_dac, b_cl, b_dcl
                braking_applied = decel
            if coll_v <= 0.0 and b_dac <= dac_v + 0.02:
                break
        cur_traj = best_traj

    int_l2 = float(np.mean(np.linalg.norm(cur_traj[:H, :2] - traj_ego[:H, :2], axis=-1)))
    return CBFShieldResult(
        trajectory_ego=cur_traj,
        intervened=bool(int_l2 > 1e-3),
        intervention_l2=int_l2,
        max_static_viol=float(st_v),
        max_dyn_viol=float(dy_v),
        max_dac_viol=float(dac_v),
        min_clearance=float(min_cl),
        min_dyn_clearance=float(min_dyn_cl),
        braking_applied=float(braking_applied),
        lat_shift_max=float(lat_shift_max),
    )
