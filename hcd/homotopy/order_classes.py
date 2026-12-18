"""Temporal (order) homotopy classes on a branch path.

A spatial branch fixes the ego path. Along that path every moving agent whose
footprint crosses the path occupies a region of the station-time (s-t) plane.
A speed profile passes that region either *behind* the agent (ego reaches the
shared stations after the agent has left them) or *ahead* of it (ego has
cleared them before the agent arrives). The pair (spatial branch, order per
agent) is the homotopy class of the full space-time trajectory.

This module
  1. forecasts moving agents (constant velocity, optionally united with the
     branch's own diffusion neighbor forecast),
  2. maps each agent onto the branch path as an s-t occupancy,
  3. reads which class the branch's own speed profile realizes (the natural
     class), and
  4. realizes a requested class assignment by retiming the branch along its
     own path, staying as close as possible to the branch's speed profile.

The path is never changed here: lateral choices stay with the spatial branch.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from hcd.safety.contingent_cbf import EGO_CORNERS_LOCAL, resample_path

EGO_FRONT_M = float(EGO_CORNERS_LOCAL[0, 0])  # rear axle -> front bumper
EGO_REAR_M = float(-EGO_CORNERS_LOCAL[2, 0])  # rear axle -> rear bumper
EGO_HALF_W_M = float(EGO_CORNERS_LOCAL[0, 1])

BEHIND = "behind"
AHEAD = "ahead"


@dataclass
class OrderConfig:
    horizon_steps: int = 40  # constraints are imposed over 4.0 s, like the shield
    dt: float = 0.1
    lat_margin_m: float = 0.35
    gap_behind_m: float = 1.0
    headway_behind_s: float = 0.3  # on the agent's speed along the path
    gap_ahead_m: float = 1.5
    headway_ahead_s: float = 0.4  # on agent speed
    a_dec: float = 4.0
    a_acc: float = 1.8
    min_vehicle_speed: float = 0.45  # slower vehicles are static obstacles for the shield
    min_ped_speed: float = 0.20
    max_flip_agents: int = 1  # agents whose class is enumerated besides the natural one
    feasible_tol_m: float = 0.05
    max_range_m: float = 65.0
    match_radius_m: float = 1.5
    path_step_m: float = 0.5


@dataclass
class AgentForecast:
    token: str
    xy: np.ndarray  # (H, 2) ego frame, times (1..H) * dt
    heading: np.ndarray  # (H,) ego frame
    length: float
    width: float
    is_ped: bool
    trailing_in_lane: bool  # strictly behind ego in its own lane at t = 0


@dataclass
class Occupancy:
    """Stations of the branch path an agent covers at the conflict time indices."""

    token: str
    t_idx: np.ndarray  # (C,) indices into 0..H-1
    s_lo: np.ndarray  # (C,)
    s_hi: np.ndarray  # (C,)
    v_along: np.ndarray  # (C,) agent speed along the path


@dataclass
class OrderRealization:
    traj: np.ndarray  # (T, 4)
    assignment: Dict[str, str]
    natural: bool
    max_violation: float  # metres, over all constrained agents and times
    deviation: float  # mean |s - s_branch| over the horizon, metres
    occupancies: List[Occupancy] = field(default_factory=list)


def _agent_velocity(obj: Any, past_pos: Dict[str, Tuple[float, float]], dt_hist: float) -> Tuple[float, float]:
    v_obj = getattr(obj, "velocity", None)
    vx, vy = (float(v_obj.x), float(v_obj.y)) if v_obj is not None else (0.0, 0.0)
    if np.hypot(vx, vy) < 0.15 and dt_hist > 1e-3:
        tok = getattr(obj, "track_token", None)
        if tok in past_pos:
            px, py = past_pos[tok]
            fvx = (float(obj.center.x) - px) / dt_hist
            fvy = (float(obj.center.y) - py) / dt_hist
            if 0.12 <= np.hypot(fvx, fvy) <= 18.0:
                vx, vy = fvx, fvy
    return vx, vy


def forecast_agents(
    tracked_objects: Sequence[Any],
    ego_pose: Tuple[float, float, float],
    cfg: OrderConfig,
    observation_history: Optional[Sequence[Any]] = None,
) -> List[AgentForecast]:
    """Constant-velocity forecasts of moving vehicles, cyclists and pedestrians in ego frame."""
    ex, ey, eh = ego_pose
    c, s = float(np.cos(-eh)), float(np.sin(-eh))
    H = cfg.horizon_steps
    ts = np.arange(1, H + 1, dtype=np.float64) * cfg.dt

    past_pos: Dict[str, Tuple[float, float]] = {}
    dt_hist = 0.0
    if observation_history is not None and len(observation_history) >= 3:
        back = min(4, len(observation_history) - 1)
        dt_hist = back * cfg.dt
        for pobj in getattr(observation_history[-1 - back], "tracked_objects", []):
            tok = getattr(pobj, "track_token", None)
            if tok is not None:
                past_pos[tok] = (float(pobj.center.x), float(pobj.center.y))

    out: List[AgentForecast] = []
    for obj in tracked_objects:
        tname = obj.tracked_object_type.name
        is_ped = tname in ("PEDESTRIAN", "BICYCLE")
        if tname != "VEHICLE" and not is_ped:
            continue
        dx, dy = float(obj.center.x) - ex, float(obj.center.y) - ey
        rx, ry = dx * c - dy * s, dx * s + dy * c
        if np.hypot(rx, ry) > cfg.max_range_m:
            continue
        vxg, vyg = _agent_velocity(obj, past_pos, dt_hist)
        vx, vy = vxg * c - vyg * s, vxg * s + vyg * c
        spd = float(np.hypot(vx, vy))
        if spd < (cfg.min_ped_speed if is_ped else cfg.min_vehicle_speed):
            continue
        length, width = float(obj.box.length), float(obj.box.width)
        h_rel = float(obj.center.heading) - eh
        xy = np.stack([rx + vx * ts, ry + vy * ts], axis=-1)
        trailing = (not is_ped) and (rx + 0.5 * length < -1.0) and (abs(ry) < 1.8) and (vx >= -0.5)
        out.append(
            AgentForecast(
                token=str(getattr(obj, "track_token", id(obj))),
                xy=xy,
                heading=np.full(H, h_rel),
                length=length,
                width=width,
                is_ped=is_ped,
                trailing_in_lane=trailing,
            )
        )
    return out


def match_diffusion_forecasts(
    agents: Sequence[AgentForecast],
    nbr_now_xy: Optional[np.ndarray],
    nbr_traj_k: Optional[np.ndarray],
    cfg: OrderConfig,
) -> Dict[str, AgentForecast]:
    """Pair each agent with the branch's diffusion forecast of the neighbor slot at its position."""
    if nbr_now_xy is None or nbr_traj_k is None or nbr_now_xy.shape[0] == 0:
        return {}
    H = cfg.horizon_steps
    out: Dict[str, AgentForecast] = {}
    used = set()
    for a in agents:
        p0 = a.xy[0] - (a.xy[1] - a.xy[0]) if a.xy.shape[0] > 1 else a.xy[0]  # position at t = 0
        d = np.hypot(nbr_now_xy[:, 0] - p0[0], nbr_now_xy[:, 1] - p0[1])
        j = int(np.argmin(d))
        if d[j] > cfg.match_radius_m or j in used or j >= nbr_traj_k.shape[0]:
            continue
        tr = nbr_traj_k[j, :H]
        if tr.shape[0] < H:
            continue
        used.add(j)
        hd = np.arctan2(tr[:, 3], tr[:, 2]) if tr.shape[1] >= 4 else a.heading
        out[a.token] = AgentForecast(a.token, tr[:, :2].copy(), hd, a.length, a.width, a.is_ped, a.trailing_in_lane)
    return out


def _path_geometry(traj: np.ndarray, step: float) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    pts = np.vstack([[0.0, 0.0], traj[:, :2]])
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s_cum = np.r_[0.0, np.cumsum(seg)]
    if s_cum[-1] < 0.5:
        return None
    s_q = np.arange(0.0, s_cum[-1] + 1e-9, step)
    q = np.stack([np.interp(s_q, s_cum, pts[:, 0]), np.interp(s_q, s_cum, pts[:, 1])], axis=-1)
    tan = np.gradient(q, axis=0)
    nrm = np.maximum(np.hypot(tan[:, 0], tan[:, 1]), 1e-6)[:, None]
    tan = tan / nrm
    return q, tan, s_q, s_cum


def path_occupancies(
    traj: np.ndarray,
    agents: Sequence[AgentForecast],
    cfg: OrderConfig,
    diffusion: Optional[Dict[str, AgentForecast]] = None,
) -> List[Occupancy]:
    """s-t occupancy of every agent that crosses the branch path within the horizon."""
    geo = _path_geometry(traj, cfg.path_step_m)
    if geo is None:
        return []
    q, tan, s_q, s_cum = geo
    s_end = float(s_cum[-1])
    H = cfg.horizon_steps
    out: List[Occupancy] = []
    for a in agents:
        if a.trailing_in_lane:
            continue
        sources = [a] + ([diffusion[a.token]] if diffusion and a.token in diffusion else [])
        lo = np.full(H, np.inf)
        hi = np.full(H, -np.inf)
        hit = np.zeros(H, dtype=bool)
        for f in sources:
            d2 = np.sum((f.xy[:, None, :] - q[None, :, :]) ** 2, axis=-1)  # (H, N)
            idx = np.argmin(d2, axis=1)
            rel = f.xy - q[idx]
            t_i = tan[idx]
            sig = s_q[idx] + np.sum(rel * t_i, axis=-1)
            lat = t_i[:, 0] * rel[:, 1] - t_i[:, 1] * rel[:, 0]
            dth = f.heading - np.arctan2(t_i[:, 1], t_i[:, 0])
            ext_lat = 0.5 * a.length * np.abs(np.sin(dth)) + 0.5 * a.width * np.abs(np.cos(dth))
            ext_lon = 0.5 * a.length * np.abs(np.cos(dth)) + 0.5 * a.width * np.abs(np.sin(dth))
            on_path = np.abs(lat) < EGO_HALF_W_M + ext_lat + cfg.lat_margin_m
            on_path &= (sig - ext_lon) <= s_end + EGO_FRONT_M
            on_path &= (sig + ext_lon) >= -EGO_REAR_M - 12.0
            lo = np.where(on_path, np.minimum(lo, sig - ext_lon), lo)
            hi = np.where(on_path, np.maximum(hi, sig + ext_lon), hi)
            hit |= on_path
        if not np.any(hit):
            continue
        t_idx = np.nonzero(hit)[0]
        centre = 0.5 * (lo[t_idx] + hi[t_idx])
        v_along = (
            np.abs(np.gradient(centre, t_idx * cfg.dt)) if t_idx.size > 1 else np.full(1, np.hypot(*(a.xy[1] - a.xy[0])) / cfg.dt)
        )
        out.append(Occupancy(a.token, t_idx, lo[t_idx], hi[t_idx], v_along))
    return out


def _stations(traj: np.ndarray) -> np.ndarray:
    """Arc length of each trajectory point from the ego origin, `(T,)`."""
    pts = np.vstack([[0.0, 0.0], traj[:, :2]])
    return np.cumsum(np.hypot(*np.diff(pts, axis=0).T))


path_stations = _stations


def shift_profile_one_step(stations: np.ndarray) -> np.ndarray:
    """Station profile seen one tick later: drop the first step, re-origin, extrapolate the end."""
    s = np.asarray(stations, dtype=np.float64)
    out = s[1:] - s[0]
    last_v = s[-1] - s[-2] if s.shape[0] >= 2 else 0.0
    return np.r_[out, out[-1] + last_v] if out.size else s.copy()


def retime_reference(reference: np.ndarray, stations: np.ndarray) -> np.ndarray:
    """Keep `reference`'s path but give it the arrival stations `stations` (clipped to its length)."""
    d = _stations(reference)
    T = min(reference.shape[0], stations.shape[0])
    s_new = np.clip(np.maximum.accumulate(stations[:T]), 0.0, d[-1])
    out = reference.copy()
    out[:T] = resample_path(reference, d, s_new)
    return out


def _bounds(
    occs: Sequence[Occupancy], assignment: Dict[str, str], v_ego: np.ndarray, cfg: OrderConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """Upper (behind) and lower (ahead) station bounds for the rear axle, per time index."""
    H = cfg.horizon_steps
    upper = np.full(H, np.inf)
    lower = np.full(H, -np.inf)
    for o in occs:
        cls = assignment.get(o.token)
        if cls == BEHIND:
            # Following gap on the leader's speed: on a shared path ego settles at it.
            gap = cfg.gap_behind_m + cfg.headway_behind_s * o.v_along
            np.minimum.at(upper, o.t_idx, o.s_lo - EGO_FRONT_M - gap)
        elif cls == AHEAD:
            gap = cfg.gap_ahead_m + cfg.headway_ahead_s * o.v_along
            np.maximum.at(lower, o.t_idx, o.s_hi + EGO_REAR_M + gap)
    return upper, lower


def _violation(s: np.ndarray, upper: np.ndarray, lower: np.ndarray) -> float:
    H = upper.shape[0]
    return float(max(0.0, np.max(s[:H] - upper), np.max(lower - s[:H])))


def class_violations(
    traj: np.ndarray, occs: Sequence[Occupancy], cfg: OrderConfig
) -> Dict[str, Tuple[float, float]]:
    """(behind, ahead) violation in metres of the branch's own profile, per agent."""
    s = _stations(traj)
    v = np.r_[np.diff(np.r_[0.0, s])] / cfg.dt
    out: Dict[str, Tuple[float, float]] = {}
    for o in occs:
        ub, _ = _bounds([o], {o.token: BEHIND}, v, cfg)
        _, lb = _bounds([o], {o.token: AHEAD}, v, cfg)
        out[o.token] = (_violation(s, ub, np.full_like(ub, -np.inf)), _violation(s, np.full_like(lb, np.inf), lb))
    return out


def retime_to_class(
    traj: np.ndarray,
    occs: Sequence[Occupancy],
    assignment: Dict[str, str],
    v0: float,
    cfg: OrderConfig,
    speed_limit: float = 15.0,
) -> Tuple[np.ndarray, float, float]:
    """Retime `traj` along its own path so its rear axle respects the class bounds.

    Each step tracks the branch's own station profile, but never exceeds the
    largest speed from which braking at `a_dec` keeps every later upper bound,
    and never falls below the smallest speed from which accelerating at `a_acc`
    still reaches every later lower bound. When the two conflict, the upper
    bound (yielding) wins and the leftover is reported as violation.

    Returns (retimed trajectory, max violation in metres, mean |ds| over horizon).
    """
    T = traj.shape[0]
    H = min(cfg.horizon_steps, T)
    s_ref = _stations(traj)
    s_end = float(s_ref[-1])
    v_ref = np.diff(np.r_[0.0, s_ref]) / cfg.dt
    upper, lower = _bounds(occs, assignment, v_ref, cfg)
    if not (np.any(np.isfinite(upper)) or np.any(np.isfinite(lower))):
        return traj.copy(), 0.0, 0.0
    upper = np.r_[upper, np.full(T - upper.shape[0], np.inf)]
    lower = np.r_[lower, np.full(T - lower.shape[0], -np.inf)]

    dt, ad, aa = cfg.dt, cfg.a_dec, cfg.a_acc
    v_cap = max(speed_limit * 1.05, float(np.max(v_ref)) if v_ref.size else 0.0, v0)
    s_new = np.zeros(T)
    s_prev, v_prev = 0.0, max(0.0, float(v0))
    for i in range(T):
        lo_v = max(0.0, v_prev - ad * dt)
        hi_v = min(v_cap, v_prev + aa * dt)
        v = float(np.clip((s_ref[i] - s_prev) / dt, lo_v, hi_v))
        tau = (np.arange(i, T) - i) * dt
        lb = lower[i:]
        fin = np.isfinite(lb)
        if np.any(fin):
            l, tt = lb[fin], tau[fin]
            v_need = float(np.max((l - s_prev - 0.5 * aa * tt * tt) / (dt + tt)))
            v = max(v, min(v_need, hi_v))
        ub = upper[i:]
        fin = np.isfinite(ub)
        if np.any(fin):  # yielding wins over keeping ahead
            u, tt = ub[fin], tau[fin]
            v_brake = (u - s_prev + 0.5 * ad * tt * tt) / (dt + tt)
            v_stop = -ad * dt + np.sqrt(np.maximum(0.0, (ad * dt) ** 2 + 2.0 * ad * (u - s_prev)))
            v_safe = float(np.min(np.where(v_brake >= ad * tt, v_brake, v_stop)))
            v = min(v, max(v_safe, lo_v))
        s_cur = min(s_prev + v * dt, s_end)
        v_prev = (s_cur - s_prev) / dt
        s_prev = s_cur
        s_new[i] = s_cur

    viol = _violation(s_new, upper[:H], lower[:H])
    dev = float(np.mean(np.abs(s_new[:H] - s_ref[:H])))
    if dev < 1e-6:
        return traj.copy(), viol, 0.0
    return resample_path(traj, s_ref, s_new), viol, dev


def realize_order_classes(
    traj: np.ndarray,
    agents: Sequence[AgentForecast],
    v0: float,
    cfg: OrderConfig,
    diffusion: Optional[Dict[str, AgentForecast]] = None,
    memory: Optional[Dict[str, str]] = None,
    speed_limit: float = 15.0,
) -> List[OrderRealization]:
    """Natural class realization of one branch, plus the flip of its most critical agents.

    The natural class of an agent is the side the branch's own profile is on
    (the smaller of its two violations). Alternatives are the classes
    committed on previous ticks (`memory`) and the flip of the agents met
    first; they are kept only when feasible. The first element is the natural
    realization, returned even when infeasible.
    """
    occs = path_occupancies(traj, agents, cfg, diffusion)
    if not occs:
        return [OrderRealization(traj.copy(), {}, True, 0.0, 0.0, [])]
    viol = class_violations(traj, occs, cfg)
    natural = {o.token: (BEHIND if viol[o.token][0] <= viol[o.token][1] else AHEAD) for o in occs}
    tr, v, d = retime_to_class(traj, occs, natural, v0, cfg, speed_limit)
    out = [OrderRealization(tr, dict(natural), True, v, d, occs)]
    seen = {tuple(sorted(natural.items()))}
    alts: List[Dict[str, str]] = []
    if memory:
        kept = {k: memory.get(k, c) for k, c in natural.items()}
        alts.append(kept)
    # The other class for the agents met first along the horizon.
    for o in sorted(occs, key=lambda o: int(o.t_idx[0]))[: cfg.max_flip_agents]:
        alt = dict(natural)
        alt[o.token] = AHEAD if natural[o.token] == BEHIND else BEHIND
        alts.append(alt)
    for alt in alts:
        key = tuple(sorted(alt.items()))
        if key in seen:
            continue
        seen.add(key)
        tr2, v2, d2 = retime_to_class(traj, occs, alt, v0, cfg, speed_limit)
        if v2 <= cfg.feasible_tol_m:
            out.append(OrderRealization(tr2, alt, False, v2, d2, occs))
    return out


def class_reference(
    reference: np.ndarray,
    agents: Sequence[AgentForecast],
    v0: float,
    cfg: OrderConfig,
    memory: Optional[Dict[str, str]] = None,
    speed_limit: float = 15.0,
) -> OrderRealization:
    """A corridor reference retimed into the committed space-time class.

    Used as the diffusion guidance target. It is computed from the corridor's
    own (sample-independent) reference and the current forecasts, so it does
    not feed back on earlier guided samples. Agents with a committed order keep
    it when that is feasible on this reference; the others take their natural
    class. No class is flipped here: the choice among classes stays with the selector.
    """
    no_flip = replace(cfg, max_flip_agents=0)
    reals = realize_order_classes(reference, agents, v0, no_flip, None, memory, speed_limit)
    return reals[-1]


def assignment_violation(
    traj: np.ndarray,
    agents: Sequence[AgentForecast],
    assignment: Dict[str, str],
    cfg: OrderConfig,
    diffusion: Optional[Dict[str, AgentForecast]] = None,
) -> float:
    """Max violation (m) of `assignment` by `traj`, with occupancies recomputed on its own path.

    Diagnostic for trajectories modified after realization (e.g. re-shielded):
    agents no longer on the path impose no bound; agents newly on it are not assigned.
    """
    occs = [o for o in path_occupancies(traj, agents, cfg, diffusion) if o.token in assignment]
    if not occs:
        return 0.0
    s = _stations(traj)
    v = np.diff(np.r_[0.0, s]) / cfg.dt
    upper, lower = _bounds(occs, assignment, v, cfg)
    return _violation(s, upper, lower)
