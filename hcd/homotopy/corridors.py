"""Topological Homotopy Corridor Extractor from HD Maps and Static Scene Geometry.

Constructs K=4 topologically distinct candidate homotopy corridors in ego frame:
  - Mode 0 (`nominal`): unconditional frozen Diffusion-Planner prior (zero guidance).
  - Mode 1 (`yield_keep`): current-lane centerline with conservative yielding speed profile.
  - Mode 2 (`left_corridor`): left lane-change or smooth overtake-left bypass inside drivable area.
  - Mode 3 (`right_corridor`): right lane-change or smooth right-nudge bypass inside drivable area.

All signals come strictly from standard nuPlan PlannerInitialization / PlannerInput
(`map_api`, `route_roadblock_ids`, `mission_goal`, `tracked_objects`, `ego_state`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely.geometry import Point
from shapely.ops import nearest_points, unary_union

from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer

DRIVABLE_LAYERS = [
    SemanticMapLayer.ROADBLOCK,
    SemanticMapLayer.ROADBLOCK_CONNECTOR,
    SemanticMapLayer.INTERSECTION,
    SemanticMapLayer.CARPARK_AREA,
]


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def global_to_ego(xy_global: np.ndarray, ego_pose: Tuple[float, float, float]) -> np.ndarray:
    """Transform `(..., 2)` global coordinates to ego rear-axle frame."""
    ex, ey, eh = ego_pose
    c, s = float(np.cos(-eh)), float(np.sin(-eh))
    dx = xy_global[..., 0] - ex
    dy = xy_global[..., 1] - ey
    return np.stack([dx * c - dy * s, dx * s + dy * c], axis=-1)


def ego_to_global(xy_ego: np.ndarray, ego_pose: Tuple[float, float, float]) -> np.ndarray:
    """Transform `(..., 2)` ego rear-axle frame coordinates to global coordinates."""
    ex, ey, eh = ego_pose
    c, s = float(np.cos(eh)), float(np.sin(eh))
    x = xy_ego[..., 0] * c - xy_ego[..., 1] * s + ex
    y = xy_ego[..., 0] * s + xy_ego[..., 1] * c + ey
    return np.stack([x, y], axis=-1)


class DrivableAreaCache:
    """Cached local Shapely union of nuPlan drivable-area polygons for fast signed-distance queries."""

    def __init__(self, refresh_dist_m: float = 18.0, query_radius_m: float = 75.0) -> None:
        self.refresh_dist_m = float(refresh_dist_m)
        self.query_radius_m = float(query_radius_m)
        self._center: Optional[Tuple[float, float]] = None
        self._union_poly: Any = None
        self._boundary: Any = None
        self._map_name: Optional[str] = None

    def reset(self) -> None:
        self._center = None
        self._union_poly = None
        self._boundary = None
        self._map_name = None

    def update(self, map_api: Any, ego_xy: Tuple[float, float]) -> None:
        map_name = getattr(map_api, "map_name", None)
        if (
            self._center is not None
            and self._union_poly is not None
            and self._map_name == map_name
            and np.hypot(ego_xy[0] - self._center[0], ego_xy[1] - self._center[1]) < self.refresh_dist_m
        ):
            return
        pt = Point2D(float(ego_xy[0]), float(ego_xy[1]))
        prox = map_api.get_proximal_map_objects(pt, self.query_radius_m, DRIVABLE_LAYERS)
        polys = []
        for layer in DRIVABLE_LAYERS:
            for obj in prox.get(layer, []):
                poly = getattr(obj, "polygon", None)
                if poly is not None and not poly.is_empty:
                    if not poly.is_valid:
                        poly = poly.buffer(0.0)
                    polys.append(poly)
        self._center = (float(ego_xy[0]), float(ego_xy[1]))
        self._map_name = map_name
        if polys:
            u = unary_union(polys)
            if hasattr(shapely, "prepare"):
                shapely.prepare(u)
            self._union_poly = u
            self._boundary = u.boundary
        else:
            self._union_poly = None
            self._boundary = None

    def signed_distance(self, x: float, y: float) -> float:
        """Positive strictly inside drivable area, negative outside."""
        if self._union_poly is None:
            return 5.0
        p = Point(float(x), float(y))
        if self._union_poly.contains(p):
            return float(p.distance(self._boundary))
        return -float(p.distance(self._union_poly))

    def signed_distances(self, xy: np.ndarray) -> np.ndarray:
        """Batched equivalent of signed_distance, including holes and boundary points."""
        if self._union_poly is None:
            return np.full(xy.shape[:-1], 5.0)
        if not hasattr(shapely, "points"):
            return np.array([self.signed_distance(*p) for p in xy.reshape(-1, 2)]).reshape(xy.shape[:-1])
        points = shapely.points(xy)
        inside = shapely.contains(self._union_poly, points)
        distance = shapely.distance(points, self._boundary)
        return np.where(inside, distance, -distance)

    def signed_distance_and_inward_normal(self, x: float, y: float) -> Tuple[float, np.ndarray]:
        """Return `(signed_dist, unit_normal_pointing_inward)` in global coordinates."""
        if self._union_poly is None:
            return 5.0, np.array([0.0, 0.0], dtype=np.float64)
        p = Point(float(x), float(y))
        inside = self._union_poly.contains(p)
        if inside:
            _, nearest_b = nearest_points(p, self._boundary)
            dx = float(x - nearest_b.x)
            dy = float(y - nearest_b.y)
            d = float(np.hypot(dx, dy))
            if d < 1e-6:
                return 0.0, np.array([0.0, 0.0], dtype=np.float64)
            return d, np.array([dx / d, dy / d], dtype=np.float64)
        else:
            _, nearest_in = nearest_points(p, self._union_poly)
            dx = float(nearest_in.x - x)
            dy = float(nearest_in.y - y)
            d = float(np.hypot(dx, dy))
            if d < 1e-6:
                return 0.0, np.array([0.0, 0.0], dtype=np.float64)
            return -d, np.array([dx / d, dy / d], dtype=np.float64)


@dataclass
class HomotopyCorridor:
    """One semantic topological corridor with reference trajectory for early-time diffusion guidance."""

    mode_name: str
    reference_ego: np.ndarray  # (80, 4) [x, y, cos_h, sin_h] in ego frame
    centerline_ego: np.ndarray  # (M, 2) polyline in ego frame
    guidance_strength: float  # 0.0 for unconditional nominal mode
    is_goal_connected: bool = True
    is_oncoming_overtake: bool = False
    blocked_ahead: bool = False
    has_static_structure: bool = False
    red_light_ahead: bool = False
    speed_limit: float = 12.0
    lane_shift_dir: int = 0  # 0=keep, +1=left, -1=right
    valid: bool = True


def _polyline_from_lane_chain(chain: Sequence[Any], step_m: float = 1.0, max_len_m: float = 85.0) -> np.ndarray:
    """Concatenate and uniformly resample baseline paths of a lane chain in global `(x, y)`."""
    pts: List[Tuple[float, float]] = []
    for edge in chain:
        dp = edge.baseline_path.discrete_path
        for st in dp:
            if not pts or np.hypot(st.x - pts[-1][0], st.y - pts[-1][1]) > 0.25:
                pts.append((float(st.x), float(st.y)))
    if len(pts) < 2:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    seg = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = min(float(s[-1]), max_len_m)
    if total < 1.0:
        return arr
    s_new = np.arange(0.0, total + 1e-6, step_m)
    x_new = np.interp(s_new, s, arr[:, 0])
    y_new = np.interp(s_new, s, arr[:, 1])
    return np.stack([x_new, y_new], axis=-1)


def _trim_polyline_from_ego(poly_ego: np.ndarray) -> np.ndarray:
    """Start polyline at closest point to ego origin `(0, 0)` and keep forward portion."""
    if poly_ego.shape[0] < 2:
        return poly_ego
    d2 = poly_ego[:, 0] ** 2 + poly_ego[:, 1] ** 2
    idx0 = int(np.argmin(d2))
    out = poly_ego[idx0:]
    if out.shape[0] < 2:
        return poly_ego[-2:]
    return out


def _build_lane_chain(
    start_lane: Any,
    route_rb_set: set,
    route_rb_index: Dict[str, int],
    goal_xy: Optional[Tuple[float, float]],
    max_edges: int = 8,
    max_len_m: float = 85.0,
) -> List[Any]:
    """Greedily extend a lane chain along `route_roadblock_ids` toward `mission_goal`."""
    chain = [start_lane]
    visited = {start_lane.id}
    cum_len = float(start_lane.baseline_path.length)
    cur = start_lane

    for _ in range(max_edges - 1):
        if cum_len >= max_len_m:
            break
        outs = [e for e in cur.outgoing_edges if e.id not in visited]
        if not outs:
            break
        cur_rb_idx = route_rb_index.get(cur.get_roadblock_id(), -1)

        def _edge_priority(e: Any) -> Tuple[int, int, float]:
            rb = e.get_roadblock_id()
            in_route = 1 if rb in route_rb_set else 0
            rb_idx = route_rb_index.get(rb, -1)
            advances = 1 if rb_idx > cur_rb_idx else 0
            # Prefer straight/goal-directed outgoing edge
            dp = e.baseline_path.discrete_path
            end_pt = dp[-1]
            g_dist = (
                float(np.hypot(end_pt.x - goal_xy[0], end_pt.y - goal_xy[1]))
                if goal_xy is not None
                else 0.0
            )
            return (in_route, advances, -g_dist)

        nxt = max(outs, key=_edge_priority)
        chain.append(nxt)
        visited.add(nxt.id)
        cum_len += float(nxt.baseline_path.length)
        cur = nxt
    return chain


def _lane_reaches_future_route(
    lane: Any,
    route_rb_set: set,
    route_rb_index: Dict[str, int],
    cur_rb_idx: int,
    goal_xy: Optional[Tuple[float, float]],
    max_depth: int = 6,
) -> Tuple[bool, float]:
    """BFS check whether `lane` has a topological path into a subsequent route roadblock (or near goal)."""
    if not route_rb_set:
        return True, 0.0
    max_rb_idx = max(route_rb_index.values()) if route_rb_index else cur_rb_idx
    target_rb_idx = min(cur_rb_idx + 2, max_rb_idx)
    if cur_rb_idx >= max_rb_idx:
        # Already on final roadblock: measure proximity to mission_goal
        dp = lane.baseline_path.discrete_path
        if goal_xy is None or not dp:
            return True, 0.0
        dists = [np.hypot(p.x - goal_xy[0], p.y - goal_xy[1]) for p in dp]
        min_d = float(min(dists))
        return min_d < 3.5, min_d

    q = deque([(lane, 0)])
    visited = {lane.id}
    best_rb_idx = route_rb_index.get(lane.get_roadblock_id(), cur_rb_idx)
    best_goal_d = 1e6
    while q:
        cur, depth = q.popleft()
        rb = cur.get_roadblock_id()
        ridx = route_rb_index.get(rb, -1)
        if ridx > best_rb_idx:
            best_rb_idx = ridx
        if goal_xy is not None and cur.baseline_path.discrete_path:
            ep = cur.baseline_path.discrete_path[-1]
            best_goal_d = min(best_goal_d, float(np.hypot(ep.x - goal_xy[0], ep.y - goal_xy[1])))
        if ridx >= target_rb_idx:
            return True, best_goal_d
        if depth >= max_depth:
            continue
        for nxt in cur.outgoing_edges:
            if nxt.id in visited:
                continue
            nxt_rb = nxt.get_roadblock_id()
            if nxt_rb in route_rb_set or depth < 2:
                visited.add(nxt.id)
                q.append((nxt, depth + 1))
    return (best_rb_idx > cur_rb_idx), best_goal_d


def _find_ego_lane(
    map_api: Any,
    ego_pose: Tuple[float, float, float],
    route_rb_set: set,
) -> Optional[Any]:
    """Locate ego's current lane or lane connector aligned with ego heading."""
    ex, ey, eh = ego_pose
    pt = Point2D(ex, ey)
    prox = map_api.get_proximal_map_objects(
        pt, 12.0, [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]
    )
    candidates = list(prox.get(SemanticMapLayer.LANE, [])) + list(
        prox.get(SemanticMapLayer.LANE_CONNECTOR, [])
    )
    if not candidates:
        return None
    p_shp = Point(ex, ey)
    best = None
    best_cost = 1e9
    for lane in candidates:
        dp = lane.baseline_path.discrete_path
        if not dp:
            continue
        pts = np.array([[s.x, s.y, s.heading] for s in dp], dtype=np.float64)
        d2 = (pts[:, 0] - ex) ** 2 + (pts[:, 1] - ey) ** 2
        idx = int(np.argmin(d2))
        dist = float(np.sqrt(d2[idx]))
        hdg_err = abs(_wrap_angle(float(pts[idx, 2]) - eh))
        if hdg_err > np.deg2rad(85.0):
            continue
        in_poly = 0.0 if lane.polygon.contains(p_shp) else 1.5
        in_route = 0.0 if (not route_rb_set or lane.get_roadblock_id() in route_rb_set) else 2.5
        cost = dist + 2.0 * hdg_err + in_poly + in_route
        if cost < best_cost:
            best_cost = cost
            best = lane
    return best


def _frenet_project(points_xy: np.ndarray, centerline: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project `(N, 2)` points onto polyline `(M, 2)` returning `(s, d)` where `+d` is left."""
    if centerline.shape[0] < 2 or points_xy.shape[0] == 0:
        return np.zeros(points_xy.shape[0]), np.zeros(points_xy.shape[0])
    diffs = np.diff(centerline, axis=0)
    seg_len = np.maximum(np.hypot(diffs[:, 0], diffs[:, 1]), 1e-6)
    s_cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    tangents = diffs / seg_len[:, None]

    # Nearest vertex (fast, polyline sampled at 1m); do NOT clamp past start/end of polyline
    # so distant objects beyond the polyline end keep their true longitudinal s instead of collapsing to the tip!
    d2 = np.sum((points_xy[:, None, :] - centerline[None, :, :]) ** 2, axis=-1)
    idx = np.argmin(d2, axis=1)
    seg_idx = np.minimum(idx, centerline.shape[0] - 2)
    rel0 = points_xy - centerline[seg_idx]
    along0 = np.sum(rel0 * tangents[seg_idx], axis=-1)
    # If point falls just behind an interior vertex, project onto preceding segment instead of clamping
    seg_idx = np.where((seg_idx > 0) & (along0 < 0.0), seg_idx - 1, seg_idx)
    rel = points_xy - centerline[seg_idx]
    t_vec = tangents[seg_idx]
    n_vec = np.stack([-t_vec[:, 1], t_vec[:, 0]], axis=-1)  # left normal
    along_raw = np.sum(rel * t_vec, axis=-1)
    last_seg = centerline.shape[0] - 2
    along = np.clip(along_raw, 0.0, seg_len[seg_idx])
    along = np.where((seg_idx == 0) & (along_raw < 0.0), along_raw, along)
    along = np.where((seg_idx == last_seg) & (along_raw > seg_len[seg_idx]), along_raw, along)
    s = s_cum[seg_idx] + along
    d = np.sum(rel * n_vec, axis=-1)
    return s, d


def _sample_trajectory_along_polyline(
    poly_ego: np.ndarray,
    v0: float,
    v_target: float,
    horizon_steps: int = 80,
    dt: float = 0.1,
    accel_max: float = 1.6,
    decel_max: float = 2.8,
    stop_at_s: Optional[float] = None,
) -> np.ndarray:
    """Sample a kinematically smooth `(horizon_steps, 4)` `[x, y, cos, sin]` reference from ego `(0, 0)`."""
    horizon_steps = int(horizon_steps)
    if poly_ego.shape[0] < 2:
        t = np.arange(1, horizon_steps + 1, dtype=np.float64) * dt
        x = np.maximum(v0, 0.5) * t
        return np.stack([x, np.zeros_like(x), np.ones_like(x), np.zeros_like(x)], axis=-1)

    # Blend smoothly from ego origin (0, 0) onto the polyline over first ~12-18m
    diffs = np.diff(poly_ego, axis=0)
    seg_len = np.maximum(np.hypot(diffs[:, 0], diffs[:, 1]), 1e-6)
    s_poly = np.concatenate([[0.0], np.cumsum(seg_len)])
    # Ensure sufficient length by linear extrapolation at the tail
    if s_poly[-1] < 100.0:
        tail_dir = diffs[-1] / seg_len[-1]
        ext_s = np.arange(1.0, 105.0 - s_poly[-1], 2.0)
        ext_pts = poly_ego[-1][None, :] + ext_s[:, None] * tail_dir[None, :]
        poly_ego = np.vstack([poly_ego, ext_pts])
        diffs = np.diff(poly_ego, axis=0)
        seg_len = np.maximum(np.hypot(diffs[:, 0], diffs[:, 1]), 1e-6)
        s_poly = np.concatenate([[0.0], np.cumsum(seg_len)])

    # Lateral blend from ego (0,0) onto poly_ego so trajectory starts smoothly at (0,0)
    start_offset = poly_ego[0].copy()
    lat_err = float(np.hypot(start_offset[0], start_offset[1]))
    blend_len = float(np.clip(max(10.0, 3.8 * lat_err, 1.8 * v0), 10.0, 26.0))
    u = np.clip(s_poly / blend_len, 0.0, 1.0)
    # Quintic smoothstep 10u^3 - 15u^4 + 6u^5 (zero vel/accel jump at both ends)
    alpha = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
    blended = poly_ego - (1.0 - alpha)[:, None] * start_offset[None, :]
    # Recompute arc length of blended curve
    b_diffs = np.diff(blended, axis=0)
    b_seg = np.maximum(np.hypot(b_diffs[:, 0], b_diffs[:, 1]), 1e-6)
    s_b = np.concatenate([[0.0], np.cumsum(b_seg)])

    # Integrate smooth speed profile
    s_cur = 0.0
    v_cur = max(0.0, float(v0))
    s_samples = np.zeros(horizon_steps, dtype=np.float64)
    for i in range(horizon_steps):
        v_des = v_target
        if stop_at_s is not None:
            rem = max(0.0, stop_at_s - s_cur)
            # Safe stopping speed sqrt(2 * a_comf * rem)
            v_stop = float(np.sqrt(2.0 * 1.8 * rem))
            v_des = min(v_des, v_stop)
        dv = v_des - v_cur
        a = float(np.clip(dv / max(dt, 1e-3), -decel_max, accel_max))
        v_cur = max(0.0, v_cur + a * dt)
        s_cur += v_cur * dt
        s_samples[i] = min(s_cur, float(s_b[-1]) - 0.1)

    xs = np.interp(s_samples, s_b, blended[:, 0])
    ys = np.interp(s_samples, s_b, blended[:, 1])
    # Compute smooth tangent headings
    xs_ext = np.concatenate([[0.0], xs])
    ys_ext = np.concatenate([[0.0], ys])
    dx = np.diff(xs_ext)
    dy = np.diff(ys_ext)
    norms = np.hypot(dx, dy)
    cos_h = np.ones(horizon_steps, dtype=np.float64)
    sin_h = np.zeros(horizon_steps, dtype=np.float64)
    last_c, last_s = 1.0, 0.0
    for i in range(horizon_steps):
        if norms[i] > 1e-3:
            last_c = float(dx[i] / norms[i])
            last_s = float(dy[i] / norms[i])
        cos_h[i] = last_c
        sin_h[i] = last_s
    return np.stack([xs, ys, cos_h, sin_h], axis=-1)


def _offset_polyline_around_blockage(
    base_poly_ego: np.ndarray,
    ego_pose: Tuple[float, float, float],
    drivable_cache: DrivableAreaCache,
    side: int,  # +1 = left, -1 = right
    s_min: float,
    s_max: float,
    target_offset_m: float,
    ego_half_width: float = 1.15,
) -> Tuple[np.ndarray, bool]:
    """Create a smooth S-curve bypass corridor on `side` (+1 left, -1 right), clamped inside drivable area."""
    if base_poly_ego.shape[0] < 3:
        return base_poly_ego.copy(), False
    diffs = np.diff(base_poly_ego, axis=0)
    seg_len = np.maximum(np.hypot(diffs[:, 0], diffs[:, 1]), 1e-6)
    s_arr = np.concatenate([[0.0], np.cumsum(seg_len)])
    tangents = np.vstack([diffs / seg_len[:, None], (diffs[-1] / seg_len[-1])[None, :]])
    left_normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=-1)

    # Smooth bump window over [s_start, s_end]: start shifting early so ego clears obstacle cleanly
    s_start = max(0.0, s_min - 22.0)
    s_enter = max(s_start + 2.5, s_min - 6.0)
    s_exit = s_max + 5.5
    s_end = s_exit + 14.0

    def _bump(s_val: float) -> float:
        if s_val <= s_start or s_val >= s_end:
            return 0.0
        if s_val < s_enter:
            u = (s_val - s_start) / max(s_enter - s_start, 1e-3)
            return u * u * (3.0 - 2.0 * u)
        if s_val <= s_exit:
            return 1.0
        u = (s_end - s_val) / max(s_end - s_exit, 1e-3)
        return u * u * (3.0 - 2.0 * u)

    out_ego = base_poly_ego.copy()
    valid_bypass = True
    max_achieved = 0.0
    for i in range(base_poly_ego.shape[0]):
        b = _bump(float(s_arr[i]))
        if b <= 1e-4:
            continue
        des_d = side * abs(target_offset_m) * b
        cand_ego = base_poly_ego[i] + des_d * left_normals[i]
        cand_g = ego_to_global(cand_ego, ego_pose)
        sd = drivable_cache.signed_distance(float(cand_g[0]), float(cand_g[1]))
        # Require ego body (half-width ~1.15m) to fit inside drivable area
        if sd < ego_half_width - 0.05:
            # Binary search safe lateral offset within drivable area
            lo, hi = 0.0, abs(des_d)
            for _ in range(6):
                mid = 0.5 * (lo + hi)
                test_ego = base_poly_ego[i] + side * mid * left_normals[i]
                test_g = ego_to_global(test_ego, ego_pose)
                if drivable_cache.signed_distance(float(test_g[0]), float(test_g[1])) >= ego_half_width:
                    lo = mid
                else:
                    hi = mid
            des_d = side * lo
            cand_ego = base_poly_ego[i] + des_d * left_normals[i]
        out_ego[i] = cand_ego
        if s_min - 1.0 <= s_arr[i] <= s_max + 1.0:
            max_achieved = max(max_achieved, abs(des_d))

    # Check if we actually achieved meaningful lateral clearance past the blockage
    if max_achieved < max(1.6, 0.55 * abs(target_offset_m)):
        valid_bypass = False
    return out_ego, valid_bypass


def extract_homotopy_corridors(
    ego_state: Any,
    map_api: Any,
    route_roadblock_ids: Sequence[str],
    mission_goal: Optional[Any],
    tracked_objects: Sequence[Any],
    drivable_cache: DrivableAreaCache,
    horizon_steps: int = 80,
    traffic_light_data: Optional[Sequence[Any]] = None,
) -> List[HomotopyCorridor]:
    """Extract K=4 semantic homotopy corridors for parallel early-time diffusion guidance."""
    ego_pose = (
        float(ego_state.rear_axle.x),
        float(ego_state.rear_axle.y),
        float(ego_state.rear_axle.heading),
    )
    v0 = float(ego_state.dynamic_car_state.speed)
    drivable_cache.update(map_api, (ego_pose[0], ego_pose[1]))

    route_rb_list = list(route_roadblock_ids) if route_roadblock_ids else []
    route_rb_set = set(route_rb_list)
    route_rb_index = {rb: idx for idx, rb in enumerate(route_rb_list)}
    goal_xy = (float(mission_goal.x), float(mission_goal.y)) if mission_goal is not None else None

    ego_lane = _find_ego_lane(map_api, ego_pose, route_rb_set)

    # Default straight fallback if map lane lookup misses
    if ego_lane is None:
        straight_ego = np.stack([np.linspace(0.0, 80.0, 81), np.zeros(81)], axis=-1)
        speed_lim = 10.0
        ref_keep = _sample_trajectory_along_polyline(straight_ego, v0, min(speed_lim, max(v0, 8.0)), horizon_steps)
        ref_yield = _sample_trajectory_along_polyline(straight_ego, v0, max(0.0, min(v0 * 0.4, 3.0)), horizon_steps)
        ref_left = _sample_trajectory_along_polyline(straight_ego + np.array([0.0, 3.2]), v0, min(speed_lim, 8.0), horizon_steps)
        ref_right = _sample_trajectory_along_polyline(straight_ego + np.array([0.0, -3.2]), v0, min(speed_lim, 8.0), horizon_steps)
        return [
            HomotopyCorridor("nominal", ref_keep, straight_ego, guidance_strength=0.0, speed_limit=speed_lim),
            HomotopyCorridor("yield_keep", ref_yield, straight_ego, guidance_strength=1.2, speed_limit=speed_lim),
            HomotopyCorridor("left_corridor", ref_left, straight_ego + np.array([0.0, 3.2]), guidance_strength=1.5, lane_shift_dir=1, speed_limit=speed_lim),
            HomotopyCorridor("right_corridor", ref_right, straight_ego + np.array([0.0, -3.2]), guidance_strength=1.5, lane_shift_dir=-1, speed_limit=speed_lim),
        ]

    speed_lim = float(ego_lane.speed_limit_mps) if ego_lane.speed_limit_mps else 11.0
    speed_lim = float(np.clip(speed_lim, 5.0, 14.0))
    cur_rb_idx = route_rb_index.get(ego_lane.get_roadblock_id(), 0)

    # 1. Build current lane centerline chain
    keep_chain = _build_lane_chain(ego_lane, route_rb_set, route_rb_index, goal_xy)
    keep_poly_g = _polyline_from_lane_chain(keep_chain)
    keep_poly_ego = _trim_polyline_from_ego(global_to_ego(keep_poly_g, ego_pose))
    keep_goal_ok, keep_goal_d = _lane_reaches_future_route(
        ego_lane, route_rb_set, route_rb_index, cur_rb_idx, goal_xy
    )

    # 2. Check upcoming traffic light status on current lane chain (for supervisory deadlock trigger)
    red_lc_ids = {
        str(tl.lane_connector_id)
        for tl in (traffic_light_data or [])
        if getattr(getattr(tl, "status", None), "name", "") in ("RED", "YELLOW")
    }
    red_light_ahead = False
    if red_lc_ids:
        for edge in keep_chain[:3]:
            if str(edge.id) in red_lc_ids:
                red_light_ahead = True
                break
        if not red_light_ahead:
            for out_e in getattr(ego_lane, "outgoing_edges", []) or []:
                if str(out_e.id) in red_lc_ids and (
                    not route_rb_set or out_e.get_roadblock_id() in route_rb_set
                ):
                    red_light_ahead = True
                    break

    # 3. Detect stationary obstacles blocking the current lane ahead (s in [1.0, 72]m)
    obs_pts_ego: List[Tuple[float, float, float, bool]] = []
    c_inv, s_inv = float(np.cos(-ego_pose[2])), float(np.sin(-ego_pose[2]))
    for obj in tracked_objects:
        tname = obj.tracked_object_type.name
        v = getattr(obj, "velocity", None)
        spd = float(np.hypot(v.x, v.y)) if v is not None else 0.0
        is_roadblock_struct = tname in ("TRAFFIC_CONE", "BARRIER", "CZONE_SIGN")
        is_static_type = is_roadblock_struct or (tname == "GENERIC_OBJECT")
        is_stopped_veh = (tname == "VEHICLE" and spd < 0.7)
        if not (is_static_type or is_stopped_veh):
            continue
        dx = float(obj.center.x) - ego_pose[0]
        dy = float(obj.center.y) - ego_pose[1]
        rx = dx * c_inv - dy * s_inv
        ry = dx * s_inv + dy * c_inv
        if -3.0 <= rx <= 75.0 and abs(ry) <= 18.0:
            # Sample 3 points along vehicle box so full footprint projects onto Frenet
            half_l = 0.5 * float(obj.box.length)
            half_w = 0.5 * float(obj.box.width)
            if is_stopped_veh and half_l > 1.0:
                oh = float(obj.center.heading) - ego_pose[2]
                co, so = float(np.cos(oh)), float(np.sin(oh))
                for off in (-half_l * 0.7, 0.0, half_l * 0.7):
                    obs_pts_ego.append((rx + off * co, ry + off * so, half_w, False))
            else:
                obs_pts_ego.append((rx, ry, max(half_l, half_w), bool(is_roadblock_struct)))

    blocked_ahead = False
    has_static_structure = False
    block_s_min, block_s_max = 1e6, -1e6
    block_d_min, block_d_max = 1e6, -1e6
    if obs_pts_ego and keep_poly_ego.shape[0] >= 2:
        pts_arr = np.array([[p[0], p[1]] for p in obs_pts_ego], dtype=np.float64)
        rad_arr = np.array([p[2] for p in obs_pts_ego], dtype=np.float64)
        struct_arr = np.array([p[3] for p in obs_pts_ego], dtype=bool)
        s_obs, d_obs = _frenet_project(pts_arr, keep_poly_ego)
        # Intrusion into ego lane: |d| - radius < 1.45m (ego half width 1.15m + 0.30m)
        in_lane = (s_obs >= 1.0) & (s_obs <= 72.0) & ((np.abs(d_obs) - rad_arr) < 1.45)
        if np.any(in_lane):
            blocked_ahead = True
            # True roadblock structure must intrude into ego's body corridor (|d|-r < 1.15m) within ~5.5s lookahead
            struct_s_lim = min(52.0, max(20.0, 5.5 * v0))
            struct_hits = (
                struct_arr
                & (s_obs >= 1.0)
                & (s_obs <= struct_s_lim)
                & ((np.abs(d_obs) - rad_arr) < 1.15)
            )
            has_static_structure = bool(np.any(struct_hits))
            block_s_min = float(np.min(s_obs[in_lane] - rad_arr[in_lane]))
            block_s_max = float(np.max(s_obs[in_lane] + rad_arr[in_lane]))
            block_d_min = float(np.min(d_obs[in_lane] - rad_arr[in_lane]))
            block_d_max = float(np.max(d_obs[in_lane] + rad_arr[in_lane]))

    # 3. Inspect same-direction adjacent lanes (left = adj[0], right = adj[1])
    adj = getattr(ego_lane, "adjacent_edges", (None, None))
    left_lane = adj[0] if adj and len(adj) > 0 else None
    right_lane = adj[1] if adj and len(adj) > 1 else None

    # Check multi-lane goal-connectivity direction (even if goal lane is 2 lanes away!)
    goal_shift_dir = 0
    if not keep_goal_ok:
        # Walk left chain of adjacent lanes
        cur_l = left_lane
        steps = 1
        while cur_l is not None and steps <= 4:
            ok_l, _ = _lane_reaches_future_route(cur_l, route_rb_set, route_rb_index, cur_rb_idx, goal_xy)
            if ok_l:
                goal_shift_dir = 1
                break
            adj_l = getattr(cur_l, "adjacent_edges", (None, None))
            cur_l = adj_l[0] if adj_l and len(adj_l) > 0 else None
            steps += 1
        if goal_shift_dir == 0:
            cur_r = right_lane
            steps = 1
            while cur_r is not None and steps <= 4:
                ok_r, _ = _lane_reaches_future_route(cur_r, route_rb_set, route_rb_index, cur_rb_idx, goal_xy)
                if ok_r:
                    goal_shift_dir = -1
                    break
                adj_r = getattr(cur_r, "adjacent_edges", (None, None))
                cur_r = adj_r[1] if adj_r and len(adj_r) > 1 else None
                steps += 1

    # 4. Build Mode 0 (nominal) & Mode 1 (yield_keep)
    v_cruise = min(speed_lim * 0.92, max(v0, 7.5))
    ref_nominal = _sample_trajectory_along_polyline(keep_poly_ego, v0, v_cruise, horizon_steps)
    stop_s = max(1.0, block_s_min - 6.0) if blocked_ahead else None
    v_yield = min(v0 * 0.45, 3.5) if not blocked_ahead else min(v_cruise, 6.0)
    ref_yield = _sample_trajectory_along_polyline(
        keep_poly_ego, v0, v_yield, horizon_steps, stop_at_s=stop_s
    )

    corridors: List[HomotopyCorridor] = [
        HomotopyCorridor(
            mode_name="nominal",
            reference_ego=ref_nominal,
            centerline_ego=keep_poly_ego,
            guidance_strength=0.0,  # STRICTLY UNCONDITIONAL
            is_goal_connected=keep_goal_ok,
            is_oncoming_overtake=False,
            blocked_ahead=blocked_ahead,
            has_static_structure=has_static_structure,
            red_light_ahead=red_light_ahead,
            speed_limit=speed_lim,
            lane_shift_dir=0,
            valid=True,
        ),
        HomotopyCorridor(
            mode_name="yield_keep",
            reference_ego=ref_yield,
            centerline_ego=keep_poly_ego,
            guidance_strength=1.4,
            is_goal_connected=keep_goal_ok,
            is_oncoming_overtake=False,
            blocked_ahead=blocked_ahead,
            has_static_structure=has_static_structure,
            red_light_ahead=red_light_ahead,
            speed_limit=speed_lim,
            lane_shift_dir=0,
            valid=True,
        ),
    ]

    # 5. Build Mode 2 (left_corridor) & Mode 3 (right_corridor)
    for side, mode_name, adj_lane in [(1, "left_corridor", left_lane), (-1, "right_corridor", right_lane)]:
        is_oncoming = False
        is_goal_conn = False
        valid = True
        if adj_lane is not None:
            chain = _build_lane_chain(adj_lane, route_rb_set, route_rb_index, goal_xy)
            poly_g = _polyline_from_lane_chain(chain)
            poly_ego = _trim_polyline_from_ego(global_to_ego(poly_g, ego_pose))
            adj_ok, _ = _lane_reaches_future_route(adj_lane, route_rb_set, route_rb_index, cur_rb_idx, goal_xy)
            is_goal_conn = bool(adj_ok or (goal_shift_dir == side))
            g_strength = 3.2 if (is_goal_conn and not keep_goal_ok) else (4.5 if blocked_ahead else 1.8)
            v_des = min(speed_lim * 0.88, max(v0, 7.5))
            ref = _sample_trajectory_along_polyline(poly_ego, v0, v_des, horizon_steps, accel_max=2.0)
        elif blocked_ahead:
            # No same-direction adjacent lane, but current lane is blocked -> check drivable bypass (e.g., oncoming overtake)
            req_offset = (
                (max(0.0, block_d_max) + 1.95) if side > 0 else (max(0.0, -block_d_min) + 1.95)
            )
            req_offset = float(np.clip(req_offset, 2.2, 4.4))
            poly_ego, ok_bypass = _offset_polyline_around_blockage(
                keep_poly_ego, ego_pose, drivable_cache, side, block_s_min, block_s_max, req_offset
            )
            is_oncoming = True
            is_goal_conn = keep_goal_ok
            valid = ok_bypass
            g_strength = 5.5 if ok_bypass else 0.6
            # Controlled speed for tight close-range obstacle bypasses
            v_des = 5.0 if block_s_min < 14.0 else min(speed_lim * 0.72, max(v0, 6.5))
            ref = _sample_trajectory_along_polyline(poly_ego, v0, v_des, horizon_steps, accel_max=2.0)
        else:
            # Gentle drivable-area-safe nudge exploration
            poly_ego, ok_nudge = _offset_polyline_around_blockage(
                keep_poly_ego, ego_pose, drivable_cache, side, 8.0, 28.0, 1.35
            )
            is_oncoming = False
            is_goal_conn = keep_goal_ok
            valid = ok_nudge
            g_strength = 1.0 if ok_nudge else 0.0
            v_des = min(speed_lim * 0.85, max(v0, 7.0))
            ref = _sample_trajectory_along_polyline(poly_ego, v0, v_des, horizon_steps)

        corridors.append(
            HomotopyCorridor(
                mode_name=mode_name,
                reference_ego=ref,
                centerline_ego=poly_ego,
                guidance_strength=g_strength,
                is_goal_connected=is_goal_conn,
                is_oncoming_overtake=is_oncoming,
                blocked_ahead=blocked_ahead,
                has_static_structure=has_static_structure,
                red_light_ahead=red_light_ahead,
                speed_limit=speed_lim,
                lane_shift_dir=side,
                valid=valid,
            )
        )

    return corridors
