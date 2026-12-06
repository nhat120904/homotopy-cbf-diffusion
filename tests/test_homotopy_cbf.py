"""Unit tests for Homotopy Corridor Guidance and Contingent Multi-Agent CBF-QP Shield."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from shapely.geometry import box as shp_box

from diffusion_planner.model.diffusion_utils import dpm_solver_pytorch as dpm
from hcd.diffusion.homotopy_sampler import _HomotopyGuidedDiTWrapper
from hcd.homotopy.corridors import DrivableAreaCache
from hcd.safety.contingent_cbf import (
    CBFConfig,
    SceneObstacles,
    shield_trajectory_cbf_qp,
)


def _make_ego_state(x: float = 0.0, y: float = 0.0, heading: float = 0.0, speed: float = 8.0):
    return SimpleNamespace(
        rear_axle=SimpleNamespace(x=x, y=y, heading=heading),
        dynamic_car_state=SimpleNamespace(speed=speed),
    )


def _make_straight_traj(speed: float = 8.0, T: int = 80, dt: float = 0.1, y_const: float = 0.0) -> np.ndarray:
    t = np.arange(1, T + 1, dtype=np.float64) * dt
    x = speed * t
    y = np.full_like(x, y_const)
    return np.stack([x, y, np.ones_like(x), np.zeros_like(x)], axis=-1)


def _make_corridor_drivable_cache(xmin=-10.0, xmax=90.0, ymin=-6.0, ymax=6.0) -> DrivableAreaCache:
    cache = DrivableAreaCache()
    poly = shp_box(xmin, ymin, xmax, ymax)
    cache._union_poly = poly
    cache._boundary = poly.boundary
    cache._center = (0.0, 0.0)
    return cache


def test_zero_intervention_fast_path():
    """Nominal safe trajectory must pass through CBF-QP with zero modification."""
    ego = _make_ego_state(speed=8.0)
    traj = _make_straight_traj(speed=8.0)
    obs = SceneObstacles(
        static_disks=np.zeros((0, 3)),
        dyn_cv_disks=np.zeros((0, 40, 3)),
        dyn_is_ped=np.zeros(0, dtype=bool),
        dyn_is_behind=np.zeros(0, dtype=bool),
        dyn_is_oncoming=np.zeros(0, dtype=bool),
        dyn_init_xy=np.zeros((0, 2)),
        dyn_init_vxy=np.zeros((0, 2)),
    )
    cache = _make_corridor_drivable_cache(ymin=-6.0, ymax=6.0)
    res = shield_trajectory_cbf_qp(traj, ego, obs, cache)
    assert not res.intervened
    assert res.intervention_l2 == 0.0
    assert np.allclose(res.trajectory_ego, traj)


def test_lateral_cbf_clears_construction_cone_and_stays_in_drivable_area():
    """Static cone near right edge of ego path must be smoothly cleared laterally without leaving road."""
    ego = _make_ego_state(speed=6.0)
    traj = _make_straight_traj(speed=6.0)
    # Place construction cone at (x=14.0, y=-0.9) intruding into ego's right bumper
    obs = SceneObstacles(
        static_disks=np.array([[14.0, -0.9, 0.60]], dtype=np.float64),
        dyn_cv_disks=np.zeros((0, 40, 3)),
        dyn_is_ped=np.zeros(0, dtype=bool),
        dyn_is_behind=np.zeros(0, dtype=bool),
        dyn_is_oncoming=np.zeros(0, dtype=bool),
        dyn_init_xy=np.zeros((0, 2)),
        dyn_init_vxy=np.zeros((0, 2)),
    )
    cache = _make_corridor_drivable_cache(ymin=-3.0, ymax=5.0)
    res = shield_trajectory_cbf_qp(traj, ego, obs, cache)
    assert res.intervened
    assert res.max_static_viol <= 1e-3
    assert res.max_dac_viol <= 1e-3
    # Ego should have shifted left (+y) around the cone
    assert np.max(res.trajectory_ego[:35, 1]) > 0.35


def test_drivable_area_cbf_pulls_offroad_trajectory_inside():
    """Trajectory drifting past road boundary must be smoothly pulled back inside drivable area."""
    ego = _make_ego_state(speed=6.0)
    t = np.arange(1, 81, dtype=np.float64) * 0.1
    x = 6.0 * t
    # Drifts smoothly right toward y=-2.8 while road edge is at y=-2.2
    y = -2.8 * np.minimum(1.0, (t / 2.5) ** 2)
    traj = np.stack([x, y, np.ones_like(x), np.zeros_like(x)], axis=-1)
    obs = SceneObstacles(
        static_disks=np.zeros((0, 3)),
        dyn_cv_disks=np.zeros((0, 40, 3)),
        dyn_is_ped=np.zeros(0, dtype=bool),
        dyn_is_behind=np.zeros(0, dtype=bool),
        dyn_is_oncoming=np.zeros(0, dtype=bool),
        dyn_init_xy=np.zeros((0, 2)),
        dyn_init_vxy=np.zeros((0, 2)),
    )
    cache = _make_corridor_drivable_cache(ymin=-2.2, ymax=6.0)
    res = shield_trajectory_cbf_qp(traj, ego, obs, cache)
    assert res.intervened
    assert res.max_dac_viol <= 0.05


def test_longitudinal_cbf_brakes_for_jaywalking_pedestrian():
    """Crossing jaywalker directly across ego lane must trigger smooth braking with zero collision."""
    ego = _make_ego_state(speed=6.5)
    traj = _make_straight_traj(speed=6.5)
    H = 40
    ts = np.arange(1, H + 1, dtype=np.float64) * 0.1
    # Pedestrian starts at (x=15.0, y=-3.2) walking across lane at vy=+1.5 m/s
    ped = np.zeros((1, H, 3), dtype=np.float64)
    ped[0, :, 0] = 15.0
    ped[0, :, 1] = -3.2 + 1.5 * np.minimum(ts, 2.8)
    ped[0, :, 2] = 1.05
    obs = SceneObstacles(
        static_disks=np.zeros((0, 3)),
        dyn_cv_disks=ped,
        dyn_is_ped=np.array([True]),
        dyn_is_behind=np.array([False]),
        dyn_is_oncoming=np.array([False]),
        dyn_init_xy=np.array([[15.0, -3.2]]),
        dyn_init_vxy=np.array([[0.0, 1.5]]),
    )
    # Narrow 1-lane road so lateral swerve isn't enough -> must brake!
    cache = _make_corridor_drivable_cache(ymin=-1.8, ymax=1.8)
    res = shield_trajectory_cbf_qp(traj, ego, obs, cache)
    assert res.intervened
    assert res.braking_applied > 0.0
    assert res.max_dyn_viol <= 1e-3


def test_early_time_homotopy_wrapper_invariants():
    """Verify Branch 0 is strictly untouched, neighbor channels untouched, and guidance shuts off at t < t_off."""

    class DummyDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model_type = "x_start"

        def forward(self, x, t, **kwargs):
            return torch.zeros_like(x)

    K, P, T = 4, 3, 10
    dit = DummyDiT()
    ns = dpm.NoiseScheduleVP(schedule="linear")
    target = torch.ones((K, 1 + T, 4)) * 2.0
    lambdas = torch.tensor([0.0, 1.5, 2.5, 2.5])
    ood_hold = torch.tensor([0.0, 0.0, 1.0, 0.0])
    wrapper = _HomotopyGuidedDiTWrapper(dit, ns, target, lambdas, ood_hold_mask=ood_hold, t_off=0.22)

    x_in = torch.zeros((K, P, (1 + T) * 4))
    # Early time t = 0.8: Branch 0 untouched, Branch 1..3 ego shifted, neighbors untouched
    out_early = wrapper(x_in, torch.full((K,), 0.8)).reshape(K, P, 1 + T, 4)
    assert torch.allclose(out_early[0], torch.zeros_like(out_early[0]))
    assert torch.allclose(out_early[:, 1:], torch.zeros_like(out_early[:, 1:]))
    assert float(out_early[2, 0, 1:, :2].mean()) > 0.5

    # Late/denoise_to_zero time t = 0.001 < t_off: Branch 0, in-dist Branch 1/3, and ALL neighbors untouched;
    # OOD bypass Branch 2 retains proximal homotopy anchor without jumping across classes
    out_late = wrapper(x_in, torch.full((K,), 0.001)).reshape(K, P, 1 + T, 4)
    assert torch.allclose(out_late[0], torch.zeros_like(out_late[0]))
    assert torch.allclose(out_late[1], torch.zeros_like(out_late[1]))
    assert torch.allclose(out_late[:, 1:], torch.zeros_like(out_late[:, 1:]))
    assert float(out_late[2, 0, 1:, :2].mean()) > 0.2
