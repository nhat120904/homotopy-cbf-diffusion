"""Unit tests for Homotopy Corridor Guidance, HCDP Verification, and Contingent CBF-QP Shield."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from shapely.geometry import box as shp_box

from diffusion_planner.model.diffusion_utils import dpm_solver_pytorch as dpm
from hcd.diffusion.hcd_planner import HCDConfig, _match_realized_corridor, build_hcd_planner
from hcd.diffusion.homotopy_sampler import (
    _HomotopyGuidedDiTWrapper,
    _lateral_only_homotopy_project,
    check_homotopy_consistency,
)
from hcd.homotopy.corridors import DrivableAreaCache, HomotopyCorridor, _frenet_project
from hcd.safety.contingent_cbf import (
    CBFConfig,
    SceneObstacles,
    _evaluate_barriers,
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


class _IdentityStateNormalizer:
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return x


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
    assert np.max(res.trajectory_ego[:35, 1]) > 0.35


def test_drivable_area_cbf_pulls_offroad_trajectory_inside():
    """Trajectory drifting past road boundary must be smoothly pulled back inside drivable area."""
    ego = _make_ego_state(speed=6.0)
    t = np.arange(1, 81, dtype=np.float64) * 0.1
    x = 6.0 * t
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
    cache = _make_corridor_drivable_cache(ymin=-1.8, ymax=1.8)
    res = shield_trajectory_cbf_qp(traj, ego, obs, cache)
    assert res.intervened
    assert res.braking_applied > 0.0
    assert res.max_dyn_viol <= 1e-3


def test_homotopy_consistency_check_obstacle_side_and_snapback():
    """HCDP must accept same-side trajectories and reject obstacle-side flips or nominal snap-backs."""
    x = np.linspace(0.5, 25.0, 40)
    nom = np.stack([x, np.zeros_like(x)], axis=-1)
    # Corridor passes cleanly to the RIGHT (y = -2.5) of obstacle at (12.0, +0.5, r=0.6)
    ref_right = np.stack([x, np.full_like(x, -2.5)], axis=-1)
    obs = np.array([[12.0, 0.5, 0.6]], dtype=np.float64)

    # Case 1: Unguided DiT stays on the RIGHT (y = -2.2) -> homotopy-consistent!
    pred_same = np.stack([x, np.full_like(x, -2.2)], axis=-1)
    assert check_homotopy_consistency(pred_same, ref_right, nom, obstacle_xyr_ego=obs) is True

    # Case 2: Unguided DiT flips to the LEFT (y = +2.0) -> obstacle-side homotopy flip!
    pred_flip = np.stack([x, np.full_like(x, 2.0)], axis=-1)
    assert check_homotopy_consistency(pred_flip, ref_right, nom, obstacle_xyr_ego=obs) is False

    # Case 3: No obstacles -> open-road/traffic maneuver stays untouched by HCDP (returns True)
    ref_lane = np.stack([x, np.full_like(x, -3.0)], axis=-1)
    pred_lane = np.stack([x, np.full_like(x, -0.2)], axis=-1)
    assert check_homotopy_consistency(pred_lane, ref_lane, nom, obstacle_xyr_ego=None) is True


def test_hcdp_wrapper_preserves_consistent_branches_and_anchors_flips():
    """Verify Branch 0 & neighbors untouched; HCDP anchors ONLY homotopy-inconsistent branches at t=0.001."""

    class DummyDiT(torch.nn.Module):
        def __init__(self, out_const: torch.Tensor):
            super().__init__()
            self.model_type = "x_start"
            self.out_const = out_const

        def forward(self, x, t, **kwargs):
            return self.out_const.clone()

    K, P, T = 4, 3, 20
    x_grid = np.linspace(1.0, 20.0, T)
    # Corridor references: Branch 0=0, Branch 1=0, Branch 2=-2.5 (right of obs), Branch 3=+2.5 (left of obs)
    ref_phys = np.zeros((K, T, 2), dtype=np.float64)
    ref_phys[:, :, 0] = x_grid[None, :]
    ref_phys[2, :, 1] = -2.5
    ref_phys[3, :, 1] = 2.5

    # Dummy DiT predicts: Branch 2 flipped to +2.0 (INCONSISTENT!), Branch 3 stayed at +2.3 (CONSISTENT!)
    dit_out = torch.zeros((K, P, 1 + T, 4))
    dit_out[:, 0, 1:, 0] = torch.from_numpy(x_grid).float()[None, :]
    dit_out[2, 0, 1:, 1] = 2.0  # flipped across obstacle at (10, 0)
    dit_out[3, 0, 1:, 1] = 2.3  # consistent with ref +2.5
    dit = DummyDiT(dit_out.reshape(K, P, -1))

    target_norm = torch.zeros((K, 1 + T, 4))
    target_norm[:, 1:, :2] = torch.from_numpy(ref_phys).float()
    lambdas = torch.tensor([0.0, 1.5, 4.0, 4.0])
    obs = np.array([[10.0, 0.0, 0.6]], dtype=np.float64)

    wrapper = _HomotopyGuidedDiTWrapper(
        dit=dit,
        noise_schedule=dpm.NoiseScheduleVP(schedule="linear"),
        state_normalizer=_IdentityStateNormalizer(),
        target_ego_norm=target_norm,
        ref_ego_phys=ref_phys,
        guidance_lambdas=lambdas,
        obstacle_xyr_ego=obs,
        t_off=0.01,
    )

    x_in = torch.zeros((K, P, 1 + T, 4))
    x_in[:, 0, 1:, :2] = torch.from_numpy(ref_phys).float()
    out_late = wrapper(x_in.reshape(K, P, -1), torch.full((K,), 0.001)).reshape(K, P, 1 + T, 4)

    # Branch 0 and ALL neighbors untouched
    assert torch.allclose(out_late[0], dit_out[0])
    assert torch.allclose(out_late[:, 1:], dit_out[:, 1:])
    # Branch 3 (homotopy-consistent) accepted UNTOUCHED from DiT
    assert torch.allclose(out_late[3, 0], dit_out[3, 0])
    # Branch 2 (flipped across obstacle) anchored back toward negative y
    assert float(out_late[2, 0, 1:, 1].mean()) < 0.0
    assert wrapper.hcdp_triggered_count == 1

    t_early = torch.full((K,), 0.4)
    x_flat = x_in.reshape(K, P, -1)
    on_early = wrapper(x_flat, t_early)
    assert not torch.equal(on_early, dit.out_const)
    wrapper.enable_hcdp = False
    torch.testing.assert_close(wrapper(x_flat, t_early), on_early, rtol=0, atol=0)
    torch.testing.assert_close(
        wrapper(x_flat, torch.full((K,), 0.001)), dit.out_const, rtol=0, atol=0
    )
    assert wrapper.hcdp_triggered_count == 1


def test_frenet_project_extrapolates_beyond_endpoints():
    """Distant obstacles past the polyline tip must keep true longitudinal s instead of clamping to tip."""
    centerline = np.stack([np.linspace(0.0, 45.0, 46), np.zeros(46)], axis=-1)
    pts = np.array([[67.0, 0.5], [-8.0, -1.2], [20.0, 2.0]], dtype=np.float64)
    s, d = _frenet_project(pts, centerline)
    assert np.isclose(s[0], 67.0, atol=1e-4)
    assert np.isclose(d[0], 0.5, atol=1e-4)
    assert np.isclose(s[1], -8.0, atol=1e-4)
    assert np.isclose(d[1], -1.2, atol=1e-4)
    assert np.isclose(s[2], 20.0, atol=1e-4)
    assert np.isclose(d[2], 2.0, atol=1e-4)


def test_hcdp_detects_pedestrian_surge_snapback():
    """HCDP detects crossing-pedestrian surge while leaving open road untouched."""
    x = np.linspace(1.0, 40.0, 60)
    nom = np.stack([x, np.zeros_like(x)], axis=-1)
    ref_yield = np.stack([np.linspace(0.5, 9.0, 60), np.zeros(60)], axis=-1)
    pred_surge = np.stack([np.linspace(0.5, 16.0, 60), np.zeros(60)], axis=-1)
    pred_yield = np.stack([np.linspace(0.5, 9.5, 60), np.zeros(60)], axis=-1)
    ped = np.array([[12.0, 0.5]], dtype=np.float64)

    assert check_homotopy_consistency(pred_surge, ref_yield, nom, obstacle_xyr_ego=None, ped_xy_ego=ped) is False
    assert check_homotopy_consistency(pred_yield, ref_yield, nom, obstacle_xyr_ego=None, ped_xy_ego=ped) is True
    assert check_homotopy_consistency(pred_surge, ref_yield, nom, obstacle_xyr_ego=None, ped_xy_ego=None) is True


def test_lateral_only_homotopy_projection_preserves_longitudinal_braking():
    """Lateral-only H-signature projection shifts y(s_DiT) while strictly preserving DiT longitudinal braking."""
    lane_cl = np.stack([np.linspace(0.0, 60.0, 61), np.zeros(61)], axis=-1)
    # Reference moves 0..40m with smooth shift to y=+3.5m over s in [15..35]m
    s_ref = np.linspace(0.5, 40.0, 60)
    u = np.clip((s_ref - 10.0) / 10.0, 0.0, 1.0)
    d_ref = 3.5 * (3.0 * u * u - 2.0 * u * u * u)
    ref_xy = np.stack([s_ref, d_ref], axis=-1)

    # Case 1: DiT brakes early for an oncoming vehicle (stops at x=8m) -> must preserve longitudinal stop!
    pred_braked = np.stack([np.linspace(0.2, 8.0, 60), np.zeros(60)], axis=-1)
    proj_braked = _lateral_only_homotopy_project(pred_braked, ref_xy, lane_cl, rho_lat=0.05)
    assert float(np.max(proj_braked[:, 0])) <= 8.5

    # Case 2: DiT drives straight through blocked lane (x=0.5..40m, y=0.1m) -> shifts y >= 3.0m while keeping x(t)!
    pred_straight = np.stack([s_ref, np.full(60, 0.1)], axis=-1)
    proj_bypass = _lateral_only_homotopy_project(pred_straight, ref_xy, lane_cl, rho_lat=0.05)
    assert np.allclose(proj_bypass[:, 0], s_ref, atol=0.15)
    mid_mask = (proj_bypass[:, 0] >= 20.0) & (proj_bypass[:, 0] <= 35.0)
    assert float(np.min(proj_bypass[mid_mask, 1])) >= 3.0


def test_curvature_aware_dac_margin_protects_lane_change_without_choking_straight():
    """Curved high-alat trajectory near road edge triggers preemptive CBF; straight line at y=0 uses base 0.02m."""
    cfg = CBFConfig()
    # Narrow straight road [-1.18, +1.18]: ego half-width 1.15 -> corner sd = 0.03m >= dac_corner_margin_m (0.02)
    narrow_cache = _make_corridor_drivable_cache(xmin=-10.0, xmax=90.0, ymin=-1.18, ymax=1.18)
    straight = _make_straight_traj(speed=8.0, T=40, y_const=0.0)
    cidx = np.arange(0, 40)
    obs_empty = SceneObstacles(
        static_disks=np.zeros((0, 3)),
        dyn_cv_disks=np.zeros((0, 40, 3)),
        dyn_is_ped=np.zeros(0, dtype=bool),
        dyn_is_behind=np.zeros(0, dtype=bool),
        dyn_is_oncoming=np.zeros(0, dtype=bool),
        dyn_init_xy=np.zeros((0, 2)),
        dyn_init_vxy=np.zeros((0, 2)),
    )
    _, _, dac_straight, _, _, _ = _evaluate_barriers(
        straight, (0.0, 0.0, 0.0), obs_empty, np.zeros((0, 40, 3)), narrow_cache, cfg, cidx
    )
    assert dac_straight == 0.0

    # Curved S-bend lane change approaching y=+3.5 road edge -> high a_lat raises m_road > 0.02 and triggers CBF
    t = np.arange(1, 41, dtype=np.float64) * 0.1
    u = np.clip(t / 3.0, 0.0, 1.0)
    y_curve = 2.28 * (3.0 * u * u - 2.0 * u * u * u)  # corner reaches y ~ 3.43 in a [-5, +3.5] box (sd ~ 0.07m)
    xy = np.stack([8.0 * t, y_curve], axis=-1)
    diffs = np.diff(np.vstack([np.zeros((1, 2)), xy]), axis=0)
    nrms = np.maximum(np.hypot(diffs[:, 0], diffs[:, 1]), 1e-6)
    curved = np.concatenate([xy, diffs / nrms[:, None]], axis=-1)
    edge_cache = _make_corridor_drivable_cache(xmin=-10.0, xmax=90.0, ymin=-5.0, ymax=3.50)
    _, _, dac_curve, min_cl_curve, _, act_curve = _evaluate_barriers(
        curved, (0.0, 0.0, 0.0), obs_empty, np.zeros((0, 40, 3)), edge_cache, cfg, cidx
    )
    assert dac_curve > 0.0 or min_cl_curve < cfg.trigger_margin_m
    assert len(act_curve) > 0


def test_no_deadlock_only_changes_stall_trigger(monkeypatch):
    from dataclasses import replace
    from itertools import product
    from pathlib import Path
    import hcd.diffusion.hcd_planner as hp
    from hcd.eval.interplan_runner import build_planner_by_name

    monkeypatch.setattr(hp, "Config", lambda *a, **k: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(hp.DiffusionPlanner, "__init__", lambda self, *a, **k: None)
    assert HCDConfig().enable_deadlock_trigger is False
    full = build_planner_by_name("hcd_full", Path("/tmp"))
    off = build_planner_by_name("hcd_no_deadlock", Path("/tmp"))
    with_dl = build_planner_by_name("hcd_with_deadlock", Path("/tmp"))
    assert full.cbf_cfg == off.cbf_cfg == with_dl.cbf_cfg
    assert not full.hcd_cfg.enable_deadlock_trigger
    assert not off.hcd_cfg.enable_deadlock_trigger
    assert with_dl.hcd_cfg.enable_deadlock_trigger
    assert off.hcd_cfg == replace(full.hcd_cfg, mode_variant="hcd_no_deadlock")
    assert with_dl.hcd_cfg == replace(
        full.hcd_cfg, mode_variant="hcd_with_deadlock", enable_deadlock_trigger=True
    )
    for flags in product((False, True), repeat=4):
        assert full.hcd_cfg.triggers_selection(*flags) == any(flags[:3])
        assert off.hcd_cfg.triggers_selection(*flags) == any(flags[:3])
        assert with_dl.hcd_cfg.triggers_selection(*flags) == any(flags)


def test_validation_ablation_configs_and_realized_corridor_matching(monkeypatch):
    """Verify A1 defaults stay untouched and random-K / shared-neighbor variants have expected configs."""
    cfg_default = HCDConfig()
    assert cfg_default.share_nominal_neighbors is False
    assert cfg_default.random_k_samples is None

    from pathlib import Path
    import hcd.diffusion.hcd_planner as hp_mod

    monkeypatch.setattr(hp_mod, "Config", lambda *a, **k: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(hp_mod.DiffusionPlanner, "__init__", lambda self, *a, **k: None)
    dummy_ckpt = Path("/tmp")
    shared = build_hcd_planner(dummy_ckpt, variant="hcd_shared_nbr")
    rand4 = build_hcd_planner(dummy_ckpt, variant="dp_random_k4_cbf")
    rand16 = build_hcd_planner(dummy_ckpt, variant="dp_random_k16_cbf")

    assert shared.hcd_cfg.enable_homotopy is True
    assert shared.hcd_cfg.enable_hcdp is True
    assert shared.hcd_cfg.share_nominal_neighbors is True
    assert shared.hcd_cfg.random_k_samples is None

    for planner, k_exp in ((rand4, 4), (rand16, 16)):
        assert planner.hcd_cfg.random_k_samples == k_exp
        assert planner.hcd_cfg.enable_homotopy is False
        assert planner.hcd_cfg.enable_hcdp is False
        assert planner.hcd_cfg.enable_cbf is True
        assert planner.hcd_cfg.warm_start_alpha == 0.0

    # Shared nominal neighbors yields exact zero cross-branch ensemble dispersion
    nbr0 = np.random.default_rng(0).normal(size=(4, 5, 40, 2))
    nbr_shared = np.repeat(nbr0[:1], 4, axis=0)
    nbr_ens_std = np.sqrt(np.sum(np.var(nbr_shared, axis=0), axis=-1))
    assert float(np.max(nbr_ens_std)) == 0.0

    # Permutation-invariant realized corridor matching
    c0_ref = _make_straight_traj(speed=6.0, y_const=0.0)
    c_left_ref = _make_straight_traj(speed=6.0, y_const=3.5)
    c_right_ref = _make_straight_traj(speed=6.0, y_const=-3.5)
    corridors = [
        HomotopyCorridor("nominal", c0_ref, c0_ref[:, :2], 0.0, is_goal_connected=False, lane_shift_dir=0, valid=True),
        HomotopyCorridor("yield_keep", c0_ref, c0_ref[:, :2], 1.4, is_goal_connected=False, lane_shift_dir=0, valid=True),
        HomotopyCorridor("left_corridor", c_left_ref, c_left_ref[:, :2], 3.2, is_goal_connected=True, lane_shift_dir=1, valid=True),
        HomotopyCorridor("right_corridor", c_right_ref, c_right_ref[:, :2], 3.2, is_goal_connected=True, lane_shift_dir=-1, valid=False),
    ]
    # Lane-keeping stays nominal
    assert _match_realized_corridor(_make_straight_traj(speed=6.0, y_const=0.2), corridors) is corridors[0]
    # Moving into left lane matches valid left goal-connected corridor
    assert _match_realized_corridor(_make_straight_traj(speed=6.0, y_const=3.0), corridors) is corridors[2]
    # Moving toward an INVALID right corridor never assigns invalid corridor metadata
    assert _match_realized_corridor(_make_straight_traj(speed=6.0, y_const=-3.4), corridors) is corridors[0]
