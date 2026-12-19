"""Temporal (order) homotopy classes: s-t occupancy, natural class, retiming."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from hcd.homotopy.order_classes import (
    AHEAD,
    BEHIND,
    EGO_FRONT_M,
    EGO_REAR_M,
    AgentForecast,
    OrderConfig,
    _stations,
    forecast_agents,
    path_occupancies,
    realize_order_classes,
)

CFG = OrderConfig()
H = CFG.horizon_steps
TS = np.arange(1, H + 1) * CFG.dt


def _straight(speed: float, y_end: float = 0.0, x_shift: float = 0.0, T: int = 80) -> np.ndarray:
    """Constant-speed path that shifts by `y_end` over 25 m, starting at `x_shift`."""
    t = np.arange(1, T + 1) * 0.1
    x = speed * t
    u = np.clip((x - x_shift) / 25.0, 0.0, 1.0)
    y = y_end * u * u * u * (10 + u * (-15 + 6 * u))
    h = np.arctan2(np.gradient(y), np.gradient(x))
    return np.stack([x, y, np.cos(h), np.sin(h)], axis=-1)


def _agent(tok, x0, y0, vx, vy, length=4.8, width=1.9, ped=False, trailing=False) -> AgentForecast:
    xy = np.stack([x0 + vx * TS, y0 + vy * TS], axis=-1)
    return AgentForecast(tok, xy, np.full(H, np.arctan2(vy, vx) if (vx or vy) else 0.0), length, width, ped, trailing)


def _min_gap_behind(traj, occ):
    s = _stations(traj)
    return float(np.min(occ.s_lo - (s[occ.t_idx] + EGO_FRONT_M)))


def test_no_agent_keeps_branch_unchanged():
    traj = _straight(9.0)
    reals = realize_order_classes(traj, [], 9.0, CFG)
    assert len(reals) == 1 and reals[0].natural
    np.testing.assert_allclose(reals[0].traj, traj)


def test_cut_in_ahead_forces_behind_with_real_braking():
    # Slower car in the adjacent lane 11 m ahead cuts into ego's lane.
    traj = _straight(9.0)
    cut_in = _agent("cut", 11.0, 3.2, 6.0, -1.2)
    reals = realize_order_classes(traj, [cut_in], 9.0, CFG)
    nat = reals[0]
    assert nat.assignment == {"cut": BEHIND}
    assert nat.max_violation <= CFG.feasible_tol_m
    occ = nat.occupancies[0]
    # The branch itself runs into the car; the realization keeps ego behind it.
    assert _min_gap_behind(traj, occ) < 0.0
    assert _min_gap_behind(nat.traj, occ) > CFG.gap_behind_m - 0.1
    # The path is untouched: only arrival times change.
    assert np.max(np.abs(nat.traj[:, 1])) < 1e-6
    # Passing ahead of a car that is already ahead in a single lane is not feasible.
    assert all(r.assignment["cut"] == BEHIND for r in reals)


def test_lane_change_with_faster_rear_car_offers_both_orders():
    # Ego (8 m/s) merges left from x = 12 m; a faster car comes up the target lane.
    traj = _straight(8.0, y_end=3.5, x_shift=12.0)
    rear = _agent("rear", -20.0, 3.5, 12.0, 0.0)
    reals = realize_order_classes(traj, [rear], 8.0, CFG)
    by = {r.assignment["rear"]: r for r in reals}
    assert set(by) == {AHEAD, BEHIND}
    assert by[AHEAD].natural  # the branch's own profile is nearer to clearing first
    s_ref = _stations(traj)
    # Ahead keeps (or gains) progress; behind waits before the merge.
    assert _stations(by[AHEAD].traj)[H - 1] >= s_ref[H - 1]
    assert _stations(by[BEHIND].traj)[H - 1] < s_ref[H - 1] - 10.0
    for r in reals:
        assert r.max_violation <= CFG.feasible_tol_m


def test_immediate_merge_cannot_wait_behind_a_close_rear_car():
    # Path-velocity decomposition: when the lateral move starts at once, braking still
    # moves ego into the target lane, so only clearing ahead remains.
    traj = _straight(9.0, y_end=3.5)
    rear = _agent("rear", -14.0, 3.5, 11.0, 0.0)
    reals = realize_order_classes(traj, [rear], 9.0, CFG)
    assert [r.assignment["rear"] for r in reals] == [AHEAD]


def test_memory_keeps_committed_order_as_candidate():
    traj = _straight(8.0, y_end=3.5, x_shift=12.0)
    rear = _agent("rear", -20.0, 3.5, 12.0, 0.0)
    no_flip = replace(CFG, max_flip_agents=0)
    assert len(realize_order_classes(traj, [rear], 8.0, no_flip)) == 1
    reals = realize_order_classes(traj, [rear], 8.0, no_flip, memory={"rear": BEHIND})
    assert reals[0].assignment["rear"] == AHEAD
    assert any(r.assignment["rear"] == BEHIND for r in reals[1:])


def test_trailing_in_lane_car_and_adjacent_parallel_car_are_ignored():
    traj = _straight(9.0)
    trailing = _agent("trail", -10.0, 0.0, 12.0, 0.0, trailing=True)
    parallel = _agent("par", 2.0, 3.6, 9.0, 0.0)
    assert path_occupancies(traj, [trailing, parallel], CFG) == []


def test_forecast_agents_skips_static_and_flags_trailing():
    def obj(tok, name, x, y, vx, vy=0.0):
        return SimpleNamespace(
            track_token=tok,
            tracked_object_type=SimpleNamespace(name=name),
            center=SimpleNamespace(x=x, y=y, heading=0.0),
            box=SimpleNamespace(length=4.8, width=1.9),
            velocity=SimpleNamespace(x=vx, y=vy),
        )

    objs = [
        obj("parked", "VEHICLE", 20.0, 0.0, 0.0),
        obj("lead", "VEHICLE", 20.0, 0.0, 5.0),
        obj("trail", "VEHICLE", -12.0, 0.3, 9.0),
        obj("cone", "TRAFFIC_CONE", 10.0, 1.0, 0.0),
        obj("ped", "PEDESTRIAN", 15.0, -4.0, 0.0, 1.2),
    ]
    agents = {a.token: a for a in forecast_agents(objs, (0.0, 0.0, 0.0), CFG)}
    assert set(agents) == {"lead", "trail", "ped"}
    assert agents["trail"].trailing_in_lane and not agents["lead"].trailing_in_lane
    np.testing.assert_allclose(agents["lead"].xy[9], [25.0, 0.0])


def test_order_variants_only_differ_by_order_flag(monkeypatch):
    from dataclasses import replace
    from pathlib import Path

    import hcd.diffusion.hcd_planner as hp

    monkeypatch.setattr(hp, "Config", lambda *a, **k: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(hp.DiffusionPlanner, "__init__", lambda self, *a, **k: None)
    full = hp.build_hcd_planner(Path("/tmp"), variant="hcd_full")
    order = hp.build_hcd_planner(Path("/tmp"), variant="hcd_order")
    off = hp.build_hcd_planner(Path("/tmp"), variant="dp_pdm_offset_cbf")
    off_order = hp.build_hcd_planner(Path("/tmp"), variant="dp_pdm_offset_order")
    assert not full.hcd_cfg.enable_order_classes and not off.hcd_cfg.enable_order_classes
    assert order.hcd_cfg == replace(full.hcd_cfg, mode_variant="hcd_order", enable_order_classes=True)
    assert off_order.hcd_cfg == replace(
        off.hcd_cfg, mode_variant="dp_pdm_offset_order", enable_order_classes=True
    )


def test_order_guidance_profile_shift_and_reference_retime():
    from hcd.homotopy.order_classes import retime_reference, shift_profile_one_step

    s = np.arange(1, 81) * 0.9  # 9 m/s
    shifted = shift_profile_one_step(s)
    np.testing.assert_allclose(shifted[:5], np.arange(1, 6) * 0.9)
    assert shifted.shape == s.shape
    ref = _straight(12.0, y_end=3.5, x_shift=10.0)
    out = retime_reference(ref, shifted)
    # Same path (every new point lies on the reference polyline), new arrival stations.
    np.testing.assert_allclose(_stations(out)[:40], shifted[:40], atol=0.05)
    assert np.all(np.diff(_stations(out)) >= -1e-9)


def test_order_guided_variant_only_adds_guidance(monkeypatch):
    from dataclasses import replace as dc_replace
    from pathlib import Path

    import hcd.diffusion.hcd_planner as hp

    monkeypatch.setattr(hp, "Config", lambda *a, **k: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(hp.DiffusionPlanner, "__init__", lambda self, *a, **k: None)
    order = hp.build_hcd_planner(Path("/tmp"), variant="hcd_order")
    guided = hp.build_hcd_planner(Path("/tmp"), variant="hcd_order_guided")
    assert guided.hcd_cfg == dc_replace(order.hcd_cfg, mode_variant="hcd_order_guided", enable_order_guidance=True)
    assert guided.hcd_cfg.order_guidance_mode == "reference"
    lagged = hp.build_hcd_planner(Path("/tmp"), variant="hcd_order_guided_lagged")
    assert lagged.hcd_cfg == dc_replace(
        guided.hcd_cfg, mode_variant="hcd_order_guided_lagged", order_guidance_mode="lagged"
    )


def test_class_reference_retimes_corridor_reference_into_committed_class():
    from hcd.homotopy.order_classes import class_reference

    # No agent: the guidance target is the corridor reference itself.
    ref = _straight(9.0)
    g = class_reference(ref, [], 9.0, CFG)
    assert g.deviation == 0.0
    np.testing.assert_allclose(g.traj, ref)
    # Cut-in: the reference is slowed into the behind class, on the same path.
    g = class_reference(ref, [_agent("cut", 11.0, 3.2, 6.0, -1.2)], 9.0, CFG)
    assert g.assignment == {"cut": BEHIND} and g.deviation > 0.3
    assert np.max(np.abs(g.traj[:, 1])) < 1e-6
    # Lane change: natural class is ahead; a committed "behind" order is kept when feasible.
    lc = _straight(8.0, y_end=3.5, x_shift=12.0)
    rear = _agent("rear", -20.0, 3.5, 12.0, 0.0)
    assert class_reference(lc, [rear], 8.0, CFG).assignment == {"rear": AHEAD}
    kept = class_reference(lc, [rear], 8.0, CFG, memory={"rear": BEHIND})
    assert kept.assignment == {"rear": BEHIND} and kept.max_violation <= CFG.feasible_tol_m
    # Nothing is flipped on its own: without memory, a single class is returned.
    assert _stations(class_reference(lc, [rear], 8.0, CFG).traj)[H - 1] >= _stations(lc)[H - 1] - 1e-6


def test_ablation_variants_change_only_their_flag(monkeypatch):
    from dataclasses import replace as dc_replace
    from pathlib import Path

    import hcd.diffusion.hcd_planner as hp

    monkeypatch.setattr(hp, "Config", lambda *a, **k: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(hp.DiffusionPlanner, "__init__", lambda self, *a, **k: None)

    def cfg(name, **kw):
        return hp.build_hcd_planner(Path("/tmp"), variant=name, **kw).hcd_cfg

    order = cfg("hcd_order")
    assert cfg("hcd_order_natural_only") == dc_replace(
        order, mode_variant="hcd_order_natural_only", order_natural_only=True
    )
    assert cfg("dp_corridor_direct_order") == dc_replace(
        cfg("dp_corridor_direct_cbf"), mode_variant="dp_corridor_direct_order", enable_order_classes=True
    )
    assert cfg("hcd_order_shared_nbr") == dc_replace(
        cfg("hcd_shared_nbr"), mode_variant="hcd_order_shared_nbr", enable_order_classes=True
    )
    # hcd_shared_nbr differs from hcd_full only by sharing the nominal neighbor forecasts.
    assert cfg("hcd_shared_nbr") == dc_replace(
        cfg("hcd_full"), mode_variant="hcd_shared_nbr", share_nominal_neighbors=True
    )
    # The planner seed only moves the diffusion noise seed; the default stays 42.
    assert order.base_seed == 42
    assert cfg("hcd_order", planner_seed=7) == dc_replace(order, base_seed=7)


def test_natural_only_realization_and_post_check_agree():
    from hcd.homotopy.order_classes import assignment_violation

    traj = _straight(8.0, y_end=3.5, x_shift=12.0)
    rear = _agent("rear", -20.0, 3.5, 12.0, 0.0)
    natural_cfg = replace(CFG, max_flip_agents=0)
    reals = realize_order_classes(traj, [rear], 8.0, natural_cfg, memory=None)
    assert len(reals) == 1 and reals[0].natural
    # Full enumeration offers the other order on the same path.
    assert len(realize_order_classes(traj, [rear], 8.0, CFG, memory={"rear": BEHIND})) == 2
    # The post-hoc check reproduces the realization's own violation on its unchanged path,
    # up to re-discretizing the resampled polyline (well under the 5 cm feasibility tolerance).
    for r in realize_order_classes(traj, [rear], 8.0, CFG, memory={"rear": BEHIND}):
        assert abs(assignment_violation(r.traj, [rear], r.assignment, CFG) - r.max_violation) < 0.02
    # A trajectory that ignores the cut-in violates the behind class it was assigned.
    straight = _straight(9.0)
    cut = _agent("cut", 11.0, 3.2, 6.0, -1.2)
    assert assignment_violation(straight, [cut], {"cut": BEHIND}, CFG) > 1.0
    assert assignment_violation(straight, [cut], {}, CFG) == 0.0


def _make_mock_planner_harness(
    monkeypatch,
    variant: str,
    *,
    ego_trajs: np.ndarray,
    tracked_objects: list,
    nom_goal_ok: bool = True,
    nom_structure: bool = False,
    nom_blocked: bool = False,
    base_intervened: tuple = (False, False, False, False),
    base_coll_viol: tuple = (0.0, 0.0, 0.0, 0.0),
):
    """Build a real HCDDiffusionPlanner instance with lightweight mocked map/model/CBF."""
    from pathlib import Path
    import torch

    import hcd.diffusion.hcd_planner as hp
    from hcd.homotopy.corridors import HomotopyCorridor
    from hcd.safety.contingent_cbf import CBFShieldResult, SceneObstacles

    monkeypatch.setattr(hp, "Config", lambda *a, **k: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(hp.DiffusionPlanner, "__init__", lambda self, *a, **k: None)

    planner = hp.build_hcd_planner(Path("/tmp"), variant=variant)
    planner._map_api = None
    planner._route_roadblock_ids = []
    planner._initialization = SimpleNamespace(mission_goal=None)
    planner._future_horizon = 8.0
    planner._step_interval = 0.1
    planner._planner = SimpleNamespace(encoder=lambda x: x, decoder=None)
    planner.planner_input_to_model_inputs = lambda inp: {
        "neighbor_agents_past": torch.zeros((1, 2, 20, 11), dtype=torch.float32)
    }
    planner.observation_normalizer = lambda x: x

    def _mk_corr(idx: int, name: str, y_off: float, goal_ok: bool) -> HomotopyCorridor:
        ref = _straight(9.0, y_end=y_off)
        return HomotopyCorridor(
            mode_name=name,
            reference_ego=ref,
            centerline_ego=ref[:, :2].copy(),
            guidance_strength=0.0 if idx == 0 else 1.5,
            is_goal_connected=goal_ok,
            valid=True,
            lane_shift_dir=0 if idx < 2 else (1 if idx == 2 else -1),
            speed_limit=15.0,
            blocked_ahead=nom_blocked if idx == 0 else False,
            has_static_structure=nom_structure if idx == 0 else False,
        )

    corridors = [
        _mk_corr(0, "nominal", 0.0, nom_goal_ok),
        _mk_corr(1, "yield", 0.0, True),
        _mk_corr(2, "left_corridor", 3.5, True),
        _mk_corr(3, "right_corridor", -3.5, True),
    ]
    empty_obs = SceneObstacles(
        static_disks=np.zeros((0, 3)),
        dyn_cv_disks=np.zeros((0, 40, 3)),
        dyn_is_ped=np.zeros((0,), dtype=bool),
        dyn_is_behind=np.zeros((0,), dtype=bool),
        dyn_is_oncoming=np.zeros((0,), dtype=bool),
        dyn_init_xy=np.zeros((0, 2)),
        dyn_init_vxy=np.zeros((0, 2)),
    )
    nbr_trajs = np.zeros((4, 2, 80, 4), dtype=np.float64)

    monkeypatch.setattr(hp, "extract_homotopy_corridors", lambda **kw: corridors)
    monkeypatch.setattr(hp, "extract_scene_obstacles", lambda *a, **kw: empty_obs)
    monkeypatch.setattr(
        hp,
        "sample_homotopy_parallel_diffusion",
        lambda **kw: (ego_trajs.copy(), nbr_trajs.copy(), 0),
    )

    shield_calls = []

    def _fake_shield(traj_ego, **kw):
        # Identify branch by matching initial call index (0..3) or nearest lateral endpoint
        call_i = len(shield_calls)
        k_est = call_i if call_i < 4 else int(np.argmin([abs(traj_ego[-1, 1] - ego_trajs[j, -1, 1]) for j in range(4)]))
        shield_calls.append((call_i, k_est, traj_ego.copy()))
        is_base = call_i < 4
        return CBFShieldResult(
            trajectory_ego=traj_ego.copy(),
            intervened=bool(base_intervened[k_est]) if is_base else False,
            intervention_l2=0.5 if (is_base and base_intervened[k_est]) else 0.0,
            max_static_viol=0.0,
            max_dyn_viol=float(base_coll_viol[k_est]) if is_base else 0.0,
            max_dac_viol=0.0,
            min_clearance=2.0,
            min_dyn_clearance=2.0,
            braking_applied=0.0,
            lat_shift_max=0.0,
        )

    monkeypatch.setattr(hp, "shield_trajectory_cbf_qp", _fake_shield)
    monkeypatch.setattr(hp, "transform_predictions_to_states", lambda pred_xyh, *a, **kw: pred_xyh)
    monkeypatch.setattr(hp, "InterpolatedTrajectory", lambda states: states)

    ego_state = SimpleNamespace(
        rear_axle=SimpleNamespace(x=0.0, y=0.0, heading=0.0),
        dynamic_car_state=SimpleNamespace(speed=9.0),
    )
    current_input = SimpleNamespace(
        history=SimpleNamespace(
            ego_states=[ego_state],
            observations=[SimpleNamespace(tracked_objects=tracked_objects)],
        ),
        traffic_light_data=[],
    )
    return planner, current_input, shield_calls


def _make_tracked_vehicle(tok: str, x: float, y: float, vx: float, vy: float):
    return SimpleNamespace(
        track_token=tok,
        tracked_object_type=SimpleNamespace(name="VEHICLE"),
        center=SimpleNamespace(x=x, y=y, heading=float(np.arctan2(vy, vx) if (vx or vy) else 0.0)),
        box=SimpleNamespace(length=4.8, width=1.9),
        velocity=SimpleNamespace(x=vx, y=vy),
    )


def test_nominal_preserving_config_differs_only_by_flag(monkeypatch):
    from dataclasses import replace as dc_replace
    from pathlib import Path

    import hcd.diffusion.hcd_planner as hp

    monkeypatch.setattr(hp, "Config", lambda *a, **k: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(hp.DiffusionPlanner, "__init__", lambda self, *a, **k: None)
    v2 = hp.build_hcd_planner(Path("/tmp"), variant="hcd_order_natural_only").hcd_cfg
    v3 = hp.build_hcd_planner(Path("/tmp"), variant="hcd_order_nominal_preserving").hcd_cfg
    assert not v2.order_preserve_nominal
    assert v3 == dc_replace(v2, mode_variant="hcd_order_nominal_preserving", order_preserve_nominal=True)


def test_nominal_preserving_gate_closed_matches_hcd_full_even_with_order_conflict(monkeypatch):
    # A cut-in vehicle would strongly retime Branch 0 under v2, triggering evt_order.
    # Under v3, when baseline gate is closed, Branch 0 is untouched and matches hcd_full identically.
    trajs = np.stack([_straight(9.0), _straight(5.0), _straight(9.0, 3.5), _straight(9.0, -3.5)], axis=0)
    orig_b0 = trajs[0].copy()
    cut_in = [_make_tracked_vehicle("cut", 11.0, 3.2, 6.0, -1.2)]

    p_full, inp_f, _ = _make_mock_planner_harness(monkeypatch, "hcd_full", ego_trajs=trajs, tracked_objects=cut_in)
    out_full = p_full.compute_planner_trajectory(inp_f)

    p_v2, inp_2, _ = _make_mock_planner_harness(
        monkeypatch, "hcd_order_natural_only", ego_trajs=trajs, tracked_objects=cut_in
    )
    out_v2 = p_v2.compute_planner_trajectory(inp_2)

    p_v3, inp_3, calls_v3 = _make_mock_planner_harness(
        monkeypatch, "hcd_order_nominal_preserving", ego_trajs=trajs, tracked_objects=cut_in
    )
    out_v3 = p_v3.compute_planner_trajectory(inp_3)

    # Invariants 1, 2, 3, 7, 8:
    np.testing.assert_array_equal(out_v3, out_full)
    np.testing.assert_array_equal(trajs[0], orig_b0)
    assert p_v3.diagnostics[-1]["sup_active"] == 0.0
    assert p_v3.diagnostics[-1]["evt_order"] == 0.0
    assert p_v3.diagnostics[-1]["order_nom_modified"] == 0.0
    assert p_v3.diagnostics[-1]["order_sel_nominal"] == 1.0
    assert p_v3.diagnostics[-1]["order_n_shield"] == 4.0  # skipped alt Order when gate closed
    assert len(calls_v3) == 4
    assert p_v3._order_memory == {}
    # Contrast with v2: v2 DOES retime Branch 0 and triggers evt_order.
    assert p_v2.diagnostics[-1]["evt_order"] == 1.0
    assert p_v2.diagnostics[-1]["sup_active"] == 1.0
    assert p_v2.diagnostics[-1]["order_nom_modified"] == 1.0
    assert not np.allclose(out_v2[:, :2], out_full[:, :2])


def test_nominal_preserving_genuine_cbf_still_triggers_safety_and_preserves_b0(monkeypatch):
    trajs = np.stack([_straight(9.0), _straight(5.0), _straight(9.0, 3.5), _straight(9.0, -3.5)], axis=0)
    cut_in = [_make_tracked_vehicle("cut", 11.0, 3.2, 6.0, -1.2)]

    p_v3, inp_3, _ = _make_mock_planner_harness(
        monkeypatch,
        "hcd_order_nominal_preserving",
        ego_trajs=trajs,
        tracked_objects=cut_in,
        base_intervened=(True, False, False, False),
        base_coll_viol=(0.8, 0.0, 0.0, 0.0),
    )
    p_v3.compute_planner_trajectory(inp_3)
    d = p_v3.diagnostics[-1]
    # Invariant 4: genuine CBF intervention opens gate and can switch away from Branch 0.
    assert d["evt_safety"] == 1.0
    assert d["sup_active"] == 1.0
    assert d["order_nom_modified"] == 0.0
    cand_k, cand_info, best_c, results = p_v3.last_candidates
    assert cand_k == [0, 1, 2, 3]
    assert cand_info[0] is None
    assert all(info is not None for info in cand_info[1:])
    np.testing.assert_array_equal(results[0].trajectory_ego, trajs[0])
    assert cand_k[best_c] != 0


def test_nominal_preserving_route_structure_trigger_and_alt_order_realization(monkeypatch):
    # Left lane (k=2) has a slow cut-in vehicle that Natural Order must retime;
    # route disconnection opens the gate and selects an alternative branch with Natural Order active.
    trajs = np.stack([_straight(9.0), _straight(4.0), _straight(9.0, 3.5, x_shift=10.0), _straight(9.0, -3.5)], axis=0)
    left_blocker = [_make_tracked_vehicle("blk_left", 18.0, 3.5, 4.0, 0.0)]

    p_v3, inp_3, calls_v3 = _make_mock_planner_harness(
        monkeypatch,
        "hcd_order_nominal_preserving",
        ego_trajs=trajs,
        tracked_objects=left_blocker,
        nom_goal_ok=False,  # triggers evt_route
        nom_structure=True,  # triggers evt_structure
    )
    p_v3.compute_planner_trajectory(inp_3)
    d = p_v3.diagnostics[-1]
    # Invariants 5, 6, 8:
    assert d["evt_route"] == 1.0
    assert d["evt_structure"] == 1.0
    assert d["sup_active"] == 1.0
    assert d["order_nom_modified"] == 0.0
    cand_k, cand_info, best_c, results = p_v3.last_candidates
    assert cand_info[0] is None
    # Branch 2 (left_corridor) encountered blk_left and was retimed + re-shielded.
    assert cand_info[2] is not None and "blk_left" in cand_info[2].assignment
    assert cand_info[2].deviation > 0.1
    assert d["order_n_shield"] > 4.0 and len(calls_v3) > 4
    assert cand_k[best_c] != 0
    # Memory updated cleanly from chosen alt branch without error.
    assert p_v3._order_memory == cand_info[best_c].assignment


def test_gate_symmetric_config_differs_only_by_flag(monkeypatch):
    from dataclasses import replace as dc_replace
    from pathlib import Path

    import hcd.diffusion.hcd_planner as hp

    monkeypatch.setattr(hp, "Config", lambda *a, **k: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(hp.DiffusionPlanner, "__init__", lambda self, *a, **k: None)
    v2 = hp.build_hcd_planner(Path("/tmp"), variant="hcd_order_natural_only").hcd_cfg
    v3 = hp.build_hcd_planner(Path("/tmp"), variant="hcd_order_nominal_preserving").hcd_cfg
    v4 = hp.build_hcd_planner(Path("/tmp"), variant="hcd_order_gate_symmetric").hcd_cfg
    assert not v2.order_gate_symmetric and not v3.order_gate_symmetric
    assert v4 == dc_replace(v2, mode_variant="hcd_order_gate_symmetric", order_gate_symmetric=True)


def test_gate_symmetric_closed_gate_matches_hcd_full_and_skips_order(monkeypatch):
    # Invariants 1, 2, 5, 7, 9, 10: when baseline gate is closed, even a strong cut-in on Branch 0
    # does not open the gate, does not run Order/re-shield, and matches hcd_full identically.
    trajs = np.stack([_straight(9.0), _straight(5.0), _straight(9.0, 3.5), _straight(9.0, -3.5)], axis=0)
    orig_b0 = trajs[0].copy()
    cut_in = [_make_tracked_vehicle("cut", 11.0, 3.2, 6.0, -1.2)]

    p_full, inp_f, _ = _make_mock_planner_harness(monkeypatch, "hcd_full", ego_trajs=trajs, tracked_objects=cut_in)
    out_full = p_full.compute_planner_trajectory(inp_f)

    p_v4, inp_4, calls_v4 = _make_mock_planner_harness(
        monkeypatch, "hcd_order_gate_symmetric", ego_trajs=trajs, tracked_objects=cut_in
    )
    out_v4 = p_v4.compute_planner_trajectory(inp_4)

    np.testing.assert_array_equal(out_v4, out_full)
    np.testing.assert_array_equal(trajs[0], orig_b0)
    d = p_v4.diagnostics[-1]
    assert d["sup_active"] == 0.0
    assert d["evt_order"] == 0.0
    assert d["order_nom_modified"] == 0.0
    assert d["order_nom_mod_closed"] == 0.0
    assert d["order_sel_nominal"] == 1.0
    assert d["order_n_shield"] == 4.0
    assert len(calls_v4) == 4
    assert p_v4._order_memory == {}


def test_gate_symmetric_open_gate_runs_order_on_all_four_branches_symmetrically(monkeypatch):
    # Invariants 3, 4, 5, 6, 8, 9: when genuine CBF or route event opens the gate,
    # all K=4 branches (including Branch 0) go through Natural Order + re-shield + symmetric scoring,
    # gate is not recomputed after Order, and supervisory hold works as in HCD.
    trajs = np.stack([_straight(9.0), _straight(5.0), _straight(9.0, 3.5, x_shift=10.0), _straight(9.0, -3.5)], axis=0)
    orig_b0 = trajs[0].copy()
    cut_in = [_make_tracked_vehicle("cut", 11.0, 3.2, 6.0, -1.2)]

    p_v4, inp_4, calls_v4 = _make_mock_planner_harness(
        monkeypatch,
        "hcd_order_gate_symmetric",
        ego_trajs=trajs,
        tracked_objects=cut_in,
        nom_goal_ok=False,  # route event opens gate without CBF intervention on Branch 0
    )
    p_v4.compute_planner_trajectory(inp_4)
    d = p_v4.diagnostics[-1]
    assert d["evt_route"] == 1.0
    assert d["evt_safety"] == 0.0  # computed BEFORE Order; Order retiming did not alter gate/evt_safety
    assert d["evt_order"] == 0.0
    assert d["sup_active"] == 1.0
    assert d["order_nom_modified"] == 1.0  # Branch 0 WAS retimed symmetrically when gate opened
    assert d["order_nom_mod_closed"] == 0.0  # invariant: never modified when gate closed
    assert d["order_n_shield"] > 4.0 and len(calls_v4) > 4
    cand_k, cand_info, best_c, results = p_v4.last_candidates
    assert cand_k == [0, 1, 2, 3]
    assert all(info is not None for info in cand_info)
    assert "cut" in cand_info[0].assignment and cand_info[0].deviation > 0.1
    # Original input trajectory was not mutated; retimed result[0] differs from raw orig_b0.
    np.testing.assert_array_equal(trajs[0], orig_b0)
    assert not np.allclose(results[0].trajectory_ego[:, :2], orig_b0[:, :2])
    # Supervisory hold engaged because evt_any and best_k != 0.
    assert cand_k[best_c] != 0
    assert p_v4._supervisory_hold == 15

    # Next tick with no events: existing supervisory hold keeps gate open (Invariant 8),
    # and decrements hold cleanly without Order refreshing it.
    p_v4_next, inp_next, _ = _make_mock_planner_harness(
        monkeypatch,
        "hcd_order_gate_symmetric",
        ego_trajs=trajs,
        tracked_objects=cut_in,
        nom_goal_ok=True,
    )
    p_v4_next._prev_mode_idx = cand_k[best_c]
    p_v4_next._supervisory_hold = 15
    p_v4_next.compute_planner_trajectory(inp_next)
    d2 = p_v4_next.diagnostics[-1]
    assert d2["evt_safety"] == 0.0 and d2["evt_route"] == 0.0 and d2["evt_order"] == 0.0
    assert d2["sup_active"] == 1.0
    assert p_v4_next._supervisory_hold in (0, 14)  # either returned to nominal (0) or decremented (14), never refreshed to 15

    # Genuine CBF intervention opens gate (Invariant 6) and reset clears state between scenarios (Invariant 9).
    p_cbf, inp_cbf, _ = _make_mock_planner_harness(
        monkeypatch,
        "hcd_order_gate_symmetric",
        ego_trajs=trajs,
        tracked_objects=cut_in,
        base_intervened=(True, False, False, False),
    )
    p_cbf.compute_planner_trajectory(inp_cbf)
    assert p_cbf.diagnostics[-1]["evt_safety"] == 1.0
    assert p_cbf.diagnostics[-1]["sup_active"] == 1.0
    p_cbf._weights_loaded = True
    p_cbf.initialize(SimpleNamespace(map_api=None, route_roadblock_ids=[], mission_goal=None))
    assert p_cbf._order_memory == {} and p_cbf._supervisory_hold == 0 and p_cbf._prev_mode_idx == 0 and p_cbf.diagnostics == []


def test_phase3_matched_controls_config_and_invariants(monkeypatch):
    """Verify opt-in Phase 3 matched controls match HCD (Ours) downstream gate-symmetric Order semantics."""
    trajs = np.stack([_straight(9.0), _straight(5.0), _straight(9.0, 3.5, x_shift=10.0), _straight(9.0, -3.5)], axis=0)
    cut_in = [_make_tracked_vehicle("cut", 11.0, 3.2, 6.0, -1.2)]

    for variant, expected_posthoc, expected_shared in [
        ("dp_corridor_direct_order_gate_symmetric", "corridor_direct", False),
        ("hcd_order_gate_symmetric_shared_nbr", None, True),
    ]:
        # Closed gate: nominal preserved, no Order work
        p_closed, inp_c, calls_c = _make_mock_planner_harness(
            monkeypatch, variant, ego_trajs=trajs, tracked_objects=cut_in, nom_goal_ok=True
        )
        assert p_closed.hcd_cfg.enable_order_classes is True
        assert p_closed.hcd_cfg.order_natural_only is True
        assert p_closed.hcd_cfg.order_gate_symmetric is True
        assert p_closed.hcd_cfg.enable_deadlock_trigger is False
        assert p_closed.hcd_cfg.posthoc_proposal_mode == expected_posthoc
        assert p_closed.hcd_cfg.share_nominal_neighbors is expected_shared
        p_closed.compute_planner_trajectory(inp_c)
        dc = p_closed.diagnostics[-1]
        assert dc["sup_active"] == 0.0
        assert dc["evt_order"] == 0.0
        assert dc["order_nom_mod_closed"] == 0.0
        assert dc["order_n_shield"] == 4.0 and len(calls_c) == 4

        # Open gate: symmetric Natural Order across all K=4 branches
        p_open, inp_o, calls_o = _make_mock_planner_harness(
            monkeypatch, variant, ego_trajs=trajs, tracked_objects=cut_in, nom_goal_ok=False
        )
        p_open.compute_planner_trajectory(inp_o)
        do = p_open.diagnostics[-1]
        assert do["sup_active"] == 1.0
        assert do["evt_order"] == 0.0
        assert do["order_nom_mod_closed"] == 0.0
        assert do["order_nom_modified"] == 1.0
        assert do["order_n_shield"] > 4.0 and len(calls_o) > 4
        cand_k, cand_info, _, _ = p_open.last_candidates
        assert cand_k == [0, 1, 2, 3]
        assert all(info is not None for info in cand_info)





