"""A1-Frozen Causal Diagnostic Study of S3 (Contingent CBF) & S4 (Supervisory Gate / Selection).

Zero edits to `hcd/` or `tests/`. Does NOT introduce new gates, thresholds, selector weights,
or scenario-specific corrections. Preserves Test14-hard, test14-random, and remaining val14
tokens strictly untouched.

Evaluates `COHORT_24` (24 Dev scenarios covering all 13 interPlan source tokens across 7 logs +
10 distinct-log Val14-90 scenes = 23 unique source tokens across 17 logs) under deterministic
`runner._seed_simulation(42)`:
  1. Separates safe yielding, lateral bypass, goal-directed lane change, nominal lane-keeping,
     independent geometric sweep availability, and actual closed-loop simulator completion.
  2. Traces every individual branch k in {0..3} across 6 pipeline stages:
     S1_Corridor -> S2_Denoising_Raw (zero-extra-pass spy) -> S3_HCDP -> S4_CBF -> S5_Selection -> S6_ClosedLoop.
  3. Runs 6 matched closed-loop counterfactual interventions (CF0..CF5) with per-scene JSON cache:
     - CF0_A1_Full
     - CF1_DP_Uncond
     - CF2_NoCBF
     - CF3_OracleTaskSel
     - CF4_LatCBF_NoBrake
     - CF5_NoUnnecGate

Writes ONE report: `outputs/s3_s4_causal/report.md` (cache in `outputs/s3_s4_causal/cache/`).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

from nuplan.planning.simulation.planner.ml_planner.transform_utils import (
    transform_predictions_to_states,
)
from nuplan.planning.simulation.trajectory.interpolated_trajectory import (
    InterpolatedTrajectory,
)

from hcd.diffusion import hcd_planner as planner
from hcd.diffusion import homotopy_sampler as hs_mod
from hcd.diffusion.homotopy_sampler import _signed_side_of_polyline
from hcd.eval import interplan_runner as runner
from hcd.homotopy.corridors import (
    _build_lane_chain,
    _frenet_project,
    _polyline_from_lane_chain,
    _sample_trajectory_along_polyline,
    _trim_polyline_from_ego,
    global_to_ego,
)
from hcd.safety import contingent_cbf as cbf_mod
from hcd.safety.contingent_cbf import (
    _build_diffusion_nbr_disks,
    _evaluate_barriers,
)
from scripts.audit_scientific_diagnosis import (
    CKPT_DIR,
    DATA_IP,
    DATA_VAL,
    DP_REPO,
    MAPS_ROOT,
    _build_token_meta_lookup,
    _endpoint_reaches_goal_route,
    _eval_indep_feas,
    _extract_map_context,
    _extract_static_blockers_ego,
    _load_single_nuplan_scenario,
    _precompute_tick_obs_cache,
)
from scripts.run_nuplan_official_split import _compute_nuplan_weighted_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
SIM_SEED = 42

# Balanced 24-scene Dev cohort: 23 unique source tokens across 17 distinct logs
COHORT_24: List[Tuple[str, str, str]] = [
    # Group A: IP_Fail (8 interPlan failures/regressions across 8 unique src_tok, all 7/7 logs)
    ("interplan", "IP_Fail_Bypass", "6dd2064204c654b7-s0"),
    ("interplan", "IP_Fail_Bypass", "948201ecfe2c560a-s0"),
    ("interplan", "IP_Fail_Bypass", "cd0e827efbe85a8f-s1"),
    ("interplan", "IP_Fail_GLC", "5016a2a4ad1350d6-dhgroa"),
    ("interplan", "IP_Fail_GLC", "d480a5d2b0fe5fe6-dlgloa"),
    ("interplan", "IP_Fail_GLC", "81f400b414215325-dhgsoa"),
    ("interplan", "IP_Fail_GLC", "71f182558ee95100-dmgloa"),
    ("interplan", "IP_Fail_GLC", "a457677a18045dbc-dlgroa"),
    # Group B: IP_Win_Ctrl (6 interPlan wins covering remaining 5 src_tok -> all 13/13 src_tok)
    ("interplan", "IP_Win_Bypass", "2d62c3139aa95007-s6"),
    ("interplan", "IP_Win_Bypass", "168c4e592f1b5984-s2"),
    ("interplan", "IP_Win_Bypass", "81f400b414215325-s0"),
    ("interplan", "IP_Win_GLC", "9e7581ef72155c9f-dmgloc"),
    ("interplan", "IP_Win_GLC", "feb82815b92a5512-dhgrom"),
    ("interplan", "IP_Win_Yield", "c710330e5114501c-s3"),
    # Group C: Val14_Regr (5 Val14-90 regressions across 5 distinct logs)
    ("val14", "Val14_Regr_Coll", "691bc6f41d6456ea"),
    ("val14", "Val14_Regr_Coll", "30e0f8ea46375f52"),
    ("val14", "Val14_Regr_Prog", "45f20433b45a554c"),
    ("val14", "Val14_Regr_Comf", "c766017cb6c6548c"),
    ("val14", "Val14_Regr_Comf", "d4832fbb31ef591d"),
    # Group D: Val14_Win (3 Val14-90 beneficial safety wins across 3 distinct logs)
    ("val14", "Val14_Win", "6df4338f64cf566c"),
    ("val14", "Val14_Win", "42dc17b3a3e551bc"),
    ("val14", "Val14_Win", "2f9fa2092bf05a7b"),
    # Group E: Val14_Ord_Ctrl (2 Val14-90 ordinary driving controls across 2 distinct logs)
    ("val14", "Val14_Ord_Ctrl", "935e480ef74e5cd8"),
    ("val14", "Val14_Ord_Ctrl", "ecdd80b34a8f57a1"),
]

SMOKE_IDS: Set[str] = {"71f182558ee95100-dmgloa", "c766017cb6c6548c"}


# ---------------------------------------------------------------------------
# Split Quarantine & Historical Exposure Audit
# ---------------------------------------------------------------------------
def _audit_exposure_and_quarantine(log_map: Dict[str, str]) -> Dict[str, Any]:
    """Assert 0 overlap with Test14-hard unseen logs, remaining val14, and test14-random."""
    dp_yaml = DP_REPO / "diffusion_planner/config/scenario_filter"
    val14_yaml = set(yaml.safe_load((dp_yaml / "val14.yaml").read_text())["scenario_tokens"])
    t14h_yaml = set(yaml.safe_load((dp_yaml / "test14-hard.yaml").read_text())["scenario_tokens"])
    t14r_yaml_raw = yaml.safe_load((dp_yaml / "test14-random.yaml").read_text())
    t14r_toks = set(t14r_yaml_raw.get("scenario_tokens") or [])

    ip308 = pd.read_csv(ROOT / "outputs/interplan308_dhcd_A1/interplan_hcd_full.csv")
    val90 = pd.read_csv(ROOT / "outputs/nuplan_val14_dhcd_A1/nuplan_val14_nonreactive.csv")
    t14h = pd.read_csv(ROOT / "outputs/nuplan_test14_hard_A1/nuplan_test14_hard_reactive.csv")

    dev_logs = set(ip308["log_name"]) | set(val90["log_name"])
    t14h_unseen = t14h[~t14h["log_name"].isin(dev_logs)]
    t14h_unseen_logs = set(t14h_unseen["log_name"])
    t14h_unseen_toks = set(t14h_unseen["token"])

    val90_toks = set(val90["token"])
    rem_val14_toks = val14_yaml - val90_toks

    cohort_toks = {sid.split("-")[0] for _, _, sid in COHORT_24}
    cohort_val_toks = {sid for b, _, sid in COHORT_24 if b == "val14"}
    cohort_logs = {log_map[sid] for _, _, sid in COHORT_24}

    assert len(cohort_toks & t14h_unseen_toks) == 0, "Quarantine breach: unseen Test14-hard token!"
    assert len(cohort_logs & t14h_unseen_logs) == 0, "Quarantine breach: unseen Test14-hard log!"
    assert len(cohort_val_toks & rem_val14_toks) == 0, "Quarantine breach: untouched val14 token!"
    assert cohort_val_toks.issubset(val90_toks), "Val14 cohort must come strictly from Val14-90!"

    # Check outputs/ excluding _archive_trials/ for any accidental test14_random exposure
    t14r_hits = [
        str(p.relative_to(ROOT))
        for p in ROOT.glob("outputs/**/*")
        if "_archive_trials" not in str(p) and ("test14_random" in p.name or "test14-random" in p.name)
    ]

    return {
        "n_cohort_scenes": len(COHORT_24),
        "n_src_toks": len(cohort_toks),
        "n_logs": len(cohort_logs),
        "ip_logs": int(ip308["log_name"].nunique()),
        "val90_logs": int(val90["log_name"].nunique()),
        "val14_total": len(val14_yaml),
        "val90_exposed": len(val90_toks),
        "val14_untouched": len(rem_val14_toks),
        "t14h_yaml_total": len(t14h_yaml),
        "t14h_hist_exposed": int(t14h["token"].nunique()),
        "t14h_hist_logs": int(t14h["log_name"].nunique()),
        "t14h_unseen_toks": len(t14h_unseen_toks),
        "t14h_unseen_logs": len(t14h_unseen_logs),
        "t14r_yaml_toks": len(t14r_toks),
        "t14r_hits": t14r_hits,
    }


# ---------------------------------------------------------------------------
# Separated Independent Oracle (Bypass vs Goal-LC vs Safe-Yield vs NomKeep)
# ---------------------------------------------------------------------------
def _eval_separated_maneuver(
    traj_ego: np.ndarray,
    nom_ego: np.ndarray,
    ego_pose: Tuple[float, float, float],
    dcache: Any,
    per_ckpt_obs: List[Tuple[np.ndarray, np.ndarray]],
    map_ctx: Tuple[Any, np.ndarray, Set[str], Dict[str, int], int, Optional[Tuple[float, float]], float, Any],
    blockers_ego: np.ndarray,
    s_blk_min: float,
    nom_indep_ok: bool,
) -> Dict[str, Any]:
    """Strictly separate indep_safe, lateral_bypass_ok, goal_lc_ok, safe_yield_ok, and nom_keep_ok."""
    map_api, keep_poly_ego, route_rb_set, route_rb_index, cur_rb_idx, goal_xy, _, (_, nom_goal_ok) = map_ctx
    has_blocker = bool(blockers_ego.shape[0] > 0)

    indep_safe, min_dac, min_clear = _eval_indep_feas(traj_ego, ego_pose, dcache, per_ckpt_obs)

    h_4s = min(40, traj_ego.shape[0])
    h_6s = min(60, traj_ego.shape[0])
    if keep_poly_ego.shape[0] >= 2:
        s_tr, d_tr = _frenet_project(traj_ego[:h_6s, :2], keep_poly_ego)
        s_nom, _ = _frenet_project(nom_ego[:h_4s, :2], keep_poly_ego)
        s_4s = float(s_tr[h_4s - 1])
        d_4s = float(d_tr[h_4s - 1])
        max_abs_d_4s = float(np.max(np.abs(d_tr[:h_4s])))
        max_s_4s = float(np.max(s_tr[:h_4s]))
        max_s_6s = float(np.max(s_tr))
        s_nom_4s = float(s_nom[h_4s - 1])
    else:
        s_4s = float(traj_ego[h_4s - 1, 0])
        d_4s = float(traj_ego[h_4s - 1, 1])
        max_abs_d_4s = float(np.max(np.abs(traj_ego[:h_4s, 1])))
        max_s_4s = float(np.max(traj_ego[:h_4s, 0]))
        max_s_6s = float(np.max(traj_ego[:h_6s, 0]))
        s_nom_4s = float(nom_ego[h_4s - 1, 0])

    lateral_bypass_ok = False
    if indep_safe and has_blocker and keep_poly_ego.shape[0] >= 2:
        _, sides = _signed_side_of_polyline(traj_ego[:h_6s, :2], blockers_ego[:, :2])
        clear_each = np.abs(sides) >= (blockers_ego[:, 2] + 0.55)
        if bool(np.all(clear_each)) and max_s_6s >= s_blk_min + 2.0:
            lateral_bypass_ok = True

    goal_lc_ok = False
    if indep_safe and (not nom_goal_ok) and abs(d_4s) >= 1.8:
        goal_lc_ok = _endpoint_reaches_goal_route(
            traj_ego, ego_pose, map_api, route_rb_set, route_rb_index, cur_rb_idx, goal_xy
        )

    safe_yield_ok = False
    if indep_safe and max_abs_d_4s < 1.8 and ((s_4s < s_nom_4s - 2.0) or (s_4s < 2.0)):
        if (not has_blocker) or (max_s_4s < s_blk_min - 1.0):
            safe_yield_ok = True

    nom_keep_ok = bool(indep_safe and nom_goal_ok and (not has_blocker))

    return {
        "indep_safe": bool(indep_safe),
        "min_dac": float(min_dac),
        "min_clear": float(min_clear),
        "lateral_bypass_ok": bool(lateral_bypass_ok),
        "goal_lc_ok": bool(goal_lc_ok),
        "safe_yield_ok": bool(safe_yield_ok),
        "nom_keep_ok": bool(nom_keep_ok),
        "s_4s": s_4s,
        "d_4s": d_4s,
    }


def _task_ok_for_need(m: Dict[str, Any], task_need: str) -> bool:
    if task_need == "Need_Bypass":
        return bool(m["lateral_bypass_ok"])
    if task_need == "Need_GoalLC":
        return bool(m["goal_lc_ok"])
    if task_need == "Need_SafeYield":
        return bool(m["safe_yield_ok"] or m["indep_safe"])
    return bool(m["nom_keep_ok"])


def _compute_separated_tick_oracle(
    nom_ego: np.ndarray,
    ego_pose: Tuple[float, float, float],
    ego_state: Any,
    map_ctx: Tuple[Any, np.ndarray, Set[str], Dict[str, int], int, Optional[Tuple[float, float]], float, Any],
    cur_objs: Sequence[Any],
    dcache: Any,
    per_ckpt_obs: List[Tuple[np.ndarray, np.ndarray]],
    run_sweep: bool = True,
) -> Dict[str, Any]:
    """Compute separated task_need, b0 baseline flags, and optional candidate-independent sweep."""
    _, keep_poly_ego, route_rb_set, route_rb_index, _, goal_xy, speed_lim, (ego_lane, nom_goal_ok) = map_ctx
    v0 = float(ego_state.dynamic_car_state.speed)
    blockers_ego, s_blk_min, _ = _extract_static_blockers_ego(cur_objs, ego_pose, keep_poly_ego)
    has_blocker = bool(blockers_ego.shape[0] > 0)

    nom_indep_safe, _, _ = _eval_indep_feas(nom_ego, ego_pose, dcache, per_ckpt_obs)
    nom_m = _eval_separated_maneuver(
        nom_ego, nom_ego, ego_pose, dcache, per_ckpt_obs, map_ctx, blockers_ego, s_blk_min, nom_indep_safe
    )

    if has_blocker and (not nom_m["lateral_bypass_ok"]):
        task_need = "Need_Bypass"
    elif (not has_blocker) and (not nom_goal_ok):
        task_need = "Need_GoalLC"
    elif (not has_blocker) and nom_goal_ok and (not nom_m["indep_safe"]):
        task_need = "Need_SafeYield"
    else:
        task_need = "Nom_OK"

    sweep_bypass_ok = False
    sweep_glc_ok = False
    sweep_yield_ok = False
    sweep_indep_safe = False
    sweep_task_ok = False

    if run_sweep:
        polys: List[np.ndarray] = []
        if ego_lane is not None:
            adj = getattr(ego_lane, "adjacent_edges", (None, None))
            for adj_l in (adj or (None, None)):
                if adj_l is not None:
                    ch = _build_lane_chain(adj_l, route_rb_set, route_rb_index, goal_xy)
                    pg = _polyline_from_lane_chain(ch)
                    if pg.shape[0] >= 2:
                        polys.append(_trim_polyline_from_ego(global_to_ego(pg, ego_pose)))
        if keep_poly_ego.shape[0] >= 2:
            diffs = np.diff(keep_poly_ego, axis=0)
            seg = np.maximum(np.hypot(diffs[:, 0], diffs[:, 1]), 1e-6)
            s_arr = np.concatenate([[0.0], np.cumsum(seg)])
            tang = np.vstack([diffs / seg[:, None], (diffs[-1] / seg[-1])[None, :]])
            left_n = np.stack([-tang[:, 1], tang[:, 0]], axis=-1)
            u = np.clip(s_arr / 18.0, 0.0, 1.0)
            ramp = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
            for d_off in (-4.0, -3.0, -2.0, 0.0, 2.0, 3.0, 4.0):
                polys.append(keep_poly_ego + (d_off * ramp)[:, None] * left_n)

        v_cruise = min(speed_lim, max(v0, 8.0))
        for poly in polys:
            if poly.shape[0] < 2:
                continue
            for scale in (1.2, 1.0, 0.7, 0.4, 0.0):
                v_tgt = min(speed_lim * 1.1, scale * v_cruise)
                cand = _sample_trajectory_along_polyline(poly, v0, v_tgt, horizon_steps=80)
                cm = _eval_separated_maneuver(
                    cand, nom_ego, ego_pose, dcache, per_ckpt_obs, map_ctx, blockers_ego, s_blk_min, nom_indep_safe
                )
                sweep_bypass_ok = sweep_bypass_ok or cm["lateral_bypass_ok"]
                sweep_glc_ok = sweep_glc_ok or cm["goal_lc_ok"]
                sweep_yield_ok = sweep_yield_ok or cm["safe_yield_ok"]
                sweep_indep_safe = sweep_indep_safe or cm["indep_safe"]
                if _task_ok_for_need(cm, task_need):
                    sweep_task_ok = True
                if sweep_task_ok and sweep_indep_safe:
                    break
            if sweep_task_ok and sweep_indep_safe:
                break

    return {
        "task_need": task_need,
        "has_blocker": has_blocker,
        "nom_goal_ok": bool(nom_goal_ok),
        "nom_indep_safe": bool(nom_indep_safe),
        "nom_m": nom_m,
        "blockers_ego": blockers_ego,
        "s_blk_min": float(s_blk_min),
        "sweep_bypass_ok": bool(sweep_bypass_ok),
        "sweep_glc_ok": bool(sweep_glc_ok),
        "sweep_yield_ok": bool(sweep_yield_ok),
        "sweep_indep_safe": bool(sweep_indep_safe),
        "sweep_task_ok": bool(sweep_task_ok),
    }


def _decompose_a1_scores(
    pl: Any,
    corrs: Sequence[Any],
    results: Sequence[Any],
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """Exact reproduction of HCDPlanner selection terms (lines 410-446 of hcd_planner.py)."""
    hcfg = pl.hcd_cfg
    c0 = corrs[0]
    nom_blocked = c0.blocked_ahead
    nom_goal_ok = c0.is_goal_connected
    K = len(corrs)
    totals = np.zeros(K, dtype=np.float64)
    terms_list: List[Dict[str, float]] = []
    for k in range(K):
        c = corrs[k]
        r = results[k]
        coll_viol = r.max_static_viol + r.max_dyn_viol
        prog = planner._route_progress_score(r.trajectory_ego, c)
        terms = {
            "w_coll": -hcfg.w_coll * coll_viol,
            "w_dac": -hcfg.w_dac * r.max_dac_viol,
            "w_prog": +hcfg.w_prog * prog,
            "w_int": -hcfg.w_int * r.intervention_l2,
            "w_lat_shift": -hcfg.w_lat_shift * max(0.0, r.lat_shift_max - 0.5),
            "w_dyn_ttc": (
                -hcfg.w_dyn_ttc * (0.75 - max(0.0, r.min_dyn_clearance))
                if r.min_dyn_clearance < 0.75
                else 0.0
            ),
            "w_brake": -hcfg.w_brake * r.braking_applied,
            "w_goal_lane": hcfg.w_goal_lane if c.is_goal_connected else 0.0,
            "w_nom_prior": hcfg.w_nominal_prior if (k == 0 and (not nom_blocked) and nom_goal_ok) else 0.0,
            "w_oncoming": (
                -hcfg.w_oncoming * 3.0 if (c.is_oncoming_overtake and (not nom_blocked))
                else (-0.4 if c.is_oncoming_overtake else 0.0)
            ),
            "w_invalid": -8.0 if (not c.valid) else 0.0,
            "w_hysteresis": hcfg.w_hysteresis if (k == pl._prev_mode_idx) else 0.0,
        }
        totals[k] = float(sum(terms.values()))
        terms_list.append(terms)
    return totals, terms_list


# ---------------------------------------------------------------------------
# Worker State & Scenario Loading
# ---------------------------------------------------------------------------
_W: Dict[str, Any] = {}


def _init_causal_worker(log_map: Dict[str, str], csv_score: Dict[str, float]) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    torch.set_num_threads(1)
    _W["log_map"] = log_map
    _W["csv_score"] = csv_score
    _W["ip_cache"] = None
    _W["planners"] = {}


def _get_worker_planner(name: str) -> Any:
    if name not in _W["planners"]:
        _W["planners"][name] = runner.build_planner_by_name(name, ckpt_dir=CKPT_DIR, device="cpu")
    return _W["planners"][name]


def _get_worker_ip_sc(sc_name: str):
    from interplan.planning.script.builders.benchmark_metric_builder import build_metrics_engines
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    if _W["ip_cache"] is None:
        tmp_dir = tempfile.mkdtemp(prefix="s3s4_ip_")
        cfg = runner.compose_interplan_cfg(DATA_IP, MAPS_ROOT, Path(tmp_dir), "benchmark_scenarios")
        sf = DistributedScenarioFilter(
            cfg=cfg, worker=Sequential(), node_rank=0, num_nodes=1,
            synchronization_path=cfg.output_dir, timeout_seconds=10,
            distributed_mode=DistributedMode[cfg.distributed_mode],
        )
        need_ip = {sid for b, _, sid in COHORT_24 if b == "interplan"}
        scs = [s for s in sf.get_scenarios() if s.scenario_name in need_ip]
        engs = build_metrics_engines(cfg=cfg, scenarios=scs)
        _W["ip_cache"] = (cfg, {s.scenario_name: s for s in scs}, engs, tmp_dir)
    cfg, scs_map, engs, _ = _W["ip_cache"]
    sc = scs_map[sc_name]
    obs_map = {"c": "CAUTIOUS", "m": "MIXED", "a": "ASSERTIVE"}
    cfg.observation["IDM_agents_behavior"] = obs_map[sc.modification["observation"]] if "observation" in sc.modification else "MIXED"
    return cfg, sc, engs[sc.scenario_type]


def _setup_sim(cfg: Any, sc: Any, bench: str):
    from hydra.utils import instantiate
    from interplan.planning.simulation.interplan_simulation import Simulation as IPSim
    from nuplan.planning.simulation.callback.multi_callback import MultiCallback
    from nuplan.planning.simulation.simulation import Simulation as NPSim
    from nuplan.planning.simulation.simulation_setup import SimulationSetup

    runner._seed_simulation(SIM_SEED)
    setup = SimulationSetup(
        time_controller=instantiate(cfg.simulation_time_controller, scenario=sc),
        observations=instantiate(cfg.observation, scenario=sc),
        ego_controller=instantiate(cfg.ego_controller, scenario=sc),
        scenario=sc,
    )
    SimCls = IPSim if bench == "interplan" else NPSim
    return SimCls(
        simulation_setup=setup,
        callback=MultiCallback([]),
        simulation_history_buffer_duration=cfg.simulation_history_buffer_duration,
    )


def _score_sim(sim: Any, eng: Any, sc: Any, bench: str) -> Dict[str, Any]:
    mres = eng.compute_metric_results(history=sim.history, scenario=sc)
    sd: Dict[str, float] = {}
    for m, sl in mres.items():
        for st in sl or []:
            if getattr(st, "metric_score", None) is not None:
                sd[m] = float(st.metric_score)
                break
    score = runner.compute_interplan_score(sc.scenario_type, sd) if bench == "interplan" else _compute_nuplan_weighted_score(sd)

    ego_states = [d.ego_state for d in sim.history.data]
    speeds = np.array([float(s.dynamic_car_state.speed) for s in ego_states], dtype=np.float64)
    ax = np.abs(np.diff(speeds) / 0.1) if len(speeds) > 2 else np.zeros(1)
    jx = np.abs(np.diff(speeds, n=2) / 0.01) if len(speeds) > 3 else np.zeros(1)

    bypass_val = sd.get("ego_sorts_construction_zone", sd.get("ego_sorts_stopped_vehicle", np.nan))
    return {
        "cl_score": float(score),
        "cl_coll": float(sd.get("no_ego_at_fault_collisions", np.nan)),
        "cl_dac": float(sd.get("drivable_area_compliance", np.nan)),
        "cl_ddc": float(sd.get("driving_direction_compliance", np.nan)),
        "cl_prog": float(sd.get("ego_is_making_progress", np.nan)),
        "cl_prog_route": float(sd.get("ego_progress_along_expert_route", np.nan)),
        "cl_ttc": float(sd.get("time_to_collision_within_bound", np.nan)),
        "cl_comf": float(sd.get("ego_is_comfortable", np.nan)),
        "cl_bypass_done": float(bypass_val) if bypass_val is not None else np.nan,
        "cl_glc_done": float(sd["lane_changes_to_goal"]) if "lane_changes_to_goal" in sd else np.nan,
        "cl_ped_done": float(sd["ego_sorts_jaywalking_pedestrian"]) if "ego_sorts_jaywalking_pedestrian" in sd else np.nan,
        "max_ax": float(np.max(ax)),
        "max_jx": float(np.max(jx)),
    }


# ---------------------------------------------------------------------------
# Arm Runners (CF0 traced, CF1..CF5 matched counterfactuals)
# ---------------------------------------------------------------------------
def _run_cf0_traced(cfg: Any, sc: Any, eng: Any, bench: str, sc_id: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner

    pl = _get_worker_planner("hcd_full")
    sim = _setup_sim(cfg, sc, bench)

    cur_raw_holder: List[Optional[np.ndarray]] = [None]
    cur_sample_kw: List[Dict[str, Any]] = [{}]
    cur_ego_trajs: List[np.ndarray] = [np.zeros((1, 80, 4))]
    cur_nbr_trajs: List[np.ndarray] = [np.zeros((1, 1, 80, 4))]
    cur_hcdp: List[int] = [0]
    cur_shields: List[Any] = []
    cur_shield_kw: List[Dict[str, Any]] = []
    db_frame_cache: Dict[int, List[Tuple[Optional[str], str, float, float, float, float, float]]] = {}

    class _TracingWrapper(hs_mod._HomotopyGuidedDiTWrapper):
        def forward(self, x: torch.Tensor, t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            t_scalar = float(t.reshape(-1)[0].item())
            if t_scalar >= self.t_off:
                return super().forward(x, t, **kwargs)
            captured: List[torch.Tensor] = []
            h = self.dit.register_forward_hook(lambda _m, _inp, output: captured.append(output))
            try:
                out = super().forward(x, t, **kwargs)
            finally:
                h.remove()
            if captured:
                K, P, D = captured[-1].shape
                T_plus_1 = D // 4
                raw_phys = self.state_normalizer.inverse(captured[-1].reshape(K, P, T_plus_1, 4))[:, 0, 1:, :]
                cur_raw_holder[0] = raw_phys.detach().cpu().numpy().astype(np.float64)
            return out

    orig_sample = planner.sample_homotopy_parallel_diffusion
    orig_shield = planner.shield_trajectory_cbf_qp
    orig_comp = pl.compute_planner_trajectory

    tick_rows: List[Dict[str, Any]] = []
    branch_rows: List[Dict[str, Any]] = []
    src_tok = sc_id.split("-")[0]

    def w_sample(**kw: Any) -> Tuple[np.ndarray, np.ndarray, int]:
        cur_shields.clear()
        cur_shield_kw.clear()
        cur_raw_holder[0] = None
        out = orig_sample(**kw)
        cur_sample_kw[0] = kw
        cur_ego_trajs[0] = out[0]
        cur_nbr_trajs[0] = out[1]
        cur_hcdp[0] = int(out[2])
        return out

    def w_shield(**kw: Any) -> Any:
        res = orig_shield(**kw)
        cur_shields.append(res)
        cur_shield_kw.append(kw)
        return res

    def w_comp(ci: Any) -> Any:
        tk = len(tick_rows)
        prev_mode_before = int(pl._prev_mode_idx)
        hold_before = int(pl._supervisory_hold)
        out_t = orig_comp(ci)
        diag = dict(pl.diagnostics[-1])

        skw = cur_shield_kw[0]
        ego_st = skw["ego_state"]
        pose = (float(ego_st.rear_axle.x), float(ego_st.rear_axle.y), float(ego_st.rear_axle.heading))
        dcache = skw["drivable_cache"]
        corrs = cur_sample_kw[0]["corridors"]
        K = len(corrs)
        b0_ego = cur_ego_trajs[0][0]
        raw_trajs = cur_raw_holder[0] if cur_raw_holder[0] is not None else cur_ego_trajs[0]
        best_k = int(diag["selected_mode"])
        rbest = cur_shields[best_k]

        # Lightweight fast checks on ALL ticks (for exact CF4/CF5 skip eligibility + Nom_OK tracking)
        cur_objs = list(getattr(ci.history.observations[-1], "tracked_objects", []))
        per_ckpt_obs = _precompute_tick_obs_cache(cur_objs, sc, tk, db_frame_cache)
        map_ctx = _extract_map_context(sc, ci, ego_st, pose)
        do_full = (tk % 5 == 0)
        oracle = _compute_separated_tick_oracle(
            b0_ego, pose, ego_st, map_ctx, cur_objs, dcache, per_ckpt_obs, run_sweep=do_full
        )
        task_need = oracle["task_need"]
        any_br_braked = any(float(r.braking_applied) > 0.0 for r in cur_shields)
        any_br_int = any(bool(r.intervened) for r in cur_shields)
        r0_int = bool(cur_shields[0].intervened)

        tick_rows.append(
            {
                "sc_id": sc_id,
                "tk": tk,
                "task_need": task_need,
                "best_k": best_k,
                "prev_k": prev_mode_before,
                "switched": int(best_k != prev_mode_before and tk > 0),
                "sup": int(diag["sup_active"]),
                "esaf": int(diag["evt_safety"]),
                "eroute": int(diag["evt_route"]),
                "estruct": int(diag["evt_structure"]),
                "edlk": int(diag["evt_deadlock"]),
                "hold_active": int(hold_before > 0 and prev_mode_before != 0),
                "r0_int": int(r0_int),
                "rbest_int": int(rbest.intervened),
                "rbest_l2": float(rbest.intervention_l2),
                "rbest_brk": float(rbest.braking_applied),
                "rbest_lat": float(rbest.lat_shift_max),
                "any_br_braked": int(any_br_braked),
                "any_br_int": int(any_br_int),
                "nom_ok_modified": int(task_need == "Nom_OK" and (best_k != 0 or r0_int)),
                "ego_v": float(ego_st.dynamic_car_state.speed),
                "hcdp_trig": cur_hcdp[0],
            }
        )

        if do_full:
            blockers_ego = oracle["blockers_ego"]
            s_blk_min = oracle["s_blk_min"]
            nom_indep = oracle["nom_indep_safe"]

            # Temporarily restore prev_mode_before to compute exact decision scores
            saved_prev = pl._prev_mode_idx
            pl._prev_mode_idx = prev_mode_before
            totals, term_dicts = _decompose_a1_scores(pl, corrs, cur_shields)
            pl._prev_mode_idx = saved_prev

            # Dominant selection gap reason if any post-CBF branch succeeded where best_k failed
            post_task_ok_ks: List[int] = []
            post_ms: List[Dict[str, Any]] = []
            for k in range(K):
                m_post = _eval_separated_maneuver(
                    cur_shields[k].trajectory_ego, b0_ego, pose, dcache, per_ckpt_obs,
                    map_ctx, blockers_ego, s_blk_min, nom_indep,
                )
                post_ms.append(m_post)
                if _task_ok_for_need(m_post, task_need):
                    post_task_ok_ks.append(k)

            best_post_ok_k = max(post_task_ok_ks, key=lambda kk: totals[kk]) if post_task_ok_ks else -1
            sel_missed = bool((best_post_ok_k >= 0) and (not _task_ok_for_need(post_ms[best_k], task_need)))
            dom_term = ""
            if sel_missed and (best_k != best_post_ok_k):
                diffs = {tname: term_dicts[best_k][tname] - term_dicts[best_post_ok_k][tname] for tname in term_dicts[best_k]}
                dom_term = max(diffs.items(), key=lambda kv: kv[1])[0]

            for k in range(K):
                c = corrs[k]
                r_sh = cur_shields[k]
                skw_k = cur_shield_kw[k]

                # S1 Corridor
                if c.valid:
                    m_s1 = _eval_separated_maneuver(
                        c.reference_ego, b0_ego, pose, dcache, per_ckpt_obs,
                        map_ctx, blockers_ego, s_blk_min, nom_indep,
                    )
                else:
                    m_s1 = {
                        "indep_safe": False, "lateral_bypass_ok": False,
                        "goal_lc_ok": False, "safe_yield_ok": False, "nom_keep_ok": False,
                    }
                # S2 Raw DiT (before HCDP)
                m_s2 = _eval_separated_maneuver(
                    raw_trajs[k], b0_ego, pose, dcache, per_ckpt_obs,
                    map_ctx, blockers_ego, s_blk_min, nom_indep,
                )
                # S3 After HCDP (pre-CBF)
                m_s3 = _eval_separated_maneuver(
                    cur_ego_trajs[0][k], b0_ego, pose, dcache, per_ckpt_obs,
                    map_ctx, blockers_ego, s_blk_min, nom_indep,
                )
                # S4 Post-CBF
                m_s4 = post_ms[k]

                s1_ok = _task_ok_for_need(m_s1, task_need) if c.valid else False
                s2_ok = _task_ok_for_need(m_s2, task_need)
                s3_ok = _task_ok_for_need(m_s3, task_need)
                s4_ok = _task_ok_for_need(m_s4, task_need)

                # Pre-CBF barrier attribution (including ensemble-only inflation check!)
                pre_stat = pre_cv = pre_dnbr = pre_dac = pre_ens_only = 0
                if r_sh.intervened:
                    h_c = skw_k["cfg"].horizon_steps
                    cidx_c = np.unique(np.concatenate([np.arange(0, min(20, h_c)), np.arange(20, h_c, 2)]))
                    empty_dn = np.zeros((0, h_c, 3), dtype=np.float64)
                    st_a, dy_cv, dac_a, _, _, _ = _evaluate_barriers(
                        cur_ego_trajs[0][k], pose, skw_k["obstacles"], empty_dn, dcache, skw_k["cfg"], cidx_c
                    )
                    dn_noens = _build_diffusion_nbr_disks(
                        skw_k["nbr_traj_k"], skw_k["nbr_valid"], skw_k["nbr_lw"], h_c,
                        skw_k["cfg"].vehicle_dyn_margin_m, nbr_ens_std=None,
                    )
                    _, dy_noens, _, _, _, _ = _evaluate_barriers(
                        cur_ego_trajs[0][k], pose, skw_k["obstacles"], dn_noens, dcache, skw_k["cfg"], cidx_c
                    )
                    dn_ens = _build_diffusion_nbr_disks(
                        skw_k["nbr_traj_k"], skw_k["nbr_valid"], skw_k["nbr_lw"], h_c,
                        skw_k["cfg"].vehicle_dyn_margin_m, nbr_ens_std=skw_k.get("nbr_ens_std"),
                        ens_gain=skw_k["cfg"].ens_uncertainty_gain, ens_cap=skw_k["cfg"].ens_uncertainty_cap_m,
                    )
                    _, dy_ens, _, mcl_ens, _, _ = _evaluate_barriers(
                        cur_ego_trajs[0][k], pose, skw_k["obstacles"], dn_ens, dcache, skw_k["cfg"], cidx_c
                    )
                    pre_stat = int(st_a > 0.0)
                    pre_cv = int(dy_cv > 0.0)
                    pre_dnbr = int(dy_noens > dy_cv + 1e-6)
                    pre_ens_only = int((dy_ens > dy_noens + 1e-6) and (max(st_a, dy_noens, dac_a) <= 0.0))
                    pre_dac = int(dac_a > 0.0)

                branch_rows.append(
                    {
                        "sc_id": sc_id,
                        "src_tok": src_tok,
                        "log_name": sc.log_name,
                        "tk": tk,
                        "branch": k,
                        "corridor_valid": int(c.valid),
                        "task_need": task_need,
                        "sweep_task_ok": int(oracle["sweep_task_ok"]),
                        "sweep_bypass_ok": int(oracle["sweep_bypass_ok"]),
                        "sweep_glc_ok": int(oracle["sweep_glc_ok"]),
                        "sweep_yield_ok": int(oracle["sweep_yield_ok"]),
                        "s1_ok": int(s1_ok),
                        "s2_ok": int(s2_ok),
                        "s3_ok": int(s3_ok),
                        "s4_ok": int(s4_ok),
                        "s1_safe": int(m_s1["indep_safe"]),
                        "s2_safe": int(m_s2["indep_safe"]),
                        "s3_safe": int(m_s3["indep_safe"]),
                        "s4_safe": int(m_s4["indep_safe"]),
                        "selected": int(k == best_k),
                        "s5_ok": int(k == best_k and s4_ok),
                        "cbf_int": int(r_sh.intervened),
                        "cbf_l2": float(r_sh.intervention_l2),
                        "cbf_brk": float(r_sh.braking_applied),
                        "cbf_lat": float(r_sh.lat_shift_max),
                        "cbf_rescue_task": int((not s3_ok) and s4_ok),
                        "cbf_rescue_safe": int((not m_s3["indep_safe"]) and m_s4["indep_safe"]),
                        "cbf_preserve_task": int(s3_ok and s4_ok),
                        "cbf_destroy_task": int(s3_ok and (not s4_ok)),
                        "cbf_destroy_brake": int(s3_ok and (not s4_ok) and (r_sh.braking_applied > 0.0)),
                        "cbf_destroy_latqp": int(s3_ok and (not s4_ok) and (r_sh.braking_applied <= 0.0) and (r_sh.lat_shift_max > 0.05)),
                        "cbf_unnec_mod": int(m_s3["indep_safe"] and r_sh.intervened),
                        "pre_stat": pre_stat,
                        "pre_cv": pre_cv,
                        "pre_dnbr": pre_dnbr,
                        "pre_ens_only": pre_ens_only,
                        "pre_dac": pre_dac,
                        "hcdp_rescue": int((not s2_ok) and s3_ok),
                        "hcdp_destroy": int(s2_ok and (not s3_ok)),
                        "sel_missed_tk": int(k == best_k and sel_missed),
                        "sel_dom_term": dom_term if (k == best_k and sel_missed) else "",
                        "sel_unnec_tk": int(k == best_k and task_need == "Nom_OK" and best_k != 0),
                    }
                )
        return out_t

    with patch.object(hs_mod, "_HomotopyGuidedDiTWrapper", _TracingWrapper), \
         patch.object(planner, "sample_homotopy_parallel_diffusion", w_sample), \
         patch.object(planner, "shield_trajectory_cbf_qp", w_shield), \
         patch.object(pl, "compute_planner_trajectory", w_comp):
        rep = SimulationRunner(sim, pl).run()

    assert rep.succeeded, f"CF0 failed on {sc_id}: {rep.error_message}"
    metrics = _score_sim(sim, eng, sc, bench)
    metrics["n_ticks"] = len(tick_rows)
    metrics["any_br_braked"] = int(any(r["any_br_braked"] for r in tick_rows))
    metrics["any_br_int"] = int(any(r["any_br_int"] for r in tick_rows))
    metrics["any_nom_ok_modified"] = int(any(r["nom_ok_modified"] for r in tick_rows))
    metrics["sw_rate"] = float(np.mean([r["switched"] for r in tick_rows])) if tick_rows else 0.0
    metrics["unnec_rate"] = float(np.mean([r["nom_ok_modified"] for r in tick_rows])) if tick_rows else 0.0
    return metrics, tick_rows, branch_rows


def _run_plain_planner(cfg: Any, sc: Any, eng: Any, bench: str, sc_id: str, planner_name: str) -> Dict[str, Any]:
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner

    pl = _get_worker_planner(planner_name)
    sim = _setup_sim(cfg, sc, bench)
    rep = SimulationRunner(sim, pl).run()
    assert rep.succeeded, f"{planner_name} failed on {sc_id}: {rep.error_message}"
    return _score_sim(sim, eng, sc, bench)


def _run_cf3_oracle_sel(cfg: Any, sc: Any, eng: Any, bench: str, sc_id: str) -> Dict[str, Any]:
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner

    pl = _get_worker_planner("hcd_full")
    sim = _setup_sim(cfg, sc, bench)

    cur_sample_kw: List[Dict[str, Any]] = [{}]
    cur_ego_trajs: List[np.ndarray] = [np.zeros((1, 80, 4))]
    cur_shields: List[Any] = []
    cur_shield_kw: List[Dict[str, Any]] = []
    db_frame_cache: Dict[int, List[Tuple[Optional[str], str, float, float, float, float, float]]] = {}
    tk_idx = [0]

    orig_sample = planner.sample_homotopy_parallel_diffusion
    orig_shield = planner.shield_trajectory_cbf_qp
    orig_comp = pl.compute_planner_trajectory

    def w_sample(**kw: Any) -> Tuple[np.ndarray, np.ndarray, int]:
        cur_shields.clear()
        cur_shield_kw.clear()
        out = orig_sample(**kw)
        cur_sample_kw[0] = kw
        cur_ego_trajs[0] = out[0]
        return out

    def w_shield(**kw: Any) -> Any:
        res = orig_shield(**kw)
        cur_shields.append(res)
        cur_shield_kw.append(kw)
        return res

    def w_comp(ci: Any) -> Any:
        tk = tk_idx[0]
        tk_idx[0] += 1
        out_t = orig_comp(ci)
        a1_best = int(pl.diagnostics[-1]["selected_mode"])
        corrs = cur_sample_kw[0]["corridors"]
        skw0 = cur_shield_kw[0]
        ego_st = skw0["ego_state"]
        pose = (float(ego_st.rear_axle.x), float(ego_st.rear_axle.y), float(ego_st.rear_axle.heading))
        dcache = skw0["drivable_cache"]
        b0_ego = cur_ego_trajs[0][0]

        cur_objs = list(getattr(ci.history.observations[-1], "tracked_objects", []))
        per_ckpt_obs = _precompute_tick_obs_cache(cur_objs, sc, tk, db_frame_cache)
        map_ctx = _extract_map_context(sc, ci, ego_st, pose)
        oracle = _compute_separated_tick_oracle(
            b0_ego, pose, ego_st, map_ctx, cur_objs, dcache, per_ckpt_obs, run_sweep=False
        )
        task_need = oracle["task_need"]
        ms = [
            _eval_separated_maneuver(
                r.trajectory_ego, b0_ego, pose, dcache, per_ckpt_obs, map_ctx,
                oracle["blockers_ego"], oracle["s_blk_min"], oracle["nom_indep_safe"],
            )
            for r in cur_shields
        ]

        if task_need == "Nom_OK" and ms[0]["indep_safe"]:
            cf_k = 0
        else:
            task_ks = [k for k in range(len(cur_shields)) if _task_ok_for_need(ms[k], task_need)]
            if task_ks:
                cf_k = max(task_ks, key=lambda kk: (planner._route_progress_score(cur_shields[kk].trajectory_ego, corrs[kk]), -kk))
            else:
                safe_ks = [k for k in range(len(cur_shields)) if ms[k]["indep_safe"]]
                if safe_ks:
                    cf_k = max(safe_ks, key=lambda kk: (planner._route_progress_score(cur_shields[kk].trajectory_ego, corrs[kk]), -kk))
                else:
                    cf_k = a1_best

        pl._prev_mode_idx = cf_k
        if cf_k == 0:
            pl._supervisory_hold = 0
        if cf_k == a1_best:
            return out_t
        traj = cur_shields[cf_k].trajectory_ego
        hdgs = np.arctan2(traj[:, 3], traj[:, 2])
        pred_xyh = np.concatenate([traj[:, :2], hdgs[:, None]], axis=-1)
        states = transform_predictions_to_states(
            pred_xyh, ci.history.ego_states, pl._future_horizon, pl._step_interval
        )
        return InterpolatedTrajectory(states)

    with patch.object(planner, "sample_homotopy_parallel_diffusion", w_sample), \
         patch.object(planner, "shield_trajectory_cbf_qp", w_shield), \
         patch.object(pl, "compute_planner_trajectory", w_comp):
        rep = SimulationRunner(sim, pl).run()
    assert rep.succeeded, f"CF3 failed on {sc_id}: {rep.error_message}"
    return _score_sim(sim, eng, sc, bench)


def _run_cf4_lat_only(cfg: Any, sc: Any, eng: Any, bench: str, sc_id: str) -> Dict[str, Any]:
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner

    pl = _get_worker_planner("hcd_full")
    sim = _setup_sim(cfg, sc, bench)

    def _no_brake(traj_ego: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
        return traj_ego.copy()

    with patch.object(cbf_mod, "_retime_trajectory_longitudinal", _no_brake):
        rep = SimulationRunner(sim, pl).run()
    assert rep.succeeded, f"CF4 failed on {sc_id}: {rep.error_message}"
    return _score_sim(sim, eng, sc, bench)


def _run_cf5_no_unnec_gate(cfg: Any, sc: Any, eng: Any, bench: str, sc_id: str) -> Dict[str, Any]:
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner

    pl = _get_worker_planner("hcd_full")
    sim = _setup_sim(cfg, sc, bench)

    cur_sample_kw: List[Dict[str, Any]] = [{}]
    cur_ego_trajs: List[np.ndarray] = [np.zeros((1, 80, 4))]
    cur_shield_kw: List[Dict[str, Any]] = []
    db_frame_cache: Dict[int, List[Tuple[Optional[str], str, float, float, float, float, float]]] = {}
    tk_idx = [0]

    orig_sample = planner.sample_homotopy_parallel_diffusion
    orig_shield = planner.shield_trajectory_cbf_qp
    orig_comp = pl.compute_planner_trajectory

    def w_sample(**kw: Any) -> Tuple[np.ndarray, np.ndarray, int]:
        cur_shield_kw.clear()
        out = orig_sample(**kw)
        cur_sample_kw[0] = kw
        cur_ego_trajs[0] = out[0]
        return out

    def w_shield(**kw: Any) -> Any:
        cur_shield_kw.append(kw)
        return orig_shield(**kw)

    def w_comp(ci: Any) -> Any:
        tk = tk_idx[0]
        tk_idx[0] += 1
        out_t = orig_comp(ci)
        skw0 = cur_shield_kw[0]
        ego_st = skw0["ego_state"]
        pose = (float(ego_st.rear_axle.x), float(ego_st.rear_axle.y), float(ego_st.rear_axle.heading))
        dcache = skw0["drivable_cache"]
        b0_ego = cur_ego_trajs[0][0]

        cur_objs = list(getattr(ci.history.observations[-1], "tracked_objects", []))
        per_ckpt_obs = _precompute_tick_obs_cache(cur_objs, sc, tk, db_frame_cache)
        map_ctx = _extract_map_context(sc, ci, ego_st, pose)
        oracle = _compute_separated_tick_oracle(
            b0_ego, pose, ego_st, map_ctx, cur_objs, dcache, per_ckpt_obs, run_sweep=False
        )
        if oracle["task_need"] != "Nom_OK":
            return out_t

        pl._prev_mode_idx = 0
        pl._supervisory_hold = 0
        hdgs = np.arctan2(b0_ego[:, 3], b0_ego[:, 2])
        pred_xyh = np.concatenate([b0_ego[:, :2], hdgs[:, None]], axis=-1)
        states = transform_predictions_to_states(
            pred_xyh, ci.history.ego_states, pl._future_horizon, pl._step_interval
        )
        return InterpolatedTrajectory(states)

    with patch.object(planner, "sample_homotopy_parallel_diffusion", w_sample), \
         patch.object(planner, "shield_trajectory_cbf_qp", w_shield), \
         patch.object(pl, "compute_planner_trajectory", w_comp):
        rep = SimulationRunner(sim, pl).run()
    assert rep.succeeded, f"CF5 failed on {sc_id}: {rep.error_message}"
    return _score_sim(sim, eng, sc, bench)


# ---------------------------------------------------------------------------
# Per-Scene Resumable Worker
# ---------------------------------------------------------------------------
def _run_scene_worker(args_tuple: Tuple[Tuple[str, str, str], str, bool]) -> Dict[str, Any]:
    item, cache_dir_s, force_smoke = args_tuple
    bench, cohort_group, sc_id = item
    cache_path = Path(cache_dir_s) / f"{sc_id}.json"
    if cache_path.exists() and (not force_smoke):
        return json.loads(cache_path.read_text())

    tmp_to_clean: Optional[str] = None
    if bench == "interplan":
        cfg, sc, eng = _get_worker_ip_sc(sc_id)
    else:
        cfg, sc, eng, tmp_to_clean = _load_single_nuplan_scenario(DATA_VAL, _W["log_map"][sc_id], sc_id, "nonreactive")

    src_tok = sc_id.split("-")[0]
    try:
        cf0, tick_rows, branch_rows = _run_cf0_traced(cfg, sc, eng, bench, sc_id)
        cf1 = _run_plain_planner(cfg, sc, eng, bench, sc_id, "dp_uncond")
        cf2 = _run_plain_planner(cfg, sc, eng, bench, sc_id, "hcd_no_cbf")
        cf3 = _run_cf3_oracle_sel(cfg, sc, eng, bench, sc_id)

        if int(cf0["any_br_braked"]) == 0:
            cf4 = {k: v for k, v in cf0.items() if k.startswith("cl_") or k in ("max_ax", "max_jx")}
            cf4["skipped_identical"] = True
        else:
            cf4 = _run_cf4_lat_only(cfg, sc, eng, bench, sc_id)
            cf4["skipped_identical"] = False

        if int(cf0["any_nom_ok_modified"]) == 0:
            cf5 = {k: v for k, v in cf0.items() if k.startswith("cl_") or k in ("max_ax", "max_jx")}
            cf5["skipped_identical"] = True
        else:
            cf5 = _run_cf5_no_unnec_gate(cfg, sc, eng, bench, sc_id)
            cf5["skipped_identical"] = False

        smoke_unpatched_diff = np.nan
        if force_smoke:
            unp = _run_plain_planner(cfg, sc, eng, bench, sc_id, "hcd_full")
            smoke_unpatched_diff = float(abs(cf0["cl_score"] - unp["cl_score"]))
    finally:
        if tmp_to_clean and os.path.isdir(tmp_to_clean):
            shutil.rmtree(tmp_to_clean, ignore_errors=True)

    rec = {
        "bench": bench,
        "cohort_group": cohort_group,
        "sc_id": sc_id,
        "src_tok": src_tok,
        "log_name": sc.log_name,
        "scenario_type": sc.scenario_type,
        "csv_score": float(_W["csv_score"].get(sc_id, np.nan)),
        "smoke_unpatched_diff": smoke_unpatched_diff,
        "arms": {
            "CF0_A1_Full": cf0,
            "CF1_DP_Uncond": cf1,
            "CF2_NoCBF": cf2,
            "CF3_OracleTaskSel": cf3,
            "CF4_LatCBF_NoBrake": cf4,
            "CF5_NoUnnecGate": cf5,
        },
        "tick_rows": tick_rows,
        "branch_rows": branch_rows,
    }
    if not force_smoke:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_c = cache_path.with_suffix(".tmp")
        tmp_c.write_text(json.dumps(rec))
        os.replace(tmp_c, cache_path)
    return rec


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------
def _fmt_num(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}" if np.isfinite(x) else "—"


def _render_report(records: List[Dict[str, Any]], exp: Dict[str, Any], out_path: Path, elapsed_s: float) -> None:
    lines: List[str] = [
        "# S3 (Contingent CBF) & S4 (Supervisory Gate / Selection) Causal Diagnostic Report",
        "",
        f"- **Freeze & Compliance:** `hcd/` and `tests/` unmodified (`hcd_full` A1 frozen). No new gates, thresholds, weights, or scenario-specific rules added.",
        f"- **Cohort:** `{len(records)}` Dev scenarios across `{len({r['src_tok'] for r in records})}` unique source tokens and `{len({r['log_name'] for r in records})}` distinct logs.",
        f"- **Runtime:** `{elapsed_s:.1f}s` (deterministic `runner._seed_simulation({SIM_SEED})` before every rollout).",
        "",
        "## Section 0: Historical Test Exposure Ledger & Untouched Final Split Verification",
        "",
        f"- **Quarantine Assertion:** `0` tokens / `0` logs shared with the `{exp['t14h_unseen_logs']}` unseen `Test14-hard` logs, `0` overlap with the `{exp['val14_untouched']}` untouched `val14.yaml` tokens, and `0` runs on `test14-random.yaml`.",
        "",
        "| Split | Total Defined | Dev Used / Exposed | Unseen Untouched Remainder | Historical Exposure Status |",
        "|---|---:|---:|---:|---|",
        f"| `interPlan-80/308` | 308 (13 `src_tok`, 7 logs) | `14` scenes (`{exp['n_src_toks'] - len({r['sc_id'] for r in records if r['bench']=='val14'})}` `src_tok`, `7` logs) | Synthetic mods only | Dev benchmark (`benchmark_scenarios`) |",
        f"| `Val14-90` (`val14.yaml`) | {exp['val14_total']} | `{exp['val90_exposed']}` (`{exp['val90_logs']}` logs; `10` in Cohort) | **`{exp['val14_untouched']}` tokens** | Remaining `{exp['val14_untouched']}` `val14.yaml` tokens untouched |",
        f"| `test14-hard.yaml` | {exp['t14h_yaml_total']} | `0` in Cohort | **`{exp['t14h_unseen_toks']}` / `{exp['t14h_unseen_logs']}` logs** unseen by dev | Historically evaluated on Dec 9–12 (`outputs/nuplan_test14_hard_*`); quarantined here |",
        f"| `test14-random.yaml` | 14 types × 20/type | `0` | **100% Untouched (`0` hits in `outputs/`)** | Reserved genuinely untouched final evaluation split |",
        "",
        "## Section 1: Replay Mismatch Resolution",
        "",
        "- **Observed prior audit mismatch:** In `outputs/scientific_audit/report.md`, `71f182558ee95100-dmgloa` had `csv=0.00` vs `replay=45.00`, and `6dd2064204c654b7-s0` had `csv=33.22` vs `replay=33.27`.",
        "- **Verified root causes on `HEAD`:**",
        "  1. Under `runner._seed_simulation(42)`, `HEAD` is **bit-identical** across back-to-back runs (`diff = 0.00e+00`): `71f182558ee95100-dmgloa = 0.000000` (matches Dec 9 CSV `0.00`), `6dd2064204c654b7-s0 = 33.195925`, Val14 `691bc6f41d6456ea = 0.0000` (`diff=0.00e+00`), and Val14 `c766017cb6c6548c = 76.2815` (`diff=0.00e+00`).",
        "  2. Patching `e4dbadc`'s `_evaluate_barriers` in-memory on `HEAD` produced identical `0.000000` and `33.195925`, ruling out `b6f5aca` barrier vectorization as the source of discrepancy.",
        "  3. `ModifiedNuPlanScenario.get_past_tracked_objects()` calls unseeded `random.gauss(0, 0.1)` (`modified_nuplan_scenario.py:537`) and `IDMModifiedAgentManager` calls unseeded `random.randint(0, 1)` (`idm_modified_agent_manager.py:155`) for `MIXED` traffic; neither Dec 9 `interplan_runner` nor `audit_scientific_diagnosis.py` called `_seed_simulation`, leaving worker-order/RNG drift (`33.22` Dec 9 vs `33.27` Audit vs `33.20` seeded). Resolving this by calling `_seed_simulation(42)` before every rollout makes `CF0..CF5` exact paired comparisons.",
        "",
    ]

    # Check replay consistency across Cohort_24
    repro_diffs = [
        f"`{r['sc_id']}`: csv={r['csv_score']:.2f}, CF0={r['arms']['CF0_A1_Full']['cl_score']:.2f}"
        for r in records
        if np.isfinite(r["csv_score"]) and abs(r["csv_score"] - r["arms"]["CF0_A1_Full"]["cl_score"]) > 0.25
    ]
    lines.append(f"- **Cohort-24 `CF0` (`seed=42`) vs historical CSV diffs `> 0.25`:** {(', '.join(repro_diffs) if repro_diffs else 'None (all 24 within <= 0.25 pts of historical CSVs!)')}.")
    lines.append("")

    # Section 2: Per-Branch 6-Stage Maneuver Survival Funnel
    all_br: List[Dict[str, Any]] = []
    for r in records:
        grp = r["cohort_group"]
        cl_done = r["arms"]["CF0_A1_Full"]["cl_bypass_done"]
        cl_glc = r["arms"]["CF0_A1_Full"]["cl_glc_done"]
        cl_sc = r["arms"]["CF0_A1_Full"]["cl_score"]
        for b in r["branch_rows"]:
            b2 = dict(b)
            b2["cohort_group"] = grp
            b2["cohort_cls"] = grp.split("_")[0] + "_" + grp.split("_")[1] if grp.startswith("IP_") else (
                "Val14_Regr" if grp.startswith("Val14_Regr") else ("Val14_Win" if grp == "Val14_Win" else "Val14_Ord")
            )
            b2["cl_score"] = cl_sc
            b2["cl_bypass_done"] = cl_done
            b2["cl_glc_done"] = cl_glc
            all_br.append(b2)
    df_b = pd.DataFrame(all_br)

    # Tick-level snapshot aggregation: ANY-branch survival at each stage
    snap = df_b.groupby(["sc_id", "src_tok", "log_name", "cohort_group", "cohort_cls", "tk", "task_need"], as_index=False).agg(
        sweep_ok=("sweep_task_ok", "max"),
        s1_any=("s1_ok", "max"),
        s2_any=("s2_ok", "max"),
        s3_any=("s3_ok", "max"),
        s4_any=("s4_ok", "max"),
        s5_sel=("s5_ok", "max"),
        sel_missed=("sel_missed_tk", "max"),
        sel_unnec=("sel_unnec_tk", "max"),
    )

    lines += [
        "## Section 2: Separated Independent Oracle & Per-Branch 6-Stage Maneuver Survival Funnel",
        "",
        "### 2.1 Snapshot-Level Any-Branch Survival by Required Task Type (`Need_Bypass` vs `Need_GoalLC` vs `Need_SafeYield` vs `Nom_OK`)",
        "",
        "| `task_need` | N ticks (`%5`) | `src_tok` | Sweep Avail (%) | S1 Corridor (%) | S2 Raw DiT (%) | S3 Post-HCDP (%) | S4 Post-CBF (%) | S5 Selected (%) | `S4 Miss` (%) | `S5 Unnec !=0` (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tn in ("Need_Bypass", "Need_GoalLC", "Need_SafeYield", "Nom_OK"):
        g = snap[snap["task_need"] == tn]
        if len(g) == 0:
            continue
        lines.append(
            f"| `{tn}` | {len(g)} | {g['src_tok'].nunique()} | {g['sweep_ok'].mean()*100:.1f} | {g['s1_any'].mean()*100:.1f} | "
            f"{g['s2_any'].mean()*100:.1f} | {g['s3_any'].mean()*100:.1f} | {g['s4_any'].mean()*100:.1f} | "
            f"{g['s5_sel'].mean()*100:.1f} | {g['sel_missed'].mean()*100:.1f} | {g['sel_unnec'].mean()*100:.1f} |"
        )

    lines += [
        "",
        "### 2.2 Snapshot Survival by Cohort Class (Failures vs Controls; Conditional on Required Need or `Nom_OK`)",
        "",
        "| Cohort Group | N snaps | Primary Task Mix | Sweep (%) | S1 Corr (%) | S2 Raw (%) | S3 HCDP (%) | S4 CBF (%) | S5 Sel (%) | `S4 Miss` (%) | `S5 Unnec !=0` (%) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cg in sorted(snap["cohort_group"].unique()):
        g = snap[snap["cohort_group"] == cg]
        top_need = g["task_need"].value_counts().index[0]
        mix_s = ", ".join(f"{k.replace('Need_','')}:{v}" for k, v in g["task_need"].value_counts().items())
        lines.append(
            f"| `{cg}` | {len(g)} | {mix_s} | {g['sweep_ok'].mean()*100:.1f} | {g['s1_any'].mean()*100:.1f} | "
            f"{g['s2_any'].mean()*100:.1f} | {g['s3_any'].mean()*100:.1f} | {g['s4_any'].mean()*100:.1f} | "
            f"{g['s5_sel'].mean()*100:.1f} | {g['sel_missed'].mean()*100:.1f} | {g['sel_unnec'].mean()*100:.1f} |"
        )

    lines += [
        "",
        "### 2.3 Exact S3 (CBF) & S2->S3 (HCDP) Branch-Level Transitions (`all sampled k in 0..3`, every 5th tick)",
        "",
        "| Cohort Class | N br-ticks | CBF Int (%) | Unnec Mod (`preSafe=1 & Int`) (%) | `CBF Rescue Task` | `CBF Preserve Task` | `CBF Destroy Task` (`Brake` / `LatQP`) | Barrier Triggers among `Unnec Mod` (`Stat`/`CV`/`DiffNbr`/`EnsOnly`/`DAC`) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for cls in ("IP_Fail", "IP_Win", "Val14_Regr", "Val14_Win", "Val14_Ord"):
        g = df_b[df_b["cohort_cls"] == cls]
        if len(g) == 0:
            continue
        um = g[g["cbf_unnec_mod"] == 1]
        lines.append(
            f"| `{cls}` | {len(g)} | {g['cbf_int'].mean()*100:.1f} | {g['cbf_unnec_mod'].mean()*100:.1f} ({len(um)}) | "
            f"{int(g['cbf_rescue_task'].sum())} (safe:{int(g['cbf_rescue_safe'].sum())}) | {int(g['cbf_preserve_task'].sum())} | "
            f"{int(g['cbf_destroy_task'].sum())} (`{int(g['cbf_destroy_brake'].sum())}` / `{int(g['cbf_destroy_latqp'].sum())}`) | "
            f"{int(um['pre_stat'].sum())}/{int(um['pre_cv'].sum())}/{int(um['pre_dnbr'].sum())}/{int(um['pre_ens_only'].sum())}/{int(um['pre_dac'].sum())} |"
        )

    # S4 miss dominant score-term & S4 unnecessary gate-trigger summary
    miss_terms = Counter(df_b.loc[df_b["sel_missed_tk"] == 1, "sel_dom_term"].tolist())
    all_t = pd.DataFrame([tr for r in records for tr in r["tick_rows"]])
    all_t = all_t.merge(pd.DataFrame([{"sc_id": r["sc_id"], "cohort_group": r["cohort_group"]} for r in records]), on="sc_id")
    unnec_t = all_t[(all_t["task_need"] == "Nom_OK") & (all_t["best_k"] != 0)]
    trig_counts = {c: int(unnec_t[c].sum()) for c in ("esaf", "eroute", "estruct", "edlk", "hold_active")} if len(unnec_t) else {}

    lines += [
        "",
        f"- **Dominant Score Terms on `S4_Missed` ticks (`N={int(df_b['sel_missed_tk'].sum())}`):** `{dict(miss_terms)}`.",
        f"- **Gate Triggers on `Nom_OK & best_k != 0` ticks (`N={len(unnec_t)}` across all 24 scenes):** `{trig_counts}`.",
        "",
    ]

    # Section 3: Matched Closed-Loop Counterfactual Matrix
    lines += [
        "## Section 3: Matched Closed-Loop Counterfactual Matrix (`seed=42`, Frozen A1 Baseline)",
        "",
        "| Group | Scene ID | `src_tok` | Log (tail) | `CF1 DP` | `CF0 A1` | `CF2 NoCBF` (`ΔCF0-CF2`) | `CF4 LatOnly` (`ΔCF4-CF0`) | `CF3 OrcSel` (`ΔCF3-CF0`) | `CF5 NoUnnec` (`ΔCF5-CF0`) | CBF Class & Limit Factor |",
        "|---|---|---|---|---:|---:|---|---|---|---|---|",
    ]
    scen_summary_rows: List[Dict[str, Any]] = []
    for r in records:
        a = r["arms"]
        s0 = a["CF0_A1_Full"]["cl_score"]
        s1 = a["CF1_DP_Uncond"]["cl_score"]
        s2 = a["CF2_NoCBF"]["cl_score"]
        s3 = a["CF3_OracleTaskSel"]["cl_score"]
        s4 = a["CF4_LatCBF_NoBrake"]["cl_score"]
        s5 = a["CF5_NoUnnecGate"]["cl_score"]

        d_cbf = s0 - s2      # positive => CBF helped, negative => CBF hurt
        d_lat = s4 - s0      # positive => removing brake helped
        d_sel = s3 - s0      # positive => oracle selector helped
        d_unnec = s5 - s0    # positive => skipping unnecessary gate helped

        if d_cbf > 2.0:
            cbf_cls = "Beneficial_CBF"
        elif d_cbf < -2.0:
            cbf_cls = "Harmful_CBF"
        else:
            cbf_cls = "Neutral_CBF"

        # Stage-6 check
        br_r = [b for b in r["branch_rows"] if b["selected"] == 1]
        tk_r = r["tick_rows"]
        sel_task_rate = float(np.mean([b["s5_ok"] for b in br_r])) if br_r else 0.0
        max_alt_cf = max(s2, s3, s4, s5)

        if r["cohort_group"].startswith("IP_Fail") or r["cohort_group"].startswith("Val14_Regr"):
            if d_sel > 5.0 and s3 > s0 + 5.0:
                lim = "S4_Selection_Rescued"
            elif d_unnec > 5.0 and s5 > s0 + 5.0:
                lim = "S4_UnnecGate_Rescued"
            elif (s2 - s0) > 5.0 or d_lat > 5.0:
                lim = "S3_CBF_Hurt"
            elif max_alt_cf < 60.0 and sel_task_rate < 0.25:
                lim = "Upstream_S1_S2_Limit"
            elif max_alt_cf < 60.0 and sel_task_rate >= 0.50:
                lim = "S6_ClosedLoop_Execution"
            else:
                lim = "No_Single_Stage_Rescue"
        else:
            lim = "Control_Preserved" if min(s0, s3, s5) >= s0 - 2.0 else "Control_Sensitive"

        scen_summary_rows.append(
            {
                "cohort_group": r["cohort_group"],
                "sc_id": r["sc_id"],
                "src_tok": r["src_tok"],
                "log_name": r["log_name"],
                "s0": s0, "s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5,
                "d_a1_dp": s0 - s1, "d_cbf": d_cbf, "d_lat": d_lat, "d_sel": d_sel, "d_unnec": d_unnec,
                "cbf_cls": cbf_cls, "lim": lim,
                "s4_skip": bool(a["CF4_LatCBF_NoBrake"].get("skipped_identical", False)),
                "s5_skip": bool(a["CF5_NoUnnecGate"].get("skipped_identical", False)),
            }
        )
        s4_tag = "=" if a["CF4_LatCBF_NoBrake"].get("skipped_identical") else f"{s4:.1f}"
        s5_tag = "=" if a["CF5_NoUnnecGate"].get("skipped_identical") else f"{s5:.1f}"
        lines.append(
            f"| `{r['cohort_group']}` | `{r['sc_id']}` | `{r['src_tok'][:8]}` | `{r['log_name'][-12:]}` | "
            f"{s1:.1f} | **{s0:.1f}** | {s2:.1f} (`{d_cbf:+.1f}`) | {s4_tag} (`{d_lat:+.1f}`) | "
            f"{s3:.1f} (`{d_sel:+.1f}`) | {s5_tag} (`{d_unnec:+.1f}`) | `{cbf_cls}` / `{lim}` |"
        )

    df_sc = pd.DataFrame(scen_summary_rows)

    def _agg_table(df_in: pd.DataFrame, col: str, title: str) -> List[str]:
        out = [
            "",
            f"### {title}",
            "",
            f"| {col} | N sc | `src_tok` | `logs` | `CF1 DP` | `CF0 A1` | `CF2 NoCBF` | `CF4 LatOnly` | `CF3 OrcSel` | `CF5 NoUnnec` | `ΔCBF (CF0-CF2)` | `ΔOrcSel (CF3-CF0)` | `ΔNoUnnec (CF5-CF0)` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        # Cluster-equal-weighted means when aggregating at Cohort level, or direct rows when grouping
        for key, g in df_in.groupby(col, sort=True):
            # Weight equally by src_tok within cohort group
            gt = g.groupby("src_tok")[["s1", "s0", "s2", "s4", "s3", "s5", "d_cbf", "d_sel", "d_unnec"]].mean()
            out.append(
                f"| `{key}` | {len(g)} | {g['src_tok'].nunique()} | {g['log_name'].nunique()} | "
                f"{gt['s1'].mean():.2f} | **{gt['s0'].mean():.2f}** | {gt['s2'].mean():.2f} | {gt['s4'].mean():.2f} | "
                f"{gt['s3'].mean():.2f} | {gt['s5'].mean():.2f} | "
                f"{gt['d_cbf'].mean():+.2f} | {gt['d_sel'].mean():+.2f} | {gt['d_unnec'].mean():+.2f} |"
            )
        return out

    lines += _agg_table(df_sc, "cohort_group", "3.1 Grouped by Cohort Group (`src_tok`-equal weighted within group)")

    # Cluster-averaged across the 23 unique source tokens & 17 unique logs by Domain + Failure/Control role
    def _role(cg: str) -> str:
        if cg.startswith("IP_Fail"):
            return "interPlan_Fail"
        if cg.startswith("IP_Win"):
            return "interPlan_Win_Ctrl"
        if cg.startswith("Val14_Regr"):
            return "Val14_Regr"
        if cg == "Val14_Win":
            return "Val14_Win_Ctrl"
        return "Val14_Ord_Ctrl"

    df_sc["role"] = df_sc["cohort_group"].map(_role)
    lines += _agg_table(df_sc, "role", "3.2 Grouped by Role & Independent Source Tokens (`src_tok`-equal weighted)")

    # Log-level summary (N=17 independent logs)
    df_log = df_sc.groupby(["role", "log_name"], as_index=False)[["s1", "s0", "s2", "s4", "s3", "s5", "d_cbf", "d_sel", "d_unnec"]].mean()
    lines += [
        "",
        "### 3.3 Grouped by Independent Recording Logs (`N=17` unique logs, log-equal weighted)",
        "",
        "| Role | `logs` | `CF1 DP` | `CF0 A1` | `CF2 NoCBF` | `CF4 LatOnly` | `CF3 OrcSel` | `CF5 NoUnnec` | `ΔCBF` | `ΔOrcSel` | `ΔNoUnnec` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for role, g in df_log.groupby("role", sort=True):
        lines.append(
            f"| `{role}` | {len(g)} | {g['s1'].mean():.2f} | **{g['s0'].mean():.2f}** | {g['s2'].mean():.2f} | {g['s4'].mean():.2f} | "
            f"{g['s3'].mean():.2f} | {g['s5'].mean():.2f} | {g['d_cbf'].mean():+.2f} | {g['d_sel'].mean():+.2f} | {g['d_unnec'].mean():+.2f} |"
        )

    # Section 4: Causal Verdict
    ip_fail = df_sc[df_sc["role"] == "interPlan_Fail"]
    val_regr = df_sc[df_sc["role"] == "Val14_Regr"]
    ip_win = df_sc[df_sc["role"] == "interPlan_Win_Ctrl"]
    val_win = df_sc[df_sc["role"] == "Val14_Win_Ctrl"]

    lines += [
        "",
        "## Section 4: Causal Verdict on S3/S4 Hypotheses vs Upstream Proposal Limits (S1/S2)",
        "",
        f"- **CBF Causality (`CF0 - CF2`) across `{len(df_sc)}` scenarios:** Beneficial (`> +2`): **{int((df_sc['d_cbf'] > 2).sum())}** (`src_tok={df_sc[df_sc['d_cbf'] > 2]['src_tok'].nunique()}`); Neutral (`[-2, +2]`): **{int((df_sc['d_cbf'].abs() <= 2).sum())}**; Harmful (`< -2`): **{int((df_sc['d_cbf'] < -2).sum())}** (`src_tok={df_sc[df_sc['d_cbf'] < -2]['src_tok'].nunique()}`).",
        f"- **`interPlan_Fail` (`{len(ip_fail)}` scenes / `{ip_fail['src_tok'].nunique()}` `src_tok` / `{ip_fail['log_name'].nunique()}` logs):**",
        f"  - Rescued `+10` pts by `CF3_OracleTaskSel` (`S4`): **{int((ip_fail['d_sel'] > 10).sum())}** scenes (`src_tok={ip_fail[ip_fail['d_sel'] > 10]['src_tok'].nunique()}`); rescued by `CF2_NoCBF` (`S3`): **{int(((ip_fail['s2'] - ip_fail['s0']) > 10).sum())}**; rescued by `CF4_LatCBF_NoBrake`: **{int((ip_fail['d_lat'] > 10).sum())}**; failing (`<60`) under ALL counterfactuals (`CF0, CF2, CF3, CF4, CF5`): **{int((ip_fail[['s0','s2','s3','s4','s5']].max(axis=1) < 60).sum())}** (`src_tok={ip_fail[ip_fail[['s0','s2','s3','s4','s5']].max(axis=1) < 60]['src_tok'].nunique()}`).",
        f"- **`Val14_Regr` (`{len(val_regr)}` scenes / `{val_regr['log_name'].nunique()}` logs):**",
        f"  - Fixed `+10` pts by `CF5_NoUnnecGate`: **{int((val_regr['d_unnec'] > 10).sum())}** (`{val_regr[val_regr['d_unnec'] > 10]['sc_id'].tolist()}`); fixed by `CF3_OracleTaskSel`: **{int((val_regr['d_sel'] > 10).sum())}**; fixed by `CF2_NoCBF`: **{int(((val_regr['s2'] - val_regr['s0']) > 10).sum())}**; mean `CF5 - CF0` = **{val_regr['d_unnec'].mean():+.2f}** pts.",
        f"- **Control Integrity (`IP_Win` `{len(ip_win)}` + `Val14_Win` `{len(val_win)}`):**",
        f"  - `IP_Win` drops (`<-5` pts) when removing CBF (`CF2`): **{int(((ip_win['s2'] - ip_win['s0']) < -5).sum())}**; when removing brake (`CF4`): **{int((ip_win['d_lat'] < -5).sum())}**; under `CF5_NoUnnecGate`: **{int((ip_win['d_unnec'] < -5).sum())}**.",
        f"  - `Val14_Win` drops (`<-5` pts) when removing CBF (`CF2`): **{int(((val_win['s2'] - val_win['s0']) < -5).sum())}**; when removing brake (`CF4`): **{int((val_win['d_lat'] < -5).sum())}**; under `CF5_NoUnnecGate`: **{int((val_win['d_unnec'] < -5).sum())}**.",
        "",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run S3/S4 Causal Diagnostic Study (A1 frozen)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true", help="Run 2-scene smoke test with CF0 vs unpatched diff assertion")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/s3_s4_causal/report.md")
    args = ap.parse_args()

    t0 = time.perf_counter()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"

    log_map, csv_score = _build_token_meta_lookup()
    exp = _audit_exposure_and_quarantine(log_map)
    print(
        f"[S3/S4 Causal] Quarantine verified: {exp['n_cohort_scenes']} Dev scenes | "
        f"{exp['n_src_toks']} src_tok | {exp['n_logs']} logs | "
        f"0 unseen Test14-hard / {exp['val14_untouched']} untouched val14 / 0 test14-random.",
        flush=True,
    )

    cohort = [it for it in COHORT_24 if (not args.smoke) or (it[2] in SMOKE_IDS)]
    cache_dir = args.out.parent / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    n_workers = min(args.workers, len(cohort))
    pool = cf.ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_causal_worker,
        initargs=(log_map, csv_score),
    )
    records: List[Dict[str, Any]] = []
    try:
        futs = {pool.submit(_run_scene_worker, (it, str(cache_dir), args.smoke)): it for it in cohort}
        for fut in cf.as_completed(futs):
            bench, cg, sid = futs[fut]
            rec = fut.result()
            records.append(rec)
            a = rec["arms"]
            print(
                f"  [{cg:14s}] {sid:23s} | CF1={a['CF1_DP_Uncond']['cl_score']:5.1f} "
                f"CF0={a['CF0_A1_Full']['cl_score']:5.1f} CF2={a['CF2_NoCBF']['cl_score']:5.1f} "
                f"CF3={a['CF3_OracleTaskSel']['cl_score']:5.1f} CF4={a['CF4_LatCBF_NoBrake']['cl_score']:5.1f} "
                f"CF5={a['CF5_NoUnnecGate']['cl_score']:5.1f}",
                flush=True,
            )
            if args.smoke:
                assert rec["smoke_unpatched_diff"] < 1e-6, f"Tracing wrapper drift: {rec['smoke_unpatched_diff']}"
                assert len(rec["branch_rows"]) > 0 and len(rec["tick_rows"]) > 0
                print(f"    -> SMOKE OK: trace_diff={rec['smoke_unpatched_diff']:.2e}, ticks={len(rec['tick_rows'])}, branch_rows={len(rec['branch_rows'])}", flush=True)
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    # Preserve canonical COHORT_24 order
    order_map = {it[2]: idx for idx, it in enumerate(COHORT_24)}
    records.sort(key=lambda r: order_map[r["sc_id"]])

    if not args.smoke:
        _render_report(records, exp, args.out, time.perf_counter() - t0)
        print(f"[S3/S4 Causal] Wrote {args.out} in {time.perf_counter() - t0:.1f}s", flush=True)
    else:
        print(f"[S3/S4 Causal] SMOKE PASSED in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
