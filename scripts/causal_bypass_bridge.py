"""Causal bridge linking asymmetric step-9 retention to HCDP bypass rescues on interPlan-80."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from interplan.planning.script.builders.benchmark_metric_builder import build_metrics_engines
from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
from nuplan.planning.simulation.callback.multi_callback import MultiCallback
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization
from nuplan.planning.simulation.simulation import Simulation
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.utils.multithreading.worker_sequential import Sequential

from hcd.diffusion import hcd_planner as hp_mod
from hcd.diffusion import homotopy_sampler as hs_mod
from hcd.eval import interplan_runner as runner
from hcd.homotopy.corridors import _frenet_project
from scripts import probe_checks_123 as check

RESCUED_LATERAL = [
    "2d62c3139aa95007-s6",
    "2d62c3139aa95007-s7",
    "5016a2a4ad1350d6-s0",
    "5016a2a4ad1350d6-s1",
    "5016a2a4ad1350d6-s2",
    "71f182558ee95100-s5",
    "6dd2064204c654b7-s0",
    "2d62c3139aa95007-s1",
]

RESCUED_PED_YIELD = [
    "71f182558ee95100-s7",
]

NEGATIVE_CONTROLS = [
    "81f400b414215325-s0",
    "168c4e592f1b5984-s1",
    "2d62c3139aa95007-s8",
]

SIMULATION_SEED = 42


def _pose_digest(ego_state: Any) -> str:
    arr = np.array(
        [
            ego_state.rear_axle.x,
            ego_state.rear_axle.y,
            ego_state.rear_axle.heading,
            ego_state.dynamic_car_state.speed,
        ],
        dtype=np.float64,
    )
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _frenet_summary(traj_xy: np.ndarray, cl_xy: np.ndarray, h: int = 60) -> Tuple[np.ndarray, np.ndarray, float, float]:
    n = min(h, traj_xy.shape[0])
    if cl_xy is None or cl_xy.shape[0] < 2:
        s = traj_xy[:n, 0]
        d = traj_xy[:n, 1]
    else:
        s, d = _frenet_project(traj_xy[:n], cl_xy)
    return s, d, float(d[min(39, n - 1)]), float(d[int(np.argmax(np.abs(d)))])


def _full_xy_homotopy_project(
    pred_xy_ego: np.ndarray,
    ref_xy_ego: np.ndarray,
    lane_cl_ego: np.ndarray,
    rho_lat: float,
) -> np.ndarray:
    """Counterfactual full-XY HCDP: blends BOTH x and y toward ref_xy_ego (overwrites DiT longitudinal s(t))."""
    del lane_cl_ego
    T = pred_xy_ego.shape[0]
    if T == 0:
        return np.zeros((0, 4), dtype=np.float64)
    w = float(rho_lat)
    xy_new = w * pred_xy_ego[:, :2] + (1.0 - w) * ref_xy_ego[:T, :2]
    ext = np.vstack([np.zeros((1, 2), dtype=np.float64), xy_new])
    dxy = np.diff(ext, axis=0)
    dn = np.hypot(dxy[:, 0], dxy[:, 1])
    cs = np.zeros((T, 2), dtype=np.float64)
    lc, ls = 1.0, 0.0
    for i in range(T):
        if dn[i] > 2e-2:
            lc = float(dxy[i, 0] / dn[i])
            ls = float(dxy[i, 1] / dn[i])
        cs[i, 0] = lc
        cs[i, 1] = ls
    return np.concatenate([xy_new, cs], axis=-1)


def _eval_sim_metrics(sim: Simulation, sc: Any, eng: Any) -> Dict[str, float]:
    mres = eng.compute_metric_results(history=sim.history, scenario=sc)
    scores: Dict[str, float] = {}
    for mname, slist in mres.items():
        for st in slist or []:
            if getattr(st, "metric_score", None) is not None:
                scores[mname] = float(st.metric_score)
                break
    total = runner.compute_interplan_score(sc.scenario_type, scores)
    sort_val = np.nan
    for k in ("ego_sorts_construction_zone", "ego_sorts_stopped_vehicle", "ego_sorts_jaywalking_pedestrian"):
        if k in scores:
            sort_val = float(scores[k])
            break
    return {
        "score": float(total),
        "coll": float(scores.get("no_ego_at_fault_collisions", np.nan)),
        "dac": float(scores.get("drivable_area_compliance", np.nan)),
        "comf": float(scores.get("ego_is_comfortable", np.nan)),
        "prog": float(scores.get("ego_progress_along_expert_route", scores.get("ego_is_making_progress", np.nan))),
        "sort": float(sort_val),
    }


def _run_sim(sc: Any, cfg: Any, planner: Any) -> Simulation:
    runner._seed_simulation(SIMULATION_SEED)
    setup = SimulationSetup(
        time_controller=instantiate(cfg.simulation_time_controller, scenario=sc),
        observations=instantiate(cfg.observation, scenario=sc),
        ego_controller=instantiate(cfg.ego_controller, scenario=sc),
        scenario=sc,
    )
    sim = Simulation(
        simulation_setup=setup,
        callback=MultiCallback([]),
        simulation_history_buffer_duration=cfg.simulation_history_buffer_duration,
    )
    sim.initialize()
    planner.initialize(
        PlannerInitialization(
            route_roadblock_ids=sc.get_route_roadblock_ids(),
            mission_goal=sc.get_mission_goal(),
            map_api=sc.map_api,
        )
    )
    while sim.is_simulation_running():
        pi = sim.get_planner_input()
        sim.propagate(planner.compute_planner_trajectory(pi))
    return sim


def _run_one_scenario(
    sc_name: str,
    sc: Any,
    cfg: Any,
    eng: Any,
    ckpt_dir: Path,
    role: str,
) -> Dict[str, Any]:
    obs_map = {"c": "CAUTIOUS", "m": "MIXED", "a": "ASSERTIVE"}
    cfg.observation["IDM_agents_behavior"] = obs_map[sc.modification["observation"]] if "observation" in sc.modification else "MIXED"

    # 1. Roll out hcd_no_hcdp to collect pre-t* trajectory hashes
    no_hcdp_planner = runner.build_planner_by_name("hcd_no_hcdp", ckpt_dir=ckpt_dir, device="cpu")
    runner._seed_simulation(SIMULATION_SEED)
    setup_nh = SimulationSetup(
        time_controller=instantiate(cfg.simulation_time_controller, scenario=sc),
        observations=instantiate(cfg.observation, scenario=sc),
        ego_controller=instantiate(cfg.ego_controller, scenario=sc),
        scenario=sc,
    )
    sim_nh = Simulation(
        simulation_setup=setup_nh,
        callback=MultiCallback([]),
        simulation_history_buffer_duration=cfg.simulation_history_buffer_duration,
    )
    sim_nh.initialize()
    no_hcdp_planner.initialize(
        PlannerInitialization(
            route_roadblock_ids=sc.get_route_roadblock_ids(),
            mission_goal=sc.get_mission_goal(),
            map_api=sc.map_api,
        )
    )
    nh_poses: Dict[int, str] = {}
    tick_nh = 0
    while sim_nh.is_simulation_running():
        pi = sim_nh.get_planner_input()
        ego_s, _ = pi.history.current_state
        nh_poses[tick_nh] = _pose_digest(ego_s)
        sim_nh.propagate(no_hcdp_planner.compute_planner_trajectory(pi))
        tick_nh += 1

    # 2. Roll out hcd_full and capture first HCDP trigger tick t* + matched 2.0m Step-9 probe
    orig_samp = hp_mod.sample_homotopy_parallel_diffusion
    orig_wrapper_cls = hs_mod._HomotopyGuidedDiTWrapper
    full_planner = runner.build_planner_by_name("hcd_full", ckpt_dir=ckpt_dir, device="cpu")
    runner._seed_simulation(SIMULATION_SEED)
    setup_full = SimulationSetup(
        time_controller=instantiate(cfg.simulation_time_controller, scenario=sc),
        observations=instantiate(cfg.observation, scenario=sc),
        ego_controller=instantiate(cfg.ego_controller, scenario=sc),
        scenario=sc,
    )
    sim_full = Simulation(
        simulation_setup=setup_full,
        callback=MultiCallback([]),
        simulation_history_buffer_duration=cfg.simulation_history_buffer_duration,
    )

    capture_state: Dict[str, Any] = {
        "tick": -1,
        "t_star": None,
        "diverged_before_hcdp": False,
        "first_div_tick": None,
        "hcdp_ticks_total": 0,
        "t_star_selected_mode": None,
        "t_star_sup_active": None,
    }
    tick_trace: Dict[str, Any] = {}

    class SpyWrapper(orig_wrapper_cls):
        def forward(self, x: torch.Tensor, t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            t_scalar = float(t.reshape(-1)[0].item())
            if t_scalar >= self.t_off:
                out = super().forward(x, t, **kwargs)
                K, P, D = out.shape
                out_4 = out.reshape(K, P, D // 4, 4)
                inv = self.state_normalizer.inverse(out_4)[:, 0, 1:, :].detach().cpu().numpy().astype(np.float64)
                tick_trace["last_guided_ego"] = inv
                tick_trace["last_guided_t"] = t_scalar
                return out

            raw_dit = self.dit(x, t, **kwargs)
            K, P, D = raw_dit.shape
            raw_4 = raw_dit.reshape(K, P, D // 4, 4)
            raw_phys = self.state_normalizer.inverse(raw_4)[:, 0, 1:, :].detach().cpu().numpy().astype(np.float64)
            tick_trace["raw_step10_ego"] = raw_phys

            prev_cnt = int(self.hcdp_triggered_count)

            class _CachedDiT(torch.nn.Module):
                def forward(self_mod, _x: torch.Tensor, _t: torch.Tensor, **_kw: Any) -> torch.Tensor:
                    return raw_dit

            with patch.object(self, "dit", _CachedDiT()):
                out = super().forward(x, t, **kwargs)
            post_4 = out.reshape(K, P, D // 4, 4)
            post_phys = self.state_normalizer.inverse(post_4)[:, 0, 1:, :].detach().cpu().numpy().astype(np.float64)
            tick_trace["post_step10_ego"] = post_phys
            tick_trace["triggered_branches"] = []
            if int(self.hcdp_triggered_count) > prev_cnt:
                diffs = np.max(np.abs(post_phys[:, :, :2] - raw_phys[:, :, :2]), axis=(1, 2))
                tick_trace["triggered_branches"] = [int(k) for k in range(K) if diffs[k] > 1e-5]
            return out

    def wrap_sample(**kw: Any) -> Tuple[np.ndarray, np.ndarray, int]:
        tick = capture_state["tick"]
        tick_trace.clear()
        with patch.object(hs_mod, "_HomotopyGuidedDiTWrapper", SpyWrapper):
            out = orig_samp(**kw)
        ego_trajs, nbr_trajs, cnt = out
        if cnt > 0:
            capture_state["hcdp_ticks_total"] += 1
        if capture_state["t_star"] is None and cnt > 0:
            corrs = kw["corridors"]
            tr_branches = list(tick_trace.get("triggered_branches", []))
            sel_k = next((k for k in tr_branches if k >= 2), tr_branches[0])
            c_trig = corrs[sel_k]
            cl = corrs[0].centerline_ego
            obs_xyr = kw.get("obstacle_xyr_ego")
            ped_xy = kw.get("ped_xy_ego")

            ref_xy = c_trig.reference_ego[:80, :2]
            nom_raw = tick_trace["raw_step10_ego"][0, :80, :2]
            g9_xy = tick_trace["last_guided_ego"][sel_k, :80, :2]
            raw10_xy = tick_trace["raw_step10_ego"][sel_k, :80, :2]
            hcdp10_xy = tick_trace["post_step10_ego"][sel_k, :80, :2]

            s_ref, d_ref, d4_ref, dmax_ref = _frenet_summary(ref_xy, cl)
            s_g9, d_g9, d4_g9, dmax_g9 = _frenet_summary(g9_xy, cl)
            s_raw, d_raw, d4_raw, dmax_raw = _frenet_summary(raw10_xy, cl)
            s_hcdp, d_hcdp, d4_hcdp, dmax_hcdp = _frenet_summary(hcdp10_xy, cl)

            cons_g9 = hs_mod.check_homotopy_consistency(g9_xy, ref_xy, nom_raw, obs_xyr, ped_xy_ego=ped_xy)
            cons_raw10 = hs_mod.check_homotopy_consistency(raw10_xy, ref_xy, nom_raw, obs_xyr, ped_xy_ego=ped_xy)
            cons_hcdp10 = hs_mod.check_homotopy_consistency(hcdp10_xy, ref_xy, nom_raw, obs_xyr, ped_xy_ego=ped_xy)

            denom = float(d_ref @ d_ref)
            d_tgt_g9 = np.interp(s_g9, np.maximum.accumulate(s_ref), d_ref)
            d_tgt_raw = np.interp(s_raw, np.maximum.accumulate(s_ref), d_ref)
            d_tgt_hcdp = np.interp(s_hcdp, np.maximum.accumulate(s_ref), d_ref)
            rho_g9 = float(np.clip((d_g9 @ d_tgt_g9) / (float(d_tgt_g9 @ d_tgt_g9) + 1e-6), -1.0, 2.0)) if denom > 1.0 else np.nan
            rho_raw10 = float(np.clip((d_raw @ d_tgt_raw) / (float(d_tgt_raw @ d_tgt_raw) + 1e-6), -1.0, 2.0)) if denom > 1.0 else np.nan
            rho_hcdp10 = float(np.clip((d_hcdp @ d_tgt_hcdp) / (float(d_tgt_hcdp @ d_tgt_hcdp) + 1e-6), -1.0, 2.0)) if denom > 1.0 else np.nan

            s_rms_diff = float(np.sqrt(np.mean((s_hcdp - s_raw) ** 2)))
            s_max_diff = float(np.max(np.abs(s_hcdp - s_raw)))
            x_rms_diff = float(np.sqrt(np.mean((hcdp10_xy[:60, 0] - raw10_xy[:60, 0]) ** 2)))
            s_corr = float(np.corrcoef(s_raw, s_hcdp)[0, 1]) if np.std(s_raw) > 1e-6 and np.std(s_hcdp) > 1e-6 else 1.0

            dec = getattr(kw["decoder"], "decoder", kw["decoder"])
            sample_kw_probe = {
                "decoder": dec,
                "encoder_outputs": kw["encoder_outputs"],
                "norm_inputs": kw["norm_inputs"],
                "corridors": corrs,
                "seed": kw["seed"],
            }
            base = check._run_base_dpm_exact(sample_kw_probe, verify_mirror=False)
            dp2, moving = check._build_4dirs_on_base(base["base_ego_phys"], cl, amp_m=2.0)
            nbr_valid = np.ones(base["base_nbr_phys"].shape[0], dtype=bool)
            nbr_d0 = np.linalg.norm(base["base_nbr_phys"][:, 0, :2], axis=-1) if base["base_nbr_phys"].shape[0] > 0 else np.zeros(0)
            near_mask = nbr_valid & (nbr_d0 >= 0.25) & (nbr_d0 <= 25.0)
            dir_stats = check._run_directional_batch(sample_kw_probe, base, dp2, step_s=9, inject_mode="state_alpha", use_hdg=False, near_nbr_mask=near_mask)
            dir_map = {r["direction"]: float(r["eta_par_fin"]) for r in dir_stats}

            capture_state["t_star"] = tick
            capture_state["probe"] = {
                "t_star": int(tick),
                "triggered_branches": ",".join(map(str, tr_branches)),
                "branch_k": int(sel_k),
                "branch_mode": str(c_trig.mode_name),
                "is_bypass": int(sel_k >= 2 and c_trig.blocked_ahead and c_trig.valid),
                "moving": int(moving),
                "eta_step9_lon_fwd": dir_map["lon_fwd"],
                "eta_step9_lon_back": dir_map["lon_back"],
                "eta_step9_lat_left": dir_map["lat_left"],
                "eta_step9_lat_right": dir_map["lat_right"],
                "d4s_ref": d4_ref,
                "dmax_ref": dmax_ref,
                "d4s_guided9": d4_g9,
                "dmax_guided9": dmax_g9,
                "rho_guided9": rho_g9,
                "cons_guided9": int(cons_g9),
                "d4s_raw10": d4_raw,
                "dmax_raw10": dmax_raw,
                "rho_raw10": rho_raw10,
                "cons_raw10": int(cons_raw10),
                "d4s_hcdp10": d4_hcdp,
                "dmax_hcdp10": dmax_hcdp,
                "rho_hcdp10": rho_hcdp10,
                "cons_hcdp10": int(cons_hcdp10),
                "s_rms_diff_hcdp_vs_raw": s_rms_diff,
                "s_max_diff_hcdp_vs_raw": s_max_diff,
                "x_rms_diff_hcdp_vs_raw": x_rms_diff,
                "s_corr_hcdp_vs_raw": s_corr,
            }
        return out

    sim_full.initialize()
    full_planner.initialize(
        PlannerInitialization(
            route_roadblock_ids=sc.get_route_roadblock_ids(),
            mission_goal=sc.get_mission_goal(),
            map_api=sc.map_api,
        )
    )
    with patch.object(hp_mod, "sample_homotopy_parallel_diffusion", wrap_sample):
        tick_f = 0
        while sim_full.is_simulation_running():
            capture_state["tick"] = tick_f
            pi = sim_full.get_planner_input()
            ego_s, _ = pi.history.current_state
            dig_f = _pose_digest(ego_s)
            dig_nh = nh_poses.get(tick_f)
            if dig_nh != dig_f and capture_state["first_div_tick"] is None:
                capture_state["first_div_tick"] = tick_f
                if capture_state["t_star"] is None:
                    capture_state["diverged_before_hcdp"] = True
            traj = full_planner.compute_planner_trajectory(pi)
            if capture_state["t_star"] == tick_f and capture_state["t_star_selected_mode"] is None:
                capture_state["t_star_selected_mode"] = int(full_planner.diagnostics[-1]["selected_mode"])
                capture_state["t_star_sup_active"] = int(full_planner.diagnostics[-1]["sup_active"])
            sim_full.propagate(traj)
            tick_f += 1

    # 3. Counterfactual arm: full-XY HCDP (overwrites DiT longitudinal s(t) when bypass triggers)
    xy_row: Dict[str, float] = {}
    if role == "rescued_lateral":
        xy_planner = runner.build_planner_by_name("hcd_full", ckpt_dir=ckpt_dir, device="cpu")
        with patch.object(hs_mod, "_lateral_only_homotopy_project", _full_xy_homotopy_project):
            sim_xy = _run_sim(sc, cfg, xy_planner)
        m_xy = _eval_sim_metrics(sim_xy, sc, eng)
        xy_row = {f"{k}_xy_proj": v for k, v in m_xy.items()}

    out_row: Dict[str, Any] = {
        "scenario_name": sc_name,
        "scenario_type": sc.scenario_type,
        "log_name": sc.log_name,
        "role": role,
        "hcdp_ticks_total": capture_state["hcdp_ticks_total"],
        "first_div_tick": capture_state["first_div_tick"],
        "diverged_before_hcdp": int(capture_state["diverged_before_hcdp"]),
        "t_star_selected_mode": capture_state.get("t_star_selected_mode"),
        "t_star_sup_active": capture_state.get("t_star_sup_active"),
    }
    if "probe" in capture_state:
        out_row.update(capture_state["probe"])
    out_row.update(xy_row)
    return out_row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, default=Path.home() / "nuplan_workspace")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/causal_bypass_bridge"))
    args = ap.parse_args()

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    torch.set_num_threads(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.workspace / "checkpoints/diffusion_planner"
    data_root = args.workspace / "dataset/interplan_db"
    maps_root = args.workspace / "dataset/maps/nuplan-maps-v1.0"

    targets = (
        [(n, "rescued_lateral") for n in RESCUED_LATERAL]
        + [(n, "rescued_ped_yield") for n in RESCUED_PED_YIELD]
        + [(n, "neg_control") for n in NEGATIVE_CONTROLS]
    )
    target_names = [n for n, _ in targets]
    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="hcd_bridge_") as td:
        cfg = runner.compose_interplan_cfg(data_root, maps_root, Path(td) / "ip", scenario_filter="interplan10")
        sf = DistributedScenarioFilter(
            cfg=cfg,
            worker=Sequential(),
            node_rank=0,
            num_nodes=1,
            synchronization_path=cfg.output_dir,
            timeout_seconds=cfg.distributed_timeout_seconds,
            distributed_mode=DistributedMode[cfg.distributed_mode],
        )
        all_scs = sf.get_scenarios()
        sc_map = {sc.scenario_name: sc for sc in all_scs}
        sel_scs = [sc_map[n] for n in target_names]
        engines = build_metrics_engines(cfg=cfg, scenarios=sel_scs)
        for sc_name, role in targets:
            sc = sc_map[sc_name]
            row = _run_one_scenario(sc_name, sc, cfg, engines[sc.scenario_type], ckpt_dir, role)
            rows.append(row)
            print(
                f"[{role:16s}] {sc_name:24s} | t*={str(row.get('t_star')):>3s} | k={str(row.get('branch_k')):>2s} | div_pre={row['diverged_before_hcdp']} | xy_proj={row.get('score_xy_proj', float('nan')):.2f}",
                flush=True,
            )

    full_df = pd.read_csv("outputs/validation_interplan80/interplan_hcd_full.csv").set_index("scenario_name")
    noh_df = pd.read_csv("outputs/hcdp_ablation/interplan_hcd_no_hcdp.csv").set_index("scenario_name")
    sh_df = pd.read_csv("outputs/validation_interplan80/interplan_hcd_shared_nbr.csv").set_index("scenario_name")
    dir_df = pd.read_csv("outputs/validation_interplan80/interplan_dp_corridor_direct_cbf.csv").set_index("scenario_name")

    df = pd.DataFrame(rows)
    for col_src, tag in [(noh_df, "no_hcdp"), (full_df, "full"), (sh_df, "shared"), (dir_df, "direct")]:
        df[f"score_{tag}"] = [float(col_src.loc[n, "score"]) for n in df["scenario_name"]]
        df[f"coll_{tag}"] = [float(col_src.loc[n, "no_ego_at_fault_collisions"]) for n in df["scenario_name"]]
        df[f"dac_{tag}"] = [float(col_src.loc[n, "drivable_area_compliance"]) for n in df["scenario_name"]]
        df[f"comf_{tag}"] = [float(col_src.loc[n, "ego_is_comfortable"]) for n in df["scenario_name"]]
        sort_cols = []
        for n in df["scenario_name"]:
            r = col_src.loc[n]
            val = np.nan
            for k in ("ego_sorts_construction_zone", "ego_sorts_stopped_vehicle", "ego_sorts_jaywalking_pedestrian"):
                if k in col_src.columns and pd.notna(r[k]):
                    val = float(r[k])
                    break
            sort_cols.append(val)
        df[f"sort_{tag}"] = sort_cols

    df["src_token"] = df["scenario_name"].str.split("-").str[0]
    df.to_csv(args.out_dir / "summary.csv", index=False)

    lat = df[df["role"] == "rescued_lateral"].copy()
    ped = df[df["role"] == "rescued_ped_yield"].copy()
    ctrl = df[df["role"] == "neg_control"].copy()

    lines = [
        "# Causal Bridge: Asymmetric Step-9 Responsiveness -> Lateral Collapse -> Closed-Loop Rescue",
        "",
        f"- **8 Lateral Bypass Rescues (`seed=42`):** across **{lat['src_token'].nunique()} independent source tokens** (`{sorted(lat['src_token'].unique())}`)",
        f"- **Bit-identical before first HCDP trigger:** lat `{int((lat['diverged_before_hcdp'] == 0).sum())}/{len(lat)}`, ped `{int((ped['diverged_before_hcdp'] == 0).sum())}/{len(ped)}`, ctrl `{int((ctrl['diverged_before_hcdp'] == 0).sum())}/{len(ctrl)}`",
        "",
        "## 8 Lateral Static-Obstacle Bypass Rescues: 4-Link Summary",
        "",
        f"- **Link 1 — Step-9 matched ±2.0 m retention (`eta_par_fin` at `t*`):** lon_fwd med `{lat['eta_step9_lon_fwd'].median()*100:.2f}%`, lon_back med `{lat['eta_step9_lon_back'].median()*100:.2f}%`, lat_left med `{lat['eta_step9_lat_left'].median()*100:.2f}%`, lat_right med `{lat['eta_step9_lat_right'].median()*100:.2f}%`",
        "- **Link 2 — Bypass branch collapse at Step-10 & Lateral-Only HCDP restoration:**",
        f"  - Step-9 Guided: `cons={int(lat['cons_guided9'].sum())}/{len(lat)}`, med `|d_max|={lat['dmax_guided9'].abs().median():.2f} m`, `rho={lat['rho_guided9'].median():.3f}`",
        f"  - Step-10 Raw DiT (`hcd_no_hcdp`): `cons={int(lat['cons_raw10'].sum())}/{len(lat)}`, med `|d_max|={lat['dmax_raw10'].abs().median():.2f} m`, `rho={lat['rho_raw10'].median():.3f}`",
        f"  - Step-10 Lateral-Only HCDP (`hcd_full`): `cons={int(lat['cons_hcdp10'].sum())}/{len(lat)}`, med `|d_max|={lat['dmax_hcdp10'].abs().median():.2f} m`, `rho={lat['rho_hcdp10'].median():.3f}`",
        f"  - Longitudinal preservation (Raw vs Lateral-Only HCDP): `s_rms_diff` med `{lat['s_rms_diff_hcdp_vs_raw'].median():.3f} m`, `s_corr` med `{lat['s_corr_hcdp_vs_raw'].median():.5f}`",
        "- **Link 3 & 4 — Closed-loop counterfactual scores (8 lateral rescues):**",
        f"  - `hcd_no_hcdp` (no lateral restore): mean **`{lat['score_no_hcdp'].mean():.2f}`** (`coll={lat['coll_no_hcdp'].mean():.3f}`, `sort={lat['sort_no_hcdp'].mean():.3f}`, `comf={lat['comf_no_hcdp'].mean():.3f}`)",
        f"  - `hcd_full` (**lateral-only HCDP**, preserves longitudinal prior): mean **`{lat['score_full'].mean():.2f}`** (`coll={lat['coll_full'].mean():.3f}`, `sort={lat['sort_full'].mean():.3f}`, `comf={lat['comf_full'].mean():.3f}`)",
        f"  - `hcd_full_xy_proj` (**full-XY HCDP**, overwrites longitudinal `s(t)`): mean **`{lat['score_xy_proj'].mean():.2f}`** (`coll={lat['coll_xy_proj'].mean():.3f}`, `sort={lat['sort_xy_proj'].mean():.3f}`, `comf={lat['comf_xy_proj'].mean():.3f}`)",
        f"  - `dp_corridor_direct_cbf` (raw corridor reference): mean **`{lat['score_direct'].mean():.2f}`** (`coll={lat['coll_direct'].mean():.3f}`, `sort={lat['sort_direct'].mean():.3f}`, `comf={lat['comf_direct'].mean():.3f}`)",
        "",
        "## Per-Scenario Breakdown",
        "",
        df[
            [
                "scenario_name",
                "role",
                "t_star",
                "branch_k",
                "branch_mode",
                "eta_step9_lon_fwd",
                "eta_step9_lat_left",
                "cons_guided9",
                "cons_raw10",
                "cons_hcdp10",
                "rho_raw10",
                "rho_hcdp10",
                "s_rms_diff_hcdp_vs_raw",
                "t_star_selected_mode",
                "score_no_hcdp",
                "score_full",
                "score_xy_proj",
                "score_direct",
            ]
        ].round(3).to_markdown(index=False),
        "",
        "## Grouped by 4 Independent Source Tokens (8 Lateral Rescues)",
        "",
        lat.groupby("src_token")[
            [
                "eta_step9_lon_fwd",
                "eta_step9_lat_left",
                "cons_raw10",
                "cons_hcdp10",
                "score_no_hcdp",
                "score_full",
                "score_xy_proj",
                "score_direct",
            ]
        ]
        .mean()
        .round(3)
        .to_markdown(),
    ]
    (args.out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\nSaved", args.out_dir / "summary.csv", "and", args.out_dir / "report.md")


if __name__ == "__main__":
    main()
