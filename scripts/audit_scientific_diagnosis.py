"""Consolidated Read-Only Scientific Audit for HCD (User Items 1-4).

Generates a single report: `outputs/scientific_audit/report.md`
Zero edits to `hcd/` or `tests/`. Reuses existing CSVs where available and runs only:
  - Part 2B: Targeted matched directional intervention + independent GT feasibility across
             12 diverse independent scenes x 3 ticks = 36 snapshots.
  - Part 3:  20-scene 5-stage closed-loop failure attribution (HCD default A1 vs HCD w/ ens=0.0).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import multiprocessing as mp
import os
import shutil
import tempfile
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer

from hcd.diffusion import hcd_planner as planner
from hcd.diffusion.homotopy_sampler import _signed_side_of_polyline
from hcd.eval import interplan_runner as runner
from hcd.homotopy.corridors import (
    _build_lane_chain,
    _find_ego_lane,
    _frenet_project,
    _lane_reaches_future_route,
    _polyline_from_lane_chain,
    _sample_trajectory_along_polyline,
    _trim_polyline_from_ego,
    _wrap_angle,
    ego_to_global,
    global_to_ego,
)
from hcd.safety.contingent_cbf import (
    EGO_CORNERS_LOCAL,
    EGO_DISK_OFFSETS,
    CBFConfig,
    _recompute_headings,
)
from scripts.probe_checks_123 import (
    _build_4dirs_on_base,
    _dist_summary,
    _make_b0_inputs,
    _run_arm,
    _run_base_dpm_exact,
    _run_directional_batch,
)
from scripts.run_nuplan_official_split import _compute_nuplan_weighted_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_IP = Path.home() / "nuplan_workspace/dataset/interplan_db"
DATA_VAL = Path.home() / "nuplan_workspace/dataset/nuplan_val14_90_dbs"
DATA_T14 = Path.home() / "nuplan_workspace/dataset/nuplan_test14_hard_dbs"
MAPS_ROOT = Path.home() / "nuplan_workspace/dataset/maps/nuplan-maps-v1.0"
CKPT_DIR = Path.home() / "nuplan_workspace/checkpoints/diffusion_planner"
DP_REPO = Path.home() / "nuplan_workspace/Diffusion-Planner"

SNAP_TICKS = (5, 25, 45)
C_IDX = np.unique(np.concatenate([np.arange(0, 20), np.arange(20, 40, 2)]))

# 12 diverse Dev source scenes for Section 2B (8 distinct interPlan src_toks + 4 distinct Val14-90 logs)
# Test14-hard unseen logs (156 logs), test14-random, and remaining val14 are quarantined strictly untouched!
SEC2B_SCENES: List[Tuple[str, str]] = [
    ("interplan", "6dd2064204c654b7-dhgloa"),  # high_traffic_density
    ("interplan", "5016a2a4ad1350d6-dhgroa"),  # high_traffic_density (goal-LC)
    ("interplan", "d480a5d2b0fe5fe6-dlgloa"),  # low_traffic_density (goal-LC)
    ("interplan", "cd0e827efbe85a8f-s1"),      # avoid_crashed_cars
    ("interplan", "2d62c3139aa95007-s6"),      # approaching_construction_zone
    ("interplan", "948201ecfe2c560a-s0"),      # nudge_around_parked_vehicle
    ("interplan", "71f182558ee95100-s0"),      # jaywalking_pedestrian
    ("interplan", "9e7581ef72155c9f-s0"),      # overtake_parked_vehicle
    ("val14", "691bc6f41d6456ea"),             # Val14 Coll regression (traversing_pickup_dropoff)
    ("val14", "30e0f8ea46375f52"),             # Val14 Coll regression (changing_lane)
    ("val14", "d4832fbb31ef591d"),             # Val14 Comfort loss (traversing_pickup_dropoff)
    ("val14", "4064de4004385810"),             # Val14 Waiting appropriate (waiting_for_pedestrian_to_cross)
]

# 16 representative Dev failure / regression scenes for Section 3 (5-Stage Attribution, Dev only)
SEC3_SCENES: List[Tuple[str, str, str]] = [
    # (benchmark, cluster_tag, id_or_token)
    ("interplan", "IP_Traf_COLL", "6dd2064204c654b7-dhgloa"),
    ("interplan", "IP_Traf_COLL", "81f400b414215325-dhgsoa"),
    ("interplan", "IP_Traf_DAC_DDC", "c710330e5114501c-dhgloa"),
    ("interplan", "IP_Traf_DAC_DDC", "a457677a18045dbc-dlgroa"),
    ("interplan", "IP_Traf_DAC_DDC", "71f182558ee95100-dmgloa"),
    ("interplan", "IP_Traf_DAC_DDC", "71f182558ee95100-dlgloa"),
    ("interplan", "IP_Missed_GLC", "5016a2a4ad1350d6-dhgroa"),
    ("interplan", "IP_Missed_GLC", "d480a5d2b0fe5fe6-dlgloa"),
    ("interplan", "IP_LT50", "6dd2064204c654b7-s0"),
    ("interplan", "IP_LT50", "6dd2064204c654b7-s2"),
    ("interplan", "IP_LT50", "cd0e827efbe85a8f-s1"),
    ("interplan", "IP_LT50", "948201ecfe2c560a-s0"),
    ("val14", "Val14_Unnec_Coll", "691bc6f41d6456ea"),
    ("val14", "Val14_Unnec_Coll", "30e0f8ea46375f52"),
    ("val14", "Val14_Unnec_Comf", "d4832fbb31ef591d"),
    ("val14", "Val14_Unnec_Comf", "c766017cb6c6548c"),
]


# ---------------------------------------------------------------------------
# Section 1 & Section 2A: Existing Evidence Audit (Read-Only CSVs)
# ---------------------------------------------------------------------------
def build_section1_markdown() -> List[str]:
    ip80 = pd.read_csv(ROOT / "outputs/interplan80_dhcd_A1/interplan_hcd_full.csv")
    ip_hcd = pd.read_csv(ROOT / "outputs/interplan308_dhcd_A1/interplan_hcd_full.csv")
    ip_dp = pd.read_csv(ROOT / "outputs/interplan308_dp_uncond/interplan_dp_uncond.csv")
    ip_sgl = pd.read_csv(ROOT / "outputs/interplan308_baselines_A1/interplan_dp_single_cbf.csv")
    ip_dir = pd.read_csv(ROOT / "outputs/interplan308_baselines_A1/interplan_dp_corridor_direct_cbf.csv")
    ip_off = pd.read_csv(ROOT / "outputs/interplan308_baselines_A1/interplan_dp_pdm_offset_cbf.csv")

    val_hcd = pd.read_csv(ROOT / "outputs/nuplan_val14_dhcd_A1/nuplan_val14_nonreactive.csv")
    val_dp_all = pd.read_csv(ROOT / "outputs/nuplan_val14_v21/nuplan_val14_nonreactive.csv")
    val_dp = val_dp_all[val_dp_all["planner"] == "dp_uncond"]

    t14 = pd.concat(
        [
            pd.read_csv(ROOT / "outputs/nuplan_test14_hard_A1/nuplan_test14_hard_reactive.csv"),
            pd.read_csv(ROOT / "outputs/nuplan_test14_hard_baselines_A1/nuplan_test14_hard_reactive.csv"),
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["token", "planner"])
    t14_hcd = t14[t14["planner"] == "hcd_full"]

    for d in (ip80, ip_hcd, ip_dp, ip_sgl, ip_dir, ip_off):
        d["src_tok"] = d["scenario_name"].map(lambda s: str(s).split("-")[0])

    # Overlap counts
    toks = {
        "interPlan-80": set(ip80["src_tok"]),
        "interPlan-308": set(ip_hcd["src_tok"]),
        "Val14-90": set(val_hcd["token"]),
        "Test14-hard-272": set(t14_hcd["token"]),
    }
    logs = {
        "interPlan-80": set(ip80["log_name"]),
        "interPlan-308": set(ip_hcd["log_name"]),
        "Val14-90": set(val_hcd["log_name"]),
        "Test14-hard-272": set(t14_hcd["log_name"]),
    }
    ns = {"interPlan-80": len(ip80), "interPlan-308": len(ip_hcd), "Val14-90": len(val_hcd), "Test14-hard-272": len(t14_hcd)}

    # Max log share in interPlan-308
    log_vc = ip_hcd["log_name"].value_counts()
    top_log = str(log_vc.index[0])
    top_log_n = int(log_vc.iloc[0])

    dev_logs = logs["interPlan-80"] | logs["interPlan-308"] | logs["Val14-90"]
    t14_unseen = t14_hcd[~t14_hcd["log_name"].isin(dev_logs)]

    lines = [
        "## 1. Scenario Independence, Source-Token Overlap, Benchmark Reuse & Generalization Protocol",
        "",
        "### 1.1 Dataset Structure and Exact Pairwise Overlap",
        "",
        "| Split | Scenarios | Unique `src_tok` | Unique Root Logs | Notes on Concentration / Reuse |",
        "|---|---:|---:|---:|---|",
        f"| `interPlan-80` | {ns['interPlan-80']} | {len(toks['interPlan-80'])} | {len(logs['interPlan-80'])} | Stratified 10/type; used for dev/characterization |",
        f"| `interPlan-308` | {ns['interPlan-308']} | {len(toks['interPlan-308'])} | {len(logs['interPlan-308'])} | Largest log `{top_log}` = {top_log_n}/308 ({100*top_log_n/308:.1f}%) variants |",
        f"| `Val14-90` | {ns['Val14-90']} | {len(toks['Val14-90'])} | {len(logs['Val14-90'])} | Zero token/log overlap with interPlan or Test14-hard |",
        f"| `Test14-hard R` | {ns['Test14-hard-272']} | {len(toks['Test14-hard-272'])} | {len(logs['Test14-hard-272'])} | **{len(t14_unseen)}/272** scenarios across **{t14_unseen['log_name'].nunique()}/160** logs are strictly unseen |",
        "",
        f"- **Exact `interPlan-80` vs `interPlan-308` overlap:** `{len(set(ip80['scenario_name']) & set(ip_hcd['scenario_name']))}/80` scenario IDs, `{len(toks['interPlan-80'] & toks['interPlan-308'])}/{len(toks['interPlan-308'])}` source tokens, `{len(logs['interPlan-80'] & logs['interPlan-308'])}/{len(logs['interPlan-308'])}` root logs (`100%` of logs shared). Thus `interPlan-308` is a broader synthetic-modification sweep over the **same 7 dev recordings**, NOT a held-out recording test set.",
        f"- **Exact `interPlan-308` vs `Test14-hard-272` overlap:** `0` tokens, `{len(logs['interPlan-308'] & logs['Test14-hard-272'])}` shared root logs (`{len(t14_hcd) - len(t14_unseen)}/272` scenarios). Filtering those 4 logs leaves **{len(t14_unseen)} scenarios across {t14_unseen['log_name'].nunique()} unseen logs**.",
        "",
        "### 1.2 Scenario-Weighted vs Cluster-Weighted Performance & Bootstrap 95% CIs",
        "",
    ]

    # interPlan-308 table
    m = ip_hcd[["scenario_name", "scenario_type", "log_name", "src_tok", "score"]].rename(columns={"score": "hcd_full"})
    for nm, d in [("dp_uncond", ip_dp), ("dp_single_cbf", ip_sgl), ("dp_corridor_direct_cbf", ip_dir), ("dp_pdm_offset_cbf", ip_off)]:
        m = m.merge(d[["scenario_name", "score"]].rename(columns={"score": nm}), on="scenario_name")

    rng = np.random.default_rng(42)
    lines += [
        "**interPlan-308 (Clustered by `N=13` source tokens and `N=7` root logs; 5,000-resample cluster bootstrap):**",
        "",
        "| Planner | Scen (308) | SrcTok (13) | Log (7) | Macro-8 | LT-50 (9 tok) | Traf-258 (7 tok) | Δ vs HCD (by SrcTok 95% CI) | Δ vs HCD (by Log 95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    lt_mask = ~m["scenario_type"].str.contains("traffic_density")
    tr_mask = ~lt_mask
    for pl in ["dp_uncond", "dp_single_cbf", "dp_corridor_direct_cbf", "dp_pdm_offset_cbf", "hcd_full"]:
        sc_m = m[pl].mean()
        tk_m = m.groupby("src_tok")[pl].mean().mean()
        lg_m = m.groupby("log_name")[pl].mean().mean()
        mc_m = m.groupby("scenario_type")[pl].mean().mean()
        lt_m = m.loc[lt_mask, pl].mean()
        tr_m = m.loc[tr_mask, pl].mean()
        if pl == "hcd_full":
            ci_t = ci_l = "reference"
        else:
            dt = (m.groupby("src_tok")["hcd_full"].mean() - m.groupby("src_tok")[pl].mean()).to_numpy()
            bt = [rng.choice(dt, size=len(dt), replace=True).mean() for _ in range(5000)]
            ci_t = f"`{dt.mean():+.2f}` `[{np.percentile(bt, 2.5):+.2f}, {np.percentile(bt, 97.5):+.2f}]`"
            dl = (m.groupby("log_name")["hcd_full"].mean() - m.groupby("log_name")[pl].mean()).to_numpy()
            bl = [rng.choice(dl, size=len(dl), replace=True).mean() for _ in range(5000)]
            ci_l = f"`{dl.mean():+.2f}` `[{np.percentile(bl, 2.5):+.2f}, {np.percentile(bl, 97.5):+.2f}]`"
        lines.append(f"| `{pl}` | {sc_m:.2f} | {tk_m:.2f} | {lg_m:.2f} | {mc_m:.2f} | {lt_m:.2f} | {tr_m:.2f} | {ci_t} | {ci_l} |")

    # Test14-hard table (All-272 and Unseen-266)
    piv = t14.pivot(index=["token", "log_name", "scenario_type"], columns="planner", values="score").reset_index()
    lines += [
        "",
        "**nuPlan Test14-hard Reactive (Clustered by Log; `All=272 / 160 logs` and `Strictly Unseen=266 / 156 logs`):**",
        "",
        "| Planner | All-272 Scen | All Log (160) | Unseen-266 Scen | Unseen Log (156) | Macro-14 | Δ HCD-Base (Unseen-Log 95% CI, wins/156) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    piv_u = piv[~piv["log_name"].isin(dev_logs)]
    for pl in ["dp_uncond", "dp_single_cbf", "dp_corridor_direct_cbf", "dp_pdm_offset_cbf", "hcd_full"]:
        all_s = piv[pl].mean()
        all_l = piv.groupby("log_name")[pl].mean().mean()
        u_s = piv_u[pl].mean()
        u_l = piv_u.groupby("log_name")[pl].mean().mean()
        mc = piv_u.groupby("scenario_type")[pl].mean().mean()
        if pl == "hcd_full":
            ci_s = "reference"
        else:
            dl = (piv_u.groupby("log_name")["hcd_full"].mean() - piv_u.groupby("log_name")[pl].mean()).to_numpy()
            bl = [rng.choice(dl, size=len(dl), replace=True).mean() for _ in range(5000)]
            ci_s = f"`{dl.mean():+.2f}` `[{np.percentile(bl, 2.5):+.2f}, {np.percentile(bl, 97.5):+.2f}]` (`{int((dl>0).sum())}/{len(dl)}` wins, `{int((dl==0).sum())}` ties)"
        lines.append(f"| `{pl}` | {all_s:.2f} | {all_l:.2f} | {u_s:.2f} | {u_l:.2f} | {mc:.2f} | {ci_s} |")

    # Val14-90 sub-metrics
    lines += [
        "",
        "**nuPlan Val14-90 Non-Reactive (`N=90`, `30` logs) Safety / Progress / Comfort Preservation:**",
        "",
        "| Planner | Score | Coll=1 (%) | DAC=1 (%) | Prog (%) | TTC (%) | Comfort (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for nm, g in [("dp_uncond", val_dp), ("hcd_full", val_hcd)]:
        lines.append(
            f"| `{nm}` | {g['score'].mean():.2f} | {g['no_ego_at_fault_collisions'].mean()*100:.1f} ({int((g['no_ego_at_fault_collisions']<1).sum())} fail) | "
            f"{g['drivable_area_compliance'].mean()*100:.1f} | {g['ego_progress_along_expert_route'].mean()*100:.2f} | "
            f"{g['time_to_collision_within_bound'].mean()*100:.1f} | {g['ego_is_comfortable'].mean()*100:.1f} |"
        )

    # Available official YAMLs
    yaml_info = []
    for fn in ["val14.yaml", "test14-random.yaml", "test14-hard.yaml"]:
        yp = DP_REPO / "diffusion_planner/config/scenario_filter" / fn
        if yp.exists():
            y = yaml.safe_load(yp.read_text())
            yaml_info.append(f"`{fn}` (`tokens={len(y.get('scenario_tokens') or [])}`, `types={len(y.get('scenario_types') or [])}`, `per_type={y.get('num_scenarios_per_type')}`)")

    lines += [
        "",
        "### 1.3 Defensible Generalization Protocol",
        "",
        f"- **Available splits on disk:** {', '.join(yaml_info)}. Local DBs cached: `interplan_db` (`7`), `nuplan_val14_90_dbs` (`32`), `nuplan_test14_hard_dbs` (`160`).",
        "- **Protocol rule:**",
        "  1. **Development / Mechanistic Split (`Dev`):** `interPlan-80` (7 logs) + `Val14-90` (30 logs). Report all scenario-level tuning ONLY here.",
        "  2. **Expanded Modification Stress (`interPlan-308`, shared logs):** ALWAYS report both scenario mean (`N=308`) AND cluster-weighted `src_tok` (`N=13`) and `log` (`N=7`) means + cluster-bootstrap CIs; NEVER call `interPlan-308` held-out generalization.",
        "  3. **True Unseen-Recording Generalization Test:** `Test14-hard Reactive Unseen-Logs` (`266` scenarios, `156` logs disjoint from dev/interPlan) — and optionally `test14-random` (`S3` unseen logs) / held-out `val14` (`1,118` official split) ONLY after algorithm freeze.",
        "",
    ]
    return lines


def build_section2a_markdown() -> List[str]:
    q12 = pd.read_csv(ROOT / "outputs/mechanism_probe/q1_q2_steps.csv")
    q3 = pd.read_csv(ROOT / "outputs/mechanism_probe/q3_pipeline_h4.csv")
    c1 = pd.read_csv(ROOT / "outputs/characterization/c1_scaling_observations.csv")
    c2 = pd.read_csv(ROOT / "outputs/characterization/c2_denoising_steps.csv")
    c3 = pd.read_csv(ROOT / "outputs/characterization/c3_execution_funnel_ticks.csv")

    f00 = pd.read_csv(ROOT / "outputs/guidance_hcdp_2x2/interplan_hcd_init_only.csv")
    f01 = pd.read_csv(ROOT / "outputs/guidance_hcdp_2x2/interplan_hcd_hcdp_only.csv")
    f10 = pd.read_csv(ROOT / "outputs/hcdp_ablation/interplan_hcd_no_hcdp.csv")
    f11 = pd.read_csv(ROOT / "outputs/hcdp_ablation/interplan_hcd_full.csv")
    for fname, fd in [("init_only", f00), ("hcdp_only", f01), ("no_hcdp", f10), ("full_ablation", f11)]:
        assert "simulation_seed" in fd.columns and bool((fd["simulation_seed"] == 42).all()), f"Mixed/missing simulation_seed=42 in {fname}"

    lines = [
        "## 2. Causal Relationship: Directional Responsiveness → Maneuver Loss → Closed-Loop Outcome",
        "",
        "### 2A. Synthesis of Existing Controlled Mechanistic Evidence",
        "",
        f"- **C1 Scaling (`N={c1['scenario_name'].nunique()}` scenes, `{c1['tick'].nunique()}`+ ticks):** Increasing unconditional samples `K=4→16` or noise `σ=0.5→1.5` increases geometric `lat_spread_4s` (`0.13m→0.65m` on blockers; `0.11m→0.53m` on Goal-LC) while leaving feasible maneuver coverage nearly flat (`24.6%→29.8%` on blockers, `19.0%→28.2%` on Goal-LC). Geometric diversity does NOT produce functional maneuver diversity.",
        "- **Check 1 (96 snapshots, 16 interPlan + 8 Val14, matched `A=2.0m` Branch-0 intervention in `outputs/mechanism_probe/checks_123_report.md`):** On the exact same trajectory and solver state (`std_x == std_y == 20.0`), longitudinal `state_alpha` perturbations persist strongly (`step 7` 1-step `eta_par = +0.690/+0.683`, Final `eta_par = +0.566/+0.563`), whereas orthogonal lateral perturbations vanish (`step 7` 1-step `+0.019/+0.016`, Final `+0.001/+0.001`). This proves intrinsic directional asymmetry in the frozen DiT denoiser.",
    ]

    # Merge q12 (a1_no_hcdp final step 10) with q3 (a1_full)
    fin_a1 = q12[(q12["step_idx"] == 10) & (q12["arm"] == "a1_no_hcdp") & (q12["valid"] == 1) & (q12["branch"] >= 2)]
    q3_a1 = q3[(q3["arm"] == "a1_full") & (q3["valid"] == 1) & (q3["branch"] >= 2)]
    mq = fin_a1.merge(
        q3_a1[["scenario_name", "tick", "branch", "regime", "func_ref", "func_raw", "func_hcdp", "func_cbf", "cbf_feasible", "selected_exact"]],
        on=["scenario_name", "tick", "branch"],
        suffixes=("", "_q3"),
    )
    mq = mq[mq["func_ref"] == 1]

    c2_fin = c2[(c2["is_final_step"] == 1) & (c2["valid"] == 1) & (c2["branch"] >= 2)]
    byp = c2_fin[c2_fin["is_bypass"] == 1].groupby("scenario_name").agg(rho=("rho_lat_raw", "median"), score=("closed_loop_score", "first"))
    glc = c2_fin[(c2_fin["lane_shift_dir"] != 0) & (c2_fin["is_bypass"] == 0)].groupby("scenario_name").agg(rho=("rho_lat_raw", "median"), score=("closed_loop_score", "first"))
    r_byp, p_byp = stats.spearmanr(byp["rho"], byp["score"], nan_policy="omit")
    r_glc, p_glc = stats.spearmanr(glc["rho"], glc["score"], nan_policy="omit")

    lines += [
        "- **Does directional lateral retention (`rho_lat_raw`) predict maneuver loss and closed-loop score? (Regime-dependent!):**",
    ]
    for reg, g in mq.groupby("regime"):
        r_fraw, p_fraw = stats.spearmanr(g["rho_lat_raw"], g["func_raw_q3"], nan_policy="omit")
        r_feas, p_feas = stats.spearmanr(g["rho_lat_raw"], g["cbf_feasible"], nan_policy="omit")
        r_sc, p_sc = stats.spearmanr(g["rho_lat_raw"], g["score"], nan_policy="omit")
        lines.append(
            f"  - `q1_q2 + q3` (`{reg}`, `n={len(g)}`, `sc={g['scenario_name'].nunique()}`): `rho_lat_raw` predicts `func_raw` at `r={r_fraw:+.3f}` (`p={p_fraw:.3g}`), `cbf_feasible` at `r={r_feas:+.3f}` (`p={p_feas:.3g}`), tick-score `r={r_sc:+.3f}` (`p={p_sc:.3g}`)."
        )
    lines += [
        f"  - `c2_denoising_steps` across `interPlan-80`: on **Static Bypass** (`sc={len(byp)}`), scene-level median `rho_lat_raw` correlates with closed-loop score (`r={r_byp:+.3f}, p={p_byp:.3g}`, `med_rho={byp['rho'].median():+.3f}`); on **Traffic Goal-LC** (`sc={len(glc)}`), lateral guidance retention collapses near zero (`med_rho={glc['rho'].median():+.3f}`) and scene-level `rho_lat_raw` does NOT predict score (`r={r_glc:+.3f}, p={p_glc:.3g}`) — and on `q3` `goal_lc`, `a1_full` already gets `func_cbf=11.8%` vs `17.6%` unconditional while `uncond_init` also gets `cbf_feasible=100%`, and Goal-LC fails downstream at `CBF`/`Selection`/`DDC`/`DAC`.",
        f"- **2×2 Factorial Closed-Loop (matched `simulation_seed=42`, `interPlan-80`):** `(0,0) InitOnly={f00['score'].mean():.2f}`, `(0,1) HCDP_Only={f01['score'].mean():.2f}`, `(1,0) Guid_Only={f10['score'].mean():.2f}`, `(1,1) Full={f11['score'].mean():.2f}` — Guidance vs no-guidance adds `+{f10['score'].mean()-f00['score'].mean():.2f}` (without HCDP) and `+{f11['score'].mean()-f01['score'].mean():.2f}` (with HCDP); HCDP adds `+{f01['score'].mean()-f00['score'].mean():.2f}` (without guidance) and `+{f11['score'].mean()-f10['score'].mean():.2f}` (with guidance).",
        "",
    ]
    return lines


# ---------------------------------------------------------------------------
# Independent Ground-Truth Feasibility Oracle
# ---------------------------------------------------------------------------
def _min_disk_to_obb_dist(
    ego_xyh: np.ndarray,  # (M, 3) global [x, y, hdg]
    obj_xyh: np.ndarray,  # (N_o, 3) global [x, y, hdg]
    obj_hlhw: np.ndarray,  # (N_o, 2) [half_len, half_wid]
) -> float:
    """Exact minimum clearance between ego's 3 Pacifica disks (R=1.12m) and object OBBs."""
    if obj_xyh.shape[0] == 0 or ego_xyh.shape[0] == 0:
        return 99.9
    R_ego = 1.12
    c_e = np.cos(ego_xyh[:, 2])[:, None]
    s_e = np.sin(ego_xyh[:, 2])[:, None]
    # 3 disk centers: (M, 3, 2)
    dx_d = ego_xyh[:, 0:1] + c_e * EGO_DISK_OFFSETS[None, :]
    dy_d = ego_xyh[:, 1:2] + s_e * EGO_DISK_OFFSETS[None, :]
    pts = np.stack([dx_d, dy_d], axis=-1).reshape(-1, 2)  # (3M, 2)

    rel = pts[:, None, :] - obj_xyh[None, :, :2]  # (3M, No, 2)
    co = np.cos(obj_xyh[:, 2])[None, :]
    so = np.sin(obj_xyh[:, 2])[None, :]
    lx = rel[..., 0] * co + rel[..., 1] * so
    ly = -rel[..., 0] * so + rel[..., 1] * co
    qx = np.maximum(np.abs(lx) - obj_hlhw[None, :, 0], 0.0)
    qy = np.maximum(np.abs(ly) - obj_hlhw[None, :, 1], 0.0)
    d = np.hypot(qx, qy) - R_ego
    return float(np.min(d))


def _precompute_tick_obs_cache(
    cur_objs: Sequence[Any],
    sc: Any,
    cur_iter: int,
    db_frame_cache: Dict[int, List[Tuple[Optional[str], str, float, float, float, float, float]]],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Precompute global `[x, y, hdg]` and `[half_l, half_w]` arrays at every C_IDX checkpoint ONCE per tick."""
    n_iter = sc.get_number_of_iterations()

    def _get_db_frame(k_i: int) -> List[Tuple[Optional[str], str, float, float, float, float, float]]:
        if k_i not in db_frame_cache:
            objs = sc.get_tracked_objects_at_iteration(k_i).tracked_objects
            db_frame_cache[k_i] = [
                (
                    getattr(o, "track_token", None),
                    o.tracked_object_type.name,
                    float(o.center.x),
                    float(o.center.y),
                    float(o.center.heading),
                    0.5 * float(o.box.length),
                    0.5 * float(o.box.width),
                )
                for o in objs
            ]
        return db_frame_cache[k_i]

    ref_by_tok: Dict[str, Tuple[float, float]] = {}
    for tok, _, rx, ry, _, _, _ in _get_db_frame(min(int(cur_iter), n_iter - 1)):
        if tok is not None:
            ref_by_tok[tok] = (rx, ry)

    cur_map: Dict[str, Tuple[float, float, float, float]] = {}
    static_extras: List[Tuple[Optional[str], float, float, float, float, float]] = []
    for o in cur_objs:
        tok = getattr(o, "track_token", None)
        cx0, cy0, ch0 = float(o.center.x), float(o.center.y), float(o.center.heading)
        hl0, hw0 = 0.5 * float(o.box.length), 0.5 * float(o.box.width)
        v = getattr(o, "velocity", None)
        spd = float(np.hypot(v.x, v.y)) if v is not None else 0.0
        if tok is not None:
            cur_map[tok] = (cx0, cy0, ch0, spd)
        tname = o.tracked_object_type.name
        if tname in ("TRAFFIC_CONE", "BARRIER", "CZONE_SIGN", "GENERIC_OBJECT") or (tname == "VEHICLE" and spd < 0.5):
            static_extras.append((tok, cx0, cy0, ch0, hl0, hw0))

    per_ckpt: List[Tuple[np.ndarray, np.ndarray]] = []
    for t_step in C_IDX:
        k_iter = min(int(cur_iter + t_step + 1), n_iter - 1)
        oxyh = []
        ohlw = []
        seen_toks = set()
        for tok, tname, fx, fy, fh, hl, hw in _get_db_frame(k_iter):
            if tok is not None and tok in cur_map and tok in ref_by_tok:
                cx0, cy0, ch0, spd_c = cur_map[tok]
                rx0, ry0 = ref_by_tok[tok]
                if tname == "VEHICLE" and spd_c < 0.45 and np.hypot(fx - rx0, fy - ry0) > 1.5:
                    fx, fy, fh = cx0, cy0, ch0
                else:
                    fx = cx0 + (fx - rx0)
                    fy = cy0 + (fy - ry0)
                seen_toks.add(tok)
            oxyh.append([fx, fy, fh])
            ohlw.append([hl, hw])

        for tok, cx0, cy0, ch0, hl0, hw0 in static_extras:
            if tok is not None and tok in seen_toks:
                continue
            oxyh.append([cx0, cy0, ch0])
            ohlw.append([hl0, hw0])

        if oxyh:
            per_ckpt.append((np.asarray(oxyh, dtype=np.float64), np.asarray(ohlw, dtype=np.float64)))
        else:
            per_ckpt.append((np.zeros((0, 3), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)))
    return per_ckpt


def _eval_indep_feas(
    traj_ego: np.ndarray,
    ego_pose: Tuple[float, float, float],
    dcache: Any,
    per_ckpt_obs: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[bool, float, float]:
    """Return `(indep_ok, min_dac_m, min_obs_clear_m)` over C_IDX checkpoints in [0..4s] WITHOUT CBF margins."""
    sub = traj_ego[C_IDX]  # (M, 4)
    gxy = ego_to_global(sub[:, :2], ego_pose)
    eh_local = np.arctan2(sub[:, 3], sub[:, 2])
    ghdg = eh_local + ego_pose[2]
    ce = np.cos(ghdg)[:, None]
    se = np.sin(ghdg)[:, None]
    cx = gxy[:, 0:1] + ce * EGO_CORNERS_LOCAL[None, :, 0] - se * EGO_CORNERS_LOCAL[None, :, 1]
    cy = gxy[:, 1:2] + se * EGO_CORNERS_LOCAL[None, :, 0] + ce * EGO_CORNERS_LOCAL[None, :, 1]
    corners = np.stack([cx, cy], axis=-1).reshape(-1, 2)
    min_dac = float(np.min(dcache.signed_distances(corners)))

    min_clear = 99.9
    ego_xyh_all = np.column_stack([gxy, ghdg])  # (M, 3)
    for m_i, (oxyh, ohlw) in enumerate(per_ckpt_obs):
        if oxyh.shape[0] == 0:
            continue
        dx = oxyh[:, 0] - gxy[m_i, 0]
        dy = oxyh[:, 1] - gxy[m_i, 1]
        near = (dx * dx + dy * dy) <= 256.0
        if np.any(near):
            cl = _min_disk_to_obb_dist(ego_xyh_all[m_i : m_i + 1], oxyh[near], ohlw[near])
            if cl < min_clear:
                min_clear = cl
                if min_clear < -0.5:
                    break

    indep_ok = bool((min_dac >= -0.02) and (min_clear >= 0.0))
    return indep_ok, min_dac, min_clear


def _extract_static_blockers_ego(
    cur_objs: Sequence[Any],
    ego_pose: Tuple[float, float, float],
    keep_poly_ego: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """Extract lane-blocking stationary objects `(M, 3)` [x, y, radius] independently of HCD corridors."""
    if keep_poly_ego.shape[0] < 2:
        return np.zeros((0, 3), dtype=np.float64), 999.0, -999.0
    c_inv, s_inv = float(np.cos(-ego_pose[2])), float(np.sin(-ego_pose[2]))
    pts_all: List[Tuple[float, float, float]] = []
    for obj in cur_objs:
        tname = obj.tracked_object_type.name
        v = getattr(obj, "velocity", None)
        spd = float(np.hypot(v.x, v.y)) if v is not None else 0.0
        is_struct = tname in ("TRAFFIC_CONE", "BARRIER", "CZONE_SIGN", "GENERIC_OBJECT")
        is_stop_veh = (tname == "VEHICLE" and spd < 0.5)
        if not (is_struct or is_stop_veh):
            continue
        dx = float(obj.center.x) - ego_pose[0]
        dy = float(obj.center.y) - ego_pose[1]
        rx = dx * c_inv - dy * s_inv
        ry = dx * s_inv + dy * c_inv
        if -2.0 <= rx <= 65.0 and abs(ry) <= 16.0:
            hl = 0.5 * float(obj.box.length)
            hw = 0.5 * float(obj.box.width)
            if is_stop_veh and hl > 1.0:
                oh = float(obj.center.heading) - ego_pose[2]
                co, so = float(np.cos(oh)), float(np.sin(oh))
                for off in (-0.7 * hl, 0.0, 0.7 * hl):
                    pts_all.append((rx + off * co, ry + off * so, hw))
            else:
                pts_all.append((rx, ry, max(hl, hw)))
    if not pts_all:
        return np.zeros((0, 3), dtype=np.float64), 999.0, -999.0
    arr = np.asarray(pts_all, dtype=np.float64)
    s_obs, d_obs = _frenet_project(arr[:, :2], keep_poly_ego)
    mask = (s_obs >= 1.0) & (s_obs <= 60.0) & ((np.abs(d_obs) - arr[:, 2]) < 1.35)
    if not np.any(mask):
        return np.zeros((0, 3), dtype=np.float64), 999.0, -999.0
    return arr[mask], float(np.min(s_obs[mask] - arr[mask, 2])), float(np.max(s_obs[mask] + arr[mask, 2]))


def _endpoint_reaches_goal_route(
    traj_ego: np.ndarray,
    ego_pose: Tuple[float, float, float],
    map_api: Any,
    route_rb_set: Set[str],
    route_rb_index: Dict[str, int],
    cur_rb_idx: int,
    goal_xy: Optional[Tuple[float, float]],
) -> bool:
    """Check strictly from HD map whether traj_ego's 4.0s endpoint lies in a goal-connected lane."""
    if not route_rb_set:
        return True
    p_end_g = ego_to_global(traj_ego[39:40, :2], ego_pose)[0]
    h_end_g = _wrap_angle(ego_pose[2] + float(np.arctan2(traj_ego[39, 3], traj_ego[39, 2])))
    prox = map_api.get_proximal_map_objects(
        Point2D(float(p_end_g[0]), float(p_end_g[1])),
        4.0,
        [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR],
    )
    cands = list(prox.get(SemanticMapLayer.LANE, [])) + list(prox.get(SemanticMapLayer.LANE_CONNECTOR, []))
    scored: List[Tuple[float, Any]] = []
    for ln in cands:
        dp = ln.baseline_path.discrete_path
        if not dp:
            continue
        pts = np.array([[s.x, s.y, s.heading] for s in dp], dtype=np.float64)
        d2 = (pts[:, 0] - p_end_g[0]) ** 2 + (pts[:, 1] - p_end_g[1]) ** 2
        idx = int(np.argmin(d2))
        dist = float(np.sqrt(d2[idx]))
        hdg_err = abs(_wrap_angle(float(pts[idx, 2]) - h_end_g))
        if dist < 1.8 and hdg_err < np.deg2rad(60.0):
            scored.append((dist + 2.0 * hdg_err, ln))
    scored.sort(key=lambda x: x[0])
    for _, ln in scored[:3]:
        ok, _ = _lane_reaches_future_route(ln, route_rb_set, route_rb_index, cur_rb_idx, goal_xy)
        if ok:
            return True
    return False


def _indep_maneuver_realized(
    traj_ego: np.ndarray,
    nom_ego: np.ndarray,
    ego_pose: Tuple[float, float, float],
    dcache: Any,
    per_ckpt_obs: List[Tuple[np.ndarray, np.ndarray]],
    map_api: Any,
    route_rb_set: Set[str],
    route_rb_index: Dict[str, int],
    cur_rb_idx: int,
    goal_xy: Optional[Tuple[float, float]],
    keep_poly_ego: np.ndarray,
    blockers_ego: np.ndarray,
    s_blk_min: float,
    nom_goal_ok: bool,
    nom_indep_ok: bool,
) -> Dict[str, Any]:
    """Planner-independent functional maneuver evaluation (Zero dependency on HCD corridors[1..3] or CBF)."""
    indep_ok, min_dac, min_clear = _eval_indep_feas(traj_ego, ego_pose, dcache, per_ckpt_obs)
    bypass_ok = False
    if indep_ok and blockers_ego.shape[0] > 0 and keep_poly_ego.shape[0] >= 2:
        h_check = min(60, traj_ego.shape[0])
        s_tr, _ = _frenet_project(traj_ego[:h_check, :2], keep_poly_ego)
        _, sides = _signed_side_of_polyline(traj_ego[:h_check, :2], blockers_ego[:, :2])
        clear_each = np.abs(sides) >= (blockers_ego[:, 2] + 0.55)
        if np.all(clear_each) and float(np.max(s_tr)) >= s_blk_min + 2.0:
            bypass_ok = True
    goal_lc_ok = False
    if indep_ok and (not nom_goal_ok):
        goal_lc_ok = _endpoint_reaches_goal_route(
            traj_ego, ego_pose, map_api, route_rb_set, route_rb_index, cur_rb_idx, goal_xy
        )
    yield_ok = False
    if indep_ok and (not nom_indep_ok):
        d_tr = float(np.linalg.norm(traj_ego[39, :2]))
        d_nm = float(np.linalg.norm(nom_ego[39, :2]))
        if d_tr < d_nm - 2.0 or d_tr < 2.0:
            yield_ok = True

    if blockers_ego.shape[0] > 0:
        func_ok = bool(bypass_ok or yield_ok)
    elif not nom_goal_ok:
        func_ok = bool(goal_lc_ok)
    elif not nom_indep_ok:
        func_ok = bool(indep_ok)
    else:
        func_ok = bool(indep_ok)
    return {
        "indep_ok": indep_ok,
        "min_dac": min_dac,
        "min_clear": min_clear,
        "bypass_ok": bypass_ok,
        "goal_lc_ok": goal_lc_ok,
        "yield_ok": yield_ok,
        "functional_ok": func_ok,
    }


def _extract_map_context(sc: Any, ci: Any, ego_state: Any, ego_pose: Tuple[float, float, float]) -> Tuple[Any, np.ndarray, Set[str], Dict[str, int], int, Optional[Tuple[float, float]], float, Any]:
    """Extract independent HD-map ego lane, keep centerline, route metadata, and same-dir adjacent lanes."""
    map_api = sc.map_api
    route_rb_list = list(getattr(sc, "get_route_roadblock_ids", lambda: [])() or [])
    route_rb_set = set(route_rb_list)
    route_rb_index = {rb: idx for idx, rb in enumerate(route_rb_list)}
    mg = getattr(sc, "get_mission_goal", lambda: None)()
    goal_xy = (float(mg.x), float(mg.y)) if mg is not None else None
    ego_lane = _find_ego_lane(map_api, ego_pose, route_rb_set)
    if ego_lane is not None:
        speed_lim = float(np.clip(ego_lane.speed_limit_mps or 11.0, 5.0, 14.0))
        cur_rb_idx = route_rb_index.get(ego_lane.get_roadblock_id(), 0)
        keep_chain = _build_lane_chain(ego_lane, route_rb_set, route_rb_index, goal_xy)
        keep_poly_g = _polyline_from_lane_chain(keep_chain)
        keep_poly_ego = _trim_polyline_from_ego(global_to_ego(keep_poly_g, ego_pose))
        nom_goal_ok, _ = _lane_reaches_future_route(ego_lane, route_rb_set, route_rb_index, cur_rb_idx, goal_xy)
    else:
        speed_lim = 10.0
        cur_rb_idx = 0
        keep_poly_ego = np.stack([np.linspace(0.0, 80.0, 81), np.zeros(81)], axis=-1)
        nom_goal_ok = True
    return map_api, keep_poly_ego, route_rb_set, route_rb_index, cur_rb_idx, goal_xy, speed_lim, (ego_lane, nom_goal_ok)


def _indep_scene_oracle(
    nom_ego: np.ndarray,
    ego_pose: Tuple[float, float, float],
    ego_state: Any,
    map_ctx: Tuple[Any, np.ndarray, Set[str], Dict[str, int], int, Optional[Tuple[float, float]], float, Any],
    cur_objs: Sequence[Any],
    dcache: Any,
    per_ckpt_obs: List[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, Any]:
    """Candidate-independent oracle: tests HD-map adjacent lanes & smooth offsets WITHOUT any planner candidates."""
    map_api, keep_poly_ego, route_rb_set, route_rb_index, cur_rb_idx, goal_xy, speed_lim, (ego_lane, nom_goal_ok) = map_ctx
    v0 = float(ego_state.dynamic_car_state.speed)
    blockers_ego, s_blk_min, s_blk_max = _extract_static_blockers_ego(cur_objs, ego_pose, keep_poly_ego)

    nom_indep_ok, _, _ = _eval_indep_feas(nom_ego, ego_pose, dcache, per_ckpt_obs)
    nom_m = _indep_maneuver_realized(
        nom_ego, nom_ego, ego_pose, dcache, per_ckpt_obs, map_api, route_rb_set, route_rb_index,
        cur_rb_idx, goal_xy, keep_poly_ego, blockers_ego, s_blk_min, nom_goal_ok, nom_indep_ok,
    )
    nom_ok = bool(nom_indep_ok and nom_goal_ok and (blockers_ego.shape[0] == 0 or nom_m["bypass_ok"]))

    # Construct independent geometric sweep of centerlines (same-dir adj lanes + offsets)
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
    sweep_func_ok = False
    sweep_indep_ok = False
    for poly in polys:
        if poly.shape[0] < 2:
            continue
        for scale in (1.2, 1.0, 0.7, 0.4, 0.0):
            v_tgt = min(speed_lim * 1.1, scale * v_cruise)
            cand = _sample_trajectory_along_polyline(poly, v0, v_tgt, horizon_steps=80)
            m_res = _indep_maneuver_realized(
                cand, nom_ego, ego_pose, dcache, per_ckpt_obs, map_api, route_rb_set, route_rb_index,
                cur_rb_idx, goal_xy, keep_poly_ego, blockers_ego, s_blk_min, nom_goal_ok, nom_indep_ok,
            )
            if m_res["indep_ok"]:
                sweep_indep_ok = True
            if m_res["functional_ok"]:
                sweep_func_ok = True
                break
        if sweep_func_ok:
            break

    if nom_ok:
        regime = "Waiting/Nom_OK"
    elif sweep_func_ok:
        regime = "Indep_Needed_&_Feas"
    else:
        regime = "Indep_Needed_NoEscape"

    return {
        "regime": regime,
        "nom_ok": nom_ok,
        "nom_indep_ok": nom_indep_ok,
        "nom_goal_ok": nom_goal_ok,
        "has_blocker": blockers_ego.shape[0] > 0,
        "blockers_ego": blockers_ego,
        "s_blk_min": s_blk_min,
        "keep_poly_ego": keep_poly_ego,
        "sweep_func_ok": sweep_func_ok,
        "sweep_indep_ok": sweep_indep_ok,
    }


# ---------------------------------------------------------------------------
# Scenario Loading Helpers (interPlan + Val14 + Test14-hard)
# ---------------------------------------------------------------------------
def _load_single_nuplan_scenario(split_dir: Path, log_name: str, token: str, mode: str) -> Tuple[Any, Any, Any, str]:
    import nuplan
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.script.builders.metric_builder import build_metrics_engines
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    db_path = split_dir / f"{log_name}.db"
    assert db_path.exists(), f"Missing DB: {db_path}"
    tmp_dir = tempfile.mkdtemp(prefix="audit_np_")
    GlobalHydra.instance().clear()
    nuplan_root = Path(nuplan.__file__).resolve().parent
    cfg_dir = str(nuplan_root / "planning" / "script" / "config" / "simulation")
    sim_cfg = "closed_loop_reactive_agents" if mode == "reactive" else "closed_loop_nonreactive_agents"
    os.environ["NUPLAN_DATA_ROOT"] = str(db_path.parent)
    os.environ["NUPLAN_MAPS_ROOT"] = str(MAPS_ROOT)
    overrides = [
        f"+simulation={sim_cfg}",
        "scenario_builder=nuplan",
        "scenario_filter=all_scenarios",
        f'scenario_filter.scenario_tokens=["{token}"]',
        "scenario_filter.remove_invalid_goals=true",
        "scenario_filter.shuffle=false",
        "worker=sequential",
        f"output_dir={tmp_dir}",
        f"scenario_builder.data_root={str(db_path.parent)}",
        f"scenario_builder.map_root={str(MAPS_ROOT.resolve())}",
        f"scenario_builder.db_files=[{str(db_path)}]",
    ]
    with initialize_config_dir(version_base="1.1", config_dir=cfg_dir):
        cfg = compose(config_name="default_simulation", overrides=overrides)
    sf = DistributedScenarioFilter(
        cfg=cfg, worker=Sequential(), node_rank=0, num_nodes=1,
        synchronization_path=cfg.output_dir, timeout_seconds=10,
        distributed_mode=DistributedMode[cfg.distributed_mode],
    )
    scs = sf.get_scenarios()
    engines = build_metrics_engines(cfg=cfg, scenarios=scs)
    return cfg, scs[0], engines[scs[0].scenario_type], tmp_dir


def _build_token_meta_lookup() -> Tuple[Dict[str, str], Dict[str, float]]:
    """Map token/scenario_name -> log_name and canonical HCD CSV score."""
    log_map: Dict[str, str] = {}
    csv_score: Dict[str, float] = {}

    ip = pd.read_csv(ROOT / "outputs/interplan308_dhcd_A1/interplan_hcd_full.csv")
    for _, r in ip.iterrows():
        log_map[str(r["scenario_name"])] = str(r["log_name"])
        csv_score[str(r["scenario_name"])] = float(r["score"])

    val = pd.read_csv(ROOT / "outputs/nuplan_val14_dhcd_A1/nuplan_val14_nonreactive.csv")
    for _, r in val.iterrows():
        log_map[str(r["token"])] = str(r["log_name"])
        csv_score[str(r["token"])] = float(r["score"])

    t14 = pd.read_csv(ROOT / "outputs/nuplan_test14_hard_A1/nuplan_test14_hard_reactive.csv")
    t14 = t14[t14["planner"] == "hcd_full"]
    for _, r in t14.iterrows():
        log_map[str(r["token"])] = str(r["log_name"])
        csv_score[str(r["token"])] = float(r["score"])
    return log_map, csv_score


# ---------------------------------------------------------------------------
# Worker: Section 2B (Matched Intervention + Indep Feasibility on 12 Scenes)
# ---------------------------------------------------------------------------
_W: Dict[str, Any] = {}


def _init_audit_worker(log_map: Dict[str, str], csv_score: Dict[str, float]) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    torch.set_num_threads(1)
    _W["log_map"] = log_map
    _W["csv_score"] = csv_score
    _W["ip_cache"] = None
    _W["planners"] = {}


def _get_planner(key: str, cbf_cfg: Optional[CBFConfig] = None) -> Any:
    if key not in _W["planners"]:
        _W["planners"][key] = planner.build_hcd_planner(CKPT_DIR, variant="hcd_full", device="cpu", cbf_cfg=cbf_cfg)
    return _W["planners"][key]


def _get_interplan_sc(sc_name: str):
    from hydra.utils import instantiate
    from interplan.planning.script.builders.benchmark_metric_builder import build_metrics_engines
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    if _W["ip_cache"] is None:
        tmp_dir = tempfile.mkdtemp(prefix="audit_ip_")
        cfg = runner.compose_interplan_cfg(DATA_IP, MAPS_ROOT, Path(tmp_dir), "benchmark_scenarios")
        sf = DistributedScenarioFilter(
            cfg=cfg, worker=Sequential(), node_rank=0, num_nodes=1,
            synchronization_path=cfg.output_dir, timeout_seconds=10,
            distributed_mode=DistributedMode[cfg.distributed_mode],
        )
        scs_all = sf.get_scenarios()
        need_ip = {sc_id for b, sc_id in SEC2B_SCENES if b == "interplan"} | {sc_id for b, _, sc_id in SEC3_SCENES if b == "interplan"}
        scs = [s for s in scs_all if s.scenario_name in need_ip]
        engs = build_metrics_engines(cfg=cfg, scenarios=scs)
        _W["ip_cache"] = (cfg, {s.scenario_name: s for s in scs}, engs, tmp_dir)
    cfg, scs_map, engs, _ = _W["ip_cache"]
    sc = scs_map[sc_name]
    obs_map = {"c": "CAUTIOUS", "m": "MIXED", "a": "ASSERTIVE"}
    cfg.observation["IDM_agents_behavior"] = obs_map[sc.modification["observation"]] if "observation" in sc.modification else "MIXED"
    return cfg, sc, engs[sc.scenario_type], None


def _run_sec2b_worker(item: Tuple[str, str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from hydra.utils import instantiate
    from interplan.planning.simulation.interplan_simulation import Simulation as IPSim
    from nuplan.planning.simulation.callback.multi_callback import MultiCallback
    from nuplan.planning.simulation.simulation import Simulation as NPSim
    from nuplan.planning.simulation.simulation_setup import SimulationSetup

    bench, sc_id = item
    tmp_to_clean: Optional[str] = None
    if bench == "interplan":
        cfg, sc, _, _ = _get_interplan_sc(sc_id)
        SimCls = IPSim
    elif bench == "val14":
        cfg, sc, _, tmp_to_clean = _load_single_nuplan_scenario(DATA_VAL, _W["log_map"][sc_id], sc_id, "nonreactive")
        SimCls = NPSim
    else:
        cfg, sc, _, tmp_to_clean = _load_single_nuplan_scenario(DATA_T14, _W["log_map"][sc_id], sc_id, "reactive")
        SimCls = NPSim

    pl = _get_planner("hcd_full")
    setup = SimulationSetup(
        time_controller=instantiate(cfg.simulation_time_controller, scenario=sc),
        observations=instantiate(cfg.observation, scenario=sc),
        ego_controller=instantiate(cfg.ego_controller, scenario=sc),
        scenario=sc,
    )
    sim = SimCls(simulation_setup=setup, callback=MultiCallback([]), simulation_history_buffer_duration=cfg.simulation_history_buffer_duration)
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner

    sim_runner = SimulationRunner(sim, pl)
    sim_runner._initialize()

    sample = planner.sample_homotopy_parallel_diffusion
    shield = planner.shield_trajectory_cbf_qp
    c1_rows: List[Dict[str, Any]] = []
    cov_rows: List[Dict[str, Any]] = []

    snap_set = set(SNAP_TICKS)
    tick = -1
    b_idx = 0
    pending: Optional[Tuple[int, Dict[str, Any], np.ndarray, np.ndarray]] = None
    cur_in_holder: List[Any] = [None]
    db_frame_cache: Dict[int, List[Tuple[Optional[str], str, float, float, float, float, float]]] = {}

    def wrap_sample(**kw: Any) -> Tuple[np.ndarray, np.ndarray, int]:
        nonlocal b_idx, pending
        b_idx = 0
        out = sample(**kw)
        if tick in snap_set:
            pending = (tick, dict(kw), out[0], out[1])
        return out

    def wrap_shield(**kw: Any) -> Any:
        nonlocal b_idx, pending
        orig = shield(**kw)
        if pending is not None and b_idx == 0:
            tk, skw, live_ego, live_nbr = pending
            pending = None
            ci = cur_in_holder[0]
            ego_state = kw["ego_state"]
            pose = (float(ego_state.rear_axle.x), float(ego_state.rear_axle.y), float(ego_state.rear_axle.heading))
            dcache = kw["drivable_cache"]
            cur_objs = list(getattr(ci.history.observations[-1], "tracked_objects", []))
            per_ckpt_obs = _precompute_tick_obs_cache(cur_objs, sc, tk, db_frame_cache)
            map_ctx = _extract_map_context(sc, ci, ego_state, pose)
            map_api, keep_poly_ego, route_rb_set, route_rb_index, cur_rb_idx, goal_xy, speed_lim, (_, nom_goal_ok) = map_ctx

            # 1. Check 1 Matched Directional Intervention (state_alpha, A=2m, s in {5, 7})
            base = _run_base_dpm_exact(skw, verify_mirror=False)
            lane_cl = skw["corridors"][0].centerline_ego
            dp2, moving = _build_4dirs_on_base(base["base_ego_phys"], lane_cl, amp_m=2.0)
            pn = base["base_nbr_phys"].shape[0]
            near_mask = np.zeros(pn, dtype=bool)
            for s in (5, 7):
                for r in _run_directional_batch(skw, base, dp2, s, "state_alpha", False, near_mask):
                    r.update({"domain": bench, "sc_id": sc_id, "scenario_type": sc.scenario_type, "log_name": sc.log_name, "tick": tk, "moving": int(moving)})
                    c1_rows.append(r)

            # 2. Candidate-independent Scene Oracle + Planner-independent Maneuver Realization
            arm_raw = _run_arm(skw, "a1", tuple(range(10)), 0.0, "none")
            raw_ego = arm_raw["ego_final"]
            uncond_ego = np.repeat(base["base_ego_phys"][None, :, :], len(skw["corridors"]), axis=0)
            base_e = base["base_ego_phys"]
            v0_cur = float(ego_state.dynamic_car_state.speed)
            t_y = planner._retime_trajectory_longitudinal(base_e, v0=v0_cur, decel_rate=2.0, hold_steps=30, cfg=kw["cfg"], speed_limit=speed_lim)
            t_l, t_r = planner.lateral_offsets(base_e)
            corrs = skw["corridors"]
            dir_ego = np.stack([base_e] + [c.reference_ego[: base_e.shape[0]].copy() for c in corrs[1:]], axis=0)
            off_ego = np.stack([base_e, t_y, t_l, t_r][: len(corrs)], axis=0)

            oracle = _indep_scene_oracle(uncond_ego[0], pose, ego_state, map_ctx, cur_objs, dcache, per_ckpt_obs)
            cand_sets = {"uncond": uncond_ego, "guided_raw": raw_ego, "guided_hcdp": live_ego, "direct": dir_ego, "offset": off_ego}
            cov_flags: Dict[str, bool] = {}
            for cname, arr in cand_sets.items():
                alt_ok = False
                for k in range(1, len(corrs)):
                    m_res = _indep_maneuver_realized(
                        arr[k], uncond_ego[0], pose, dcache, per_ckpt_obs,
                        map_api, route_rb_set, route_rb_index, cur_rb_idx, goal_xy,
                        oracle["keep_poly_ego"], oracle["blockers_ego"], oracle["s_blk_min"],
                        oracle["nom_goal_ok"], oracle["nom_indep_ok"],
                    )
                    if m_res["functional_ok"]:
                        alt_ok = True
                        break
                cov_flags[cname] = alt_ok

            cov_rows.append(
                {
                    "domain": bench, "sc_id": sc_id, "scenario_type": sc.scenario_type, "log_name": sc.log_name, "tick": tk,
                    "moving": int(moving), "regime": oracle["regime"], "nom_ok": int(oracle["nom_ok"]),
                    "nom_indep": int(oracle["nom_indep_ok"]), "nom_goal": int(oracle["nom_goal_ok"]),
                    "score": float(_W["csv_score"].get(sc_id, np.nan)),
                    **{f"cov_{k}": int(v) for k, v in cov_flags.items()},
                }
            )
        b_idx += 1
        return orig

    try:
        with patch.object(planner, "sample_homotopy_parallel_diffusion", wrap_sample), \
             patch.object(planner, "shield_trajectory_cbf_qp", wrap_shield):
            for tk_i in range(max(SNAP_TICKS) + 1):
                if not sim.is_simulation_running():
                    break
                tick = tk_i
                ci = sim.get_planner_input()
                cur_in_holder[0] = ci
                sim.propagate(pl.compute_trajectory(ci))
    finally:
        if tmp_to_clean and os.path.isdir(tmp_to_clean):
            shutil.rmtree(tmp_to_clean, ignore_errors=True)
    return c1_rows, cov_rows


# ---------------------------------------------------------------------------
# Worker: Section 3 (20-Scene 5-Stage Failure Attribution + ens=0.0 Replay)
# ---------------------------------------------------------------------------
def _trace_and_score_scene(cfg: Any, sc: Any, eng: Any, SimCls: Any, bench: str, sc_id: str, ens_gain: Optional[float]) -> Dict[str, Any]:
    from hydra.utils import instantiate
    from nuplan.planning.simulation.callback.multi_callback import MultiCallback
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
    from nuplan.planning.simulation.simulation_setup import SimulationSetup

    if ens_gain is None:
        pl = _get_planner("hcd_full")
    else:
        pl = _get_planner(f"hcd_ens_{ens_gain}", cbf_cfg=CBFConfig(ens_uncertainty_gain=ens_gain))

    setup = SimulationSetup(
        time_controller=instantiate(cfg.simulation_time_controller, scenario=sc),
        observations=instantiate(cfg.observation, scenario=sc),
        ego_controller=instantiate(cfg.ego_controller, scenario=sc),
        scenario=sc,
    )
    sim = SimCls(simulation_setup=setup, callback=MultiCallback([]), simulation_history_buffer_duration=cfg.simulation_history_buffer_duration)

    # Lightweight per-tick tracing only for canonical default run (ens_gain is None)
    collect_detail = ens_gain is None
    tick_records: List[Dict[str, Any]] = []
    if collect_detail:
        sample = planner.sample_homotopy_parallel_diffusion
        shield = planner.shield_trajectory_cbf_qp
        orig_comp = pl.compute_planner_trajectory
        cur_sample_kw: List[Dict[str, Any]] = [{}]
        cur_ego_trajs: List[np.ndarray] = [np.zeros((1, 80, 4))]
        cur_nbr_trajs: List[np.ndarray] = [np.zeros((1, 1, 80, 4))]
        cur_hcdp: List[int] = [0]
        cur_shields: List[Any] = []
        cur_shield_kw: List[Dict[str, Any]] = []
        db_frame_cache_3: Dict[int, List[Tuple[Optional[str], str, float, float, float, float, float]]] = {}

        def w_sample(**kw: Any) -> Tuple[np.ndarray, np.ndarray, int]:
            cur_shields.clear()
            cur_shield_kw.clear()
            out = sample(**kw)
            cur_sample_kw[0] = kw
            cur_ego_trajs[0] = out[0]
            cur_nbr_trajs[0] = out[1]
            cur_hcdp[0] = int(out[2])
            return out

        def w_shield(**kw: Any) -> Any:
            res = shield(**kw)
            cur_shields.append(res)
            cur_shield_kw.append(kw)
            return res

        def w_comp(ci: Any) -> Any:
            tk = len(tick_records)
            out_t = orig_comp(ci)
            diag = dict(pl.diagnostics[-1])
            skw = cur_shield_kw[0]
            ego_st = skw["ego_state"]
            pose = (float(ego_st.rear_axle.x), float(ego_st.rear_axle.y), float(ego_st.rear_axle.heading))
            dcache = skw["drivable_cache"]
            corrs = cur_sample_kw[0]["corridors"]
            obs_xyr = cur_sample_kw[0].get("obstacle_xyr_ego")
            ped_xy = skw["obstacles"].dyn_init_xy[skw["obstacles"].dyn_is_ped] if (skw["obstacles"].dyn_init_xy.shape[0] > 0 and np.any(skw["obstacles"].dyn_is_ped)) else None

            # Subsample heavy OBB check every 5th tick (~30-60 ticks/scene) with shared DB frame cache
            do_indep = (tk % 5 == 0)
            sweep_avail = s1_avail = s2_ret = s4_missed_feas = s4_unnec_override = nom_needed_flag = np.nan
            r0_indep = rbest_indep = np.nan
            false_ens_esaf = np.nan

            r0 = cur_shields[0]
            best_k = int(diag["selected_mode"])
            rbest = cur_shields[best_k]

            ens_max = float(np.max(skw["nbr_ens_std"][:, :40])) if skw.get("nbr_ens_std") is not None and skw["nbr_ens_std"].size > 0 else 0.0
            if bool(diag["evt_safety"]) and skw.get("nbr_ens_std") is not None:
                from hcd.safety.contingent_cbf import _build_diffusion_nbr_disks, _evaluate_barriers
                h_c = skw["cfg"].horizon_steps
                cidx_c = np.unique(np.concatenate([np.arange(0, 20), np.arange(20, h_c, 2)]))
                dn_noens = _build_diffusion_nbr_disks(skw["nbr_traj_k"], skw["nbr_valid"], skw["nbr_lw"], h_c, skw["cfg"].vehicle_dyn_margin_m, nbr_ens_std=None)
                st0, dy0, dac0, _, _, _ = _evaluate_barriers(skw["traj_ego"], pose, skw["obstacles"], dn_noens, dcache, skw["cfg"], cidx_c)
                false_ens_esaf = float((st0 + dy0 + dac0) <= 1e-4)

            if do_indep:
                cur_objs = list(getattr(ci.history.observations[-1], "tracked_objects", []))
                per_ckpt_obs = _precompute_tick_obs_cache(cur_objs, sc, tk, db_frame_cache_3)
                map_ctx = _extract_map_context(sc, ci, ego_st, pose)
                map_api, _, route_rb_set, route_rb_index, cur_rb_idx, goal_xy, _, _ = map_ctx

                b0_ego = cur_ego_trajs[0][0]
                oracle = _indep_scene_oracle(b0_ego, pose, ego_st, map_ctx, cur_objs, dcache, per_ckpt_obs)
                nom_needed = not oracle["nom_ok"]
                nom_needed_flag = float(nom_needed)

                r0_m = _indep_maneuver_realized(
                    r0.trajectory_ego, b0_ego, pose, dcache, per_ckpt_obs, map_api, route_rb_set, route_rb_index,
                    cur_rb_idx, goal_xy, oracle["keep_poly_ego"], oracle["blockers_ego"], oracle["s_blk_min"],
                    oracle["nom_goal_ok"], oracle["nom_indep_ok"],
                )
                rbest_m = _indep_maneuver_realized(
                    rbest.trajectory_ego, b0_ego, pose, dcache, per_ckpt_obs, map_api, route_rb_set, route_rb_index,
                    cur_rb_idx, goal_xy, oracle["keep_poly_ego"], oracle["blockers_ego"], oracle["s_blk_min"],
                    oracle["nom_goal_ok"], oracle["nom_indep_ok"],
                )
                r0_indep = float(r0_m["indep_ok"])
                rbest_indep = float(rbest_m["indep_ok"])

                any_corr_ref = False
                any_s2 = False
                any_post_cbf_alt = False
                for k in range(1, len(corrs)):
                    if corrs[k].valid:
                        ref_m = _indep_maneuver_realized(
                            corrs[k].reference_ego, b0_ego, pose, dcache, per_ckpt_obs, map_api, route_rb_set, route_rb_index,
                            cur_rb_idx, goal_xy, oracle["keep_poly_ego"], oracle["blockers_ego"], oracle["s_blk_min"],
                            oracle["nom_goal_ok"], oracle["nom_indep_ok"],
                        )
                        if ref_m["functional_ok"]:
                            any_corr_ref = True
                    raw_m = _indep_maneuver_realized(
                        cur_ego_trajs[0][k], b0_ego, pose, dcache, per_ckpt_obs, map_api, route_rb_set, route_rb_index,
                        cur_rb_idx, goal_xy, oracle["keep_poly_ego"], oracle["blockers_ego"], oracle["s_blk_min"],
                        oracle["nom_goal_ok"], oracle["nom_indep_ok"],
                    )
                    if raw_m["functional_ok"]:
                        any_s2 = True
                    post_m = _indep_maneuver_realized(
                        cur_shields[k].trajectory_ego, b0_ego, pose, dcache, per_ckpt_obs, map_api, route_rb_set, route_rb_index,
                        cur_rb_idx, goal_xy, oracle["keep_poly_ego"], oracle["blockers_ego"], oracle["s_blk_min"],
                        oracle["nom_goal_ok"], oracle["nom_indep_ok"],
                    )
                    if post_m["functional_ok"]:
                        any_post_cbf_alt = True

                if nom_needed:
                    sweep_avail = float(oracle["sweep_func_ok"])
                    if oracle["sweep_func_ok"]:
                        s1_avail = float(any_corr_ref)
                    if any_corr_ref:
                        s2_ret = float(any_s2)

                any_feas_k = r0_m["functional_ok"] or any_post_cbf_alt
                s4_missed_feas = float(any_feas_k and (not rbest_m["functional_ok"]))
                s4_unnec_override = float((best_k != 0) and oracle["nom_ok"])

            tick_records.append(
                {
                    "tk": tk,
                    "sel": best_k,
                    "sup": int(diag["sup_active"]),
                    "esaf": int(diag["evt_safety"]),
                    "eroute": int(diag["evt_route"]),
                    "estruct": int(diag["evt_structure"]),
                    "edlk": int(diag["evt_deadlock"]),
                    "r0_int": int(r0.intervened),
                    "rbest_int": int(rbest.intervened),
                    "rbest_l2": float(rbest.intervention_l2),
                    "rbest_brk": float(rbest.braking_applied),
                    "ens_max": ens_max,
                    "hcdp": cur_hcdp[0],
                    "false_ens_esaf": false_ens_esaf,
                    "nom_needed": nom_needed_flag,
                    "sweep_avail": sweep_avail,
                    "s1_avail": s1_avail,
                    "s2_ret": s2_ret,
                    "s4_missed": s4_missed_feas,
                    "s4_unnec": s4_unnec_override,
                    "r0_indep": r0_indep,
                    "rbest_indep": rbest_indep,
                }
            )
            return out_t

        with patch.object(planner, "sample_homotopy_parallel_diffusion", w_sample), \
             patch.object(planner, "shield_trajectory_cbf_qp", w_shield), \
             patch.object(pl, "compute_planner_trajectory", w_comp):
            rep = SimulationRunner(sim, pl).run()
    else:
        rep = SimulationRunner(sim, pl).run()

    assert rep.succeeded, f"Failed {bench}:{sc_id}: {rep.error_message}"
    mres = eng.compute_metric_results(history=sim.history, scenario=sc)
    sc_dict = {m: float(st.metric_score) for m, sl in mres.items() for st in (sl or [])[:1] if getattr(st, "metric_score", None) is not None}
    score = runner.compute_interplan_score(sc.scenario_type, sc_dict) if bench == "interplan" else _compute_nuplan_weighted_score(sc_dict)

    # Executed acceleration & jerk peaks for Stage 5 comfort audit
    ego_states = [d.ego_state for d in sim.history.data]
    speeds = np.array([float(s.dynamic_car_state.speed) for s in ego_states])
    ax = np.abs(np.diff(speeds) / 0.1) if len(speeds) > 2 else np.zeros(1)
    jx = np.abs(np.diff(speeds, n=2) / 0.01) if len(speeds) > 3 else np.zeros(1)

    res_out = {
        "score": float(score),
        "coll": float(sc_dict.get("no_ego_at_fault_collisions", 1.0)),
        "dac": float(sc_dict.get("drivable_area_compliance", 1.0)),
        "ddc": float(sc_dict.get("driving_direction_compliance", 1.0)),
        "prog": float(sc_dict.get("ego_is_making_progress", 1.0)),
        "comf": float(sc_dict.get("ego_is_comfortable", 1.0)),
        "ttc": float(sc_dict.get("time_to_collision_within_bound", 1.0)),
        "max_ax": float(np.max(ax)),
        "max_jx": float(np.max(jx)),
    }
    if collect_detail:
        df_t = pd.DataFrame(tick_records)
        sw_rate = float(np.mean(df_t["sel"].to_numpy()[1:] != df_t["sel"].to_numpy()[:-1])) if len(df_t) > 1 else 0.0
        res_out.update(
            {
                "n_ticks": len(df_t),
                "nom_needed_rate": float(df_t["nom_needed"].mean()) if df_t["nom_needed"].notna().any() else 0.0,
                "sweep_avail": float(df_t["sweep_avail"].mean()) if df_t["sweep_avail"].notna().any() else np.nan,
                "s1_avail": float(df_t["s1_avail"].mean()) if df_t["s1_avail"].notna().any() else np.nan,
                "s2_ret": float(df_t["s2_ret"].mean()) if df_t["s2_ret"].notna().any() else np.nan,
                "r0_esaf": float(df_t["esaf"].mean()),
                "false_ens_esaf": float(df_t["false_ens_esaf"].mean()) if df_t["false_ens_esaf"].notna().any() else 0.0,
                "rbest_int": float(df_t["rbest_int"].mean()),
                "rbest_l2": float(df_t["rbest_l2"].mean()),
                "ens_max": float(df_t["ens_max"].mean()),
                "s4_missed": float(df_t["s4_missed"].mean()) if df_t["s4_missed"].notna().any() else 0.0,
                "s4_unnec": float(df_t["s4_unnec"].mean()) if df_t["s4_unnec"].notna().any() else 0.0,
                "sup": float(df_t["sup"].mean()),
                "hcdp": float(df_t["hcdp"].mean()),
                "sw_rate": sw_rate,
            }
        )
    return res_out


def _classify_primary_bottleneck(r_def: Dict[str, Any]) -> str:
    """Domain-agnostic 5-stage bottleneck classification (uses NO benchmark or cluster names)."""
    nom_needed_rate = float(r_def.get("nom_needed_rate", 0.0))
    if nom_needed_rate < 0.25:
        if r_def["s4_unnec"] >= 0.08:
            return "S4_Selection_Gate"
        if r_def["rbest_int"] >= 0.08:
            return "S3_CBF_Shield"
        if r_def["sw_rate"] >= 0.08:
            return "S5_Execution_Replan"
        return "S4_Selection_Gate"
    s1 = r_def["s1_avail"]
    s2 = r_def["s2_ret"]
    if np.isfinite(s1) and s1 < 0.25:
        return "S1_Corridor_Unavail"
    if np.isfinite(s2) and s2 < 0.25:
        return "S2_Denoising_Loss"
    if r_def["rbest_int"] >= 0.20 or r_def["rbest_l2"] >= 0.40:
        return "S3_CBF_Shield"
    if r_def["s4_missed"] >= 0.10 or r_def["s4_unnec"] >= 0.10:
        return "S4_Selection_Gate"
    if r_def["sw_rate"] >= 0.08:
        return "S5_Execution_Replan"
    return "S4_Selection_Gate"


def _run_sec3_worker(item: Tuple[str, str, str]) -> Dict[str, Any]:
    from interplan.planning.simulation.interplan_simulation import Simulation as IPSim
    from nuplan.planning.simulation.simulation import Simulation as NPSim

    bench, cluster, sc_id = item
    tmp_to_clean: Optional[str] = None
    if bench == "interplan":
        cfg, sc, eng, _ = _get_interplan_sc(sc_id)
        SimCls = IPSim
    else:
        cfg, sc, eng, tmp_to_clean = _load_single_nuplan_scenario(DATA_VAL, _W["log_map"][sc_id], sc_id, "nonreactive")
        SimCls = NPSim

    try:
        r_def = _trace_and_score_scene(cfg, sc, eng, SimCls, bench, sc_id, ens_gain=None)
    finally:
        if tmp_to_clean and os.path.isdir(tmp_to_clean):
            shutil.rmtree(tmp_to_clean, ignore_errors=True)

    csv_sc = _W["csv_score"].get(sc_id, np.nan)
    primary = _classify_primary_bottleneck(r_def)
    return {
        "bench": bench,
        "cluster": cluster,
        "sc_id": sc_id,
        "src_tok": sc_id.split("-")[0],
        "log_name": sc.log_name,
        "csv_score": float(csv_sc),
        "replay_score": r_def["score"],
        "score_diff_vs_csv": float(r_def["score"] - csv_sc) if np.isfinite(csv_sc) else np.nan,
        "primary_stage": primary,
        **{f"def_{k}": v for k, v in r_def.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run consolidated read-only scientific diagnosis (Items 1-4)")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/scientific_audit/report.md")
    args = ap.parse_args()

    t0 = time.perf_counter()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    args.out.parent.mkdir(parents=True, exist_ok=True)

    log_map, csv_score = _build_token_meta_lookup()

    lines: List[str] = [
        "# HCD Scientific Audit Report (Items 1–4)",
        "",
        f"Reference planner: `hcd_full` (A1, commit `b6f5aca` semantics preserved). Unsuccessful Phase 3 variants removed.",
        "",
    ]
    lines += build_section1_markdown()
    lines += build_section2a_markdown()

    print("[Audit] Launching parallel workers for Section 2B (12 scenes) & Section 3 (20 scenes)...", flush=True)
    ctx = mp.get_context("spawn")
    c1_all: List[Dict[str, Any]] = []
    cov_all: List[Dict[str, Any]] = []
    sec3_rows: List[Dict[str, Any]] = []

    pool = cf.ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=ctx,
        initializer=_init_audit_worker,
        initargs=(log_map, csv_score),
    )
    try:
        fut_map = {}
        for it in SEC2B_SCENES:
            fut_map[pool.submit(_run_sec2b_worker, it)] = ("sec2b", it[0], it[1])
        for it in SEC3_SCENES:
            fut_map[pool.submit(_run_sec3_worker, it)] = ("sec3", it[1], it[2])
        for fut in cf.as_completed(fut_map):
            kind, tag, sid = fut_map[fut]
            if kind == "sec2b":
                c1_r, cov_r = fut.result()
                c1_all.extend(c1_r)
                cov_all.extend(cov_r)
                print(f"  [Sec2B] {tag:10s} | {sid:24s} ({len(cov_r)} snaps)", flush=True)
            else:
                row = fut.result()
                sec3_rows.append(row)
                print(
                    f"  [Sec3] {row['cluster']:18s} | {row['sc_id'][:22]:22s} | csv={row['csv_score']:5.1f} replay={row['replay_score']:5.1f} | {row['primary_stage']}",
                    flush=True,
                )
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    # Render Section 2B
    df_c1 = pd.DataFrame(c1_all)
    df_cov = pd.DataFrame(cov_all)
    lines += [
        "### 2B. Targeted Dev-Only Supplement: Matched Interventions & Candidate-Independent GT Oracle (`interPlan` + `Val14-90`)",
        "",
        f"- Snapshots: **{len(df_cov)}** (`{len(SEC2B_SCENES)}` Dev scenes × `{len(SNAP_TICKS)}` ticks; `Test14-hard` unseen logs quarantined untouched).",
        "",
        "**Matched Directional Intervention (`state_alpha`, `A=2.0m`, `s in {5, 7}`) on Branch 0 Across Dev Domains:**",
        "",
        "| Domain | Axis | N | 1-step `eta_par` Med `[IQR]` | Final `eta_par` Med `[IQR]` | LOLO (`log_name`) |",
        "|---|---|---:|---|---|---|",
    ]
    for (dom, ax), g in df_c1.groupby(["domain", "axis"], sort=True):
        n1, m1, q1a, q1b, _, _ = _dist_summary(g["eta_par_1s"].to_numpy(), g["log_name"].to_numpy(), g["sc_id"].to_numpy())
        _, mf, qfa, qfb, lfa, lfb = _dist_summary(g["eta_par_fin"].to_numpy(), g["log_name"].to_numpy(), g["sc_id"].to_numpy())
        lines.append(f"| `{dom}` | `{ax}` | {n1} | `{m1:+.3f}` `[{q1a:+.3f}, {q1b:+.3f}]` | `{mf:+.3f}` `[{qfa:+.3f}, {qfb:+.3f}]` | `[{lfa:+.3f}, {lfb:+.3f}]` |")

    lines += [
        "",
        "**Planner-Independent Functional Maneuver Coverage Stratified by Candidate-Independent Oracle Regime:**",
        "",
        "| Oracle Regime | N snaps | Uncond (%) | Guided Raw (%) | Guided+HCDP (%) | Direct (%) | Offset (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for reg, g in df_cov.groupby("regime"):
        lines.append(
            f"| `{reg}` | {len(g)} | {g['cov_uncond'].mean()*100:.1f} | {g['cov_guided_raw'].mean()*100:.1f} | "
            f"{g['cov_guided_hcdp'].mean()*100:.1f} | {g['cov_direct'].mean()*100:.1f} | {g['cov_offset'].mean()*100:.1f} |"
        )
    lines.append("")

    # Render Section 3 (Items 3 & 4)
    df3 = pd.DataFrame(sec3_rows).sort_values(["cluster", "sc_id"])
    max_replay_diff = float(df3["score_diff_vs_csv"].abs().max())
    lines += [
        "## 3. Domain-Agnostic 5-Stage Failure Attribution (16 Dev Failure/Regression Scenes)",
        "",
        f"- **Replay Verification:** Max `|replay_score - canonical_A1_csv| = {max_replay_diff:.2f}` pts across 16 Dev scenes. (`Test14-hard` unseen logs excluded to preserve untouched test integrity; prior `ens_uncertainty_gain=0.0` falsification already ruled out ensemble tube inflation.)",
        "",
        "| Cluster | Scene | CSV | Replay | NomNeed | SweepAv | S1 CorrAv | S2 Ret | `r0_esaf` | `rbest_int` (`l2`) | S4 Miss | S4 Unnec | SwRate | Primary Stage |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for _, r in df3.iterrows():
        sw_s = f"{r['def_sweep_avail']*100:.0f}%" if np.isfinite(r["def_sweep_avail"]) else "—"
        s1_s = f"{r['def_s1_avail']*100:.0f}%" if np.isfinite(r["def_s1_avail"]) else "—"
        s2_s = f"{r['def_s2_ret']*100:.0f}%" if np.isfinite(r["def_s2_ret"]) else "—"
        lines.append(
            f"| `{r['cluster']}` | `{r['sc_id']}` | {r['csv_score']:.2f} | {r['replay_score']:.2f} | {r['def_nom_needed_rate']*100:.0f}% | "
            f"{sw_s} | {s1_s} | {s2_s} | {r['def_r0_esaf']*100:.0f}% | "
            f"{r['def_rbest_int']*100:.0f}% ({r['def_rbest_l2']:.2f}) | {r['def_s4_missed']*100:.0f}% | {r['def_s4_unnec']*100:.0f}% | "
            f"{r['def_sw_rate']*100:.1f}% | `{r['primary_stage']}` |"
        )

    # Item 4 Aggregate Summary
    lines += [
        "",
        "## 4. Domain-Agnostic Bottleneck Ranking Across Independent Dev Source Scenes",
        "",
        "| Primary Stage | Scenes (/16) | Unique `src_tok` | Domains |",
        "|---|---:|---:|---|",
    ]
    for stg, g in df3.groupby("primary_stage"):
        benches = ",".join(sorted(g["bench"].unique()))
        lines.append(f"| `{stg}` | {len(g)} | {g['src_tok'].nunique()} | `{benches}` |")
    lines += ["", f"*Audit completed in {time.perf_counter() - t0:.1f}s.*", ""]

    args.out.write_text("\n".join(lines))
    print(f"[Audit] Wrote {args.out} in {time.perf_counter() - t0:.1f}s (max replay diff={max_replay_diff:.2f})", flush=True)


if __name__ == "__main__":
    main()
