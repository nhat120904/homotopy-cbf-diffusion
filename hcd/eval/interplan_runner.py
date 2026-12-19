"""Official interPlan (IROS 2024) closed-loop evaluation harness with exact metric aggregation."""

from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import os
import random
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from hcd.diffusion.base_planners import (
    build_best_of_k_diffusion_planner,
    build_cached_diffusion_planner,
    build_safe_idm_planner,
)
from hcd.diffusion.hcd_planner import build_hcd_planner

warnings.filterwarnings("ignore")

# Exact weights & multiplicative metrics from interplan/planning/script/config/simulation/metric_aggregator/benchmark_weighted_average.yaml
INTERPLAN_METRIC_WEIGHTS: Dict[str, float] = {
    "ego_progress_along_expert_route": 5.0,
    "time_to_collision_within_bound": 5.0,
    "lane_changes_to_goal": 4.0,
    "speed_limit_compliance": 4.0,
    "ego_is_comfortable": 2.0,
}

INTERPLAN_MULTIPLE_METRICS: Dict[str, List[str]] = {
    "default": [
        "no_ego_at_fault_collisions",
        "drivable_area_compliance",
        "ego_is_making_progress",
        "driving_direction_compliance",
    ],
    "approaching_construction_zone": [
        "no_ego_at_fault_collisions",
        "drivable_area_compliance",
        "ego_is_making_progress",
        "ego_sorts_construction_zone",
    ],
    "overtake_parked_vehicle": [
        "no_ego_at_fault_collisions",
        "drivable_area_compliance",
        "ego_is_making_progress",
        "ego_sorts_stopped_vehicle",
    ],
    "avoid_crashed_cars": [
        "no_ego_at_fault_collisions",
        "drivable_area_compliance",
        "ego_is_making_progress",
        "ego_sorts_stopped_vehicle",
    ],
    "nudge_around_parked_vehicle": [
        "no_ego_at_fault_collisions",
        "drivable_area_compliance",
        "ego_is_making_progress",
        "ego_sorts_stopped_vehicle",
    ],
    "jaywalking_pedestrian": [
        "no_ego_at_fault_collisions",
        "drivable_area_compliance",
        "ego_is_making_progress",
        "driving_direction_compliance",
        "ego_sorts_jaywalking_pedestrian",
    ],
}


def compute_interplan_score(scenario_type: str, scores: Dict[str, float]) -> float:
    """Compute exact official interPlan weighted scenario score in [0, 100]."""
    mult_keys = INTERPLAN_MULTIPLE_METRICS.get(scenario_type, INTERPLAN_MULTIPLE_METRICS["default"])
    mult = 1.0
    w_sum = 0.0
    v_sum = 0.0
    for k, v in scores.items():
        if v is None:
            continue
        if k in mult_keys:
            mult *= float(v)
        else:
            w = INTERPLAN_METRIC_WEIGHTS.get(k, 1.0)
            w_sum += w
            v_sum += w * float(v)
    return float(mult * (v_sum / w_sum) * 100.0) if w_sum > 0 else 0.0


def compose_interplan_cfg(
    data_root: Path,
    maps_root: Path,
    output_dir: Path,
    scenario_filter: str = "interplan10",
) -> Any:
    """Compose official interPlan Hydra simulation config pointed at local DBs & maps."""
    import nuplan
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from interplan.planning.utils.modifications_preprocessing import preprocess_scenario_filter

    os.environ["NUPLAN_DATA_ROOT"] = str(data_root)
    os.environ["NUPLAN_MAPS_ROOT"] = str(maps_root)
    os.environ["NUPLAN_SIMULATION_ALLOW_ANY_BUILDER"] = "1"

    db_files = sorted(str(p) for p in data_root.rglob("*.db"))
    if not db_files:
        raise FileNotFoundError(f"No .db files found under {data_root}")

    GlobalHydra.instance().clear()
    nuplan_root = Path(nuplan.__file__).resolve().parent
    cfg_dir = str(nuplan_root / "planning" / "script" / "config" / "simulation")
    output_dir.mkdir(parents=True, exist_ok=True)

    overrides = [
        "+simulation=default_interplan_benchmark",
        f"scenario_filter={scenario_filter}",
        "worker=sequential",
        f"output_dir={str(output_dir.resolve())}",
        f"scenario_builder.data_root={str(data_root.resolve())}",
        f"scenario_builder.map_root={str(maps_root.resolve())}",
        f"scenario_builder.db_files=[{','.join(db_files)}]",
        'hydra.searchpath=["pkg://interplan.planning.script.config.common","pkg://interplan.planning.script.config.simulation","pkg://interplan.planning.script.experiments","pkg://nuplan.planning.script.config.common","pkg://nuplan.planning.script.config.simulation","pkg://nuplan.planning.script.experiments"]',
    ]
    with initialize_config_dir(version_base="1.1", config_dir=cfg_dir):
        cfg = compose(config_name="default_simulation", overrides=overrides)
    preprocess_scenario_filter(cfg)
    return cfg


def build_planner_by_name(
    name: str, ckpt_dir: Path, device: str = "cpu", planner_seed: Optional[int] = None
) -> Any:
    """`planner_seed` sets the diffusion noise seed of HCD-family planners (default 42)."""
    if name == "idm":
        return build_safe_idm_planner()
    if name == "dp_uncond":
        return build_cached_diffusion_planner(ckpt_dir=ckpt_dir, guided=False, device=device)
    if name == "dp_guided":
        return build_cached_diffusion_planner(ckpt_dir=ckpt_dir, guided=True, device=device)
    if name.startswith("dp_best_of_"):
        k = int(name.split("_")[-1])
        return build_best_of_k_diffusion_planner(ckpt_dir=ckpt_dir, num_samples=k, device=device)
    if name in (
        "dp_single_cbf",
        "hcd_no_cbf",
        "hcd_no_homotopy",
        "hcd_no_hcdp",
        "hcd_no_deadlock",
        "hcd_with_deadlock",
        "hcd_full",
        "hcd_order",
        "hcd_order_guided",
        "hcd_order_guided_lagged",
        "hcd_order_natural_only",
        "hcd_order_nominal_preserving",
        "hcd_order_gate_symmetric",
        "hcd_order_gate_symmetric_shared_nbr",
        "hcd_order_shared_nbr",
        "hcd_shared_nbr",
        "dp_high_noise_cbf",
        "dp_pdm_offset_cbf",
        "dp_pdm_offset_order",
        "dp_corridor_direct_cbf",
        "dp_corridor_direct_order",
        "dp_corridor_direct_order_gate_symmetric",
        "dp_random_k4_cbf",
        "dp_random_k16_cbf",
    ):
        return build_hcd_planner(ckpt_dir=ckpt_dir, variant=name, device=device, planner_seed=planner_seed)
    if planner_seed is not None:
        raise ValueError(f"--planner-seed is only supported by HCD-family planners, not {name}")
    raise ValueError(f"Unknown planner name: {name}")


_WORKER: Dict[str, Any] = {}


def _init_worker(
    data_root_s: str,
    maps_root_s: str,
    ckpt_dir_s: str,
    metrics_dir_s: str,
    scenario_filter: str,
    device: str,
    simulation_seed: Optional[int] = None,
    planner_seed: Optional[int] = None,
) -> None:
    import torch

    torch.set_num_threads(1)
    _WORKER["simulation_seed"] = simulation_seed
    _WORKER["planner_seed"] = planner_seed
    if simulation_seed is not None:
        _seed_simulation(simulation_seed)
    _WORKER["data_root"] = Path(data_root_s)
    _WORKER["maps_root"] = Path(maps_root_s)
    _WORKER["ckpt_dir"] = Path(ckpt_dir_s)
    _WORKER["metrics_dir"] = Path(metrics_dir_s) / f"w_{os.getpid()}"
    _WORKER["scenario_filter"] = scenario_filter
    _WORKER["device"] = device
    _WORKER["cfg"] = None
    _WORKER["scenarios"] = {}
    _WORKER["engines"] = {}
    _WORKER["planners"] = {}


def _seed_simulation(seed: int) -> None:
    """Reset simulator RNGs independently of the order jobs land on a worker."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _effective_planner_seed(planner: Any) -> Optional[int]:
    cfg = getattr(planner, "hcd_cfg", None)
    return int(cfg.base_seed) if cfg is not None else None


def _eval_one_task(task: Tuple[str, str]) -> Dict[str, Any]:
    scenario_name, planner_name = task
    from hydra.utils import instantiate
    from interplan.planning.script.builders.benchmark_metric_builder import build_metrics_engines
    from interplan.planning.simulation.interplan_simulation import Simulation
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.simulation.callback.multi_callback import MultiCallback
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
    from nuplan.planning.simulation.simulation_setup import SimulationSetup
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    if _WORKER["cfg"] is None:
        cfg = compose_interplan_cfg(
            _WORKER["data_root"],
            _WORKER["maps_root"],
            _WORKER["metrics_dir"],
            scenario_filter=_WORKER["scenario_filter"],
        )
        sf = DistributedScenarioFilter(
            cfg=cfg,
            worker=Sequential(),
            node_rank=0,
            num_nodes=1,
            synchronization_path=cfg.output_dir,
            timeout_seconds=cfg.distributed_timeout_seconds,
            distributed_mode=DistributedMode[cfg.distributed_mode],
        )
        scs = sf.get_scenarios()
        _WORKER["cfg"] = cfg
        for sc in scs:
            _WORKER["scenarios"][sc.scenario_name] = sc
        _WORKER["engines"] = build_metrics_engines(cfg=cfg, scenarios=scs)

    cfg = _WORKER["cfg"]
    sc = _WORKER["scenarios"][scenario_name]
    eng = _WORKER["engines"][sc.scenario_type]

    if planner_name not in _WORKER["planners"]:
        _WORKER["planners"][planner_name] = build_planner_by_name(
            planner_name,
            ckpt_dir=_WORKER["ckpt_dir"],
            device=_WORKER["device"],
            planner_seed=_WORKER.get("planner_seed"),
        )
    planner = _WORKER["planners"][planner_name]
    seed = _WORKER["simulation_seed"]
    if seed is not None:
        _seed_simulation(seed)

    obs_map = {"c": "CAUTIOUS", "m": "MIXED", "a": "ASSERTIVE"}
    if "observation" in sc.modification:
        cfg.observation["IDM_agents_behavior"] = obs_map[sc.modification["observation"]]
    else:
        cfg.observation["IDM_agents_behavior"] = "MIXED"

    ego_controller = instantiate(cfg.ego_controller, scenario=sc)
    time_controller = instantiate(cfg.simulation_time_controller, scenario=sc)
    observations = instantiate(cfg.observation, scenario=sc)
    setup = SimulationSetup(
        time_controller=time_controller,
        observations=observations,
        ego_controller=ego_controller,
        scenario=sc,
    )
    sim = Simulation(
        simulation_setup=setup,
        callback=MultiCallback([]),
        simulation_history_buffer_duration=cfg.simulation_history_buffer_duration,
    )
    runner = SimulationRunner(sim, planner)
    t0 = time.perf_counter()
    report = runner.run()
    wall_s = time.perf_counter() - t0
    if not report.succeeded:
        return {
            "scenario_name": sc.scenario_name,
            "scenario_type": sc.scenario_type,
            "log_name": sc.log_name,
            "planner": planner_name,
            "score": 0.0,
            "error": str(report.error_message)[:200],
            "wall_s": wall_s,
        }

    mres = eng.compute_metric_results(history=sim.history, scenario=sc)
    scores: Dict[str, float] = {}
    for mname, slist in mres.items():
        for st in slist or []:
            if getattr(st, "metric_score", None) is not None:
                scores[mname] = float(st.metric_score)
                break
    total = compute_interplan_score(sc.scenario_type, scores)
    row: Dict[str, Any] = {
        "scenario_name": sc.scenario_name,
        "scenario_type": sc.scenario_type,
        "log_name": sc.log_name,
        "planner": planner_name,
        "score": total,
        "error": "",
        "wall_s": wall_s,
        "simulation_seed": seed,
        "planner_seed": _effective_planner_seed(planner),
        "ticks": len(sim.history.data),
        **scores,
    }
    if hasattr(planner, "summary_diagnostics"):
        row.update(planner.summary_diagnostics())
    return row


def run_interplan_benchmark(
    data_root: Path,
    maps_root: Path,
    ckpt_dir: Path,
    output_dir: Path,
    planners: List[str],
    per_type: int = 3,
    scenario_filter: str = "interplan10",
    workers: int = 3,
    device: str = "cpu",
    scenario_names: Optional[List[str]] = None,
    simulation_seed: Optional[int] = None,
    planner_seed: Optional[int] = None,
) -> pd.DataFrame:
    """Run stratified official interPlan benchmark across planners with CSV resume."""
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    output_dir.mkdir(parents=True, exist_ok=True)
    if simulation_seed is not None:
        if not 0 <= simulation_seed < 2**32:
            raise ValueError("simulation_seed must fit in an unsigned 32-bit integer")
        os.environ["PYTHONHASHSEED"] = str(simulation_seed)
        _seed_simulation(simulation_seed)
    cfg = compose_interplan_cfg(data_root, maps_root, output_dir / "main_tmp", scenario_filter=scenario_filter)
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
    if scenario_names is not None:
        requested = set(scenario_names)
        all_scs = [sc for sc in all_scs if sc.scenario_name in requested]
        missing = requested.difference(sc.scenario_name for sc in all_scs)
        if missing or not all_scs:
            raise ValueError(f"Check requested scenarios for {scenario_filter}: {sorted(missing)}")
    by_type = defaultdict(list)
    for sc in all_scs:
        by_type[sc.scenario_type].append(sc)

    selected = []
    print(f"[interPlan] Loaded {len(all_scs)} official {scenario_filter} scenarios across {len(by_type)} OOD types:", flush=True)
    for stype in sorted(by_type):
        take = by_type[stype] if scenario_names is not None else by_type[stype][:per_type]
        selected.extend(take)
        print(f"  - {stype:32s}: taking {len(take)} / {len(by_type[stype])}", flush=True)

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"

    all_rows: List[Dict[str, Any]] = []
    mp_ctx = mp.get_context("spawn") if device == "cuda" or simulation_seed is not None else None
    with cf.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp_ctx,
        initializer=_init_worker,
        initargs=(
            str(data_root),
            str(maps_root),
            str(ckpt_dir),
            str(output_dir / "m_tmp"),
            scenario_filter,
            device,
            simulation_seed,
            planner_seed,
        ),
    ) as pool:
        order = {s.scenario_name: idx for idx, s in enumerate(selected)}
        for ptype in planners:
            csv_p = output_dir / f"interplan_{ptype}.csv"
            tmp_csv_p = output_dir / f".interplan_{ptype}.csv.tmp"
            rows: List[Dict[str, Any]] = []
            done_names = set()
            if csv_p.exists():
                df_p = pd.read_csv(csv_p)
                if not {"scenario_name", "planner", "score"}.issubset(df_p.columns):
                    raise ValueError(f"Missing required result columns in {csv_p}")
                seeds = df_p.get("simulation_seed", pd.Series(np.nan, index=df_p.index))
                if not (seeds.isna() if simulation_seed is None else seeds.eq(simulation_seed)).all():
                    raise ValueError(f"Different simulation seed in {csv_p}. Choose a separate output directory.")
                # Rows written before planner seeds were recorded used the default base seed 42.
                p_seeds = df_p.get("planner_seed", pd.Series(np.nan, index=df_p.index)).fillna(42)
                if not p_seeds.eq(42 if planner_seed is None else planner_seed).all():
                    raise ValueError(f"Different planner seed in {csv_p}. Choose a separate output directory.")
                if "error" in df_p:
                    df_p = df_p[df_p.error.isna()]
                df_p = df_p[df_p.score.notna()]
                if not df_p["planner"].eq(ptype).all() or not df_p["scenario_name"].isin(order).all():
                    raise ValueError(f"{csv_p} contains a different run. Choose a separate output directory.")
                if len(df_p) == len(selected) and df_p["scenario_name"].is_unique:
                    print(f"[{ptype}] RESUMED | overall={df_p['score'].mean():.2f}", flush=True)
                    all_rows.extend(df_p.to_dict(orient="records"))
                    continue
                if len(df_p) > 0:
                    valid_df = df_p.drop_duplicates(subset=["scenario_name"])
                    rows = valid_df.to_dict(orient="records")
                    done_names = {r["scenario_name"] for r in rows}
                    if done_names:
                        print(f"[{ptype}] RESUMING {len(done_names)}/{len(selected)} completed scenarios", flush=True)

            t0 = time.perf_counter()
            pending = [s for s in selected if s.scenario_name not in done_names]
            tasks = [(s.scenario_name, ptype) for s in pending]
            futs = [pool.submit(_eval_one_task, t) for t in tasks]
            for i, fut in enumerate(cf.as_completed(futs), 1):
                result = fut.result()
                if result.get("error"):
                    raise RuntimeError(f"{result['scenario_name']} / {ptype}: {result['error']}")
                rows.append(result)
                if i % 4 == 0 or i == len(tasks):
                    print(
                        f"  [{ptype:14s}] {len(rows):2d}/{len(selected)} ({time.perf_counter()-t0:.0f}s) "
                        f"running_score={np.mean([x['score'] for x in rows]):.2f}",
                        flush=True,
                    )
                if i % 2 == 0 or i == len(tasks):
                    rows_sorted = sorted(rows, key=lambda r: order[r["scenario_name"]])
                    pd.DataFrame(rows_sorted).to_csv(tmp_csv_p, index=False)
                    os.replace(tmp_csv_p, csv_p)

            rows.sort(key=lambda r: order[r["scenario_name"]])
            df_p = pd.DataFrame(rows)
            df_p.to_csv(tmp_csv_p, index=False)
            os.replace(tmp_csv_p, csv_p)
            all_rows.extend(rows)
            print(
                f"[{ptype}] DONE {len(rows)} in {time.perf_counter()-t0:.1f}s | OVERALL={df_p['score'].mean():.2f}",
                flush=True,
            )

    df = pd.DataFrame(all_rows)
    df.to_csv(output_dir / "interplan_all.csv", index=False)
    return df
