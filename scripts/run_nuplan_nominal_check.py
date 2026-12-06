"""No-Regression Check on Nominal nuPlan Mini Closed-Loop Simulation (CLS-NR & CLS-R).

Verifies that Homotopy-Guided Parallel Diffusion + Contingent CBF-QP (`hcd_full`)
preserves frozen Diffusion-Planner's strong nominal driving score (`dp_uncond`)
without unnecessary interventions or comfort loss.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from hcd.eval.interplan_runner import build_planner_by_name

warnings.filterwarnings("ignore")

_W: Dict[str, Any] = {}


def _compose_nuplan_cfg(data_root: Path, maps_root: Path, output_dir: Path, mode: str) -> Any:
    import nuplan
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    os.environ["NUPLAN_DATA_ROOT"] = str(data_root)
    os.environ["NUPLAN_MAPS_ROOT"] = str(maps_root)
    GlobalHydra.instance().clear()
    nuplan_root = Path(nuplan.__file__).resolve().parent
    cfg_dir = str(nuplan_root / "planning" / "script" / "config" / "simulation")
    output_dir.mkdir(parents=True, exist_ok=True)
    sim_cfg = (
        "closed_loop_reactive_agents" if mode == "reactive" else "closed_loop_nonreactive_agents"
    )
    db_files = sorted(str(p) for p in data_root.rglob("*.db"))[:6]
    if not db_files:
        raise FileNotFoundError(f"No .db files found under {data_root}")
    overrides = [
        f"+simulation={sim_cfg}",
        "scenario_builder=nuplan_mini",
        "scenario_filter=all_scenarios",
        "scenario_filter.limit_total_scenarios=18",
        "scenario_filter.shuffle=false",
        "worker=sequential",
        f"output_dir={str(output_dir.resolve())}",
        f"scenario_builder.data_root={str(data_root.resolve())}",
        f"scenario_builder.map_root={str(maps_root.resolve())}",
        f"scenario_builder.db_files=[{','.join(db_files)}]",
    ]
    with initialize_config_dir(version_base="1.1", config_dir=cfg_dir):
        cfg = compose(config_name="default_simulation", overrides=overrides)
    return cfg


def _init_w(data_root_s: str, maps_root_s: str, ckpt_dir_s: str, out_dir_s: str, mode: str, device: str) -> None:
    import torch

    torch.set_num_threads(1)
    _W["data_root"] = Path(data_root_s)
    _W["maps_root"] = Path(maps_root_s)
    _W["ckpt_dir"] = Path(ckpt_dir_s)
    _W["out_dir"] = Path(out_dir_s) / f"w_{os.getpid()}"
    _W["mode"] = mode
    _W["device"] = device
    _W["cfg"] = None
    _W["scenarios"] = {}
    _W["engine"] = None
    _W["planners"] = {}


def _compute_nuplan_weighted_score(scores: Dict[str, float]) -> float:
    mult_keys = [
        "no_ego_at_fault_collisions",
        "drivable_area_compliance",
        "ego_is_making_progress",
        "driving_direction_compliance",
    ]
    weights = {
        "ego_progress_along_expert_route": 5.0,
        "time_to_collision_within_bound": 5.0,
        "speed_limit_compliance": 4.0,
        "ego_is_comfortable": 2.0,
    }
    mult = 1.0
    for k in mult_keys:
        if k in scores:
            mult *= float(scores[k])
    w_sum, v_sum = 0.0, 0.0
    for k, w in weights.items():
        if k in scores:
            w_sum += w
            v_sum += w * float(scores[k])
    return float(mult * (v_sum / w_sum) * 100.0) if w_sum > 0 else 0.0


def _eval_one(task: Tuple[str, str]) -> Dict[str, Any]:
    sc_token, planner_name = task
    from hydra.utils import instantiate
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.metrics.metric_engine import MetricsEngine
    from nuplan.planning.script.builders.metric_builder import build_metrics_engines
    from nuplan.planning.simulation.callback.multi_callback import MultiCallback
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
    from nuplan.planning.simulation.simulation import Simulation
    from nuplan.planning.simulation.simulation_setup import SimulationSetup
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    if _W["cfg"] is None:
        cfg = _compose_nuplan_cfg(_W["data_root"], _W["maps_root"], _W["out_dir"], _W["mode"])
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
        _W["cfg"] = cfg
        for sc in scs:
            _W["scenarios"][sc.token] = sc
        _W["engines"] = build_metrics_engines(cfg=cfg, scenarios=scs)

    cfg = _W["cfg"]
    sc = _W["scenarios"][sc_token]
    eng: MetricsEngine = _W["engines"][sc.scenario_type]

    if planner_name not in _W["planners"]:
        _W["planners"][planner_name] = build_planner_by_name(
            planner_name, ckpt_dir=_W["ckpt_dir"], device=_W["device"]
        )
    planner = _W["planners"][planner_name]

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
    runner = SimulationRunner(sim, planner)
    t0 = time.perf_counter()
    report = runner.run()
    wall_s = time.perf_counter() - t0
    if not report.succeeded:
        return {
            "token": sc.token,
            "scenario_type": sc.scenario_type,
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
    row = {
        "token": sc.token,
        "scenario_type": sc.scenario_type,
        "planner": planner_name,
        "score": _compute_nuplan_weighted_score(scores),
        "error": "",
        "wall_s": wall_s,
        **scores,
    }
    if hasattr(planner, "summary_diagnostics"):
        row.update(planner.summary_diagnostics())
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Nominal nuPlan Mini No-Regression Check")
    ap.add_argument("--data-root", type=Path, default=Path.home() / "nuplan_workspace/dataset/nuplan_db")
    ap.add_argument("--maps-root", type=Path, default=Path.home() / "nuplan_workspace/dataset/maps/nuplan-maps-v1.0")
    ap.add_argument("--ckpt-dir", type=Path, default=Path.home() / "nuplan_workspace/checkpoints/diffusion_planner")
    ap.add_argument("--planners", nargs="+", default=["dp_uncond", "hcd_full"])
    ap.add_argument("--mode", default="reactive", choices=["reactive", "nonreactive"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/nuplan_nominal_check"))
    args = ap.parse_args()

    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = _compose_nuplan_cfg(args.data_root, args.maps_root, args.output_dir / "main_tmp", args.mode)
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
    print(f"[nuPlan {args.mode}] Loaded {len(scs)} nominal scenarios", flush=True)

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"

    all_rows = []
    with cf.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_w,
        initargs=(
            str(args.data_root),
            str(args.maps_root),
            str(args.ckpt_dir),
            str(args.output_dir / "m_tmp"),
            args.mode,
            args.device,
        ),
    ) as pool:
        for p in args.planners:
            t0 = time.perf_counter()
            futs = [pool.submit(_eval_one, (sc.token, p)) for sc in scs]
            rows = [f.result() for f in cf.as_completed(futs)]
            df_p = pd.DataFrame(rows)
            df_p.to_csv(args.output_dir / f"nuplan_{args.mode}_{p}.csv", index=False)
            all_rows.extend(rows)
            print(
                f"[{p}] DONE {len(rows)} in {time.perf_counter()-t0:.1f}s | MEAN={df_p['score'].mean():.2f}",
                flush=True,
            )

    df = pd.DataFrame(all_rows)
    df.to_csv(args.output_dir / f"nuplan_{args.mode}_all.csv", index=False)
    print("\n=== NOMINAL NUPLAN SUMMARY ===")
    print(df.groupby("planner")[["score", "no_ego_at_fault_collisions", "drivable_area_compliance", "ego_is_comfortable"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
