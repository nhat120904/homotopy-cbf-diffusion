"""Steady-state per-step runtime and component latency benchmark for HCD and baselines."""

from __future__ import annotations

import argparse
import functools
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from hcd.diffusion import hcd_planner as hp_mod
from hcd.eval import interplan_runner as runner

PLANNERS = [
    "dp_uncond",
    "dp_pdm_offset_cbf",
    "hcd_full",
    "hcd_order_gate_symmetric",
]

IP_SCENARIOS = [
    "2d62c3139aa95007-s6",
    "71f182558ee95100-s7",
    "7bc92573f75d5a4c-dhgrom",
]

T14_SCENARIOS = [
    ("0681f7fa37dd5f63", "2021.05.25.12.40.06_veh-47_01110_01596.db", "closed_loop_reactive_agents"),
    ("a2ec5056da3c5c67", "2021.05.25.12.30.39_veh-25_04267_04848.db", "closed_loop_nonreactive_agents"),
]


def _load_interplan_scenarios(workspace: Path, tmp_dir: Path) -> List[Tuple[str, str, Any, Any]]:
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    data_root = workspace / "dataset/interplan_db"
    maps_root = workspace / "dataset/maps/nuplan-maps-v1.0"
    cfg = runner.compose_interplan_cfg(data_root, maps_root, tmp_dir / "ip_meta", scenario_filter="interplan10")
    sf = DistributedScenarioFilter(
        cfg=cfg,
        worker=Sequential(),
        node_rank=0,
        num_nodes=1,
        synchronization_path=cfg.output_dir,
        timeout_seconds=cfg.distributed_timeout_seconds,
        distributed_mode=DistributedMode[cfg.distributed_mode],
    )
    sc_map = {sc.scenario_name: sc for sc in sf.get_scenarios()}
    out = []
    for name in IP_SCENARIOS:
        sc = sc_map[name]
        out.append(("interPlan", name, sc, cfg))
    return out


def _load_nuplan_scenarios(workspace: Path, tmp_dir: Path) -> List[Tuple[str, str, Any, Any]]:
    import nuplan
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    db_dir = workspace / "dataset/nuplan_test14_hard_dbs"
    maps_root = workspace / "dataset/maps/nuplan-maps-v1.0"
    nuplan_root = Path(nuplan.__file__).resolve().parent
    cfg_dir = str(nuplan_root / "planning/script/config/simulation")
    os.environ["NUPLAN_MAPS_ROOT"] = str(maps_root)

    out = []
    for tok, db_name, sim_mode in T14_SCENARIOS:
        db_path = db_dir / db_name
        assert db_path.exists(), f"Missing DB: {db_path}"
        os.environ["NUPLAN_DATA_ROOT"] = str(db_path.parent)
        GlobalHydra.instance().clear()
        sdir = tmp_dir / f"t14_{tok}"
        sdir.mkdir(parents=True, exist_ok=True)
        overrides = [
            f"+simulation={sim_mode}",
            "scenario_builder=nuplan",
            "scenario_filter=all_scenarios",
            f'scenario_filter.scenario_tokens=["{tok}"]',
            "scenario_filter.remove_invalid_goals=true",
            "scenario_filter.shuffle=false",
            "worker=sequential",
            f"output_dir={sdir}",
            f"scenario_builder.data_root={db_path.parent}",
            f"scenario_builder.map_root={maps_root.resolve()}",
            f"scenario_builder.db_files=[{db_path}]",
        ]
        with initialize_config_dir(version_base="1.1", config_dir=cfg_dir):
            cfg = compose(config_name="default_simulation", overrides=overrides)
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
        sc = next(s for s in scs if s.token.lower() == tok.lower())
        out.append(("Test14-hard", f"{tok}_{sim_mode.split('_')[2]}", sc, cfg))
    return out


def _sync(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _measure_planner(
    planner_name: str,
    scenarios: List[Tuple[str, str, Any, Any]],
    ckpt_dir: Path,
    ticks_per_scene: int,
    warmup_ticks: int,
    device: str = "cpu",
    decompose: bool = False,
) -> Dict[str, Any]:
    from hydra.utils import instantiate
    from nuplan.planning.simulation.callback.multi_callback import MultiCallback
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization
    from nuplan.planning.simulation.simulation import Simulation
    from nuplan.planning.simulation.simulation_setup import SimulationSetup

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    planner = runner.build_planner_by_name(planner_name, ckpt_dir=ckpt_dir, device=device)
    all_step_ms: List[float] = []
    comp_ms: Dict[str, List[float]] = {
        "corridor_extraction_ms": [],
        "parallel_diffusion_ms": [],
        "cbf_shield_ms": [],
        "order_realization_ms": [],
        "other_ms": [],
    }
    tick_bucket: Dict[str, float] = {}

    orig_corr = hp_mod.extract_homotopy_corridors
    orig_samp = hp_mod.sample_homotopy_parallel_diffusion
    orig_cbf = hp_mod.shield_trajectory_cbf_qp
    orig_ord = hp_mod.realize_order_classes

    if decompose:
        @functools.wraps(orig_corr)
        def timed_corr(*a: Any, **kw: Any) -> Any:
            _sync(device)
            t0 = time.perf_counter()
            res = orig_corr(*a, **kw)
            _sync(device)
            tick_bucket["corridor_extraction_ms"] = tick_bucket.get("corridor_extraction_ms", 0.0) + (time.perf_counter() - t0) * 1e3
            return res

        @functools.wraps(orig_samp)
        def timed_samp(*a: Any, **kw: Any) -> Any:
            _sync(device)
            t0 = time.perf_counter()
            res = orig_samp(*a, **kw)
            _sync(device)
            tick_bucket["parallel_diffusion_ms"] = tick_bucket.get("parallel_diffusion_ms", 0.0) + (time.perf_counter() - t0) * 1e3
            return res

        @functools.wraps(orig_cbf)
        def timed_cbf(*a: Any, **kw: Any) -> Any:
            _sync(device)
            t0 = time.perf_counter()
            res = orig_cbf(*a, **kw)
            _sync(device)
            tick_bucket["cbf_shield_ms"] = tick_bucket.get("cbf_shield_ms", 0.0) + (time.perf_counter() - t0) * 1e3
            return res

        @functools.wraps(orig_ord)
        def timed_ord(*a: Any, **kw: Any) -> Any:
            _sync(device)
            t0 = time.perf_counter()
            res = orig_ord(*a, **kw)
            _sync(device)
            tick_bucket["order_realization_ms"] = tick_bucket.get("order_realization_ms", 0.0) + (time.perf_counter() - t0) * 1e3
            return res

        hp_mod.extract_homotopy_corridors = timed_corr
        hp_mod.sample_homotopy_parallel_diffusion = timed_samp
        hp_mod.shield_trajectory_cbf_qp = timed_cbf
        hp_mod.realize_order_classes = timed_ord

    try:
        for domain, label, sc, cfg in scenarios:
            runner._seed_simulation(42)
            if domain == "interPlan":
                obs_map = {"c": "CAUTIOUS", "m": "MIXED", "a": "ASSERTIVE"}
                cfg.observation["IDM_agents_behavior"] = obs_map[sc.modification["observation"]] if "observation" in sc.modification else "MIXED"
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
            init = PlannerInitialization(
                route_roadblock_ids=sc.get_route_roadblock_ids(),
                mission_goal=sc.get_mission_goal(),
                map_api=sc.map_api,
            )
            planner.initialize(init)

            max_steps = warmup_ticks + ticks_per_scene
            for step_i in range(max_steps):
                if not sim.is_simulation_running():
                    break
                p_input = sim.get_planner_input()
                tick_bucket.clear()
                _sync(device)
                t0 = time.perf_counter()
                traj = planner.compute_planner_trajectory(p_input)
                _sync(device)
                tot_ms = (time.perf_counter() - t0) * 1e3
                sim.propagate(traj)
                if step_i >= warmup_ticks:
                    all_step_ms.append(tot_ms)
                    if decompose:
                        c_ms = tick_bucket.get("corridor_extraction_ms", 0.0)
                        d_ms = tick_bucket.get("parallel_diffusion_ms", 0.0)
                        s_ms = tick_bucket.get("cbf_shield_ms", 0.0)
                        o_ms = tick_bucket.get("order_realization_ms", 0.0)
                        comp_ms["corridor_extraction_ms"].append(c_ms)
                        comp_ms["parallel_diffusion_ms"].append(d_ms)
                        comp_ms["cbf_shield_ms"].append(s_ms)
                        comp_ms["order_realization_ms"].append(o_ms)
                        comp_ms["other_ms"].append(max(0.0, tot_ms - c_ms - d_ms - s_ms - o_ms))
    finally:
        if decompose:
            hp_mod.extract_homotopy_corridors = orig_corr
            hp_mod.sample_homotopy_parallel_diffusion = orig_samp
            hp_mod.shield_trajectory_cbf_qp = orig_cbf
            hp_mod.realize_order_classes = orig_ord

    arr = np.asarray(all_step_ms, dtype=np.float64)
    res: Dict[str, Any] = {
        "planner": planner_name,
        "device": device,
        "ticks": int(arr.size),
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "peak_gpu_alloc_mb": float(torch.cuda.max_memory_allocated() / 1e6) if device == "cuda" else None,
        "peak_gpu_reserved_mb": float(torch.cuda.max_memory_reserved() / 1e6) if device == "cuda" else None,
    }
    if decompose:
        res["components_ms"] = {
            k: {
                "mean_ms": float(np.mean(v)),
                "median_ms": float(np.median(v)),
                "p95_ms": float(np.percentile(v, 95)),
                "share_pct": float(100.0 * np.sum(v) / np.sum(arr)) if np.sum(arr) > 0 else 0.0,
            }
            for k, v in comp_ms.items()
        }
    del planner
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, default=Path.home() / "nuplan_workspace")
    ap.add_argument("--out-dir", "--output-dir", dest="out_dir", type=Path, default=Path("outputs/validation_runtime"))
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--ticks-per-scene", type=int, default=20)
    ap.add_argument("--warmup-ticks", type=int, default=3)
    ap.add_argument("--interplan-only", action="store_true", help="Benchmark only interPlan scenes (useful if Test14-hard DBs are absent)")
    ap.add_argument("--planners", nargs="+", default=PLANNERS)
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False.")

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = str(args.threads)
    torch.set_num_threads(args.threads)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.workspace / "checkpoints/diffusion_planner"
    with tempfile.TemporaryDirectory(prefix="hcd_rt_") as td:
        tmp = Path(td)
        scenarios = _load_interplan_scenarios(args.workspace, tmp)
        if not args.interplan_only:
            scenarios = scenarios + _load_nuplan_scenarios(args.workspace, tmp)
        rows = []
        for pl in args.planners:
            row = _measure_planner(
                pl,
                scenarios,
                ckpt_dir,
                ticks_per_scene=args.ticks_per_scene,
                warmup_ticks=args.warmup_ticks,
                device=args.device,
                decompose=(pl in ("hcd_full", "hcd_order_gate_symmetric")),
            )
            rows.append(row)
            mem_s = f" | peak_vram={row['peak_gpu_alloc_mb']:.1f} MB" if row["peak_gpu_alloc_mb"] is not None else ""
            print(
                f"{pl:26s} | {args.device:4s} | n={row['ticks']:3d} | mean={row['mean_ms']:6.1f} | "
                f"med={row['median_ms']:6.1f} | p95={row['p95_ms']:6.1f} ms{mem_s}",
                flush=True,
            )

    hw: Dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_version": str(torch.__version__),
        "torch_num_threads": int(torch.get_num_threads()),
        "device": args.device,
    }
    if args.device == "cuda":
        props = torch.cuda.get_device_properties(0)
        hw.update(
            {
                "cuda_version": str(torch.version.cuda),
                "gpu_name": str(props.name),
                "gpu_total_mem_mb": float(props.total_memory / 1e6),
            }
        )
    summary = {
        "hardware": hw,
        "scenarios": [{"domain": d, "label": l} for d, l, _, _ in scenarios],
        "warmup_ticks_per_scene": args.warmup_ticks,
        "measured_ticks_per_scene": args.ticks_per_scene,
        "results": rows,
    }
    (args.out_dir / "runtime_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    flat_rows = [{k: v for k, v in r.items() if k != "components_ms"} for r in rows]
    pd.DataFrame(flat_rows).to_csv(args.out_dir / "runtime_summary.csv", index=False)


if __name__ == "__main__":
    main()
