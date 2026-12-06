"""Official nuPlan Val14 (1,118) & Test14-hard (272) Chunked HTTP-Range Benchmark Runner.

Evaluates planners on the EXACT official `val14.yaml` or `test14-hard.yaml` scenario tokens
without requiring 151 GB of local disk:
  1. Streams `.db` files from Motional S3 (`nuplan-v1.1_val.zip` or `nuplan-v1.1_test.zip`)
     via HTTP-Range in small chunks (default 20 `.db` files, ~2.2 GB peak disk).
  2. Queries SQLite `SELECT DISTINCT lower(hex(lidar_pc_token)) FROM scenario_tag` (~0.05s/DB)
     to identify exact `.db` files containing official split tokens and caches the mapping
     into `<output_dir>/{split}_manifest.json` on Drive.
  3. Runs exact official nuPlan closed-loop simulation (`CLS-NR` and/or `CLS-R`) on ONLY the
     matched official tokens, appending per-scenario scores to Drive CSV with full resume,
     then deletes the temporary `.db` chunk immediately.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import os
import sqlite3
import tempfile
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import yaml

from hcd.eval.interplan_runner import build_planner_by_name

warnings.filterwarnings("ignore")

S3_BASE = "https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1"
SPLIT_CONFIG = {
    "test14_hard": {
        "zip_url": f"{S3_BASE}/nuplan-v1.1_test.zip",
        "yaml_rel": "diffusion_planner/config/scenario_filter/test14-hard.yaml",
    },
    "val14": {
        "zip_url": f"{S3_BASE}/nuplan-v1.1_val.zip",
        "yaml_rel": "diffusion_planner/config/scenario_filter/val14.yaml",
    },
}


class HttpRangeFile(io.RawIOBase):
    """Seekable HTTP-Range reader for streaming individual `.db` files out of S3 zip archives."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b: bytearray) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b) - 1, self.size - 1)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def _load_split_spec(split: str, dp_repo_root: Path) -> Tuple[List[str], Set[str]]:
    cfg_path = dp_repo_root / SPLIT_CONFIG[split]["yaml_rel"]
    if not cfg_path.exists():
        raise FileNotFoundError(f"Could not find official split YAML at {cfg_path}")
    y = yaml.safe_load(cfg_path.read_text())
    stypes = list(y.get("scenario_types") or [])
    tokens = {str(t).lower() for t in (y.get("scenario_tokens") or [])}
    return stypes, tokens


def _find_matching_tokens_in_db(db_path: Path, target_tokens: Set[str]) -> List[str]:
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.execute("SELECT DISTINCT lower(hex(lidar_pc_token)) FROM scenario_tag")
    found = [r[0] for r in cur.fetchall() if r[0] in target_tokens]
    con.close()
    return sorted(found)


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


def _evaluate_db_chunk(
    db_files: List[Path],
    matched_tokens: List[str],
    scenario_types: List[str],
    maps_root: Path,
    ckpt_dir: Path,
    planners: List[str],
    mode: str,
    device: str,
    done_keys: Set[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    """Evaluate all `(token, planner)` pairs in a local `.db` chunk using official nuPlan Simulation."""
    import nuplan
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate
    from nuplan.common.utils.distributed_scenario_filter import DistributedMode, DistributedScenarioFilter
    from nuplan.planning.script.builders.metric_builder import build_metrics_engines
    from nuplan.planning.simulation.callback.multi_callback import MultiCallback
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
    from nuplan.planning.simulation.simulation import Simulation
    from nuplan.planning.simulation.simulation_setup import SimulationSetup
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    torch.set_num_threads(2 if device == "cpu" else 1)
    with tempfile.TemporaryDirectory(prefix="nuplan_chunk_") as tmp_dir:
        GlobalHydra.instance().clear()
        nuplan_root = Path(nuplan.__file__).resolve().parent
        cfg_dir = str(nuplan_root / "planning" / "script" / "config" / "simulation")
        sim_cfg = (
            "closed_loop_reactive_agents" if mode == "reactive" else "closed_loop_nonreactive_agents"
        )
        os.environ["NUPLAN_DATA_ROOT"] = str(db_files[0].parent)
        os.environ["NUPLAN_MAPS_ROOT"] = str(maps_root)

        overrides = [
            f"+simulation={sim_cfg}",
            "scenario_builder=nuplan",
            "scenario_filter=all_scenarios",
            f"scenario_filter.scenario_tokens=[{','.join(matched_tokens)}]",
            "scenario_filter.remove_invalid_goals=true",
            "scenario_filter.shuffle=false",
            "worker=sequential",
            f"output_dir={tmp_dir}",
            f"scenario_builder.data_root={str(db_files[0].parent)}",
            f"scenario_builder.map_root={str(maps_root.resolve())}",
            f"scenario_builder.db_files=[{','.join(str(p) for p in db_files)}]",
        ]
        if scenario_types:
            overrides.append(f"scenario_filter.scenario_types=[{','.join(scenario_types)}]")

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
        if not scs:
            return []
        engines = build_metrics_engines(cfg=cfg, scenarios=scs)

        rows: List[Dict[str, Any]] = []
        for pname in planners:
            todo = [sc for sc in scs if (sc.token, pname) not in done_keys]
            if not todo:
                continue
            planner = build_planner_by_name(pname, ckpt_dir=ckpt_dir, device=device)
            for sc in todo:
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
                    rows.append(
                        {
                            "token": sc.token,
                            "log_name": sc.log_name,
                            "scenario_type": sc.scenario_type,
                            "planner": pname,
                            "score": 0.0,
                            "error": str(report.error_message)[:200],
                            "wall_s": wall_s,
                        }
                    )
                    continue
                mres = engines[sc.scenario_type].compute_metric_results(history=sim.history, scenario=sc)
                scores: Dict[str, float] = {}
                for mname, slist in mres.items():
                    for st in slist or []:
                        if getattr(st, "metric_score", None) is not None:
                            scores[mname] = float(st.metric_score)
                            break
                row: Dict[str, Any] = {
                    "token": sc.token,
                    "log_name": sc.log_name,
                    "scenario_type": sc.scenario_type,
                    "planner": pname,
                    "score": _compute_nuplan_weighted_score(scores),
                    "error": "",
                    "wall_s": wall_s,
                    **scores,
                }
                if hasattr(planner, "summary_diagnostics"):
                    row.update(planner.summary_diagnostics())
                rows.append(row)
        return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Official nuPlan Val14 / Test14-hard Streaming Evaluator")
    ap.add_argument("--split", required=True, choices=["test14_hard", "val14"])
    ap.add_argument("--mode", default="nonreactive", choices=["nonreactive", "reactive"])
    ap.add_argument("--planners", nargs="+", default=["dp_uncond", "hcd_full"])
    ap.add_argument("--dp-repo", type=Path, default=Path.home() / "nuplan_workspace/Diffusion-Planner")
    ap.add_argument("--maps-root", type=Path, default=Path.home() / "nuplan_workspace/dataset/maps/nuplan-maps-v1.0")
    ap.add_argument("--ckpt-dir", type=Path, default=Path.home() / "nuplan_workspace/checkpoints/diffusion_planner")
    ap.add_argument("--local-db-dir", type=Path, default=None, help="Optional directory if full split DBs are already local")
    ap.add_argument("--chunk-size", type=int, default=20, help="Number of .db files per streamed chunk (~2.2 GB)")
    ap.add_argument("--max-scenarios", type=int, default=0, help="Stop early once >= N official scenarios evaluated (0=all)")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stypes, target_tokens = _load_split_spec(args.split, args.dp_repo)
    print(f"[{args.split}] Loaded {len(target_tokens)} official scenario tokens across {len(stypes)} types", flush=True)

    csv_path = args.output_dir / f"nuplan_{args.split}_{args.mode}.csv"
    manifest_path = args.output_dir / f"{args.split}_manifest.json"
    manifest: Dict[str, List[str]] = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    done_rows: List[Dict[str, Any]] = []
    done_keys: Set[Tuple[str, str]] = set()
    if csv_path.exists():
        df_old = pd.read_csv(csv_path)
        done_rows = df_old.to_dict(orient="records")
        done_keys = {(str(r["token"]).lower(), str(r["planner"])) for r in done_rows}
        print(f"[RESUME] Loaded {len(done_rows)} completed (token, planner) rows from {csv_path.name}", flush=True)

    # Local directory fast path if user already unpacked val/test split locally
    if args.local_db_dir is not None and args.local_db_dir.exists():
        local_dbs = sorted(args.local_db_dir.rglob("*.db"))
        matched_dbs, matched_toks = [], []
        for db in local_dbs:
            toks = manifest.get(db.name)
            if toks is None:
                toks = _find_matching_tokens_in_db(db, target_tokens)
                manifest[db.name] = toks
            if toks:
                matched_dbs.append(db)
                matched_toks.extend(toks)
        manifest_path.write_text(json.dumps(manifest, indent=1))
        print(f"[LOCAL] Found {len(matched_toks)} tokens in {len(matched_dbs)} local .db files", flush=True)
        for i in range(0, len(matched_dbs), args.chunk_size):
            total_eval = len({t for t, p in done_keys if p == args.planners[0]})
            if args.max_scenarios > 0 and total_eval >= args.max_scenarios:
                break
            chunk = matched_dbs[i : i + args.chunk_size]
            ctoks = [t for db in chunk for t in manifest[db.name]]
            if args.max_scenarios > 0:
                ctoks = ctoks[: max(1, args.max_scenarios - total_eval)]
            new_rows = _evaluate_db_chunk(chunk, ctoks, stypes, args.maps_root, args.ckpt_dir, args.planners, args.mode, args.device, done_keys)
            if new_rows:
                done_rows.extend(new_rows)
                for r in new_rows:
                    done_keys.add((str(r["token"]).lower(), str(r["planner"])))
                pd.DataFrame(done_rows).to_csv(csv_path, index=False)
    else:
        # Streaming chunked HTTP-Range evaluation directly from Motional S3 (~2.2 GB peak disk!)
        zip_url = SPLIT_CONFIG[args.split]["zip_url"]
        print(f"[STREAM] Opening S3 zip index: {zip_url}", flush=True)
        with zipfile.ZipFile(io.BufferedReader(HttpRangeFile(zip_url), buffer_size=4 * 1024 * 1024)) as zf:
            all_entries = sorted(n for n in zf.namelist() if n.endswith(".db"))
            print(f"[STREAM] {len(all_entries)} total .db logs in archive; streaming in chunks of {args.chunk_size}", flush=True)

            total_eval_tokens = len({t for t, p in done_keys if p == args.planners[0]})
            with tempfile.TemporaryDirectory(prefix="nuplan_s3_chunk_") as work_tmp:
                work_dir = Path(work_tmp)
                for c_idx in range(0, len(all_entries), args.chunk_size):
                    if args.max_scenarios > 0 and total_eval_tokens >= args.max_scenarios:
                        print(f"[DONE] Reached --max-scenarios={args.max_scenarios}", flush=True)
                        break
                    chunk_entries = all_entries[c_idx : c_idx + args.chunk_size]
                    # Skip entries already known from manifest to have 0 tokens OR all (token, planner) done
                    entries_to_fetch = []
                    for entry in chunk_entries:
                        name = Path(entry).name
                        if name in manifest:
                            toks = manifest[name]
                            if not toks:
                                continue
                            if all((t, p) in done_keys for t in toks for p in args.planners):
                                continue
                        entries_to_fetch.append(entry)

                    if not entries_to_fetch:
                        continue

                    t_dl = time.perf_counter()
                    matched_dbs: List[Path] = []
                    matched_toks: List[str] = []
                    downloaded_paths: List[Path] = []
                    for entry in entries_to_fetch:
                        fname = Path(entry).name
                        dst = work_dir / fname
                        with zf.open(entry) as src, open(dst, "wb") as out_f:
                            while True:
                                buf = src.read(4 * 1024 * 1024)
                                if not buf:
                                    break
                                out_f.write(buf)
                        downloaded_paths.append(dst)
                        toks = manifest.get(fname)
                        if toks is None:
                            toks = _find_matching_tokens_in_db(dst, target_tokens)
                            manifest[fname] = toks
                        if toks:
                            matched_dbs.append(dst)
                            matched_toks.extend(toks)
                        else:
                            dst.unlink(missing_ok=True)
                    manifest_path.write_text(json.dumps(manifest, indent=1))
                    print(
                        f"  [Chunk {c_idx//args.chunk_size + 1:3d}] fetched {len(entries_to_fetch)} DBs in "
                        f"{time.perf_counter()-t_dl:.1f}s -> matched {len(matched_toks)} tokens in {len(matched_dbs)} DBs",
                        flush=True,
                    )

                    if matched_dbs:
                        new_rows = _evaluate_db_chunk(
                            matched_dbs,
                            matched_toks,
                            stypes,
                            args.maps_root,
                            args.ckpt_dir,
                            args.planners,
                            args.mode,
                            args.device,
                            done_keys,
                        )
                        if new_rows:
                            done_rows.extend(new_rows)
                            for r in new_rows:
                                done_keys.add((str(r["token"]).lower(), str(r["planner"])))
                            df_cur = pd.DataFrame(done_rows)
                            df_cur.to_csv(csv_path, index=False)
                            total_eval_tokens = len({t for t, p in done_keys if p == args.planners[0]})
                            summary_str = " | ".join(
                                f"{p}={df_cur[df_cur['planner']==p]['score'].mean():.2f}"
                                for p in args.planners
                                if p in df_cur["planner"].values
                            )
                            print(
                                f"  [SAVED] {total_eval_tokens}/{len(target_tokens)} official tokens | {summary_str}",
                                flush=True,
                            )

                    # Delete temporary DBs immediately so disk stays < 4 GB!
                    for p in downloaded_paths:
                        p.unlink(missing_ok=True)

    if done_rows:
        df_fin = pd.DataFrame(done_rows)
        print(f"\n=== OFFICIAL NUPLAN {args.split.upper()} ({args.mode.upper()}) SUMMARY ===")
        mcols = [c for c in ["score", "no_ego_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_is_comfortable"] if c in df_fin.columns]
        print(df_fin.groupby("planner")[mcols].agg(["count", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
