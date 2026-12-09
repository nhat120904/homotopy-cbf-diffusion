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
import gc
import io
import json
import multiprocessing as mp
import os
import random
import shutil
import sqlite3
import struct
import tempfile
import threading
import time
import warnings
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
import yaml
from requests.adapters import HTTPAdapter

from hcd.eval.interplan_runner import build_planner_by_name

warnings.filterwarnings("ignore")

S3_BASE = "https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1"
SPLIT_CONFIG = {
    "test14_hard": {
        "zip_url": f"{S3_BASE}/nuplan-v1.1_test.zip",
        "yaml_rel": "diffusion_planner/config/scenario_filter/test14-hard.yaml",
    },
    "test14_random": {
        "zip_url": f"{S3_BASE}/nuplan-v1.1_test.zip",
        "yaml_rel": "diffusion_planner/config/scenario_filter/test14-random.yaml",
    },
    "val14": {
        "zip_url": f"{S3_BASE}/nuplan-v1.1_val.zip",
        "yaml_rel": "diffusion_planner/config/scenario_filter/val14.yaml",
    },
}


def _make_http_session(pool_size: int = 16) -> requests.Session:
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


class HttpRangeFile(io.RawIOBase):
    """Keep-alive, auto-retrying HTTP-Range reader for reading ZIP central directories on S3."""

    def __init__(self, url: str, max_retries: int = 6) -> None:
        self.url = url
        self.max_retries = max_retries
        self.session = _make_http_session(pool_size=4)
        for attempt in range(max_retries):
            try:
                resp = self.session.head(url, timeout=(20, 60))
                resp.raise_for_status()
                self.size = int(resp.headers["Content-Length"])
                break
            except Exception:
                if attempt == max_retries - 1:
                    raise
                time.sleep(min(20.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.5))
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
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=(20, 90),
                )
                resp.raise_for_status()
                data = resp.content
                n = len(data)
                b[:n] = data
                self.pos += n
                return n
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries - 1:
                    time.sleep(min(20.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.5))
        raise RuntimeError(f"HttpRangeFile failed after {self.max_retries} retries: {last_err}") from last_err


_THREAD_LOCAL = threading.local()


def _get_thread_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = _make_http_session(pool_size=4)
        _THREAD_LOCAL.session = sess
    return sess


def _download_zip_entry_direct(
    url: str,
    zip_size: int,
    info: zipfile.ZipInfo,
    dst: Path,
    max_retries: int = 10,
) -> Path:
    """Download & decompress one ZIP entry in ONE keep-alive HTTP Range request with CRC32 verification."""
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"Unsupported ZIP compression type {info.compress_type} for {info.filename}")

    fname_len_est = len(info.filename.encode("utf-8"))
    extra_pad = 1024
    tmp_dst = dst.with_suffix(dst.suffix + f".part_{threading.get_ident()}")

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        sess = _get_thread_session()
        try:
            start = int(info.header_offset)
            end = min(zip_size - 1, start + 30 + fname_len_est + extra_pad + int(info.compress_size) - 1)
            with sess.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(30, 300),
            ) as resp:
                resp.raise_for_status()
                hdr_buf = bytearray()
                hdr_len: Optional[int] = None
                comp_rem = int(info.compress_size)
                decomp = zlib.decompressobj(-zlib.MAX_WBITS) if info.compress_type == zipfile.ZIP_DEFLATED else None
                crc = 0
                written = 0

                with open(tmp_dst, "wb") as out_f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        if hdr_len is None:
                            hdr_buf.extend(chunk)
                            if len(hdr_buf) < 30:
                                continue
                            if hdr_buf[:4] != b"PK\x03\x04":
                                raise ValueError(f"Invalid ZIP local header magic for {info.filename}")
                            fn_len, ex_len = struct.unpack("<HH", hdr_buf[26:30])
                            hdr_len = 30 + fn_len + ex_len
                            if ex_len > extra_pad:
                                extra_pad = ex_len + 256
                                raise ValueError(f"Local extra header {ex_len} > pad; retrying with larger pad")
                            if len(hdr_buf) < hdr_len:
                                continue
                            payload = bytes(hdr_buf[hdr_len:])
                            hdr_buf.clear()
                        else:
                            payload = chunk

                        if not payload or comp_rem <= 0:
                            continue
                        if len(payload) > comp_rem:
                            payload = payload[:comp_rem]
                        comp_rem -= len(payload)

                        out_bytes = decomp.decompress(payload) if decomp is not None else payload
                        if out_bytes:
                            out_f.write(out_bytes)
                            crc = zlib.crc32(out_bytes, crc) & 0xFFFFFFFF
                            written += len(out_bytes)

                        if comp_rem == 0:
                            break

                    if decomp is not None:
                        tail = decomp.flush()
                        if tail:
                            out_f.write(tail)
                            crc = zlib.crc32(tail, crc) & 0xFFFFFFFF
                            written += len(tail)

            if comp_rem != 0:
                raise IOError(f"Truncated stream for {info.filename}: {comp_rem} compressed bytes missing")
            if written != info.file_size:
                raise IOError(f"Size mismatch for {info.filename}: got {written}, expected {info.file_size}")
            if crc != info.CRC:
                raise IOError(f"CRC32 mismatch for {info.filename}: got {crc:#x}, expected {info.CRC:#x}")

            os.replace(tmp_dst, dst)
            return dst
        except Exception as exc:
            last_err = exc
            tmp_dst.unlink(missing_ok=True)
            # Reset thread session on connection errors to avoid stale sockets
            _THREAD_LOCAL.session = None
            if attempt < max_retries - 1:
                time.sleep(min(25.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.7))

    raise RuntimeError(f"Failed downloading {info.filename} after {max_retries} attempts: {last_err}") from last_err


def _fetch_and_scan_chunk(
    url: str,
    zip_size: int,
    entry_infos: List[zipfile.ZipInfo],
    work_dir: Path,
    target_tokens: Set[str],
    manifest: Dict[str, List[str]],
    dl_workers: int,
    cache_dir: Optional[Path] = None,
) -> Tuple[List[Tuple[Path, List[str]]], List[Path]]:
    """Download a chunk of `.db` entries in parallel, scan SQLite tokens, keep matched DBs if cache_dir set."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    def _one(info: zipfile.ZipInfo) -> Tuple[str, Optional[Path], List[str], bool]:
        fname = Path(info.filename).name
        cache_dst = (cache_dir / fname) if cache_dir is not None else None
        if cache_dst is not None and cache_dst.exists():
            toks = manifest.get(fname)
            if toks is None:
                toks = _find_matching_tokens_in_db(cache_dst, target_tokens)
            if toks:
                return fname, cache_dst, toks, False
            return fname, None, [], False

        dst = work_dir / fname
        _download_zip_entry_direct(url, zip_size, info, dst)
        toks = manifest.get(fname)
        if toks is None:
            toks = _find_matching_tokens_in_db(dst, target_tokens)
        if toks:
            if cache_dst is not None:
                tmp_cache = cache_dir / f".tmp_{fname}_{threading.get_ident()}"
                shutil.move(str(dst), str(tmp_cache))
                os.replace(tmp_cache, cache_dst)
                return fname, cache_dst, toks, False
            return fname, dst, toks, True
        dst.unlink(missing_ok=True)
        return fname, None, [], False

    matched_pairs: List[Tuple[Path, List[str]]] = []
    temp_paths: List[Path] = []
    with cf.ThreadPoolExecutor(max_workers=max(1, dl_workers)) as dl_pool:
        futs = [dl_pool.submit(_one, info) for info in entry_infos]
        for fut in cf.as_completed(futs):
            fname, dst_opt, toks, is_temp = fut.result()
            manifest[fname] = toks
            if dst_opt is not None:
                matched_pairs.append((dst_opt, toks))
                if is_temp:
                    temp_paths.append(dst_opt)
    matched_pairs.sort(key=lambda x: x[0].name)
    return matched_pairs, temp_paths


def _load_split_yaml(split: str, dp_repo_root: Path) -> Tuple[List[str], Set[str], int, float]:
    cfg_path = dp_repo_root / SPLIT_CONFIG[split]["yaml_rel"]
    if not cfg_path.exists():
        raise FileNotFoundError(f"Could not find official split YAML at {cfg_path}")
    y = yaml.safe_load(cfg_path.read_text())
    stypes = list(y.get("scenario_types") or [])
    tokens = {str(t).lower() for t in (y.get("scenario_tokens") or [])}
    num_per_type = int(y.get("num_scenarios_per_type") or 0)
    ts_thresh = float(y.get("timestamp_threshold_s") or 15.0)
    return stypes, tokens, num_per_type, ts_thresh


def _load_split_spec(split: str, dp_repo_root: Path) -> Tuple[List[str], Set[str]]:
    stypes, tokens, _, _ = _load_split_yaml(split, dp_repo_root)
    return stypes, tokens


def _extract_type_tokens_from_db(
    db_path: Path,
    scenario_types: List[str],
    timestamp_threshold_s: float = 15.0,
) -> Dict[str, List[str]]:
    """Extract timestamp-spaced lidar_pc tokens per scenario_type matching nuPlan equisampling."""
    if not scenario_types:
        return {}
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    placeholders = ",".join("?" for _ in scenario_types)
    cur.execute(
        f"SELECT st.type, lower(hex(st.lidar_pc_token)), lp.timestamp "
        f"FROM scenario_tag st JOIN lidar_pc lp ON st.lidar_pc_token = lp.token "
        f"WHERE st.type IN ({placeholders}) ORDER BY lp.timestamp ASC",
        tuple(scenario_types),
    )
    thresh_us = int(round(timestamp_threshold_s * 1_000_000))
    by_type: Dict[str, List[str]] = {st: [] for st in scenario_types}
    last_ts: Dict[str, int] = {}
    seen_tok: Dict[str, Set[str]] = {st: set() for st in scenario_types}
    for stype, tok, ts in cur.fetchall():
        if tok in seen_tok[stype]:
            continue
        prev = last_ts.get(stype)
        if prev is not None and (int(ts) - prev) < thresh_us:
            continue
        seen_tok[stype].add(tok)
        by_type[stype].append(tok)
        last_ts[stype] = int(ts)
    con.close()
    return {st: toks for st, toks in by_type.items() if toks}


def _equisample_type_manifest(
    per_db_by_type: Dict[str, Dict[str, List[str]]],
    scenario_types: List[str],
    num_per_type: int,
) -> Dict[str, List[str]]:
    """Apply nuPlan deterministic equisampling (filter_num_scenarios_per_type, randomize=False)."""
    all_cands: Dict[str, List[Tuple[str, str]]] = {st: [] for st in scenario_types}
    for db_name in sorted(per_db_by_type.keys()):
        by_type = per_db_by_type[db_name]
        for st in scenario_types:
            for tok in by_type.get(st, []):
                all_cands[st].append((db_name, tok))

    manifest: Dict[str, Set[str]] = {db_name: set() for db_name in per_db_by_type.keys()}
    for st in scenario_types:
        cands = all_cands[st]
        if not cands:
            continue
        if num_per_type > 0:
            step = max(len(cands) // num_per_type, 1)
            chosen = cands[::step][:num_per_type]
        else:
            chosen = cands
        for db_name, tok in chosen:
            manifest[db_name].add(tok)

    return {db_name: sorted(toks) for db_name, toks in sorted(manifest.items())}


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


_NUPLAN_WORKER: Dict[str, Any] = {}


def _init_nuplan_worker(
    maps_root_s: str,
    ckpt_dir_s: str,
    scenario_types: List[str],
    mode: str,
    device: str,
) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    import torch

    torch.set_num_threads(1)
    _NUPLAN_WORKER["maps_root"] = Path(maps_root_s)
    _NUPLAN_WORKER["ckpt_dir"] = Path(ckpt_dir_s)
    _NUPLAN_WORKER["scenario_types"] = list(scenario_types)
    _NUPLAN_WORKER["mode"] = mode
    _NUPLAN_WORKER["device"] = device
    _NUPLAN_WORKER["planners"] = {}
    _NUPLAN_WORKER["last_db_key"] = None
    _NUPLAN_WORKER["last_tmp_dir"] = None
    _NUPLAN_WORKER["last_cfg"] = None
    _NUPLAN_WORKER["last_scs"] = {}
    _NUPLAN_WORKER["last_engines"] = {}


def _cleanup_worker_db_cache() -> None:
    _NUPLAN_WORKER["last_scs"] = {}
    _NUPLAN_WORKER["last_engines"] = {}
    _NUPLAN_WORKER["last_cfg"] = None
    _NUPLAN_WORKER["last_db_key"] = None
    old_tmp = _NUPLAN_WORKER.get("last_tmp_dir")
    if old_tmp and os.path.isdir(old_tmp):
        shutil.rmtree(old_tmp, ignore_errors=True)
    _NUPLAN_WORKER["last_tmp_dir"] = None
    gc.collect()


def _eval_nuplan_token_task(
    task: Tuple[str, Tuple[str, ...], str, str, int],
) -> Optional[Dict[str, Any]]:
    """Evaluate a single `(db_path, token, planner)` task inside a persistent worker."""
    db_path_s, db_tokens, token, pname, chunk_id = task
    import nuplan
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

    db_key = (db_path_s, chunk_id)
    if _NUPLAN_WORKER.get("last_db_key") != db_key:
        _cleanup_worker_db_cache()
        tmp_dir = tempfile.mkdtemp(prefix=f"nuplan_w{os.getpid()}_")
        _NUPLAN_WORKER["last_tmp_dir"] = tmp_dir
        GlobalHydra.instance().clear()
        nuplan_root = Path(nuplan.__file__).resolve().parent
        cfg_dir = str(nuplan_root / "planning" / "script" / "config" / "simulation")
        sim_cfg = (
            "closed_loop_reactive_agents"
            if _NUPLAN_WORKER["mode"] == "reactive"
            else "closed_loop_nonreactive_agents"
        )
        db_path = Path(db_path_s)
        maps_root = _NUPLAN_WORKER["maps_root"]
        os.environ["NUPLAN_DATA_ROOT"] = str(db_path.parent)
        os.environ["NUPLAN_MAPS_ROOT"] = str(maps_root)

        quoted_toks = ",".join(f'"{t}"' for t in db_tokens)
        overrides = [
            f"+simulation={sim_cfg}",
            "scenario_builder=nuplan",
            "scenario_filter=all_scenarios",
            f"scenario_filter.scenario_tokens=[{quoted_toks}]",
            "scenario_filter.remove_invalid_goals=true",
            "scenario_filter.shuffle=false",
            "worker=sequential",
            f"output_dir={tmp_dir}",
            f"scenario_builder.data_root={str(db_path.parent)}",
            f"scenario_builder.map_root={str(maps_root.resolve())}",
            f"scenario_builder.db_files=[{str(db_path)}]",
        ]
        if _NUPLAN_WORKER["scenario_types"]:
            overrides.append(
                f"scenario_filter.scenario_types=[{','.join(_NUPLAN_WORKER['scenario_types'])}]"
            )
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
        _NUPLAN_WORKER["last_cfg"] = cfg
        _NUPLAN_WORKER["last_scs"] = {sc.token.lower(): sc for sc in scs}
        _NUPLAN_WORKER["last_engines"] = build_metrics_engines(cfg=cfg, scenarios=scs) if scs else {}
        _NUPLAN_WORKER["last_db_key"] = db_key

    sc = _NUPLAN_WORKER["last_scs"].get(token.lower())
    if sc is None:
        return None
    cfg = _NUPLAN_WORKER["last_cfg"]
    engines = _NUPLAN_WORKER["last_engines"]

    if pname not in _NUPLAN_WORKER["planners"]:
        _NUPLAN_WORKER["planners"][pname] = build_planner_by_name(
            pname, ckpt_dir=_NUPLAN_WORKER["ckpt_dir"], device=_NUPLAN_WORKER["device"]
        )
    planner = _NUPLAN_WORKER["planners"][pname]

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
            "log_name": sc.log_name,
            "scenario_type": sc.scenario_type,
            "planner": pname,
            "score": 0.0,
            "error": str(report.error_message)[:200],
            "wall_s": wall_s,
        }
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
    return row


def _evaluate_db_chunk(
    db_to_tokens: List[Tuple[Path, List[str]]],
    scenario_types: List[str],
    maps_root: Path,
    ckpt_dir: Path,
    planners: List[str],
    mode: str,
    device: str,
    done_keys: Set[Tuple[str, str]],
    pool: Optional[cf.ProcessPoolExecutor],
    chunk_id: int,
) -> List[Dict[str, Any]]:
    """Evaluate all `(token, planner)` pairs in a local `.db` chunk using 1 or N workers."""
    tasks: List[Tuple[str, Tuple[str, ...], str, str, int]] = []
    for db_path, toks in db_to_tokens:
        toks_tuple = tuple(toks)
        for pname in planners:
            for t in toks:
                if (t.lower(), pname) not in done_keys:
                    tasks.append((str(db_path), toks_tuple, t.lower(), pname, chunk_id))
    if not tasks:
        return []

    rows: List[Dict[str, Any]] = []
    if pool is None:
        if not _NUPLAN_WORKER:
            _init_nuplan_worker(str(maps_root), str(ckpt_dir), scenario_types, mode, device)
        for task in tasks:
            r = _eval_nuplan_token_task(task)
            if r is not None:
                rows.append(r)
        _cleanup_worker_db_cache()
    else:
        futs = [pool.submit(_eval_nuplan_token_task, t) for t in tasks]
        for fut in cf.as_completed(futs):
            r = fut.result()
            if r is not None:
                rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Official nuPlan Val14 / Test14-hard / Test14-random Streaming Evaluator")
    ap.add_argument("--split", required=True, choices=["test14_hard", "test14_random", "val14"])
    ap.add_argument("--mode", default="nonreactive", choices=["nonreactive", "reactive"])
    ap.add_argument("--planners", nargs="+", default=["dp_uncond", "hcd_full"])
    ap.add_argument("--dp-repo", type=Path, default=Path.home() / "nuplan_workspace/Diffusion-Planner")
    ap.add_argument("--maps-root", type=Path, default=Path.home() / "nuplan_workspace/dataset/maps/nuplan-maps-v1.0")
    ap.add_argument("--ckpt-dir", type=Path, default=Path.home() / "nuplan_workspace/checkpoints/diffusion_planner")
    ap.add_argument("--local-db-dir", type=Path, default=None, help="Optional directory if full split DBs are already local")
    ap.add_argument(
        "--cache-db-dir",
        type=Path,
        default=None,
        help="Optional directory to persistently keep matched .db files downloaded from S3 for offline reuse",
    )
    ap.add_argument(
        "--scan-only",
        action="store_true",
        help="Only scan S3 chunks to populate manifest and cache matched DBs without simulating",
    )
    ap.add_argument("--chunk-size", type=int, default=30, help="Number of .db files scanned per S3 chunk")
    ap.add_argument("--workers", type=int, default=4, help="Parallel simulation workers (use 10 on Colab Pro L4, 5-6 on Mac)")
    ap.add_argument("--dl-workers", type=int, default=12, help="Parallel HTTP keep-alive S3 download threads")
    ap.add_argument("--max-scenarios", type=int, default=0, help="Stop early once >= N official scenarios evaluated (0=all)")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stypes, target_tokens, num_per_type, ts_thresh = _load_split_yaml(args.split, args.dp_repo)
    print(
        f"[{args.split}] Loaded {len(target_tokens)} explicit tokens across {len(stypes)} types "
        f"(num_per_type={num_per_type}) | workers={args.workers} | dl_workers={args.dl_workers} | "
        f"device={args.device} | chunk={args.chunk_size}",
        flush=True,
    )

    csv_path = args.output_dir / f"nuplan_{args.split}_{args.mode}.csv"
    manifest_path = args.output_dir / f"{args.split}_manifest.json"
    manifest: Dict[str, List[str]] = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    # For type-equisampled splits (e.g. test14_random without explicit scenario_tokens),
    # deterministically construct manifest once and cache it identically to explicit splits.
    if not target_tokens:
        if any(manifest.values()):
            target_tokens = {str(t).lower() for toks in manifest.values() for t in toks}
            print(f"[{args.split}] Reusing cached manifest: {len(target_tokens)} tokens", flush=True)
        elif args.local_db_dir is not None and args.local_db_dir.exists():
            local_dbs = sorted(args.local_db_dir.rglob("*.db"))
            per_db_by_type = {
                db.name: _extract_type_tokens_from_db(db, stypes, ts_thresh)
                for db in local_dbs
            }
            manifest = _equisample_type_manifest(per_db_by_type, stypes, num_per_type)
            tmp_man = manifest_path.with_suffix(".json.tmp")
            tmp_man.write_text(json.dumps(manifest, indent=1))
            os.replace(tmp_man, manifest_path)
            target_tokens = {str(t).lower() for toks in manifest.values() for t in toks}
            print(f"[{args.split}] Built local manifest: {len(target_tokens)} equisampled tokens across {len(local_dbs)} DBs", flush=True)
        else:
            zip_url = SPLIT_CONFIG[args.split]["zip_url"]
            type_idx_path = args.output_dir / f"{args.split}_type_index.json"
            type_index: Dict[str, Dict[str, List[str]]] = (
                json.loads(type_idx_path.read_text()) if type_idx_path.exists() else {}
            )
            hrf = HttpRangeFile(zip_url)
            zip_size = hrf.size
            with zipfile.ZipFile(io.BufferedReader(hrf, buffer_size=4 * 1024 * 1024)) as zf:
                entry_infos = sorted(
                    (info for info in zf.infolist() if info.filename.endswith(".db")),
                    key=lambda x: x.filename,
                )
            missing_infos = [i for i in entry_infos if Path(i.filename).name not in type_index]
            if missing_infos:
                print(
                    f"[{args.split}] Indexing {len(missing_infos)}/{len(entry_infos)} S3 DBs for deterministic equisampling...",
                    flush=True,
                )
                idx_work = Path(tempfile.mkdtemp(prefix=f"nuplan_idx_{args.split}_"))
                try:
                    for c_idx in range(0, len(missing_infos), args.chunk_size):
                        chunk = missing_infos[c_idx : c_idx + args.chunk_size]

                        def _scan_one(info: zipfile.ZipInfo) -> Tuple[str, Dict[str, List[str]]]:
                            fname = Path(info.filename).name
                            dst = idx_work / fname
                            _download_zip_entry_direct(zip_url, zip_size, info, dst)
                            try:
                                by_t = _extract_type_tokens_from_db(dst, stypes, ts_thresh)
                            finally:
                                dst.unlink(missing_ok=True)
                            return fname, by_t

                        with cf.ThreadPoolExecutor(max_workers=max(1, args.dl_workers)) as dl_pool:
                            for fname, by_t in dl_pool.map(_scan_one, chunk):
                                type_index[fname] = by_t
                        tmp_idx = type_idx_path.with_suffix(".json.tmp")
                        tmp_idx.write_text(json.dumps(type_index, indent=1))
                        os.replace(tmp_idx, type_idx_path)
                        print(
                            f"  [INDEX] {len(type_index)}/{len(entry_infos)} DBs indexed",
                            flush=True,
                        )
                finally:
                    shutil.rmtree(idx_work, ignore_errors=True)
            manifest = _equisample_type_manifest(type_index, stypes, num_per_type)
            tmp_man = manifest_path.with_suffix(".json.tmp")
            tmp_man.write_text(json.dumps(manifest, indent=1))
            os.replace(tmp_man, manifest_path)
            target_tokens = {str(t).lower() for toks in manifest.values() for t in toks}
            n_active = sum(1 for v in manifest.values() if v)
            print(
                f"[{args.split}] Built S3 manifest: {len(target_tokens)} equisampled tokens in {n_active}/{len(manifest)} DBs",
                flush=True,
            )

    done_rows: List[Dict[str, Any]] = []
    done_keys: Set[Tuple[str, str]] = set()
    if csv_path.exists():
        df_old = pd.read_csv(csv_path)
        done_rows = df_old.to_dict(orient="records")
        done_keys = {(str(r["token"]).lower(), str(r["planner"])) for r in done_rows}
        print(f"[RESUME] Loaded {len(done_rows)} completed (token, planner) rows from {csv_path.name}", flush=True)

    pool: Optional[cf.ProcessPoolExecutor] = None
    if args.workers > 1 and not args.scan_only:
        pool = cf.ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_nuplan_worker,
            initargs=(str(args.maps_root), str(args.ckpt_dir), stypes, args.mode, args.device),
        )

    try:
        # Local directory fast path if user already unpacked val/test split locally
        if args.local_db_dir is not None and args.local_db_dir.exists():
            local_dbs = sorted(args.local_db_dir.rglob("*.db"))
            matched_pairs: List[Tuple[Path, List[str]]] = []
            for db in local_dbs:
                toks = manifest.get(db.name)
                if toks is None:
                    toks = _find_matching_tokens_in_db(db, target_tokens)
                    manifest[db.name] = toks
                if toks:
                    matched_pairs.append((db, toks))
            manifest_path.write_text(json.dumps(manifest, indent=1))
            total_toks = sum(len(t) for _, t in matched_pairs)
            print(f"[LOCAL] Found {total_toks} tokens in {len(matched_pairs)} local .db files", flush=True)
            for c_idx in range(0, len(matched_pairs), args.chunk_size):
                total_eval = len({t for t, p in done_keys if p == args.planners[0]})
                if args.max_scenarios > 0 and total_eval >= args.max_scenarios:
                    break
                chunk_pairs = matched_pairs[c_idx : c_idx + args.chunk_size]
                if args.max_scenarios > 0:
                    rem = max(1, args.max_scenarios - total_eval)
                    trimmed: List[Tuple[Path, List[str]]] = []
                    for db, toks in chunk_pairs:
                        if rem <= 0:
                            break
                        take = toks[:rem]
                        trimmed.append((db, take))
                        rem -= len(take)
                    chunk_pairs = trimmed
                t_sim = time.perf_counter()
                new_rows = _evaluate_db_chunk(
                    chunk_pairs,
                    stypes,
                    args.maps_root,
                    args.ckpt_dir,
                    args.planners,
                    args.mode,
                    args.device,
                    done_keys,
                    pool,
                    chunk_id=c_idx,
                )
                if new_rows:
                    done_rows.extend(new_rows)
                    for r in new_rows:
                        done_keys.add((str(r["token"]).lower(), str(r["planner"])))
                    pd.DataFrame(done_rows).to_csv(csv_path, index=False)
                    print(
                        f"  [LOCAL Chunk {c_idx//args.chunk_size + 1}] {len(new_rows)} runs in {time.perf_counter()-t_sim:.1f}s",
                        flush=True,
                    )
        else:
            # Streaming chunked parallel HTTP-Range evaluation directly from Motional S3 (keep-alive + retry!)
            zip_url = SPLIT_CONFIG[args.split]["zip_url"]
            print(f"[STREAM] Opening S3 zip index: {zip_url}", flush=True)
            hrf = HttpRangeFile(zip_url)
            zip_size = hrf.size
            with zipfile.ZipFile(io.BufferedReader(hrf, buffer_size=4 * 1024 * 1024)) as zf:
                entry_infos = sorted(
                    (info for info in zf.infolist() if info.filename.endswith(".db")),
                    key=lambda x: x.filename,
                )
            print(
                f"[STREAM] {len(entry_infos)} total .db logs in archive ({zip_size / 1e9:.1f} GB); "
                f"streaming in chunks of {args.chunk_size} with {args.dl_workers} parallel S3 threads",
                flush=True,
            )

            total_eval_tokens = len({t for t, p in done_keys if p == args.planners[0]})
            if args.cache_db_dir is not None:
                args.cache_db_dir.mkdir(parents=True, exist_ok=True)
                missing_cached = [
                    info
                    for info in entry_infos
                    if manifest.get(Path(info.filename).name)
                    and not (args.cache_db_dir / Path(info.filename).name).exists()
                ]
                if missing_cached:
                    print(
                        f"[CACHE] Backfilling {len(missing_cached)} previously matched DBs into {args.cache_db_dir}...",
                        flush=True,
                    )
                    with cf.ThreadPoolExecutor(max_workers=max(1, args.dl_workers)) as bf_pool:
                        bf_futs = [
                            bf_pool.submit(
                                _download_zip_entry_direct,
                                zip_url,
                                zip_size,
                                info,
                                args.cache_db_dir / Path(info.filename).name,
                            )
                            for info in missing_cached
                        ]
                        for fut in cf.as_completed(bf_futs):
                            fut.result()
                    print(f"[CACHE] Backfill complete ({len(missing_cached)} DBs cached).", flush=True)

            work_dir = Path(tempfile.mkdtemp(prefix="nuplan_s3_chunk_"))
            try:
                for c_idx in range(0, len(entry_infos), args.chunk_size):
                    if args.max_scenarios > 0 and total_eval_tokens >= args.max_scenarios:
                        print(f"[DONE] Reached --max-scenarios={args.max_scenarios}", flush=True)
                        break
                    chunk_infos = entry_infos[c_idx : c_idx + args.chunk_size]
                    # Skip entries already known from manifest to have 0 tokens OR all (token, planner) done
                    infos_to_fetch: List[zipfile.ZipInfo] = []
                    for info in chunk_infos:
                        name = Path(info.filename).name
                        if name in manifest:
                            toks = manifest[name]
                            if not toks:
                                continue
                            all_done = args.scan_only or all((t, p) in done_keys for t in toks for p in args.planners)
                            cached_ok = (args.cache_db_dir is None) or (args.cache_db_dir / name).exists()
                            if all_done and cached_ok:
                                continue
                        infos_to_fetch.append(info)

                    if not infos_to_fetch:
                        continue

                    t_dl = time.perf_counter()
                    matched_pairs, downloaded_paths = _fetch_and_scan_chunk(
                        zip_url,
                        zip_size,
                        infos_to_fetch,
                        work_dir,
                        target_tokens,
                        manifest,
                        dl_workers=args.dl_workers,
                        cache_dir=args.cache_db_dir,
                    )
                    tmp_man = manifest_path.with_suffix(".json.tmp")
                    tmp_man.write_text(json.dumps(manifest, indent=1))
                    os.replace(tmp_man, manifest_path)

                    n_toks = sum(len(t) for _, t in matched_pairs)
                    dl_sec = time.perf_counter() - t_dl
                    dl_gb = sum(i.compress_size for i in infos_to_fetch) / 1e9
                    print(
                        f"  [Chunk {c_idx//args.chunk_size + 1:3d}] fetched {len(infos_to_fetch)} DBs ({dl_gb:.2f} GB) in "
                        f"{dl_sec:.1f}s ({dl_gb*1000/max(dl_sec,0.1):.1f} MB/s) -> matched {n_toks} tokens in {len(matched_pairs)} DBs",
                        flush=True,
                    )

                    if matched_pairs and not args.scan_only:
                        if args.max_scenarios > 0:
                            rem = max(1, args.max_scenarios - total_eval_tokens)
                            trimmed = []
                            for db, toks in matched_pairs:
                                if rem <= 0:
                                    break
                                take = toks[:rem]
                                trimmed.append((db, take))
                                rem -= len(take)
                            matched_pairs = trimmed
                        t_sim = time.perf_counter()
                        new_rows = _evaluate_db_chunk(
                            matched_pairs,
                            stypes,
                            args.maps_root,
                            args.ckpt_dir,
                            args.planners,
                            args.mode,
                            args.device,
                            done_keys,
                            pool,
                            chunk_id=c_idx,
                        )
                        if new_rows:
                            done_rows.extend(new_rows)
                            for r in new_rows:
                                done_keys.add((str(r["token"]).lower(), str(r["planner"])))
                            df_cur = pd.DataFrame(done_rows)
                            tmp_csv = csv_path.with_suffix(".csv.tmp")
                            df_cur.to_csv(tmp_csv, index=False)
                            os.replace(tmp_csv, csv_path)
                            total_eval_tokens = len({t for t, p in done_keys if p == args.planners[0]})
                            summary_str = " | ".join(
                                f"{p}={df_cur[df_cur['planner']==p]['score'].mean():.2f}"
                                for p in args.planners
                                if p in df_cur["planner"].values
                            )
                            print(
                                f"  [SAVED] {total_eval_tokens}/{len(target_tokens)} official tokens "
                                f"({len(new_rows)} runs in {time.perf_counter()-t_sim:.1f}s) | {summary_str}",
                                flush=True,
                            )

                    # Delete temporary DBs immediately so disk stays < 3 GB!
                    for p in downloaded_paths:
                        p.unlink(missing_ok=True)
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    if done_rows:
        df_fin = pd.DataFrame(done_rows)
        print(f"\n=== OFFICIAL NUPLAN {args.split.upper()} ({args.mode.upper()}) SUMMARY ===")
        mcols = [c for c in ["score", "no_ego_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_is_comfortable"] if c in df_fin.columns]
        print(df_fin.groupby("planner")[mcols].agg(["count", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
