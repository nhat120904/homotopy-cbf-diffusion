"""Fetch ONLY the ~14 `.db` files required for InterPlan-Full (335 scenarios, benchmark_scenarios.yaml)."""

from __future__ import annotations

import argparse
import io
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Set

import yaml

from scripts.run_nuplan_official_split import (
    SPLIT_CONFIG,
    HttpRangeFile,
    _fetch_and_scan_chunk,
    _find_matching_tokens_in_db,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch all .db logs needed for InterPlan-Full (335 scenarios)")
    ap.add_argument(
        "--interplan-repo",
        type=Path,
        default=Path.home() / "nuplan_workspace/interPlan",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=None, help="Optional Drive cache dir to reuse/save DBs & manifest")
    ap.add_argument("--existing-db-dir", type=Path, default=None, help="Optional existing interplan10 DB dir")
    ap.add_argument("--dl-workers", type=int, default=12)
    ap.add_argument("--chunk-size", type=int, default=40)
    args = ap.parse_args()

    yaml_path = (
        args.interplan_repo
        / "interplan/planning/script/config/common/scenario_filter/benchmark_scenarios.yaml"
    )
    y = yaml.safe_load(yaml_path.read_text())
    base_tokens: Set[str] = {str(t).split("-")[0].lower() for t in y["scenario_tokens"]}
    print(f"[InterPlan-Full] {len(y['scenario_tokens'])} scenarios come from {len(base_tokens)} unique base tokens", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = (args.cache_dir or args.out_dir) / "interplan_full_manifest.json"
    manifest: Dict[str, List[str]] = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    found_tokens: Set[str] = set()
    # 1. Copy any already-available DBs from existing-db-dir or cache-dir
    for src_dir in [args.existing_db_dir, args.cache_dir]:
        if src_dir is None or not src_dir.exists():
            continue
        for db in sorted(src_dir.glob("*.db")):
            toks = manifest.get(db.name)
            if toks is None:
                toks = _find_matching_tokens_in_db(db, base_tokens)
                manifest[db.name] = toks
            if toks:
                dst = args.out_dir / db.name
                if not dst.exists():
                    shutil.copy2(db, dst)
                found_tokens.update(toks)

    print(f"[InterPlan-Full] Already have {len(found_tokens)}/{len(base_tokens)} base tokens locally", flush=True)
    if found_tokens >= base_tokens:
        manifest_path.write_text(json.dumps(manifest, indent=1))
        print("[InterPlan-Full] All required DBs ready!", flush=True)
        return

    # 2. Stream nuplan-v1.1_test.zip in parallel chunks until all 14 base tokens are found!
    zip_url = SPLIT_CONFIG["test14_hard"]["zip_url"]
    hrf = HttpRangeFile(zip_url)
    zip_size = hrf.size
    with zipfile.ZipFile(io.BufferedReader(hrf, buffer_size=4 * 1024 * 1024)) as zf:
        entry_infos = sorted(
            (i for i in zf.infolist() if i.filename.endswith(".db")),
            key=lambda x: x.filename,
        )

    with tempfile.TemporaryDirectory(prefix="ip_full_") as tmp:
        tmp_dir = Path(tmp)
        for c_idx in range(0, len(entry_infos), args.chunk_size):
            if found_tokens >= base_tokens:
                break
            chunk = []
            for info in entry_infos[c_idx : c_idx + args.chunk_size]:
                fname = Path(info.filename).name
                if fname in manifest:
                    if not manifest[fname]:
                        continue
                    if (args.out_dir / fname).exists():
                        continue
                chunk.append(info)
            if not chunk:
                continue
            t0 = time.perf_counter()
            matched, _ = _fetch_and_scan_chunk(
                zip_url, zip_size, chunk, tmp_dir, base_tokens, manifest, dl_workers=args.dl_workers
            )
            for db_p, toks in matched:
                dst = args.out_dir / db_p.name
                shutil.move(str(db_p), str(dst))
                if args.cache_dir is not None and not (args.cache_dir / db_p.name).exists():
                    shutil.copy2(dst, args.cache_dir / db_p.name)
                found_tokens.update(toks)
            manifest_path.write_text(json.dumps(manifest, indent=1))
            print(
                f"  [Scan {c_idx//args.chunk_size + 1:3d}] scanned {len(chunk)} DBs in {time.perf_counter()-t0:.1f}s "
                f"| base tokens found: {len(found_tokens)}/{len(base_tokens)}",
                flush=True,
            )

    print(f"[InterPlan-Full] DONE! Found {len(found_tokens)}/{len(base_tokens)} base tokens in {len(list(args.out_dir.glob('*.db')))} DBs", flush=True)


if __name__ == "__main__":
    main()
