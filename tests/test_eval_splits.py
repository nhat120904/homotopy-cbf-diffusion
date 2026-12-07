"""Unit tests for Test14-random equisampling and 9-column paper summary tooling."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_filter_utils import (
    filter_num_scenarios_per_type,
)
from scripts.run_nuplan_official_split import (
    _equisample_type_manifest,
    _extract_type_tokens_from_db,
)
from scripts.summarize_paper_table import (
    COLUMNS_9,
    build_paper_summary_table,
    extract_interplan_lt,
)


def test_equisample_type_manifest_matches_nuplan_exact():
    """Equisampling over DB type index must match nuPlan filter_num_scenarios_per_type(..., randomize=False)."""
    stypes = ["changing_lane", "starting_left_turn"]
    per_db_by_type = {
        "db_02.db": {
            "changing_lane": [f"cl_2_{i:02d}" for i in range(25)],
            "starting_left_turn": [f"lt_2_{i:02d}" for i in range(6)],
        },
        "db_01.db": {
            "changing_lane": [f"cl_1_{i:02d}" for i in range(20)],
            "starting_left_turn": [f"lt_1_{i:02d}" for i in range(6)],
        },
        "db_03.db": {
            "changing_lane": [],
            "starting_left_turn": [],
        },
    }

    manifest = _equisample_type_manifest(per_db_by_type, stypes, num_per_type=20)

    # Mirror exact nuPlan flat ordering by sorted DB name then per-DB tokens
    scenario_dict = {st: [] for st in stypes}
    for db_name in sorted(per_db_by_type.keys()):
        for st in stypes:
            for tok in per_db_by_type[db_name][st]:
                scenario_dict[st].append((db_name, tok))

    expected_dict = filter_num_scenarios_per_type(
        {k: list(v) for k, v in scenario_dict.items()},
        num_scenarios_per_type=20,
        randomize=False,
    )
    expected_tokens_by_db = {db: set() for db in per_db_by_type}
    for st in stypes:
        for db_name, tok in expected_dict[st]:
            expected_tokens_by_db[db_name].add(tok)

    assert manifest == {db: sorted(toks) for db, toks in sorted(expected_tokens_by_db.items())}
    assert sum(len(v) for v in manifest.values()) == 20 + 12


def test_extract_type_tokens_from_db_respects_timestamp_threshold(tmp_path: Path):
    """SQLite extraction must enforce timestamp_threshold_s spacing per scenario_type."""
    db_path = tmp_path / "mini.db"
    con = sqlite3.connect(str(db_path))
    con.execute("CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER)")
    con.execute("CREATE TABLE scenario_tag (token BLOB PRIMARY KEY, lidar_pc_token BLOB, type TEXT)")

    toks = [bytes.fromhex(f"{i:032x}") for i in range(1, 5)]
    # Timestamps in microseconds: 0s, 5s (skip), 16s (keep), 32s (keep)
    ts_list = [0, 5_000_000, 16_000_000, 32_000_000]
    for i, (tok, ts) in enumerate(zip(toks, ts_list)):
        con.execute("INSERT INTO lidar_pc VALUES (?, ?)", (tok, ts))
        con.execute("INSERT INTO scenario_tag VALUES (?, ?, ?)", (bytes([i + 10]), tok, "changing_lane"))
    con.commit()
    con.close()

    by_type = _extract_type_tokens_from_db(db_path, ["changing_lane", "stopping_with_lead"], timestamp_threshold_s=15.0)
    assert list(by_type.keys()) == ["changing_lane"]
    assert by_type["changing_lane"] == [t.hex() for t in (toks[0], toks[2], toks[3])]


def test_summarize_paper_table_extracts_50_interplan_lt():
    """Summary table must produce all 9 columns and derive exact 50-scenario InterPlanLT subset."""
    lt_rows = [
        {"scenario_name": f"aaaa00000000{i:04x}-s{i % 15}", "planner": "hcd_full", "score": 60.0}
        for i in range(50)
    ]
    non_lt_rows = [
        {"scenario_name": f"bbbb00000000{i:04x}-dlgloa", "planner": "hcd_full", "score": 30.0}
        for i in range(30)
    ]
    ip10_df = pd.DataFrame(lt_rows + non_lt_rows)
    lt_df = extract_interplan_lt(ip10_df)
    assert len(lt_df) == 50

    tbl = build_paper_summary_table({"InterPlan10": ip10_df})
    assert list(tbl.columns) == COLUMNS_9
    assert abs(float(tbl.loc["hcd_full", "InterPlan10"]) - (50 * 60.0 + 30 * 30.0) / 80.0) < 1e-6
    assert abs(float(tbl.loc["hcd_full", "InterPlanLT"]) - 60.0) < 1e-6
