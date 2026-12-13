"""Summarize the full 9-column paper benchmark table across nuPlan and interPlan CSV outputs.

Columns:
  Val14 (NR, R) | Test14-hard (NR, R) | Test14-random (NR, R) | InterPlan (Full, InterPlan10, InterPlanLT)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_PLANNER_ORDER = [
    "dp_uncond",
    "dp_guided",
    "dp_best_of_4",
    "dp_single_cbf",
    "dp_corridor_direct_cbf",
    "dp_pdm_offset_cbf",
    "dp_high_noise_cbf",
    "hcd_no_homotopy",
    "hcd_no_cbf",
    "hcd_no_hcdp",
    "hcd_full",
    "idm",
]

COLUMNS_9 = [
    "Val14_NR",
    "Val14_R",
    "Test14_hard_NR",
    "Test14_hard_R",
    "Test14_random_NR",
    "Test14_random_R",
    "InterPlan_Full",
    "InterPlan10",
    "InterPlanLT",
]

DISPLAY_HEADERS = {
    "Val14_NR": "Val14 NR",
    "Val14_R": "Val14 R",
    "Test14_hard_NR": "Test14-hard NR",
    "Test14_hard_R": "Test14-hard R",
    "Test14_random_NR": "Test14-random NR",
    "Test14_random_R": "Test14-random R",
    "InterPlan_Full": "IP-Full",
    "InterPlan10": "IP-10",
    "InterPlanLT": "IP-LT",
}


def _dedup_df(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate rows on scenario identifier + planner, preserving latest entry."""
    key_col = "token" if "token" in df.columns else "scenario_name"
    if key_col in df.columns and "planner" in df.columns:
        return df.drop_duplicates(subset=[key_col, "planner"], keep="last").copy()
    return df.copy()


def extract_interplan_lt(df: pd.DataFrame) -> pd.DataFrame:
    """Filter the 50 official InterPlanLT long-tail scenarios (tokens ending with '-s<k>')."""
    if "scenario_name" not in df.columns:
        return df.iloc[0:0].copy()
    mask = df["scenario_name"].astype(str).str.contains(r"-s\d+$", regex=True)
    return _dedup_df(df[mask])


def paired_bootstrap_ci(
    df: pd.DataFrame,
    planner: str,
    baseline: str = "dp_uncond",
    n_boot: int = 2000,
    seed: int = 42,
) -> Optional[Tuple[int, float, float, float]]:
    """Compute paired mean difference (planner - baseline) and 95% bootstrap CI."""
    key_col = "token" if "token" in df.columns else "scenario_name"
    if key_col not in df.columns or "planner" not in df.columns:
        return None
    a = df[df["planner"] == planner][[key_col, "score"]].dropna()
    b = df[df["planner"] == baseline][[key_col, "score"]].dropna()
    merged = a.merge(b, on=key_col, suffixes=("_p", "_b"))
    if len(merged) < 2:
        return None
    diff = (merged["score_p"] - merged["score_b"]).to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return int(len(diff)), float(diff.mean()), float(lo), float(hi)


def build_paper_summary_table(
    datasets: Dict[str, Optional[pd.DataFrame]],
    planners: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Build the 9-column summary DataFrame indexed by planner."""
    clean: Dict[str, pd.DataFrame] = {}
    for col in COLUMNS_9:
        df = datasets.get(col)
        if df is not None and len(df) > 0:
            clean[col] = _dedup_df(df)

    # Derive InterPlanLT (50 long-tail scenarios) from InterPlan_Full if present, else InterPlan10
    if "InterPlanLT" not in clean:
        ip_src = clean.get("InterPlan_Full")
        if ip_src is None:
            ip_src = clean.get("InterPlan10")
        if ip_src is not None:
            lt_df = extract_interplan_lt(ip_src)
            if len(lt_df) > 0:
                clean["InterPlanLT"] = lt_df

    found_planners = set()
    for df in clean.values():
        if "planner" in df.columns:
            found_planners.update(df["planner"].astype(str).unique().tolist())

    if planners is None:
        ordered = [p for p in DEFAULT_PLANNER_ORDER if p in found_planners]
        ordered.extend(sorted(p for p in found_planners if p not in ordered))
    else:
        ordered = [p for p in planners if p in found_planners]

    rows = []
    for p in ordered:
        row: Dict[str, object] = {"planner": p}
        for col in COLUMNS_9:
            df = clean.get(col)
            if df is None:
                row[col] = np.nan
                continue
            sub = df[df["planner"] == p]
            row[col] = float(sub["score"].mean()) if len(sub) > 0 else np.nan
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=COLUMNS_9)
    return pd.DataFrame(rows).set_index("planner")


def _format_markdown_table(tbl: pd.DataFrame, counts: Dict[str, str]) -> str:
    headers = ["Planner"] + [f"{DISPLAY_HEADERS[c]} ({counts.get(c, '-')})" for c in COLUMNS_9]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:" for _ in COLUMNS_9]) + " |",
    ]
    for planner, row in tbl.iterrows():
        vals = [
            f"{row[c]:.2f}" if pd.notna(row[c]) else "—"
            for c in COLUMNS_9
        ]
        lines.append("| " + " | ".join([f"`{planner}`"] + vals) + " |")
    return "\n".join(lines)


def _detailed_breakdown(df: pd.DataFrame, title: str, baseline: str) -> None:
    df = _dedup_df(df)
    rows = []
    for p, sub in df.groupby("planner"):
        ci = paired_bootstrap_ci(df, str(p), baseline=baseline) if str(p) != baseline else None
        ci_str = f"{ci[1]:+.2f} [{ci[2]:+.2f}, {ci[3]:+.2f}] (n={ci[0]})" if ci is not None else "—"
        rows.append(
            {
                "planner": str(p),
                "N": int(len(sub)),
                "Score": float(sub["score"].mean()),
                "Coll(#)": int((sub["no_ego_at_fault_collisions"] < 1.0).sum())
                if "no_ego_at_fault_collisions" in sub
                else -1,
                "NC%": float(sub["no_ego_at_fault_collisions"].mean() * 100.0)
                if "no_ego_at_fault_collisions" in sub
                else np.nan,
                "DAC%": float(sub["drivable_area_compliance"].mean() * 100.0)
                if "drivable_area_compliance" in sub
                else np.nan,
                "Comf%": float(sub["ego_is_comfortable"].mean() * 100.0)
                if "ego_is_comfortable" in sub
                else np.nan,
                f"vs_{baseline}_CI95": ci_str,
            }
        )
    out = pd.DataFrame(rows).set_index("planner").round(2)
    print(f"\n=== {title} ===")
    print(out.to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize 9-column nuPlan + interPlan paper benchmark table")
    ap.add_argument("--val14-nr", type=Path, default=None)
    ap.add_argument("--val14-r", type=Path, default=None)
    ap.add_argument("--test14-hard-nr", type=Path, default=None)
    ap.add_argument("--test14-hard-r", type=Path, default=None)
    ap.add_argument("--test14-random-nr", type=Path, default=None)
    ap.add_argument("--test14-random-r", type=Path, default=None)
    ap.add_argument("--interplan-full", type=Path, default=None)
    ap.add_argument("--interplan10", type=Path, default=None)
    ap.add_argument("--baseline", default="dp_uncond")
    ap.add_argument("--latex-out", type=Path, default=None)
    args = ap.parse_args()

    path_map = {
        "Val14_NR": args.val14_nr,
        "Val14_R": args.val14_r,
        "Test14_hard_NR": args.test14_hard_nr,
        "Test14_hard_R": args.test14_hard_r,
        "Test14_random_NR": args.test14_random_nr,
        "Test14_random_R": args.test14_random_r,
        "InterPlan_Full": args.interplan_full,
        "InterPlan10": args.interplan10,
    }
    datasets: Dict[str, Optional[pd.DataFrame]] = {}
    for col, path in path_map.items():
        if path is not None and path.exists():
            datasets[col] = pd.read_csv(path)
        else:
            datasets[col] = None

    tbl = build_paper_summary_table(datasets)

    # Track per-column scenario counts (for primary planner or max planner count)
    counts: Dict[str, str] = {}
    key_cols = {}
    for col in COLUMNS_9:
        df = datasets.get(col)
        if col == "InterPlanLT":
            src = datasets.get("InterPlan_Full")
            if src is None:
                src = datasets.get("InterPlan10")
            df = extract_interplan_lt(src) if src is not None else None
        if df is not None and len(df) > 0:
            df = _dedup_df(df)
            counts[col] = f"N={int(df.groupby('planner').size().max())}"
            key_cols[col] = df
        else:
            counts[col] = "—"

    print("\n=== 9-COLUMN PAPER BENCHMARK TABLE ===")
    print(_format_markdown_table(tbl, counts))

    for col in COLUMNS_9:
        if col in key_cols:
            _detailed_breakdown(key_cols[col], f"{DISPLAY_HEADERS[col]} ({counts[col]})", baseline=args.baseline)

    if args.latex_out is not None:
        args.latex_out.parent.mkdir(parents=True, exist_ok=True)
        renamed = tbl.rename(columns=DISPLAY_HEADERS).round(2)
        args.latex_out.write_text(renamed.to_latex(na_rep="--"))
        print(f"\nSaved 9-column LaTeX table to {args.latex_out}")


if __name__ == "__main__":
    main()
