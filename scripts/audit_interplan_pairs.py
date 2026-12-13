"""Audit matched closed-loop runs without treating repeated variants as independent logs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hcd.eval.interplan_runner import (
    INTERPLAN_METRIC_WEIGHTS, INTERPLAN_MULTIPLE_METRICS, compute_interplan_score,
)


def read_arm(path):
    df = pd.read_csv(path)
    if df.empty or df.planner.nunique(dropna=False) != 1:
        raise ValueError(f"Expected one planner in {path}")
    if df.error.notna().any() or df.scenario_name.isna().any():
        raise ValueError(f"Invalid rollouts in {path}")
    if df.simulation_seed.isna().any() or df.simulation_seed.nunique() != 1:
        raise ValueError(f"Missing or mixed simulation seeds in {path}")
    df = df.set_index("scenario_name", verify_integrity=True).sort_index()
    for name, row in df.iterrows():
        required = INTERPLAN_MULTIPLE_METRICS.get(row.scenario_type, INTERPLAN_MULTIPLE_METRICS["default"])
        metrics = set(INTERPLAN_METRIC_WEIGHTS).union(required)
        if "driving_direction_compliance" in row and pd.notna(row.driving_direction_compliance):
            metrics.add("driving_direction_compliance")
        values = {key: row.get(key, np.nan) for key in sorted(metrics)}
        if not np.isfinite(list(values.values())).all() or not np.isclose(
            compute_interplan_score(row.scenario_type, values), row.score, rtol=0, atol=1e-8
        ):
            raise ValueError(f"Missing metrics or inconsistent score in {path}: {name}")
    return df


def paired(base, candidate):
    keys = ["scenario_type", "log_name", "simulation_seed"]
    if not base[keys].equals(candidate[keys]):
        raise ValueError("Unmatched names, types, logs or seeds")
    pairs = base[keys].copy()
    for col in ("score", "drivable_area_compliance", "no_ego_at_fault_collisions",
                "time_to_collision_within_bound", "ego_progress_along_expert_route", "ego_is_comfortable"):
        pairs[f"base_{col}"] = base[col]
        pairs[f"new_{col}"] = candidate[col]
    pairs["delta"] = candidate.score - base.score
    pairs["rescued"] = (candidate.score > 0) & (base.score == 0)
    pairs["lost"] = (candidate.score == 0) & (base.score > 0)
    return pairs


def summarize(df):
    return {
        "n": len(df), "logs": df.log_name.nunique(), "base": df.base_score.mean(),
        "new": df.new_score.mean(), "delta": df.delta.mean(),
        "rescued": df.rescued.sum(), "lost": df.lost.sum(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expect", type=int, default=80)
    args = parser.parse_args()
    a, b = read_arm(args.base), read_arm(args.candidate)
    pairs = paired(a, b)
    if len(pairs) != args.expect:
        raise ValueError(f"Only {len(pairs)} distinct pairs, expected {args.expect}")
    if args.expect == 80 and sorted(pairs.scenario_type.value_counts()) != [10] * 8:
        raise ValueError("Expected 10 scenarios per category")
    summary = {name: summarize(df) for name, df in pairs.groupby("scenario_type")}
    summary["all"] = summarize(pairs)
    summary = pd.DataFrame.from_dict(summary, orient="index")
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "summary.csv")
    pairs.to_csv(args.out / "pairs.csv")
    print(summary.round(3).to_string())
    loo = {log: pairs.loc[pairs.log_name != log, "delta"].mean() for log in pairs.log_name.unique()}
    pd.Series(loo, name="mean_without_log").to_csv(args.out / "leave_one_log_out.csv")
    print("Leave-one-log-out delta range", min(loo.values()), max(loo.values()))
    for col in [key for key in pairs if key.startswith("base_") and key != "base_score"]:
        print(col[5:], round(pairs[col].mean(), 4), round(pairs["new_" + col[5:]].mean(), 4))


if __name__ == "__main__":
    main()
