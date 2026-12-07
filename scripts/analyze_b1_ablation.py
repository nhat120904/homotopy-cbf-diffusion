"""Paired-bootstrap statistical analysis for B1 Killer Ablation & Full-80 interPlan results."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd


def paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Tuple[float, float, float, float]:
    """Return (mean_diff, ci_lo, ci_hi, p_two_sided) for paired difference `a - b`."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided bootstrap p-value (proportion crossing 0)
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return float(diff.mean()), float(lo), float(hi), p_two


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=Path("outputs/interplan80_v21_frozen"),
    )
    args = ap.parse_args()

    csvs = sorted(args.results_dir.glob("interplan_*.csv"))
    frames = []
    for p in csvs:
        if p.name == "interplan_all.csv":
            continue
        df = pd.read_csv(p)
        if len(df) == 80:
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No completed 80-scenario CSVs in {args.results_dir}")

    df = pd.concat(frames, ignore_index=True)
    # Identify Dev-16 (first 2 per type in canonical order) vs Unseen-64
    ref_p = df["planner"].unique()[0]
    dev_names = set()
    for _, grp in df[df["planner"] == ref_p].groupby("scenario_type"):
        dev_names.update(grp["scenario_name"].iloc[:2].tolist())
    df["split"] = df["scenario_name"].apply(lambda x: "Dev-16" if x in dev_names else "Unseen-64")

    order = [
        "dp_guided",
        "dp_best_of_4",
        "dp_uncond",
        "idm",
        "hcd_no_cbf",
        "dp_single_cbf",
        "hcd_no_homotopy",
        "dp_high_noise_cbf",
        "dp_pdm_offset_cbf",
        "dp_corridor_direct_cbf",
        "hcd_full",
    ]
    planners = [p for p in order if p in df["planner"].unique()]
    for p in df["planner"].unique():
        if p not in planners:
            planners.append(p)

    print("=== FULL-80 & UNSEEN-64 SUMMARY ===")
    rows = []
    for p in planners:
        sub = df[df["planner"] == p]
        u64 = sub[sub["split"] == "Unseen-64"]
        d16 = sub[sub["split"] == "Dev-16"]
        n_coll = int((sub["no_ego_at_fault_collisions"] < 1.0).sum())
        rows.append(
            {
                "planner": p,
                "Full-80": sub["score"].mean(),
                "Unseen-64": u64["score"].mean(),
                "Dev-16": d16["score"].mean(),
                "NC%": sub["no_ego_at_fault_collisions"].mean() * 100.0,
                "Coll(#)": n_coll,
                "DAC%": sub["drivable_area_compliance"].mean() * 100.0,
                "Comfort%": sub["ego_is_comfortable"].mean() * 100.0,
                "Spread(m)": sub["diag_lat_spread_4s"].mean() if "diag_lat_spread_4s" in sub else np.nan,
                "Wall(s)": sub["wall_s"].mean(),
            }
        )
    print(pd.DataFrame(rows).set_index("planner").round(2).to_string())

    print("\n=== PER-CATEGORY BREAKDOWN (FULL-80) ===")
    piv = df.pivot_table(index="scenario_type", columns="planner", values="score", aggfunc="mean")
    print(piv[planners].round(1).to_string())

    if "hcd_full" in planners:
        print("\n=== PAIRED BOOTSTRAP 95% CI: hcd_full MINUS BASELINE ===")
        piv_sc = df.pivot(index="scenario_name", columns="planner", values="score")
        unseen_idx = [s for s in piv_sc.index if s not in dev_names]
        for b in planners:
            if b == "hcd_full":
                continue
            m80, lo80, hi80, p80 = paired_bootstrap_ci(piv_sc["hcd_full"].values, piv_sc[b].values)
            m64, lo64, hi64, p64 = paired_bootstrap_ci(
                piv_sc.loc[unseen_idx, "hcd_full"].values, piv_sc.loc[unseen_idx, b].values
            )
            sig80 = "SIG" if (lo80 > 0 or hi80 < 0) else "NS"
            sig64 = "SIG" if (lo64 > 0 or hi64 < 0) else "NS"
            print(
                f"  vs {b:22s} | Full-80: {m80:+6.2f} [{lo80:+6.2f}, {hi80:+6.2f}] ({sig80:3s}, p={p80:.4f}) "
                f"| Unseen-64: {m64:+6.2f} [{lo64:+6.2f}, {hi64:+6.2f}] ({sig64:3s}, p={p64:.4f})"
            )


if __name__ == "__main__":
    main()
