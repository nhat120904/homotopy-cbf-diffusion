"""Render the ICML directional-intervention figure from the Check 1 replay exports."""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import Bbox

STEPS = (2, 5, 7, 9)
DIRECTIONS = ("lon_fwd", "lon_back", "lat_left", "lat_right")
SHOWN_DIRECTIONS = ("lon_fwd", "lat_left")
DISPLAY_SECONDS = 4.0
WIDTH_IN = 6.75
HEIGHT_IN = 3.86
BEV_WIDTH = 0.458
BEV_HEIGHT = 0.435
CAMERA_ASPECT = WIDTH_IN * BEV_WIDTH / (HEIGHT_IN * BEV_HEIGHT)

INK = "#20272d"
SUBTLE = "#4e5961"
BASE = "#5c666e"
CLEAN = "#0072b2"
FINAL = "#bd4d0e"
BOUNDARY = "#acb7bd"
BASE_STYLE = (0, (2.5, 2.3))
CLEAN_STYLE = (1.8, (4.1, 2.3))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#748089",
    "axes.linewidth": 0.55,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
    "path.simplify": False,
})


def read_aggregate(report, replay_csv):
    """Check every replay quartile against the corresponding reported value."""
    check1a = report.read_text().split("### 1A.", 1)[1].split("### 1B.", 1)[0]
    recorded = {}
    for line in check1a.splitlines():
        if line.startswith("| `"):
            fields = [part.strip() for part in line.strip("|").split("|")]
            step, direction = int(fields[0].strip("`")), fields[1].strip("`")
            med, q1, q3 = map(float, re.findall(r"[+-]\d+\.\d+", fields[5]))
            recorded[step, direction] = (int(fields[2]), med, q1, q3)

    with replay_csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 96 * len(STEPS) * len(DIRECTIONS)
    reference_keys = {(row["domain"], row["scenario_name"], row["tick"]) for row in rows}
    assert len(reference_keys) == 96
    table = []
    for step in STEPS:
        for direction in DIRECTIONS:
            group = [
                row for row in rows if int(row["step_s"]) == step and row["direction"] == direction
                and row["inject_mode"] == "state_alpha" and row["use_hdg"] == "0"
                and np.isclose(float(row["amp_m"]), 2.0)
            ]
            keys = {(row["domain"], row["scenario_name"], row["tick"]) for row in group}
            n, med, q1, q3 = recorded[step, direction]
            assert len(group) == n == len(keys) and keys == reference_keys
            vals = np.array([float(row["eta_par_fin"]) for row in group])
            recovered = np.quantile(vals, [0.5, 0.25, 0.75])
            np.testing.assert_allclose(
                recovered, [med, q1, q3], rtol=0, atol=0.000500001,
                err_msg=f"Check 1A, step {step}, {direction}",
            )
            table.append({
                "step": step, "direction": direction, "n": n,
                "median": med, "q1": q1, "q3": q3,
                "replay_median": recovered[0], "replay_q1": recovered[1], "replay_q3": recovered[2],
            })
    return table


def world_to_ego(xy, pose):
    x, y, heading = pose
    c, s = np.cos(heading), np.sin(heading)
    return (np.asarray(xy)[..., :2] - np.array([x, y])) @ np.array([[c, -s], [s, c]])


def crop_limits(points):
    lo = points.min(axis=0) - [4.2, 3.1]
    hi = points.max(axis=0) + [3.5, 3.1]
    width = max(hi[0] - lo[0], CAMERA_ASPECT * (hi[1] - lo[1]), 19)
    height = width / CAMERA_ASPECT
    center = (lo + hi) / 2
    return center[0] - width / 2, center[0] + width / 2, center[1] - height / 2, center[1] + height / 2


def choose_scenes(replay, manifest, aggregate):
    targets = {row["direction"]: row for row in aggregate if row["step"] == 7}
    ranking = []
    for filename in manifest["snapshots"]:
        meta = json.loads((replay / filename).read_text())
        with np.load(replay / meta["arrays"]) as data:
            shown = np.flatnonzero(data["time_s"] <= DISPLAY_SECONDS + 1e-6)
            assert len(shown) == 40 and np.isclose(data["time_s"][-1], 8.0)
            indices = [meta["directions_in_array_order"].index(direction) for direction in SHOWN_DIRECTIONS]
            base = data["base_ego_xycs"][shown, :2]
            clean = data["clean_offset_xy_m"][indices][:, shown]
            final = data["final_ego_xycs"][indices][:, shown, :2]
            camera = crop_limits(np.vstack([np.zeros((1, 2)), base, *clean, *final]))
        x0, x1, y0, y1 = camera
        ego_pose = meta["ego_rear_axle_world"]
        vehicles = [
            world_to_ego(obj["center_world"][:2], ego_pose) for obj in meta["tracked_objects"]
            if obj["type"] == "VEHICLE"
        ]
        visible_vehicles = sum(x0 < x < x1 and y0 < y < y1 for x, y in vehicles)
        bounds = Bbox.from_extents(x0, y0, x1, y1)
        intersects_crop = sum(
            PlotPath(world_to_ego(line["coordinates"], ego_pose)).intersects_bbox(bounds, filled=False)
            for line in meta["lane_boundaries_world"]
        )

        measurements = {row["direction"]: row["eta_par_fin"] for row in meta["retention"]}
        score = np.linalg.norm([
            (measurements[direction] - targets[direction]["median"]) /
            (targets[direction]["q3"] - targets[direction]["q1"])
            for direction in SHOWN_DIRECTIONS
        ])
        reasons = []
        if not 12 <= base[-1, 0] <= 36:
            reasons.append("4 s forward travel outside [12, 36] m")
        if np.max(np.abs(base[:, 1])) > 0.25 * base[-1, 0]:
            reasons.append("4 s lateral excursion exceeds one quarter of forward travel")
        if visible_vehicles < 1:
            reasons.append("no observed vehicle centered in the crop")
        if intersects_crop < 2:
            reasons.append("fewer than two HD lane boundaries intersect the crop")
        ranking.append({
            "file": filename, "scene_token": meta["scene_token"], "log_name": meta["log_name"],
            "tick": meta["tick"], "score": float(score), "forward_travel_m": float(base[-1, 0]),
            "max_abs_lateral_m": float(np.max(np.abs(base[:, 1]))),
            "visible_vehicles": int(visible_vehicles), "lane_boundary_count": int(intersects_crop),
            "eta_lon_fwd": measurements["lon_fwd"], "eta_lat_left": measurements["lat_left"],
            "ineligible_reasons": reasons, "camera_extent_m": list(camera),
        })

    ranking.sort(key=lambda row: (row["score"], row["file"]))
    selected = []
    seen_logs = set()
    seen_tokens = set()
    for row in ranking:
        if row["ineligible_reasons"] or row["log_name"] in seen_logs or row["scene_token"] in seen_tokens:
            continue
        selected.append(row)
        seen_logs.add(row["log_name"])
        seen_tokens.add(row["scene_token"])
        if len(selected) == 3:
            break
    if not selected:
        raise ValueError("No replay snapshot met the predeclared road and vehicle visibility criteria.")
    return selected, ranking


def map_patch(polygon, pose, **kwargs):
    rings = [world_to_ego(ring, pose) for ring in polygon]
    codes = []
    for idx, ring in enumerate(rings):
        # Opposite winding for holes preserves interior islands in the map fill.
        area = np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1])
        if (area > 0) != (idx == 0):
            rings[idx] = ring[::-1]
        codes.extend([PlotPath.MOVETO] + [PlotPath.LINETO] * (len(ring) - 2) + [PlotPath.CLOSEPOLY])
    return PathPatch(PlotPath(np.concatenate(rings), codes), **kwargs)


def draw_map(ax, meta):
    pose = meta["ego_rear_axle_world"]
    fills = {"INTERSECTION": "#f1f3f3", "LANE_CONNECTOR": "#edf0f1", "LANE": "#e7ecee",
             "CROSSWALK": "#dfe5e7"}
    for layer, color in fills.items():
        for geom in meta["map_polygons_world"][layer]:
            polygons = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
            for polygon in polygons:
                ax.add_patch(map_patch(polygon, pose, facecolor=color, edgecolor="none", zorder=1))
    edges = [world_to_ego(line["coordinates"], pose) for line in meta["lane_boundaries_world"]]
    ax.add_collection(LineCollection(edges, colors=BOUNDARY, linewidths=0.55, zorder=2))

    for obj in meta["tracked_objects"]:
        vehicle = obj["type"] == "VEHICLE"
        xy = world_to_ego(obj["box_world"], pose)
        ax.add_patch(Polygon(xy, facecolor="#83919a" if vehicle else "#aab4b8",
                             edgecolor="white", linewidth=0.32, zorder=3))
    ego_box = world_to_ego(meta["ego_box_world"], pose)
    ax.add_patch(Polygon(ego_box, facecolor="#293a48", edgecolor="white", linewidth=0.45, zorder=6))
    ax.text(*ego_box[:-1].mean(axis=0), "Ego", color="white", ha="center", va="center",
            fontsize=6.0, zorder=7)


def scene_panel(fig, left, title, direction, meta, data, camera):
    ax = fig.add_axes([left, 0.426, BEV_WIDTH, BEV_HEIGHT])
    x0, x1, y0, y1 = camera
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal", xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_color("#c2ccd0")
    draw_map(ax, meta)

    shown = data["time_s"] <= DISPLAY_SECONDS + 1e-6
    index = meta["directions_in_array_order"].index(direction)
    curves = [
        (data["base_ego_xycs"][shown, :2], BASE, BASE_STYLE, 2.0, "o", 3.2),
        (data["clean_offset_xy_m"][index, shown], CLEAN, CLEAN_STYLE, 1.65, "D", 2.7),
        (data["final_ego_xycs"][index, shown, :2], FINAL, "-", 1.02, "o", 2.1),
    ]
    for path, color, style, width, _, _ in curves:
        ax.plot(*path.T, color=color, ls=style, lw=width, solid_capstyle="round", zorder=5)
    for path, color, _, _, marker, size in curves:
        ax.plot(*path[-1], marker=marker, markersize=size, color=color, linestyle="none",
                markerfacecolor="white" if color == BASE else color, markeredgewidth=0.52, zorder=8)

    # Scale bar is aligned in data units in both panels.
    scale_x = x0 + 0.55
    scale_y = y0 + (y1 - y0) * 0.07
    outline = [path_effects.withStroke(linewidth=2.8, foreground="white")]
    ax.plot([scale_x, scale_x + 5], [scale_y, scale_y], color=INK, lw=0.9,
            solid_capstyle="butt", zorder=10, path_effects=outline)
    ax.annotate("5 m", (scale_x + 2.5, scale_y), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=6.3, zorder=10, path_effects=outline)

    eta = next(row["eta_par_fin"] for row in meta["retention"] if row["direction"] == direction)
    applied_direction = "forward" if direction == "lon_fwd" else "leftward"
    fig.text(left, 0.976, title, fontsize=9.2, fontweight="bold", va="top")
    fig.text(left, 0.918, f"2.0 m {applied_direction}", color=CLEAN, fontsize=8, va="top")
    fig.text(left + BEV_WIDTH, 0.918, f"{eta * 100:.2f}% retained", color=FINAL, fontsize=8,
             fontweight="bold", ha="right", va="top")


def aggregate_panel(fig, table):
    fig.text(0.028, 0.327, "(c) Final retention across Check 1 snapshots", fontsize=9.2,
             fontweight="bold", va="top")
    fig.text(0.972, 0.326, "Median and IQR  ·  96 snapshots per direction", fontsize=7.1,
             ha="right", va="top", color=SUBTLE)

    ax = fig.add_axes([0.090, 0.129, 0.882, 0.151])
    centers = np.arange(len(STEPS))
    style = (("#37697c", "Longitudinal (forward)"), ("#8a6aa9", "Lateral (left)"))
    for ix, (direction, (color, label)) in enumerate(zip(SHOWN_DIRECTIONS, style)):
        stats = [next(row for row in table if (row["step"], row["direction"]) == (step, direction))
                 for step in STEPS]
        med = np.array([stat["median"] for stat in stats])
        q1 = np.array([stat["q1"] for stat in stats])
        q3 = np.array([stat["q3"] for stat in stats])
        x = centers + (ix - 0.5) * 0.265
        ax.bar(x, med, width=0.235, color=color, label=label, zorder=3)
        ax.errorbar(x, med, yerr=[med - q1, q3 - med], fmt="none", ecolor=INK, elinewidth=0.7,
                    capsize=2.1, capthick=0.7, zorder=4)
        for xi, median, upper in zip(x, med, q3):
            ax.annotate(f"{100 * median:.1f}%", (xi, upper), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=6.65, color=color,
                        annotation_clip=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlim=(-0.53, 3.53), ylim=(0, 1.12), xticks=centers, xticklabels=list(STEPS),
           yticks=(0, 0.5, 1), xlabel="Intervention step")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e7e9", lw=0.55)
    ax.tick_params(axis="both", length=0, pad=3, labelsize=7)
    ax.xaxis.label.set_size(7.4)
    ax.xaxis.labelpad = 1.1
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.52, -0.004), frameon=False,
               ncol=2, columnspacing=1.7, handlelength=1.3, handletextpad=0.55, fontsize=7.4)


def render(stem, meta, data, camera, table):
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
    scene_panel(fig, 0.028, "(a) Longitudinal responsiveness", "lon_fwd", meta, data, camera)
    scene_panel(fig, 0.514, "(b) Lateral responsiveness", "lat_left", meta, data, camera)
    handles = [
        Line2D([], [], color=BASE, lw=1.5, ls=BASE_STYLE, label="Unperturbed"),
        Line2D([], [], color=CLEAN, lw=1.5, ls=CLEAN_STYLE, label="Clean-space perturbation"),
        Line2D([], [], color=FINAL, lw=1.35, label="Final denoised"),
    ]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.020, 0.385), ncol=3,
               frameon=False, handlelength=2.6, handletextpad=0.58, columnspacing=1.25, fontsize=7.4)
    fig.text(0.972, 0.385, "First 4 s shown", fontsize=7.15, ha="right", va="center", color=SUBTLE)
    aggregate_panel(fig, table)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=Path("outputs/asymmetric_responsiveness/replay"))
    parser.add_argument("--report", type=Path, default=Path("outputs/mechanism_probe/checks_123_report.md"))
    parser.add_argument("--paper-dir", type=Path, default=Path("paper/icml2027/figures"))
    parser.add_argument("--bundle", type=Path, default=Path("outputs/asymmetric_responsiveness"))
    parser.add_argument("--rerender", action="store_true", help="Render the delivered bundle without the full replay.")
    args = parser.parse_args()

    args.paper_dir.mkdir(parents=True, exist_ok=True)
    if args.rerender:
        bundle = json.loads((args.bundle / "figure_metadata.json").read_text())
    else:
        manifest_path = args.replay / "replay_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        stats_path = args.replay / "check1_snapshot_statistics.csv"
        table = read_aggregate(args.report, stats_path)
        selected, ranking = choose_scenes(args.replay, manifest, table)
        args.bundle.mkdir(parents=True, exist_ok=True)
        bundle = {
            "aggregate_source": str(args.report) + " §1A, final step 10",
            "aggregate_units": "fraction",
            "aggregate": table,
            "scene_selection": (
                "Screens were applied to the first 4 s of all 96 original Check 1 development snapshots. "
                "Require 12–36 m forward travel, lateral excursion no larger than one quarter of forward "
                "travel, one vehicle centered in the crop, and two HD lane boundaries intersecting "
                "the crop. Eligible scenes were ranked by Euclidean distance to the reported step-7 "
                "forward and left retention medians, scaling each direction by its IQR width. "
                "Select the first three eligible snapshots with distinct scene tokens and root logs."
            ),
            "selection_ranking": ranking,
            "replay_provenance": {key: value for key, value in manifest.items() if key != "snapshots"},
            "scenes": selected,
        }
        for i, row in enumerate(selected):
            row["figure"] = "asymmetric_responsiveness" + (f"_variant_{i + 1}" if i > 0 else "")
            meta = json.loads((args.replay / row["file"]).read_text())
            shutil.copy2(args.replay / row["file"], args.bundle / row["file"])
            shutil.copy2(args.replay / meta["arrays"], args.bundle / meta["arrays"])
        shutil.copy2(stats_path, args.bundle / stats_path.name)
        (args.bundle / "figure_metadata.json").write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n")

    for i, row in enumerate(bundle["scenes"]):
        meta = json.loads((args.bundle / row["file"]).read_text())
        with np.load(args.bundle / meta["arrays"]) as data:
            target = args.paper_dir if i == 0 else args.bundle
            render(target / row["figure"], meta, data, row["camera_extent_m"], bundle["aggregate"])
        print(f"{row['figure']}: {meta['scene_token']} | {meta['log_name']} | tick {meta['tick']} | "
              f"forward {row['eta_lon_fwd']:.6f} | left {row['eta_lat_left']:.6f}")


if __name__ == "__main__":
    main()
