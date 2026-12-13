"""Measure frozen proposal sets on identical observations, without changing control.

Reproduce the two construction windows of the draft on all interPlan10 static
obstruction scenarios. Only A1 closes the loop. All comparison filters see its
nominal forecast, without ensemble inflation. These are local diagnostics.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from hcd.diffusion import hcd_planner as planner
from hcd.eval import interplan_runner as runner
from hcd.homotopy.corridors import _frenet_project
from hcd.safety.contingent_cbf import EGO_DISK_RADIUS, _build_diffusion_nbr_disks, _evaluate_barriers

TYPES = ("approaching_construction_zone", "avoid_crashed_cars",
         "nudge_around_parked_vehicle", "overtake_parked_vehicle")
METHODS = ("random", "high_noise", "raw", "guided", "direct", "offset")


def blocker(lane, disks):
    if len(lane) < 2 or not len(disks):
        return None
    s0 = _frenet_project(np.zeros((1, 2)), lane)[0][0]
    s, d = _frenet_project(disks[:, :2], lane)
    candidates = (s > s0) & (abs(d) < EGO_DISK_RADIUS + disks[:, 2])
    if not candidates.any():
        return None
    j = np.argmin(np.where(candidates, s - disks[:, 2], np.inf))
    return s[j], d[j], disks[j, 2]


def side(path, lane, obstacle):
    if obstacle is None:
        return 0
    target, lateral, radius = obstacle
    s, d = _frenet_project(np.vstack(([0., 0.], path[:40, :2])), lane)
    if s[-1] < target + radius:
        return 0
    gap = np.interp(target, np.maximum.accumulate(s), d) - lateral
    return int(np.sign(gap)) if abs(gap) >= EGO_DISK_RADIUS + radius else 0


def sample_sets(sample, kw):
    dec = getattr(kw["decoder"], "decoder", kw["decoder"])
    last = []
    def capture(_, args, output):
        last[:] = [output.detach().clone()]
    hook = dec.dit.register_forward_hook(capture)
    try:
        result = sample(**kw)
    finally:
        hook.remove()
    guided, forecasts, triggers = result
    k, p, _ = last[0].shape
    raw = dec._state_normalizer.inverse(last[0].reshape(k, p, -1, 4))[:, 0, 1:].cpu().numpy().astype(float)
    control = dict(kw, enable_homotopy_guidance=False, warm_start_alpha=0.)
    random = sample(**control)[0]
    noisy = sample(**dict(control, high_noise_scale=1.25))[0]
    for batch in (raw, random, noisy):
        np.testing.assert_allclose(batch[0], guided[0], atol=1e-5, rtol=1e-5)
    direct = np.stack([guided[0]] + [c.reference_ego for c in kw['corridors'][1:]])
    sets = dict(random=random, high_noise=noisy, raw=raw, guided=guided, direct=direct)
    return result, sets


def evaluate(kw, sets, lane, shield):
    ego = kw["ego_state"]
    cfg = kw["cfg"]
    base = sets["guided"][0]
    brake = planner._retime_trajectory_longitudinal(
        base, ego.dynamic_car_state.speed, 2., 30, cfg, speed_limit=kw["speed_limit"]
    )
    sets["offset"] = np.stack([base, brake, *planner.lateral_offsets(base)])
    pose = (ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading)
    obs = kw["obstacles"]
    target = blocker(lane, obs.static_disks)
    predictions = _build_diffusion_nbr_disks(
        kw["nbr_traj_k"], kw["nbr_valid"], kw["nbr_lw"], 40, cfg.vehicle_dyn_margin_m
    )
    memo = {}
    for method, batch in sets.items():
        after, raw_sides, post_sides = [], set(), set()
        for path in batch:
            key = path.tobytes()
            if key not in memo:
                filtered = shield(**dict(kw, traj_ego=path, nbr_ens_std=None)).trajectory_ego
                accepted = False
                if side(filtered, lane, target):
                    violations = _evaluate_barriers(
                        filtered, pose, obs, predictions, kw['drivable_cache'], cfg, np.arange(40)
                    )[:3]
                    accepted = sum(violations) <= 1e-4
                memo[key] = (filtered, accepted)
            filtered, accepted = memo[key]
            after.append(filtered)
            raw_sides.add(side(path, lane, target))
            if accepted:
                post_sides.add(side(filtered, lane, target))
        yield dict(method=method, blocker=int(target is not None),
                   spread=np.ptp(batch[:, 39, 1]), filtered_spread=np.ptp(np.stack(after)[:, 39, 1]),
                   raw_sides=len(raw_sides - {0}), feasible_sides=len(post_sides - {0}),
                   pass_available=int(bool(post_sides - {0})))


class WindowComplete(Exception):
    """End the diagnostic window before computing any official score."""


def replay(task):
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
    name, folder = task
    sample = planner.sample_homotopy_parallel_diffusion
    shield = planner.shield_trajectory_cbf_qp
    tick, pending, rows = -1, None, []

    def inspect(**kw):
        nonlocal tick, pending
        tick += 1
        if tick % 5:
            return sample(**kw)
        result, sets = sample_sets(sample, kw)
        pending = (sets, kw["corridors"][0].centerline_ego, result[2])
        return result

    def inspect_shield(**kw):
        nonlocal pending
        original = shield(**kw)
        if pending is not None:
            sets, lane, triggers = pending
            pending = None
            for item in evaluate(kw, sets, lane, shield):
                rows.append(dict(scenario_name=name, tick=tick, triggers=triggers, **item))
        return original

    def window(sim_runner):
        sim_runner._initialize()
        sim = sim_runner.simulation
        for _ in range(76):
            if not sim.is_simulation_running():
                break
            sim.propagate(sim_runner.planner.compute_trajectory(sim.get_planner_input()))
        raise WindowComplete

    with patch.object(planner, "sample_homotopy_parallel_diffusion", inspect), \
         patch.object(planner, "shield_trajectory_cbf_qp", inspect_shield), \
         patch.object(SimulationRunner, "run", window):
        try:
            runner._eval_one_task((name, "hcd_full"))
        except WindowComplete:
            pass
    frame = pd.DataFrame(rows)
    assert len(rows) and frame.groupby("tick").method.nunique().eq(len(METHODS)).all()
    path = folder / (name + ".csv")
    frame.to_csv(path.with_suffix(".tmp"), index=False)
    path.with_suffix(".tmp").replace(path)
    return name, len(rows)//len(METHODS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("outputs/review80/interplan_hcd_full.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/coverage40"))
    parser.add_argument("--root", type=Path, default=Path.home()/"nuplan_workspace")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    manifest = pd.read_csv(args.manifest)
    selected = manifest[manifest.scenario_type.isin(TYPES)]
    assert selected.scenario_name.nunique() == len(selected) == 40
    args.output.mkdir(exist_ok=True, parents=True)
    params = (str(args.root / 'dataset/interplan_db'), str(args.root / 'dataset/maps/nuplan-maps-v1.0'),
              str(args.root / 'checkpoints/diffusion_planner'), str(args.output/'m_tmp'), 'interplan10', 'cpu', 42)
    names = sorted(selected.scenario_name)
    tasks = [(n, args.output) for n in names if not (args.output/(n+'.csv')).exists()]
    with ProcessPoolExecutor(args.workers, initializer=runner._init_worker, initargs=params) as pool:
        for result in pool.map(replay, tasks):
            print(*result, flush=True)
    all_rows = pd.concat([pd.read_csv(args.output/(n+'.csv')) for n in names])
    all_rows = all_rows.merge(selected[['scenario_name','scenario_type','log_name']], validate='many_to_one')
    all_rows.to_csv(args.output/'observations.csv', index=False)
    means = all_rows.groupby(['scenario_name','method'])[['spread','filtered_spread','feasible_sides','pass_available']].mean()
    print(means.groupby('method').mean().round(4))


if __name__ == "__main__":
    main()
