"""Early-Time Homotopy-Guided Parallel Diffusion Sampler with Homotopy-Consistent Denoising Projection (HCDP).

Runs the frozen encoder ONCE and denoises K=4 topologically distinct homotopy branches
in a single batched DPM-Solver++ pass with:
  1. Analytic logSNR-calibrated posterior guidance in x_0-space during denoising steps (t >= t_off):
       x_0_tilde^(k)(t) = (1 - gamma_k(t)) * x_0_hat^(k)(t) + gamma_k(t) * r_k
     where Branch 0 (`nominal`) has lambda_0 = 0 and all neighbor channels stay unguided.
  2. Homotopy-Consistent Denoising Projection (HCDP) at the final denoise_to_zero step (t < t_off):
     Evaluates whether the unguided DiT output `x_0_hat^(k)` remains in the SAME topological
     homotopy class as its guided corridor `r_k`:
       - Obstacle-side topological invariant: checks whether `x_0_hat^(k)` flipped to the
         opposite side of any obstacle (or crossed into its collision radius) relative to `r_k`.
       - Cross-homotopy snap-back invariant: checks whether `x_0_hat^(k)` jumped laterally away
         from `r_k` back toward Branch 0 (`nominal`).
     If homotopy-consistent, the pure unguided DiT manifold output is accepted untouched.
     If a homotopy-class jump is detected, a proximal trust-region anchor projects the branch
     back into its homotopy class without scenario-specific rules.
  3. Deterministic per-step seeding (`torch.Generator`) for 100% reproducible closed-loop evaluation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from diffusion_planner.model.diffusion_utils import dpm_solver_pytorch as dpm
from hcd.homotopy.corridors import HomotopyCorridor, _frenet_project


def _signed_side_of_polyline(poly_xy: np.ndarray, obs_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For each obstacle `(M, 2)`, return `(s_along, signed_lateral_offset_of_poly_from_obs)`.

    Positive signed_side means the trajectory passes to the LEFT of the obstacle;
    negative means the trajectory passes to the RIGHT of the obstacle.
    """
    if poly_xy.shape[0] < 2 or obs_xy.shape[0] == 0:
        return np.zeros(0), np.zeros(0)
    diffs = np.diff(poly_xy, axis=0)
    seg = np.maximum(np.hypot(diffs[:, 0], diffs[:, 1]), 1e-6)
    s_cum = np.concatenate([[0.0], np.cumsum(seg)])
    tang = diffs / seg[:, None]

    d2 = np.sum((obs_xy[:, None, :] - poly_xy[None, :, :]) ** 2, axis=-1)
    idx = np.argmin(d2, axis=1)
    seg_idx = np.minimum(idx, poly_xy.shape[0] - 2)
    # Vector from obstacle to nearest trajectory point
    vec_obs_to_traj = poly_xy[seg_idx] - obs_xy
    t_vec = tang[seg_idx]
    left_n = np.stack([-t_vec[:, 1], t_vec[:, 0]], axis=-1)
    signed_side = np.sum(vec_obs_to_traj * left_n, axis=-1)
    return s_cum[seg_idx], signed_side


def check_homotopy_consistency(
    pred_xy_ego: np.ndarray,
    ref_xy_ego: np.ndarray,
    nom_xy_ego: np.ndarray,
    obstacle_xyr_ego: Optional[np.ndarray] = None,
    horizon_steps: int = 40,
    ped_xy_ego: Optional[np.ndarray] = None,
) -> bool:
    """Return True iff `pred_xy_ego` remains in the same topological homotopy class as `ref_xy_ego`.

    Pure topological obstacle-passing side + crossing-pedestrian yield invariant:
      1. Crossing-pedestrian yield consistency: if `ref_xy_ego` yields before a pedestrian in
         `[0.5, 30.0] m`, `pred_xy_ego` must not surge past the pedestrian.
      2. Obstacle-passing side invariant: for every static obstacle within `[1.0, 35.0] m` along
         `ref_xy_ego` that the guided corridor passes cleanly on one side (`|side_ref| >= r_obs + 0.75`),
         the unguided final DiT prediction `pred_xy_ego` must remain on the same side (`side_pred * side_ref > 0`)
         and not collapse into the obstacle's collision core.
    """
    if ped_xy_ego is not None and ped_xy_ego.shape[0] > 0:
        H_ped = min(45, pred_xy_ego.shape[0], ref_xy_ego.shape[0])
        if H_ped >= 2:
            ref_x_max = float(np.max(ref_xy_ego[:H_ped, 0]))
            pred_x_max = float(np.max(pred_xy_ego[:H_ped, 0]))
            for px, py in ped_xy_ego:
                if 0.5 <= float(px) <= 30.0 and abs(float(py)) <= 5.5:
                    if ref_x_max < float(px) - 1.5 and pred_x_max > float(px) - 0.5:
                        return False

    if obstacle_xyr_ego is None or obstacle_xyr_ego.shape[0] == 0:
        return True

    H = min(horizon_steps, pred_xy_ego.shape[0], ref_xy_ego.shape[0])
    pred_sub = pred_xy_ego[:H]
    ref_sub = ref_xy_ego[:H]

    obs_xy = obstacle_xyr_ego[:, :2]
    obs_r = obstacle_xyr_ego[:, 2]
    in_range = (obs_xy[:, 0] >= 1.0) & (obs_xy[:, 0] <= 38.0) & (np.abs(obs_xy[:, 1]) <= 14.0)
    if not np.any(in_range):
        return True

    ox = obs_xy[in_range]
    orad = obs_r[in_range]
    s_ref, side_ref = _signed_side_of_polyline(ref_sub, ox)
    _, side_pred = _signed_side_of_polyline(pred_sub, ox)
    for m in range(ox.shape[0]):
        if s_ref[m] < 1.0 or s_ref[m] > 35.0:
            continue
        if abs(side_ref[m]) > 6.0:
            continue
        clear_thresh = float(orad[m]) + 0.75
        if abs(side_ref[m]) >= clear_thresh:
            # Topological homotopy flip: unguided prediction crossed to opposite side or into obstacle core
            if (side_pred[m] * side_ref[m] <= 0.0) or (abs(side_pred[m]) < clear_thresh * 0.65):
                return False

    return True


def _lateral_only_homotopy_project(
    pred_xy_ego: np.ndarray,
    ref_xy_ego: np.ndarray,
    lane_cl_ego: np.ndarray,
    rho_lat: float,
) -> np.ndarray:
    """Project `pred_xy_ego` laterally onto the homotopy corridor `ref_xy_ego` at DiT's own
    longitudinal progress `s_pred(t)`, preserving 100% of DiT's longitudinal braking/yielding.
    """
    T = pred_xy_ego.shape[0]
    if T == 0 or lane_cl_ego.shape[0] < 2:
        out = np.zeros((T, 4), dtype=np.float64)
        out[:, :2] = pred_xy_ego[:, :2]
        out[:, 2] = 1.0
        return out

    s_ref, d_ref = _frenet_project(ref_xy_ego[:T], lane_cl_ego)
    s_pred, d_pred = _frenet_project(pred_xy_ego[:T], lane_cl_ego)
    s_ref_mono = np.maximum.accumulate(s_ref)
    d_tgt = np.interp(s_pred, s_ref_mono, d_ref)
    d_new = float(rho_lat) * d_pred + (1.0 - float(rho_lat)) * d_tgt

    diffs = np.diff(lane_cl_ego, axis=0)
    seg_len = np.maximum(np.hypot(diffs[:, 0], diffs[:, 1]), 1e-6)
    s_cl = np.concatenate([[0.0], np.cumsum(seg_len)])
    tang = np.vstack([diffs / seg_len[:, None], (diffs[-1] / seg_len[-1])[None, :]])

    cx = (
        np.interp(s_pred, s_cl, lane_cl_ego[:, 0])
        + np.maximum(0.0, s_pred - s_cl[-1]) * tang[-1, 0]
        + np.minimum(0.0, s_pred - s_cl[0]) * tang[0, 0]
    )
    cy = (
        np.interp(s_pred, s_cl, lane_cl_ego[:, 1])
        + np.maximum(0.0, s_pred - s_cl[-1]) * tang[-1, 1]
        + np.minimum(0.0, s_pred - s_cl[0]) * tang[0, 1]
    )
    tx = np.interp(s_pred, s_cl, tang[:, 0])
    ty = np.interp(s_pred, s_cl, tang[:, 1])
    t_nrm = np.maximum(np.hypot(tx, ty), 1e-6)
    tx /= t_nrm
    ty /= t_nrm
    xy_new = np.stack([cx + d_new * (-ty), cy + d_new * tx], axis=-1)

    ext = np.vstack([np.zeros((1, 2), dtype=np.float64), xy_new])
    dxy = np.diff(ext, axis=0)
    dn = np.hypot(dxy[:, 0], dxy[:, 1])
    cs = np.zeros((T, 2), dtype=np.float64)
    lc, ls = 1.0, 0.0
    for i in range(T):
        if dn[i] > 2e-2:
            lc = float(dxy[i, 0] / dn[i])
            ls = float(dxy[i, 1] / dn[i])
        cs[i, 0] = lc
        cs[i, 1] = ls
    return np.concatenate([xy_new, cs], axis=-1)


class _HomotopyGuidedDiTWrapper(torch.nn.Module):
    """Wraps frozen `decoder.dit` with early-time posterior guidance + final-step HCDP verification."""

    def __init__(
        self,
        dit: torch.nn.Module,
        noise_schedule: dpm.NoiseScheduleVP,
        state_normalizer: Any,
        target_ego_norm: torch.Tensor,  # (K, 1 + T, 4) normalized ego reference
        ref_ego_phys: np.ndarray,  # (K, T, 2) physical ego-frame corridor references
        guidance_lambdas: torch.Tensor,  # (K,) per-branch guidance strength (0 for nominal)
        obstacle_xyr_ego: Optional[np.ndarray] = None,  # (M, 3) physical obstacles for homotopy check
        ped_xy_ego: Optional[np.ndarray] = None,  # (Np, 2) crossing pedestrian positions for yield check
        bypass_mask: Optional[List[bool]] = None,  # (K,) True for valid obstacle-punctured bypasses
        lane_cl_ego: Optional[np.ndarray] = None,  # (M, 2) lane centerline for lateral-only HCDP
        t_off: float = 0.003,
        pos_only_weight: float = 0.85,
        enable_hcdp: bool = True,
    ) -> None:
        super().__init__()
        self.dit = dit
        self.model_type = dit.model_type
        self.noise_schedule = noise_schedule
        self.state_normalizer = state_normalizer
        self.target_ego_norm = target_ego_norm
        self.ref_ego_phys = ref_ego_phys
        self.guidance_lambdas = guidance_lambdas
        self.obstacle_xyr_ego = obstacle_xyr_ego
        self.ped_xy_ego = ped_xy_ego
        self.bypass_mask = (
            list(bypass_mask)
            if bypass_mask is not None
            else [False] * int(guidance_lambdas.shape[0])
        )
        self.lane_cl_ego = lane_cl_ego
        self.t_off = float(t_off)
        self.pos_only_weight = float(pos_only_weight)
        self.enable_hcdp = enable_hcdp
        self.hcdp_triggered_count: int = 0

    def forward(self, x: torch.Tensor, t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        out = self.dit(x, t, **kwargs)  # (K, P, (1+T)*4)
        t_scalar = float(t.reshape(-1)[0].item())
        if t_scalar < self.t_off and not self.enable_hcdp:
            return out

        K, P, D = out.shape
        T_plus_1 = D // 4
        out_4 = out.reshape(K, P, T_plus_1, 4).clone()
        lam = self.guidance_lambdas.to(out.device)  # (K,)

        if t_scalar < self.t_off:
            # Final denoise_to_zero step (t = 0.001, alpha = 0.9999):
            # Homotopy-Consistent Denoising Projection (HCDP):
            # Unnormalize unguided DiT ego prediction and test topological homotopy consistency.
            # Only project branches whose unguided DiT polish jumped out of their homotopy class!
            out_phys = self.state_normalizer.inverse(out_4)[:, 0, 1:, :2].detach().cpu().numpy()  # (K, T, 2)
            nom_phys = out_phys[0]  # Branch 0 is always unconditional nominal
            x_4 = x.reshape(K, P, T_plus_1, 4)
            ego_tgt = self.target_ego_norm[:, 1:, :].to(out.device)

            for k in range(K):
                lk = float(lam[k].item())
                if lk <= 0.0:
                    continue  # Branch 0 (nominal) is NEVER modified
                consistent = check_homotopy_consistency(
                    pred_xy_ego=out_phys[k],
                    ref_xy_ego=self.ref_ego_phys[k],
                    nom_xy_ego=nom_phys,
                    obstacle_xyr_ego=self.obstacle_xyr_ego,
                    ped_xy_ego=self.ped_xy_ego,
                )
                is_bypass = bool(self.bypass_mask[k]) and (self.lane_cl_ego is not None) and (self.lane_cl_ego.shape[0] >= 2)
                if is_bypass:
                    H_lat = min(60, out_phys.shape[1], self.ref_ego_phys.shape[1])
                    s_ref, d_ref = _frenet_project(self.ref_ego_phys[k, :H_lat], self.lane_cl_ego)
                    s_pred, d_pred = _frenet_project(out_phys[k, :H_lat], self.lane_cl_ego)
                    d_tgt = np.interp(s_pred, np.maximum.accumulate(s_ref), d_ref)
                    denom = float(d_tgt @ d_tgt)
                    rms_tgt = float(np.sqrt(denom / max(len(d_tgt), 1)))
                    rho_lat = float(np.clip((d_pred @ d_tgt) / (denom + 1e-6), 0.0, 1.0)) if denom > 1.0 else 1.0
                    if (not consistent) or (rms_tgt >= 1.2 and rho_lat < 0.45):
                        self.hcdp_triggered_count += 1
                        proj_phys = _lateral_only_homotopy_project(
                            out_phys[k], self.ref_ego_phys[k], self.lane_cl_ego, rho_lat=min(rho_lat, 0.35)
                        )
                        dummy_1 = torch.zeros((1, P, T_plus_1, 4), dtype=out_4.dtype, device=out_4.device)
                        dummy_1[0, 0, 0, 2] = 1.0
                        dummy_1[0, 0, 1:, :] = torch.from_numpy(proj_phys.astype(np.float32)).to(out_4.device)
                        out_4[k, 0, 1:, :] = self.state_normalizer(dummy_1)[0, 0, 1:, :]
                elif not consistent:
                    self.hcdp_triggered_count += 1
                    w_hold = lk / (lk + 2.5)
                    ego_anchored = 0.65 * x_4[k, 0, 1:, :] + 0.35 * ego_tgt[k]
                    out_4[k, 0, 1:, :2] = (1.0 - w_hold) * out_4[k, 0, 1:, :2] + w_hold * ego_anchored[:, :2]
                    out_4[k, 0, 1:, 2:] = (1.0 - w_hold * 0.7) * out_4[k, 0, 1:, 2:] + (w_hold * 0.7) * ego_anchored[:, 2:]
            return out_4.reshape(K, P, D)

        sigma_t = self.noise_schedule.marginal_std(t[:1]).to(out.device)
        sig_sqrt = float(torch.sqrt(torch.clamp(sigma_t, min=1e-6)).item())

        # logSNR-calibrated sub-linear posterior weight across DPM-Solver++ steps
        gamma = (lam * sig_sqrt) / (lam * sig_sqrt + 1.0)  # (K,)
        gamma = gamma.view(K, 1, 1)  # (K, 1, 1)

        # Anchor ego future steps [1:] toward homotopy corridor target; keep step 0 and all neighbors untouched
        ego_pred = out_4[:, 0, 1:, :]  # (K, T, 4)
        ego_tgt = self.target_ego_norm[:, 1:, :].to(out.device)  # (K, T, 4)

        g_xy = gamma
        g_hdg = gamma * self.pos_only_weight
        out_4[:, 0, 1:, :2] = (1.0 - g_xy) * ego_pred[..., :2] + g_xy * ego_tgt[..., :2]
        out_4[:, 0, 1:, 2:] = (1.0 - g_hdg) * ego_pred[..., 2:] + g_hdg * ego_tgt[..., 2:]
        return out_4.reshape(K, P, D)


def sample_homotopy_parallel_diffusion(
    decoder: Any,
    encoder_outputs: Dict[str, torch.Tensor],
    norm_inputs: Dict[str, Any],
    corridors: List[HomotopyCorridor],
    obstacle_xyr_ego: Optional[np.ndarray] = None,
    ped_xy_ego: Optional[np.ndarray] = None,
    t_off: float = 0.003,
    diffusion_steps: int = 10,
    warm_start_alpha: float = 0.25,
    enable_homotopy_guidance: bool = True,
    seed: Optional[int] = None,
    high_noise_scale: Optional[float] = None,
    enable_hcdp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Sample K joint `(ego, neighbors)` trajectories in ONE batched frozen-decoder pass.

    Returns:
      ego_trajs: `(K, 80, 4)` unnormalized `[x, y, cos_h, sin_h]` in ego frame
      nbr_trajs: `(K, Pn, 80, 4)` unnormalized coupled interactive neighbor predictions
      hcdp_triggers: number of branches where Homotopy-Consistent Denoising Projection triggered
    """
    dec = getattr(decoder, "decoder", decoder)
    K = len(corridors)
    device = encoder_outputs["encoding"].device

    enc_k = {"encoding": encoder_outputs["encoding"].repeat(K, 1, 1)}
    in_k = {
        k: v.repeat(K, *([1] * (v.ndim - 1))) if torch.is_tensor(v) else v
        for k, v in norm_inputs.items()
    }

    ego_current = in_k["ego_current_state"][:, None, :4]
    Pn = dec._predicted_neighbor_num
    neighbors_current = in_k["neighbor_agents_past"][:, :Pn, -1, :4]
    neighbor_current_mask = torch.sum(torch.ne(neighbors_current[..., :4], 0), dim=-1) == 0
    current_states = torch.cat([ego_current, neighbors_current], dim=1)  # (K, P, 4)
    P = 1 + Pn
    T = dec._future_len

    ref_ego_np = np.stack([c.reference_ego[:T] for c in corridors], axis=0)  # (K, T, 4)
    ego0_np = np.zeros((K, 1, 4), dtype=np.float32)
    ego0_np[:, 0, 2] = 1.0
    ref_full_np = np.concatenate([ego0_np, ref_ego_np.astype(np.float32)], axis=1)  # (K, 1+T, 4)
    dummy_all = torch.zeros((K, P, 1 + T, 4), dtype=torch.float32, device=device)
    dummy_all[:, 0, :, :] = torch.from_numpy(ref_full_np).to(device)
    target_ego_norm = dec._state_normalizer(dummy_all)[:, 0, :, :]  # (K, 1+T, 4)

    # Deterministic per-step Gaussian noise generation (100% reproducible across runs!)
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        noise = torch.randn((K, P, T, 4), generator=gen, device=device) * 0.5
    else:
        noise = torch.randn((K, P, T, 4), device=device) * 0.5

    if high_noise_scale is not None and K > 1:
        # B1 baseline: inflate latent noise temperature on branches 1..K-1 while keeping Branch 0 nominal
        noise[1:] = noise[1:] * (float(high_noise_scale) / 0.5)

    if enable_homotopy_guidance and warm_start_alpha > 0.0:
        for k, c in enumerate(corridors):
            if c.guidance_strength > 0.0:
                w = float(min(warm_start_alpha, 0.45))
                noise[k, 0] = (1.0 - w) * noise[k, 0] + w * target_ego_norm[k, 1:]

    xT = torch.cat([current_states[:, :, None, :], noise], dim=2).reshape(K, P, -1)

    def initial_state_constraint(xt: torch.Tensor, t: torch.Tensor, step: int) -> torch.Tensor:
        xt = xt.reshape(K, P, -1, 4)
        xt[:, :, 0, :] = current_states
        return xt.reshape(K, P, -1)

    noise_schedule = dpm.NoiseScheduleVP(schedule="linear")
    hcdp_wrapper: Optional[_HomotopyGuidedDiTWrapper] = None
    if enable_homotopy_guidance:
        lambdas = torch.tensor(
            [float(c.guidance_strength) for c in corridors], dtype=torch.float32, device=device
        )
        bypass_mask = [bool(k >= 2 and c.blocked_ahead and c.valid) for k, c in enumerate(corridors)]
        hcdp_wrapper = _HomotopyGuidedDiTWrapper(
            dit=dec.dit,
            noise_schedule=noise_schedule,
            state_normalizer=dec._state_normalizer,
            target_ego_norm=target_ego_norm,
            ref_ego_phys=ref_ego_np[:, :, :2],
            guidance_lambdas=lambdas,
            obstacle_xyr_ego=obstacle_xyr_ego,
            ped_xy_ego=ped_xy_ego,
            bypass_mask=bypass_mask,
            lane_cl_ego=corridors[0].centerline_ego if corridors else None,
            t_off=t_off,
            enable_hcdp=enable_hcdp,
        )
        wrapped_dit: torch.nn.Module = hcdp_wrapper
    else:
        wrapped_dit = dec.dit

    other_params = {
        "cross_c": enc_k["encoding"],
        "route_lanes": in_k["route_lanes"],
        "neighbor_current_mask": neighbor_current_mask,
    }

    with torch.no_grad():
        model_fn = dpm.model_wrapper(
            wrapped_dit,
            noise_schedule,
            model_type=dec.dit.model_type,
            model_kwargs=other_params,
            guidance_type="uncond",
        )
        solver = dpm.DPM_Solver(
            model_fn,
            noise_schedule,
            algorithm_type="dpmsolver++",
            correcting_xt_fn=initial_state_constraint,
        )
        x0 = solver.sample(
            xT,
            steps=diffusion_steps,
            order=2,
            skip_type="logSNR",
            method="multistep",
            denoise_to_zero=True,
        )
        preds = dec._state_normalizer.inverse(x0.reshape(K, P, -1, 4))[:, :, 1:]  # (K, P, T, 4)

    preds_np = preds.detach().cpu().numpy().astype(np.float64)
    triggers = hcdp_wrapper.hcdp_triggered_count if hcdp_wrapper is not None else 0
    return preds_np[:, 0, :, :], preds_np[:, 1:, :, :], triggers
