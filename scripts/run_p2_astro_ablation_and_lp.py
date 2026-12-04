"""P2 (G4) Astrophysical Ablation & Nonparametric LP Feasibility Envelopes.

Uses all 45 archived gravityCU 512^3 simulations (PL, BT1, BT10, BT1_ms2, BT3_ms25
x L=25, 50, 128 h^-1 Mpc x 3 seeds) to quantify how duty cycle (f_duty), UV
luminosity scatter (sigma_UV), satellites, assembly bias, observational UVLF
uncertainties, and nonparametric Charnes-Cooper LP occupation envelopes affect
fixed-UVLF galaxy bias b_g(M_UV, z) and cosmology discrimination.

Key discipline:
  - Strict fixed-UVLF re-matching: for every (cosmology, f_duty, sigma_UV, f_sat),
    the mean M_UV(M_h) relation is re-inverted/re-fitted to reproduce the exact
    same Planck-18 observed UVLF within its observed magnitude support.
  - Built-in numerical checks verify linear-basis vs direct weighted CIC FFT
    (<1% discrepancy), Monte Carlo realizations, and G2 deterministic recovery.
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares, linprog
from scipy.special import ndtr, ndtri

from measure_g1_fixedlf_sham import (
    DELTA_C,
    H,
    bin_power_from_dk,
    build_cumulative_lf_curve,
    build_sigma_interpolator,
    cic_deposit_3d,
    compute_dk_deconv,
    growth_factor,
    halo_bias_tinker10_200m,
    measure_sample_bias,
)

MODELS: list[tuple[str, float | None, float | None]] = [
    ("PL", None, None),
    ("BT1", 1.0, 1.5),
    ("BT10", 10.0, 1.5),
    ("BT1_ms2", 1.0, 2.0),
    ("BT3_ms25", 3.0, 2.5),
]
BOXES = [25, 50, 128]
SEEDS = ["s1", "s2", "s3"]
MASS_BIN_DEX = 0.05

# Global worker cache populated once per process or passed cleanly via args
_SIG_INTERP_CACHE: dict[str, Any] = {}


def find_run_dir(run_id: str, search_dirs: list[Path]) -> Path | None:
    for d in search_dirs:
        p = d / run_id
        if (p / "summary.json").exists():
            return p
    return None


def agg_stats(vals: list[float | None]) -> dict[str, float | int | None]:
    arr = np.array([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "sem": None}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    sem = float(std / math.sqrt(arr.size)) if arr.size > 1 else None
    return {
        "n": int(arr.size),
        "mean": round(mean, 5),
        "std": round(std, 5),
        "sem": round(sem, 5) if sem is not None else None,
    }


def _extract_snapshot_basis_worker(task: tuple[str, int, str, str, float, str, str]) -> tuple[tuple[float, int, str, str], dict[str, Any]]:
    """Measure exact 0.05-dex mass-bin (N_b, b_lin_b) basis for one snapshot."""
    mod, L, sname, rp_str, z_t, z_tag, pl_pk_str = task
    rp = Path(rp_str)
    box_hmpc = float(L)
    box_mpc = box_hmpc / H
    vol_mpc3 = box_mpc**3
    k_edges_mpc = np.geomspace(2.0 * math.pi / box_mpc * 0.99, 2.0 * H, 11)

    hz = np.load(rp / f"snap_z{z_tag}_halos.npz")
    p128 = rp / f"snap_z{z_tag}_deltam128.npy"
    p256 = rp / f"snap_z{z_tag}_deltam256.npy"
    dm = np.load(p128 if p128.exists() else p256)
    mesh_grid = int(dm.shape[0])
    m_part = float(hz["m_particle_msun"])
    m200m = np.asarray(hz["m200m_msun"], dtype=np.float64)
    com = np.asarray(hz["com_mpc"], dtype=np.float64)

    comp_mask = m200m >= (100.0 * m_part)
    m_comp = m200m[comp_mask]
    com_comp = com[comp_mask]
    lm_comp = np.log10(np.maximum(m_comp, 1.0))

    dk_m, kmag, mult = compute_dk_deconv(dm, box_mpc, 1)
    k_mm_mpc, p_mm, modes_mm = bin_power_from_dk(dk_m, None, kmag, mult, box_mpc, k_edges_mpc)
    k_mm_h = k_mm_mpc / H
    del dm

    lin_hi = 0.16 if box_hmpc >= 100.0 else (0.30 if box_hmpc >= 45.0 else 0.55)
    sel_lin = np.isfinite(p_mm) & np.isfinite(k_mm_h) & (modes_mm > 0) & (k_mm_h <= lin_hi)
    if not np.any(sel_lin):
        valid = np.where(np.isfinite(p_mm) & (modes_mm > 0))[0]
        sel_lin = valid[:2]

    lm_comp_floor = math.log10(100.0 * m_part)
    b0 = math.floor(lm_comp_floor / MASS_BIN_DEX) * MASS_BIN_DEX
    b_max = math.ceil(float(np.max(lm_comp)) / MASS_BIN_DEX) * MASS_BIN_DEX + MASS_BIN_DEX if lm_comp.size > 0 else b0 + MASS_BIN_DEX
    edges = np.arange(b0, b_max + 1e-9, MASS_BIN_DEX)
    n_bins = len(edges) - 1

    counts = np.zeros(n_bins, dtype=np.int64)
    sum_m = np.zeros(n_bins, dtype=np.float64)
    b_lin = np.full(n_bins, np.nan, dtype=np.float64)

    bin_idx = np.floor((lm_comp - b0) / MASS_BIN_DEX).astype(np.int64)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    for b in range(n_bins):
        mask_b = bin_idx == b
        cnt = int(np.sum(mask_b))
        if cnt == 0:
            continue
        counts[b] = cnt
        sum_m[b] = float(np.sum(m_comp[mask_b]))
        delta_g = cic_deposit_3d(com_comp[mask_b], box_mpc, mesh_grid)
        dk_g, _, _ = compute_dk_deconv(delta_g, box_mpc, 1)
        _, p_gm, _ = bin_power_from_dk(dk_g, dk_m, kmag, mult, box_mpc, k_edges_mpc)
        b_of_k = p_gm / p_mm
        w = modes_mm[sel_lin]
        b_lin[b] = float(np.sum(w * b_of_k[sel_lin]) / np.sum(w))

    return (z_t, L, sname, mod), {
        "m_comp_log10": lm_comp_floor,
        "vol_mpc3": vol_mpc3,
        "edges": edges,
        "m_mid": 0.5 * (edges[:-1] + edges[1:]),
        "counts": counts,
        "n_h": counts.astype(np.float64) / vol_mpc3,
        "b_lin": b_lin,
        "sum_m": sum_m,
    }


def eval_bias_from_weights(basis: dict[str, Any], weights_per_halo: np.ndarray) -> float | None:
    """Exact linear-basis bias estimator given mean occupation weight q_b >= 0 per 0.05-dex bin."""
    n_h = basis["n_h"]
    b_lin = basis["b_lin"]
    valid = (n_h > 0.0) & np.isfinite(b_lin) & (weights_per_halo > 0.0)
    if not np.any(valid):
        return None
    w_tot = n_h[valid] * weights_per_halo[valid]
    denom = float(np.sum(w_tot))
    if denom <= 0.0:
        return None
    return float(np.sum(w_tot * b_lin[valid]) / denom)


def duty_curve(m_mid: np.ndarray, mode: str, f_const: float = 1.0) -> np.ndarray:
    """Evaluate f_duty(M) across log10(M/Msun) bin centers."""
    if mode == "const":
        return np.full_like(m_mid, float(f_const), dtype=np.float64)
    if mode == "lowM_suppress":
        # Smooth suppression in low-mass halos (< 10^10 Msun)
        return 1.0 / (1.0 + 10.0 ** (10.0 - m_mid))
    if mode == "bursty_lowM":
        # High stochastic duty in dwarfs, rising smoothly toward massive systems? No:
        # burster dwarf scenario: lower duty cycle in massive quiescent halos or vice versa;
        # specifically f_duty = 0.2 + 0.8 * exp(-(M / 10^11)^0.5) drops at high mass!
        return np.clip(0.2 + 0.8 * np.exp(-(10.0 ** (0.5 * (m_mid - 11.0)))), 0.05, 1.0)
    raise ValueError(f"Unknown duty mode: {mode}")


def sigma_curve(m_mid: np.ndarray, mode: str, sig_const: float = 0.0) -> np.ndarray:
    if mode == "const":
        return np.full_like(m_mid, float(sig_const), dtype=np.float64)
    if mode == "mass_dep":
        # Larger bursty scatter in low-mass halos, tighter in massive halos
        return np.clip(0.4 + 0.3 * (11.0 - m_mid), 0.3, 1.2)
    raise ValueError(f"Unknown sigma mode: {mode}")


def solve_deterministic_sham(
    n_h: np.ndarray,
    m_mid: np.ndarray,
    f_duty_arr: np.ndarray,
    n_obs_cum_at_target: float,
) -> tuple[np.ndarray, float | None, bool]:
    """Exact cumulative inversion at sigma_UV=0 using linear fractional occupation in the threshold bin."""
    eff_n = n_h * f_duty_arr
    tot_cap = float(np.sum(eff_n))
    if n_obs_cum_at_target <= 0.0 or n_obs_cum_at_target > tot_cap * (1.0 + 1e-12):
        return np.zeros_like(n_h), None, False

    w_occ = np.zeros_like(n_h, dtype=np.float64)
    rem = float(n_obs_cum_at_target)
    thresh_logm = float(m_mid[-1])
    for b in range(len(n_h) - 1, -1, -1):
        avail = float(eff_n[b])
        if avail <= 0.0:
            continue
        if rem >= avail:
            w_occ[b] = f_duty_arr[b]
            rem -= avail
            thresh_logm = float(m_mid[b])
            if rem <= 1e-15 * n_obs_cum_at_target:
                break
        else:
            frac = rem / avail
            w_occ[b] = f_duty_arr[b] * frac
            thresh_logm = float(m_mid[b])
            rem = 0.0
            break
    return w_occ, thresh_logm, True


def fit_rematched_muv_of_m(
    n_h: np.ndarray,
    m_mid: np.ndarray,
    f_duty_arr: np.ndarray,
    sig_arr: np.ndarray,
    bins_obs: list[dict[str, Any]],
    m_lf_grid: np.ndarray,
    n_lf_cum: np.ndarray,
    *,
    m_comp_floor: float,
    sat_n_mean: np.ndarray | None = None,
) -> dict[str, Any]:
    """Strictly fit monotonic mean M_UV(M_h) so convolved LF (+ satellites) matches observed UVLF."""
    bs = sorted(bins_obs, key=lambda r: float(r["MUV"]))
    bin_lo = np.array([float(b["MUV"]) - 0.5 * float(b["width"]) for b in bs], dtype=np.float64)
    bin_hi = np.array([float(b["MUV"]) + 0.5 * float(b["width"]) for b in bs], dtype=np.float64)
    phi_obs = np.array([float(b["phi"]) for b in bs], dtype=np.float64)
    widths = np.array([float(b["width"]) for b in bs], dtype=np.float64)
    n_bin_obs = phi_obs * widths

    # Target cumulative checkpoints spanning observed support
    m_sup_bright = float(bin_lo[0])
    m_sup_faint = float(bin_hi[-1])
    m_chk = np.linspace(m_sup_bright + 0.25, m_sup_faint, min(14, len(bs) + 2))
    n_chk_obs = np.interp(m_chk, m_lf_grid, n_lf_cum)

    eff_n = n_h * f_duty_arr + (0.0 if sat_n_mean is None else sat_n_mean)
    cap_tot = float(np.sum(eff_n))
    max_obs = float(n_chk_obs[-1])
    if cap_tot <= max_obs * 0.995:
        # Even matching the full observed support is impossible if capacity is below faintest target,
        # unless we restrict targets; still fit on feasible checkpoints, and mark per-threshold feasibility later.
        pass

    pos_m = n_h > 0.0
    if not np.any(pos_m):
        return {"ok": False}

    m_lo_k = float(m_mid[pos_m][0]) - 0.05
    m_hi_k = float(m_mid[pos_m][-1]) + 0.05
    n_knots = 12
    m_knots = np.linspace(m_lo_k, m_hi_k, n_knots)

    # Initial guess from sigma_UV=0 cumulative SHAM at knot masses
    cum_eff = np.cumsum((n_h * f_duty_arr + (0.0 if sat_n_mean is None else sat_n_mean))[::-1])[::-1]
    muv_init = np.interp(
        np.clip(np.interp(m_knots, m_mid, cum_eff), n_lf_cum[1] if len(n_lf_cum) > 1 else 1e-8, n_lf_cum[-1]),
        n_lf_cum,
        m_lf_grid,
    )
    # Parameterize M_UV(m_knots) via rightmost value p0 = M_UV(m_hi_k) and strictly positive steps exp(s_k)
    # going leftward (brighter as M increases -> negative step in M_UV, so M_UV increases monotonically leftward).
    p0_init = float(np.clip(muv_init[-1], -25.0, -14.0))
    diffs = np.maximum(np.diff(muv_init[::-1]), 0.08)  # positive increments going from high mass to low mass
    s_init = np.log(diffs)
    theta0 = np.concatenate([[p0_init], s_init])
    lb = np.concatenate([[-26.0], np.full(n_knots - 1, math.log(0.02))])
    ub = np.concatenate([[-12.0], np.full(n_knots - 1, math.log(4.5))])
    theta0 = np.clip(theta0, lb + 1e-4, ub - 1e-4)

    eff_cen = n_h * f_duty_arr
    eff_sat = np.zeros_like(n_h) if sat_n_mean is None else sat_n_mean
    # Satellites share the same M_UV(M_h) shape shifted fainter by +0.8 mag or assigned to same host bin?
    # Better: assign satellites by an independent faint shift delta_M_sat = +0.5 mag or match combined n_eff;
    # here keep same conditional distribution for satellites or shifted by +0.5 mag so centrals dominate bright end!
    sig_eff = np.maximum(sig_arr, 1e-3)

    def unpack_muv(theta: np.ndarray) -> np.ndarray:
        inc = np.exp(theta[1:])
        rev = np.empty(n_knots, dtype=np.float64)
        rev[0] = theta[0]
        rev[1:] = theta[0] + np.cumsum(inc)
        muv_k = rev[::-1]
        return np.interp(m_mid, m_knots, muv_k)

    # Weights emphasize valid checkpoints within capacity
    chk_valid = n_chk_obs <= cap_tot * 0.995
    if not np.any(chk_valid):
        return {"ok": False, "reason": "capacity_below_brightest_checkpoint"}

    # Combine cumulative checkpoints and differential bins where achievable
    bin_cum_top = np.interp(bin_hi, m_lf_grid, n_lf_cum)
    bin_valid = bin_cum_top <= cap_tot * 0.995

    def residuals(theta: np.ndarray) -> np.ndarray:
        muv_m = unpack_muv(theta)
        # Cumulative predictions at m_chk
        z_chk = (m_chk[:, None] - muv_m[None, :]) / sig_eff[None, :]
        p_chk = ndtr(z_chk)
        if sat_n_mean is not None:
            z_chk_sat = (m_chk[:, None] - (muv_m[None, :] + 0.5)) / sig_eff[None, :]
            n_chk_pred = p_chk @ eff_cen + ndtr(z_chk_sat) @ eff_sat
        else:
            n_chk_pred = p_chk @ eff_cen
        r_chk = np.log((np.maximum(n_chk_pred[chk_valid], 1e-12)) / np.maximum(n_chk_obs[chk_valid], 1e-12))

        if np.any(bin_valid):
            z_hi = (bin_hi[bin_valid, None] - muv_m[None, :]) / sig_eff[None, :]
            z_lo = (bin_lo[bin_valid, None] - muv_m[None, :]) / sig_eff[None, :]
            p_bin = ndtr(z_hi) - ndtr(z_lo)
            if sat_n_mean is not None:
                z_hi_s = (bin_hi[bin_valid, None] - (muv_m[None, :] + 0.5)) / sig_eff[None, :]
                z_lo_s = (bin_lo[bin_valid, None] - (muv_m[None, :] + 0.5)) / sig_eff[None, :]
                n_bin_pred = p_bin @ eff_cen + (ndtr(z_hi_s) - ndtr(z_lo_s)) @ eff_sat
            else:
                n_bin_pred = p_bin @ eff_cen
            r_bin = 0.6 * np.log(np.maximum(n_bin_pred, 1e-12) / np.maximum(n_bin_obs[bin_valid], 1e-12))
        else:
            r_bin = np.empty(0, dtype=np.float64)

        # Mild smoothness regularizer on log step sizes
        r_smooth = 0.02 * np.diff(theta[1:])
        return np.concatenate([r_chk, r_bin, r_smooth])

    res = least_squares(residuals, theta0, bounds=(lb, ub), method="trf", ftol=1e-7, xtol=1e-7, max_nfev=250)
    muv_m = unpack_muv(res.x)

    # Compute fit diagnostics
    z_chk = (m_chk[:, None] - muv_m[None, :]) / sig_eff[None, :]
    n_chk_pred = ndtr(z_chk) @ eff_cen
    if sat_n_mean is not None:
        n_chk_pred = n_chk_pred + ndtr((m_chk[:, None] - (muv_m[None, :] + 0.5)) / sig_eff[None, :]) @ eff_sat
    rel_err = np.abs(n_chk_pred[chk_valid] - n_chk_obs[chk_valid]) / np.maximum(n_chk_obs[chk_valid], 1e-12)

    z_hi = (bin_hi[:, None] - muv_m[None, :]) / sig_eff[None, :]
    z_lo = (bin_lo[:, None] - muv_m[None, :]) / sig_eff[None, :]
    n_bin_pred = (ndtr(z_hi) - ndtr(z_lo)) @ eff_cen
    if sat_n_mean is not None:
        n_bin_pred += (ndtr((bin_hi[:, None] - (muv_m[None, :] + 0.5)) / sig_eff[None, :]) - ndtr((bin_lo[:, None] - (muv_m[None, :] + 0.5)) / sig_eff[None, :])) @ eff_sat
    phi_ratio = (n_bin_pred[bin_valid] / np.maximum(n_bin_obs[bin_valid], 1e-12)) if np.any(bin_valid) else np.array([np.nan])

    return {
        "ok": True,
        "muv_m": muv_m,
        "sig_eff": sig_eff,
        "eff_cen": eff_cen,
        "eff_sat": eff_sat,
        "cap_tot": cap_tot,
        "max_rel_err_ncum": float(np.max(rel_err)),
        "median_phi_ratio": float(np.median(phi_ratio)),
        "m_comp_floor": m_comp_floor,
    }


def eval_threshold_from_rematched(
    fit_res: dict[str, Any],
    basis: dict[str, Any],
    m_uv_th: float,
    n_obs_cum_th: float,
) -> dict[str, Any]:
    """Evaluate galaxy bias and Eddington resolution-floor leakage at M_UV < m_uv_th."""
    if not fit_res.get("ok", False):
        return {"feasible": False, "b_lin": None}
    if n_obs_cum_th <= 0.0 or n_obs_cum_th > fit_res["cap_tot"] * 0.995:
        return {"feasible": False, "b_lin": None}

    p_cen = ndtr((m_uv_th - fit_res["muv_m"]) / fit_res["sig_eff"])
    w_cen = fit_res["eff_cen"] * p_cen
    if np.any(fit_res["eff_sat"] > 0.0):
        p_sat = ndtr((m_uv_th - (fit_res["muv_m"] + 0.5)) / fit_res["sig_eff"])
        w_tot_dens = w_cen + fit_res["eff_sat"] * p_sat
    else:
        w_tot_dens = w_cen

    # Convert back to per-halo occupation weight for eval_bias_from_weights
    n_h = basis["n_h"]
    w_per_halo = np.where(n_h > 0.0, w_tot_dens / np.maximum(n_h, 1e-30), 0.0)
    b_lin = eval_bias_from_weights(basis, w_per_halo)
    n_pred = float(np.sum(w_tot_dens))
    near_floor = basis["m_mid"] <= (fit_res["m_comp_floor"] + 0.15)
    leak_frac = float(np.sum(w_tot_dens[near_floor]) / max(n_pred, 1e-30))
    return {
        "feasible": b_lin is not None,
        "b_lin": b_lin,
        "rel_ncum_err": float(abs(n_pred - n_obs_cum_th) / max(n_obs_cum_th, 1e-30)),
        "boundary_leak_frac": leak_frac,
        "w_per_halo": w_per_halo,
    }


def isotonic_increasing_pava(y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pool-Adjacent-Violators Algorithm enforcing non-decreasing b_h(M) on pooled 3-seed bins."""
    blocks: list[list[float]] = []
    for yi, wi in zip(y, weights):
        w_eff = max(float(wi), 1e-12)
        blocks.append([float(yi) * w_eff, w_eff, 1])
        while len(blocks) >= 2:
            m1 = blocks[-2][0] / blocks[-2][1]
            m2 = blocks[-1][0] / blocks[-1][1]
            if m1 > m2 + 1e-12:
                b2 = blocks.pop()
                blocks[-1][0] += b2[0]
                blocks[-1][1] += b2[1]
                blocks[-1][2] += b2[2]
            else:
                break
    out = np.empty_like(y, dtype=np.float64)
    idx = 0
    for s_val, s_w, cnt in blocks:
        val = s_val / s_w
        out[idx : idx + cnt] = val
        idx += cnt
    return out


def build_lp_table_from_bases(
    bases_per_seed: list[dict[str, Any]],
    m_min_cut: float,
    m_max_cut: float | None = None,
    *,
    target_dex: float = 0.15,
    min_pooled_count: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build pooled 3-seed (m_mid, n_h, b_raw, b_sem, b_pava, counts) table for LP."""
    # Common log10M grid across seeds
    m_lo = max(m_min_cut, max(b["m_comp_log10"] for b in bases_per_seed))
    m_hi = max(float(b["edges"][-1]) for b in bases_per_seed)
    if m_max_cut is not None:
        m_hi = min(m_hi, m_max_cut)

    # First aggregate per seed on fine 0.05-dex grid
    fine_edges = np.arange(math.floor(m_lo / MASS_BIN_DEX) * MASS_BIN_DEX, m_hi + 1e-9, MASS_BIN_DEX)
    if len(fine_edges) < 2:
        return (np.empty(0),) * 6

    step_bins = max(1, int(round(target_dex / MASS_BIN_DEX)))
    n_f = len(fine_edges) - 1

    # Helper to extract per-seed (N, b_lin) in fine bin center
    seed_fine_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for bs in bases_per_seed:
        n_arr = np.zeros(n_f, dtype=np.float64)
        b_arr = np.full(n_f, np.nan, dtype=np.float64)
        c_arr = np.zeros(n_f, dtype=np.int64)
        b_edges = bs["edges"]
        b_cnts = bs["counts"]
        b_bl = bs["b_lin"]
        for i in range(len(b_cnts)):
            mc = 0.5 * (b_edges[i] + b_edges[i + 1])
            if mc < m_lo - 1e-9 or mc >= m_hi - 1e-9:
                continue
            j = int(round((b_edges[i] - fine_edges[0]) / MASS_BIN_DEX))
            if 0 <= j < n_f and b_cnts[i] > 0:
                c_arr[j] = b_cnts[i]
                n_arr[j] = bs["n_h"][i]
                b_arr[j] = b_bl[i]
        seed_fine_data.append((c_arr, n_arr, b_arr, bs["vol_mpc3"]))

    # Group fine bins from bright (high M) down or faint up?
    # Top-down grouping ensures the brightest massive tail always gets >= min_pooled_count!
    groups_idx: list[list[int]] = []
    cur: list[int] = []
    cur_cnt = 0
    for j in range(n_f - 1, -1, -1):
        tot_j = sum(int(sd[0][j]) for sd in seed_fine_data)
        cur.append(j)
        cur_cnt += tot_j
        if len(cur) >= step_bins and cur_cnt >= min_pooled_count:
            groups_idx.append(sorted(cur))
            cur = []
            cur_cnt = 0
    if cur:
        if groups_idx and cur_cnt < min_pooled_count:
            groups_idx[-1] = sorted(groups_idx[-1] + cur)
        elif cur_cnt > 0:
            groups_idx.append(sorted(cur))

    groups_idx = sorted(groups_idx, key=lambda g: g[0])
    m_list, n_list, br_list, bsem_list, cnt_list = [], [], [], [], []
    for grp in groups_idx:
        seed_ns = []
        seed_bs = []
        tot_cnt = 0
        for c_arr, n_arr, b_arr, _vol in seed_fine_data:
            sub_n = n_arr[grp]
            sub_b = b_arr[grp]
            sub_c = c_arr[grp]
            tot_cnt += int(np.sum(sub_c))
            n_sum = float(np.sum(sub_n))
            seed_ns.append(n_sum)
            valid = (sub_n > 0.0) & np.isfinite(sub_b)
            if np.any(valid):
                seed_bs.append(float(np.sum(sub_n[valid] * sub_b[valid]) / np.sum(sub_n[valid])))
        if tot_cnt == 0 or not seed_bs:
            continue
        b_arr_s = np.asarray(seed_bs, dtype=np.float64)
        b_mean = float(np.mean(b_arr_s))
        b_sem = float(np.std(b_arr_s, ddof=1) / math.sqrt(b_arr_s.size)) if b_arr_s.size > 1 else 0.0
        m_list.append(0.5 * (fine_edges[grp[0]] + fine_edges[grp[-1] + 1]))
        n_list.append(float(np.mean(seed_ns)))
        br_list.append(b_mean)
        bsem_list.append(b_sem)
        cnt_list.append(tot_cnt)

    if not m_list:
        return (np.empty(0),) * 6
    m_out = np.asarray(m_list, dtype=np.float64)
    n_out = np.asarray(n_list, dtype=np.float64)
    br_out = np.asarray(br_list, dtype=np.float64)
    bsem_out = np.asarray(bsem_list, dtype=np.float64)
    cnt_out = np.asarray(cnt_list, dtype=np.int64)
    # Weight PAVA by inverse variance (capped) or total halo count
    bp_out = isotonic_increasing_pava(br_out, np.maximum(cnt_out.astype(np.float64), 1.0))
    return m_out, n_out, br_out, bsem_out, bp_out, cnt_out


def stitch_3box_bases(
    b25_seeds: list[dict[str, Any]],
    b50_seeds: list[dict[str, Any]],
    b128_seeds: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build per-seed 3-box stitched fine 0.05-dex basis + boundary continuity diagnostics."""
    m50_floor = max(b["m_comp_log10"] for b in b50_seeds)
    m128_floor = max(b["m_comp_log10"] for b in b128_seeds)
    # Snap cuts cleanly onto 0.05-dex bin boundaries
    cut_25_50 = math.ceil(m50_floor / MASS_BIN_DEX - 1e-6) * MASS_BIN_DEX
    cut_50_128 = math.ceil(m128_floor / MASS_BIN_DEX - 1e-6) * MASS_BIN_DEX

    stitched: list[dict[str, Any]] = []
    # Continuity diagnostics at boundaries (within [cut - 0.15, cut + 0.15] vs [cut, cut + 0.25])
    diag_25_50 = {"n_ratio_25_over_50": [], "b_ratio_25_over_50": []}
    diag_50_128 = {"n_ratio_50_over_128": [], "b_ratio_50_over_128": []}

    for s_idx in range(min(len(b25_seeds), len(b50_seeds), len(b128_seeds))):
        b25, b50, b128 = b25_seeds[s_idx], b50_seeds[s_idx], b128_seeds[s_idx]
        m_lo = b25["edges"][0]
        m_hi = max(b25["edges"][-1], b50["edges"][-1], b128["edges"][-1])
        edges = np.arange(m_lo, m_hi + 1e-9, MASS_BIN_DEX)
        m_mid = 0.5 * (edges[:-1] + edges[1:])
        n_b = len(m_mid)
        n_h = np.zeros(n_b, dtype=np.float64)
        b_lin = np.full(n_b, np.nan, dtype=np.float64)
        counts = np.zeros(n_b, dtype=np.int64)
        sum_m = np.zeros(n_b, dtype=np.float64)

        def fill_range(src: dict[str, Any], lo_m: float, hi_m: float | None) -> None:
            for i, mc in enumerate(src["m_mid"]):
                if mc < lo_m - 1e-9 or (hi_m is not None and mc >= hi_m - 1e-9):
                    continue
                j = int(round((src["edges"][i] - edges[0]) / MASS_BIN_DEX))
                if 0 <= j < n_b:
                    n_h[j] = src["n_h"][i]
                    b_lin[j] = src["b_lin"][i]
                    counts[j] = src["counts"][i]
                    sum_m[j] = src["sum_m"][i]

        fill_range(b25, -1e9, cut_25_50)
        fill_range(b50, cut_25_50, cut_50_128)
        fill_range(b128, cut_50_128, None)

        stitched.append(
            {
                "m_comp_log10": b25["m_comp_log10"],
                "vol_mpc3": 1.0,  # pseudo volume for stitched basis (counts remain raw from source box)
                "edges": edges,
                "m_mid": m_mid,
                "counts": counts,
                "n_h": n_h,
                "b_lin": b_lin,
                "sum_m": sum_m,
            }
        )

        # Boundary overlap ratios in [cut, cut + 0.25]
        def overlap_ratios(src_lo: dict[str, Any], src_hi: dict[str, Any], c_cut: float) -> tuple[float | None, float | None]:
            w_lo, w_hi = c_cut, c_cut + 0.25
            m1 = (src_lo["m_mid"] >= w_lo - 1e-6) & (src_lo["m_mid"] <= w_hi + 1e-6) & np.isfinite(src_lo["b_lin"])
            m2 = (src_hi["m_mid"] >= w_lo - 1e-6) & (src_hi["m_mid"] <= w_hi + 1e-6) & np.isfinite(src_hi["b_lin"])
            if not (np.any(m1) and np.any(m2)):
                return None, None
            n1 = float(np.sum(src_lo["n_h"][m1]))
            n2 = float(np.sum(src_hi["n_h"][m2]))
            if n1 <= 0.0 or n2 <= 0.0:
                return None, None
            b1 = float(np.sum(src_lo["n_h"][m1] * src_lo["b_lin"][m1]) / n1)
            b2 = float(np.sum(src_hi["n_h"][m2] * src_hi["b_lin"][m2]) / n2)
            return n1 / n2, b1 / b2 if b2 > 0 else None

        r25n, r25b = overlap_ratios(b25, b50, cut_25_50)
        if r25n is not None:
            diag_25_50["n_ratio_25_over_50"].append(r25n)
        if r25b is not None:
            diag_25_50["b_ratio_25_over_50"].append(r25b)
        r50n, r50b = overlap_ratios(b50, b128, cut_50_128)
        if r50n is not None:
            diag_50_128["n_ratio_50_over_128"].append(r50n)
        if r50b is not None:
            diag_50_128["b_ratio_50_over_128"].append(r50b)

    diag = {
        "cut_25_50_logM": round(cut_25_50, 3),
        "cut_50_128_logM": round(cut_50_128, 3),
        "n_ratio_25_over_50": agg_stats(diag_25_50["n_ratio_25_over_50"]),
        "b_ratio_25_over_50": agg_stats(diag_25_50["b_ratio_25_over_50"]),
        "n_ratio_50_over_128": agg_stats(diag_50_128["n_ratio_50_over_128"]),
        "b_ratio_50_over_128": agg_stats(diag_50_128["b_ratio_50_over_128"]),
    }
    return stitched, diag


def build_lp_table_stitched(
    b25_seeds: list[dict[str, Any]],
    b50_seeds: list[dict[str, Any]],
    b128_seeds: list[dict[str, Any]],
    m_min_cut: float,
    *,
    target_dex: float = 0.15,
    min_pooled_count: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pool 3-seed LP table from stitched 3-box basis without re-sampling box boundaries."""
    stitched, _ = stitch_3box_bases(b25_seeds, b50_seeds, b128_seeds)
    return build_lp_table_from_bases(stitched, m_min_cut, None, target_dex=target_dex, min_pooled_count=min_pooled_count)


def solve_single_threshold_lp_cc(
    n_halo: np.ndarray,
    b_halo: np.ndarray,
    n_lo: float,
    n_hi: float,
    *,
    q_max_vec: np.ndarray | float = 1.0,
    monotonic: bool = False,
) -> dict[str, Any]:
    """Charnes-Cooper single-threshold LP supporting [n_lo, n_hi], q_max(M), and monotonicity."""
    n_arr = np.asarray(n_halo, dtype=np.float64)
    b_arr = np.asarray(b_halo, dtype=np.float64)
    n_m = n_arr.size
    if n_m == 0:
        return {"feasible": False, "b_min": None, "b_max": None}
    q_max_arr = np.full(n_m, float(q_max_vec)) if np.ndim(q_max_vec) == 0 else np.asarray(q_max_vec, dtype=np.float64)
    cap = float(np.sum(n_arr * q_max_arr))
    if n_hi <= 0.0 or n_lo > cap * (1.0 + 1e-12):
        return {"feasible": False, "b_min": None, "b_max": None, "capacity": cap}
    n_hi_eff = min(float(n_hi), cap)
    n_lo_eff = max(0.0, min(float(n_lo), n_hi_eff))
    if n_hi_eff <= 0.0:
        return {"feasible": False, "b_min": None, "b_max": None, "capacity": cap}

    scale = max(cap, n_hi_eff, 1e-30)
    n_sc = n_arr / scale
    lo_sc = n_lo_eff / scale
    hi_sc = n_hi_eff / scale
    t_min = 1.0 / max(hi_sc, 1e-30)
    t_max = (1.0 / max(lo_sc, 1e-30)) if lo_sc > 0.0 else None

    # Variables: [y_0 .. y_{M-1}, t] where y_i = t * q_i
    n_vars = n_m + 1
    t_col = n_m
    c_vec = np.zeros(n_vars, dtype=np.float64)
    c_vec[:n_m] = n_sc * b_arr

    A_eq = np.zeros((1, n_vars), dtype=np.float64)
    A_eq[0, :n_m] = n_sc
    b_eq = np.array([1.0], dtype=np.float64)

    rows_ub = []
    # y_i - q_max_i * t <= 0
    for i in range(n_m):
        r = np.zeros(n_vars, dtype=np.float64)
        r[i] = 1.0
        r[t_col] = -q_max_arr[i]
        rows_ub.append(r)
    if monotonic and n_m > 1:
        # Non-decreasing occupation with mass: y_i - y_{i+1} <= 0
        for i in range(n_m - 1):
            r = np.zeros(n_vars, dtype=np.float64)
            r[i] = 1.0
            r[i + 1] = -1.0
            rows_ub.append(r)

    A_ub = np.vstack(rows_ub)
    b_ub = np.zeros(A_ub.shape[0], dtype=np.float64)
    bounds = [(0.0, None)] * n_m + [(t_min, t_max)]

    opts = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
    res_min = linprog(c=c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=opts)
    res_max = linprog(c=-c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=opts)
    if (not res_min.success) or (not res_max.success):
        return {"feasible": False, "b_min": None, "b_max": None, "capacity": cap}
    return {"feasible": True, "b_min": float(res_min.fun), "b_max": float(-res_max.fun), "capacity": cap}


def solve_multibin_lp_cc(
    n_halo: np.ndarray,
    b_halo: np.ndarray,
    n_gal_lo: np.ndarray,
    n_gal_hi: np.ndarray,
    target_bins: list[int],
    *,
    q_max_vec: np.ndarray | float = 1.0,
    cumulative_monotonic: bool = False,
) -> dict[str, Any]:
    """Charnes-Cooper LP over J disjoint UVLF bins (bright->faint) evaluating union of target_bins.

    If cumulative_monotonic=True, enforces sum_{j<=k} q_{i,j} <= sum_{j<=k} q_{i+1,j}
    for every brightness prefix k = 0..J-1 (monotonicity of cumulative luminosity occupation).
    """
    n_arr = np.asarray(n_halo, dtype=np.float64)
    b_arr = np.asarray(b_halo, dtype=np.float64)
    lo_arr = np.asarray(n_gal_lo, dtype=np.float64)
    hi_arr = np.asarray(n_gal_hi, dtype=np.float64)
    n_m = n_arr.size
    n_j = lo_arr.size
    if n_m == 0 or n_j == 0 or not target_bins:
        return {"feasible": False, "b_min": None, "b_max": None}

    q_max_arr = np.full(n_m, float(q_max_vec)) if np.ndim(q_max_vec) == 0 else np.asarray(q_max_vec, dtype=np.float64)
    cap = float(np.sum(n_arr * q_max_arr))
    if float(np.sum(lo_arr)) > cap * (1.0 + 1e-12) or float(np.sum(hi_arr[target_bins])) <= 0.0:
        return {"feasible": False, "b_min": None, "b_max": None, "capacity": cap}

    scale = max(cap, float(np.sum(hi_arr)), 1e-30)
    n_sc = n_arr / scale
    lo_sc = np.maximum(lo_arr / scale, 0.0)
    hi_sc = np.maximum(hi_arr / scale, 0.0)
    t_min = 1.0 / max(float(np.sum(hi_sc[target_bins])), 1e-30)
    t_sum_lo = float(np.sum(lo_sc[target_bins]))
    t_max = (1.0 / t_sum_lo) if t_sum_lo > 0.0 else None

    n_vars = n_m * n_j + 1
    t_col = n_m * n_j

    def _y_idx(i: int, j: int) -> int:
        return j * n_m + i

    c_vec = np.zeros(n_vars, dtype=np.float64)
    A_eq = np.zeros((1, n_vars), dtype=np.float64)
    for j in target_bins:
        for i in range(n_m):
            idx = _y_idx(i, j)
            c_vec[idx] = n_sc[i] * b_arr[i]
            A_eq[0, idx] = n_sc[i]
    b_eq = np.array([1.0], dtype=np.float64)

    n_ub = n_m + 2 * n_j + (n_j * max(0, n_m - 1) if cumulative_monotonic else 0)
    A_ub = np.zeros((n_ub, n_vars), dtype=np.float64)
    b_ub = np.zeros(n_ub, dtype=np.float64)

    row = 0
    for i in range(n_m):
        for j in range(n_j):
            A_ub[row, _y_idx(i, j)] = 1.0
        A_ub[row, t_col] = -q_max_arr[i]
        row += 1

    for j in range(n_j):
        for i in range(n_m):
            A_ub[row, _y_idx(i, j)] = n_sc[i]
            A_ub[row + 1, _y_idx(i, j)] = -n_sc[i]
        A_ub[row, t_col] = -hi_sc[j]
        A_ub[row + 1, t_col] = lo_sc[j]
        row += 2

    if cumulative_monotonic and n_m > 1:
        for k in range(n_j):
            for i in range(n_m - 1):
                for j in range(k + 1):
                    A_ub[row, _y_idx(i, j)] = 1.0
                    A_ub[row, _y_idx(i + 1, j)] = -1.0
                row += 1

    bounds = [(0.0, None)] * (n_m * n_j) + [(t_min, t_max)]
    opts = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
    res_min = linprog(c=c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=opts)
    res_max = linprog(c=-c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=opts)
    if (not res_min.success) or (not res_max.success):
        return {"feasible": False, "b_min": None, "b_max": None, "capacity": cap}
    return {"feasible": True, "b_min": float(res_min.fun), "b_max": float(-res_max.fun), "capacity": cap}


def weighted_cic_deposit_3d(pos: np.ndarray, weights: np.ndarray, box: float, n_grid: int) -> np.ndarray:
    """Chunked 3D CIC density contrast with per-halo weights w_i >= 0."""
    grid = np.zeros((n_grid, n_grid, n_grid), dtype=np.float32)
    inv_dx = float(n_grid) / box
    n_tot = pos.shape[0]
    chunk = 1_000_000
    w_arr = np.asarray(weights, dtype=np.float32)
    for i0 in range(0, n_tot, chunk):
        i1 = min(n_tot, i0 + chunk)
        p = np.mod(pos[i0:i1] * inv_dx, float(n_grid))
        idx0 = np.floor(p).astype(np.int32)
        f = (p - idx0).astype(np.float32)
        idx1 = (idx0 + 1) % n_grid
        w_c = w_arr[i0:i1]
        for ox in (0, 1):
            wx = w_c * (f[:, 0] if ox else (1.0 - f[:, 0]))
            ix = idx1[:, 0] if ox else idx0[:, 0]
            for oy in (0, 1):
                wy = wx * (f[:, 1] if oy else (1.0 - f[:, 1]))
                iy = idx1[:, 1] if oy else idx0[:, 1]
                for oz in (0, 1):
                    wxyz = wy * (f[:, 2] if oz else (1.0 - f[:, 2]))
                    iz = idx1[:, 2] if oz else idx0[:, 2]
                    np.add.at(grid, (ix, iy, iz), wxyz)
    mean_c = float(np.mean(grid, dtype=np.float64))
    if mean_c <= 0.0:
        return grid
    grid /= np.float32(mean_c)
    grid -= np.float32(1.0)
    return grid


def direct_weighted_bias(pos: np.ndarray, weights: np.ndarray, dm_grid: np.ndarray, box_hmpc: float, workers: int = 4) -> float | None:
    box_mpc = box_hmpc / H
    mesh_grid = int(dm_grid.shape[0])
    k_edges_mpc = np.geomspace(2.0 * math.pi / box_mpc * 0.99, 2.0 * H, 11)
    dk_m, kmag, mult = compute_dk_deconv(dm_grid, box_mpc, workers)
    k_mm_mpc, p_mm, modes_mm = bin_power_from_dk(dk_m, None, kmag, mult, box_mpc, k_edges_mpc)
    k_mm_h = k_mm_mpc / H

    delta_g = weighted_cic_deposit_3d(pos, weights, box_mpc, mesh_grid)
    dk_g, _, _ = compute_dk_deconv(delta_g, box_mpc, workers)
    _, p_gm, _ = bin_power_from_dk(dk_g, dk_m, kmag, mult, box_mpc, k_edges_mpc)
    b_of_k = p_gm / p_mm
    lin_hi = 0.16 if box_hmpc >= 100.0 else (0.30 if box_hmpc >= 45.0 else 0.55)
    sel = np.isfinite(b_of_k) & np.isfinite(k_mm_h) & (modes_mm > 0) & (k_mm_h <= lin_hi)
    if not np.any(sel):
        valid = np.where(np.isfinite(b_of_k) & (modes_mm > 0))[0][:2]
        sel = valid
    w = modes_mm[sel]
    return float(np.sum(w * b_of_k[sel]) / np.sum(w)) if np.sum(w) > 0 else None


def within_mass_rank_gauss(vals: np.ndarray, logm: np.ndarray, bin_w: float = 0.20) -> np.ndarray:
    """Rank-transform secondary property inside 0.2-dex mass bins onto N(0,1) without changing mass distribution."""
    z_out = np.zeros_like(vals, dtype=np.float64)
    edges = np.arange(math.floor(float(np.min(logm)) / bin_w) * bin_w, float(np.max(logm)) + bin_w, bin_w)
    for b in range(len(edges) - 1):
        msk = (logm >= edges[b]) & (logm < edges[b + 1])
        cnt = int(np.sum(msk))
        if cnt < 5:
            continue
        sub = vals[msk]
        order = np.argsort(sub, kind="mergesort")
        ranks = np.empty(cnt, dtype=np.float64)
        ranks[order] = (np.arange(cnt, dtype=np.float64) + 0.5) / float(cnt)
        z_out[msk] = ndtri(np.clip(ranks, 1e-4, 1.0 - 1e-4))
    return z_out


def run_assembly_bias_checks(
    run_paths: dict[tuple[str, int, str], Path],
    obs_lf: dict[str, Any],
    all_bases: dict[tuple[float, int, str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Measure marginal-preserving concentration and environment assembly bias directly on gravityCU halos."""
    targets = [
        (6.0, 50, -18.0),
        (6.0, 128, -20.5),
        (8.0, 50, -18.0),
        (10.0, 50, -18.5),
    ]
    mods_check = ["PL", "BT1", "BT1_ms2", "BT3_ms25"]
    sig_uv = 0.6
    out: dict[str, Any] = {}

    for z_t, L, m_th in targets:
        z_str = f"{z_t:.1f}" if f"{z_t:.1f}" in obs_lf else f"{z_t:g}"
        z_tag = f"{z_t:05.2f}".replace(".", "p")
        bins_obs = sorted(obs_lf[z_str]["bins"], key=lambda r: float(r["MUV"]))
        m_lf_grid, n_lf_cum, _, _ = build_cumulative_lf_curve(bins_obs)
        n_obs_th = float(np.interp(m_th, m_lf_grid, n_lf_cum))

        key_t = f"z{z_t:g}_L{L}_M{m_th:g}"
        out[key_t] = {}
        box_hmpc = float(L)
        box_mpc = box_hmpc / H

        for mod in mods_check:
            per_seed_vals: dict[str, list[float]] = {
                "base_sig06": [],
                "conc_p05": [],
                "conc_m05": [],
                "env_p03": [],
                "env_m03": [],
            }
            for sname in SEEDS:
                rp = run_paths.get((mod, L, sname))
                bs = all_bases.get((z_t, L, sname, mod))
                if rp is None or bs is None:
                    continue
                f_arr = duty_curve(bs["m_mid"], "const", 1.0)
                s_arr = sigma_curve(bs["m_mid"], "const", sig_uv)
                fit_res = fit_rematched_muv_of_m(
                    bs["n_h"], bs["m_mid"], f_arr, s_arr, bins_obs, m_lf_grid, n_lf_cum, m_comp_floor=bs["m_comp_log10"]
                )
                if not fit_res.get("ok", False):
                    continue

                hz = np.load(rp / f"snap_z{z_tag}_halos.npz")
                p128 = rp / f"snap_z{z_tag}_deltam128.npy"
                p256 = rp / f"snap_z{z_tag}_deltam256.npy"
                dm = np.load(p128 if p128.exists() else p256)
                m_part = float(hz["m_particle_msun"])
                m200m = np.asarray(hz["m200m_msun"], dtype=np.float64)
                m200c = np.asarray(hz["m200c_msun"], dtype=np.float64)
                com = np.asarray(hz["com_mpc"], dtype=np.float64)

                mask = m200m >= (100.0 * m_part)
                m_c = m200m[mask]
                c_proxy = m200c[mask] / np.maximum(m_c, 1.0)
                pos_c = com[mask]
                logm_c = np.log10(np.maximum(m_c, 1.0))

                muv_halo = np.interp(logm_c, bs["m_mid"], fit_res["muv_m"])
                z_conc = within_mass_rank_gauss(c_proxy, logm_c)

                # Environment density smoothed at R = 3 h^-1 Mpc on dm grid
                dx_hmpc = box_hmpc / float(dm.shape[0])
                sig_pix = 3.0 / dx_hmpc
                dm_sm = gaussian_filter(dm.astype(np.float64), sigma=sig_pix, mode="wrap")
                ix = np.clip(np.floor(np.mod(pos_c[:, 0] / box_mpc, 1.0) * dm.shape[0]).astype(np.int32), 0, dm.shape[0] - 1)
                iy = np.clip(np.floor(np.mod(pos_c[:, 1] / box_mpc, 1.0) * dm.shape[0]).astype(np.int32), 0, dm.shape[0] - 1)
                iz = np.clip(np.floor(np.mod(pos_c[:, 2] / box_mpc, 1.0) * dm.shape[0]).astype(np.int32), 0, dm.shape[0] - 1)
                env_val = dm_sm[ix, iy, iz]
                z_env = within_mass_rank_gauss(env_val, logm_c)

                # Base sigma=0.6
                w0 = ndtr((m_th - muv_halo) / sig_uv)
                b0 = direct_weighted_bias(pos_c, w0, dm, box_hmpc, workers=4)
                if b0 is not None:
                    per_seed_vals["base_sig06"].append(b0)

                for tag, z_sec, rho in [
                    ("conc_p05", z_conc, +0.5),
                    ("conc_m05", z_conc, -0.5),
                    ("env_p03", z_env, +0.3),
                    ("env_m03", z_env, -0.3),
                ]:
                    sig_c = sig_uv * math.sqrt(1.0 - rho * rho)
                    w_ab = ndtr((m_th - (muv_halo - rho * sig_uv * z_sec)) / sig_c)
                    b_ab = direct_weighted_bias(pos_c, w_ab, dm, box_hmpc, workers=4)
                    if b_ab is not None:
                        per_seed_vals[tag].append(b_ab)

            out[key_t][mod] = {k: agg_stats(v) for k, v in per_seed_vals.items()}
    return out


def run_verification_suite(
    run_paths: dict[tuple[str, int, str], Path],
    obs_lf: dict[str, Any],
    all_bases: dict[tuple[float, int, str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Verify linear-basis exactness vs direct weighted CIC FFT and 20-draw Monte Carlo."""
    checks = [
        ("PL", 50, "s1", 6.0, -18.0, 0.5, 0.6),
        ("BT1", 50, "s1", 6.0, -18.0, 0.5, 0.6),
        ("BT1_ms2", 50, "s1", 6.0, -18.0, 0.2, 1.0),
        ("PL", 50, "s1", 6.0, -19.5, 0.2, 1.0),
        ("PL", 128, "s1", 6.0, -21.0, 0.5, 0.6),
        ("BT1", 128, "s1", 6.0, -21.0, 0.5, 0.6),
        ("PL", 50, "s1", 8.0, -18.5, 0.5, 0.6),
        ("BT1", 50, "s1", 8.0, -18.5, 0.5, 1.0),
        ("BT1_ms2", 50, "s1", 10.0, -19.0, 0.5, 0.6),
        ("BT3_ms25", 25, "s1", 10.0, -18.0, 0.2, 1.0),
    ]
    rng = np.random.default_rng(20261204)
    rows = []
    max_rel_direct = 0.0
    max_rel_mc = 0.0

    for mod, L, sname, z_t, m_th, f_d, sig_v in checks:
        z_str = f"{z_t:.1f}" if f"{z_t:.1f}" in obs_lf else f"{z_t:g}"
        z_tag = f"{z_t:05.2f}".replace(".", "p")
        bins_obs = sorted(obs_lf[z_str]["bins"], key=lambda r: float(r["MUV"]))
        m_lf_grid, n_lf_cum, _, _ = build_cumulative_lf_curve(bins_obs)
        n_obs_th = float(np.interp(m_th, m_lf_grid, n_lf_cum))

        bs = all_bases[(z_t, L, sname, mod)]
        fit_res = fit_rematched_muv_of_m(
            bs["n_h"],
            bs["m_mid"],
            duty_curve(bs["m_mid"], "const", f_d),
            sigma_curve(bs["m_mid"], "const", sig_v),
            bins_obs,
            m_lf_grid,
            n_lf_cum,
            m_comp_floor=bs["m_comp_log10"],
        )
        ev = eval_threshold_from_rematched(fit_res, bs, m_th, n_obs_th)
        b_basis = ev["b_lin"]
        if (not ev["feasible"]) or (b_basis is None):
            rows.append({"case": f"{mod}_L{L}_z{z_t:g}_f{f_d}_s{sig_v}", "feasible": False})
            continue

        rp = run_paths[(mod, L, sname)]
        hz = np.load(rp / f"snap_z{z_tag}_halos.npz")
        p128 = rp / f"snap_z{z_tag}_deltam128.npy"
        p256 = rp / f"snap_z{z_tag}_deltam256.npy"
        dm = np.load(p128 if p128.exists() else p256)
        m_part = float(hz["m_particle_msun"])
        m200m = np.asarray(hz["m200m_msun"], dtype=np.float64)
        com = np.asarray(hz["com_mpc"], dtype=np.float64)
        mask = m200m >= (100.0 * m_part)
        m_c, pos_c = m200m[mask], com[mask]
        logm_c = np.log10(np.maximum(m_c, 1.0))

        muv_h = np.interp(logm_c, bs["m_mid"], fit_res["muv_m"])
        w_h = f_d * ndtr((m_th - muv_h) / sig_v)
        b_direct = direct_weighted_bias(pos_c, w_h, dm, float(L), workers=4)
        rel_direct = abs(b_basis - b_direct) / abs(b_direct)
        max_rel_direct = max(max_rel_direct, rel_direct)

        # 20 Monte Carlo Bernoulli + Gaussian realizations
        b_mc_list = []
        box_mpc = float(L) / H
        k_edges_mpc = np.geomspace(2.0 * math.pi / box_mpc * 0.99, 2.0 * H, 11)
        dk_m, kmag, mult = compute_dk_deconv(dm, box_mpc, 4)
        k_mm_mpc, p_mm, modes_mm = bin_power_from_dk(dk_m, None, kmag, mult, box_mpc, k_edges_mpc)
        k_mm_h = k_mm_mpc / H
        for _ in range(20):
            active = rng.random(len(m_c)) < f_d
            muv_draw = muv_h[active] + rng.normal(0.0, sig_v, size=int(np.sum(active)))
            sel = pos_c[active][muv_draw <= m_th]
            if len(sel) >= 20:
                bm = measure_sample_bias(sel, dk_m, kmag, mult, k_mm_h, p_mm, modes_mm, k_edges_mpc, box_mpc, float(L), dm.shape[0], 4)["b_lin"]
                if bm is not None:
                    b_mc_list.append(bm)
        mc_mean = float(np.mean(b_mc_list))
        mc_std = float(np.std(b_mc_list, ddof=1))
        rel_mc = abs(b_basis - mc_mean) / abs(mc_mean)
        max_rel_mc = max(max_rel_mc, rel_mc)

        rows.append(
            {
                "case": f"{mod}_L{L}_z{z_t:g}_f{f_d}_s{sig_v}",
                "b_basis": round(b_basis, 5),
                "b_direct": round(b_direct, 5),
                "rel_diff_direct": round(rel_direct, 6),
                "mc20_mean": round(mc_mean, 5),
                "mc20_std": round(mc_std, 5),
                "rel_diff_mc20": round(rel_mc, 5),
                "fit_max_rel_err_ncum": round(fit_res["max_rel_err_ncum"], 5),
                "boundary_leak_frac": round(ev["boundary_leak_frac"], 4),
            }
        )
    return {
        "max_rel_diff_direct_weighted": round(max_rel_direct, 6),
        "max_rel_diff_mc20": round(max_rel_mc, 5),
        "cases": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="P2 (G4) astro ablation & nonparametric LP suite.")
    ap.add_argument("--g1-dir", type=Path, required=True)
    ap.add_argument("--g2-dir", type=Path, required=True)
    ap.add_argument("--uvlf-json", type=Path, required=True)
    ap.add_argument("--pl-pk", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--z-list", default="5.0,6.0,7.0,8.0,9.0,10.0,10.6,11.0")
    args = ap.parse_args()

    obs_lf = json.loads(args.uvlf_json.read_text(encoding="utf-8"))
    z_list = [float(x.strip()) for x in args.z_list.split(",") if x.strip()]
    search_dirs = [args.g2_dir, args.g1_dir]

    run_paths: dict[tuple[str, int, str], Path] = {}
    for mod, _, _ in MODELS:
        for L in BOXES:
            for sname in SEEDS:
                rp = find_run_dir(f"{mod}_L{L}_N512_{sname}", search_dirs)
                if rp is not None:
                    run_paths[(mod, L, sname)] = rp
    print(f"[P2] Discovered {len(run_paths)} / 45 simulation directories", flush=True)

    # 1. Parallel fine mass-bin basis extraction across all 360 snapshots
    tasks = []
    for z_t in z_list:
        z_tag = f"{z_t:05.2f}".replace(".", "p")
        for L in BOXES:
            for sname in SEEDS:
                for mod, _, _ in MODELS:
                    rp = run_paths.get((mod, L, sname))
                    if rp is not None:
                        tasks.append((mod, L, sname, str(rp), z_t, z_tag, str(args.pl_pk)))

    print(f"[P2] Extracting 0.05-dex mass-bin cross-spectrum basis for {len(tasks)} snapshots on {args.workers} workers...", flush=True)
    all_bases: dict[tuple[float, int, str, str], dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for key, val in ex.map(_extract_snapshot_basis_worker, tasks, chunksize=4):
            all_bases[key] = val
    print(f"[P2] Basis extraction finished ({len(all_bases)} snapshots).", flush=True)

    # 2. Exactness verification (10 snapshots: basis vs direct weighted CIC vs 20-draw MC)
    print("[P2] Running 10-case direct weighted CIC & Monte Carlo verification...", flush=True)
    verification = run_verification_suite(run_paths, obs_lf, all_bases)
    print(
        f"[P2] Verification complete: max_rel_direct={verification['max_rel_diff_direct_weighted']:.2e}, "
        f"max_rel_mc20={verification['max_rel_diff_mc20']:.4f}",
        flush=True,
    )

    # 3. Assembly bias checks (concentration + environment proxy on gravityCU halos)
    print("[P2] Measuring concentration & environment assembly bias on gravityCU halos...", flush=True)
    assembly_bias = run_assembly_bias_checks(run_paths, obs_lf, all_bases)

    # 4. Main ablation + LP loop per redshift
    muv_targets = [-21.0, -20.5, -20.0, -19.5, -19.0, -18.5, -18.0, -17.5, -17.0]
    duty_grid = [1.0, 0.5, 0.2, 0.1]
    sig_grid = [0.0, 0.3, 0.6, 0.9, 1.2]

    by_z: dict[str, Any] = {}
    for z_t in z_list:
        z_str = f"{z_t:.1f}" if f"{z_t:.1f}" in obs_lf else f"{z_t:g}"
        bins_obs = sorted(obs_lf[z_str]["bins"], key=lambda r: float(r["MUV"]))
        m_lf_grid, n_lf_cum, m_sup_bright, m_sup_faint = build_cumulative_lf_curve(bins_obs)
        valid_mths = [m for m in muv_targets if (m_sup_bright + 0.05 <= m <= m_sup_faint + 1e-6)]

        # Precompute LF +/-1 sigma curves for Stage D and LP
        phis_obs = np.array([float(b["phi"]) for b in bins_obs], dtype=np.float64)
        widths_obs = np.array([float(b["width"]) for b in bins_obs], dtype=np.float64)
        sp_obs = np.array([float(b["sigma_plus"]) for b in bins_obs], dtype=np.float64)
        sm_obs = np.array([float(b["sigma_minus"]) for b in bins_obs], dtype=np.float64)
        phi_plus1 = phis_obs + sp_obs
        phi_minus1 = np.maximum(phis_obs - sm_obs, 0.05 * phis_obs)
        _, n_lf_plus1, _, _ = build_cumulative_lf_curve(bins_obs, phi_plus1)
        _, n_lf_minus1, _, _ = build_cumulative_lf_curve(bins_obs, phi_minus1)

        # Build stitched bases per (mod, seed) and continuity diagnostics
        stitched_by_mod_seed: dict[tuple[str, str], dict[str, Any]] = {}
        stitch_diag: dict[str, Any] = {}
        for mod, _, _ in MODELS:
            b25_l = [all_bases[(z_t, 25, s, mod)] for s in SEEDS if (z_t, 25, s, mod) in all_bases]
            b50_l = [all_bases[(z_t, 50, s, mod)] for s in SEEDS if (z_t, 50, s, mod) in all_bases]
            b128_l = [all_bases[(z_t, 128, s, mod)] for s in SEEDS if (z_t, 128, s, mod) in all_bases]
            if len(b25_l) == len(SEEDS) and len(b50_l) == len(SEEDS) and len(b128_l) == len(SEEDS):
                st_list, sdiag = stitch_3box_bases(b25_l, b50_l, b128_l)
                stitch_diag[mod] = sdiag
                for sname, st in zip(SEEDS, st_list):
                    stitched_by_mod_seed[(mod, sname)] = st

        # Helper to run an (f_mode, f_val, s_mode, s_val, phi_mod_mode) scenario across boxes & stitched
        def eval_scenario(
            basis_getter: Any,
            f_mode: str,
            f_val: float,
            s_mode: str,
            s_val: float,
            *,
            f_sat_target: float = 0.0,
            lf_shift: str = "nom",
            unrematched: bool = False,
        ) -> dict[str, Any]:
            if lf_shift == "plus1":
                use_bins = [{**b, "phi": float(phi_plus1[i])} for i, b in enumerate(bins_obs)]
                use_ncum = n_lf_plus1
            elif lf_shift == "minus1":
                use_bins = [{**b, "phi": float(phi_minus1[i])} for i, b in enumerate(bins_obs)]
                use_ncum = n_lf_minus1
            else:
                use_bins = bins_obs
                use_ncum = n_lf_cum

            res_by_mod_m: dict[str, dict[str, list[float | None]]] = {m[0]: {str(mth): [] for mth in valid_mths} for m in MODELS}
            ratio_vs_pl: dict[str, dict[str, list[float | None]]] = {m[0]: {str(mth): [] for mth in valid_mths} for m in MODELS if m[0] != "PL"}
            leak_by_mod_m: dict[str, dict[str, list[float | None]]] = {m[0]: {str(mth): [] for mth in valid_mths} for m in MODELS}
            fit_errs: list[float] = []
            infeasible_counts: dict[str, dict[str, int]] = {m[0]: {str(mth): 0 for mth in valid_mths} for m in MODELS}

            for sname in SEEDS:
                seed_b: dict[str, dict[float, float | None]] = {m[0]: {} for m in MODELS}
                for mod, _, _ in MODELS:
                    bs = basis_getter(mod, sname)
                    if bs is None:
                        continue
                    f_arr = duty_curve(bs["m_mid"], f_mode, f_val)
                    s_arr = sigma_curve(bs["m_mid"], s_mode, s_val)
                    sat_arr = None
                    if f_sat_target > 0.0:
                        # Scale satellite occupancy above 10^10.8 Msun proportional to M/10^11
                        sat_shape = np.where(bs["m_mid"] >= 10.8, 10.0 ** (bs["m_mid"] - 11.0), 0.0) * bs["n_h"]
                        # Set amplitude so satellites supply ~f_sat_target of resolved massive-halo galaxy budget
                        # For target cut M_UV < -18.5 (or brightest valid cut), normalize dynamically at cumulative match:
                        denom_s = float(np.sum(sat_shape))
                        if denom_s > 0.0:
                            # Calibrate at a reference abundance near middle of UVLF
                            ref_n = float(np.interp(valid_mths[len(valid_mths) // 2], m_lf_grid, use_ncum)) if valid_mths else 1e-3
                            # Scale sat_arr so at halos above threshold, sat/tot ~ f_sat_target
                            amp = (f_sat_target / max(1.0 - f_sat_target, 1e-6)) * ref_n / max(denom_s, 1e-30)
                            # Cap per halo reasonably <= 20 satellites
                            sat_arr = np.minimum(amp * (10.0 ** (bs["m_mid"] - 11.0)) * np.where(bs["m_mid"] >= 10.8, 1.0, 0.0), 20.0) * bs["n_h"]

                    if s_mode == "const" and s_val == 0.0 and f_sat_target == 0.0:
                        for m_th in valid_mths:
                            n_obs_th = float(np.interp(m_th, m_lf_grid, use_ncum))
                            w_occ, _, ok = solve_deterministic_sham(bs["n_h"], bs["m_mid"], f_arr, n_obs_th)
                            if not ok:
                                infeasible_counts[mod][str(m_th)] += 1
                                seed_b[mod][m_th] = None
                                continue
                            bl = eval_bias_from_weights(bs, w_occ)
                            seed_b[mod][m_th] = bl
                            res_by_mod_m[mod][str(m_th)].append(bl)
                            near_floor = bs["m_mid"] <= (bs["m_comp_log10"] + 0.15)
                            w_d = bs["n_h"] * w_occ
                            leak_by_mod_m[mod][str(m_th)].append(float(np.sum(w_d[near_floor]) / max(float(np.sum(w_d)), 1e-30)))
                    elif unrematched:
                        # Diagnostic ONLY: use sigma_UV=0 mean relation without re-inverting, convolved with sigma_UV!
                        cum_n = np.cumsum((bs["n_h"] * f_arr)[::-1])[::-1]
                        muv_un = np.interp(np.clip(cum_n, use_ncum[1] if len(use_ncum) > 1 else 1e-8, use_ncum[-1]), use_ncum, m_lf_grid)
                        fake_fit = {
                            "ok": True,
                            "muv_m": muv_un,
                            "sig_eff": np.maximum(s_arr, 1e-3),
                            "eff_cen": bs["n_h"] * f_arr,
                            "eff_sat": np.zeros_like(bs["n_h"]),
                            "cap_tot": float(np.sum(bs["n_h"] * f_arr)),
                        }
                        for m_th in valid_mths:
                            p_cen = ndtr((m_th - fake_fit["muv_m"]) / fake_fit["sig_eff"])
                            w_d = fake_fit["eff_cen"] * p_cen
                            w_ph = np.where(bs["n_h"] > 0.0, w_d / np.maximum(bs["n_h"], 1e-30), 0.0)
                            bl = eval_bias_from_weights(bs, w_ph)
                            seed_b[mod][m_th] = bl
                            res_by_mod_m[mod][str(m_th)].append(bl)
                    else:
                        fit_res = fit_rematched_muv_of_m(
                            bs["n_h"], bs["m_mid"], f_arr, s_arr, use_bins, m_lf_grid, use_ncum,
                            m_comp_floor=bs["m_comp_log10"], sat_n_mean=sat_arr
                        )
                        if fit_res.get("ok", False):
                            fit_errs.append(fit_res["max_rel_err_ncum"])
                        for m_th in valid_mths:
                            n_obs_th = float(np.interp(m_th, m_lf_grid, use_ncum))
                            ev = eval_threshold_from_rematched(fit_res, bs, m_th, n_obs_th)
                            if not ev["feasible"]:
                                infeasible_counts[mod][str(m_th)] += 1
                                seed_b[mod][m_th] = None
                                continue
                            bl = ev["b_lin"]
                            seed_b[mod][m_th] = bl
                            res_by_mod_m[mod][str(m_th)].append(bl)
                            leak_by_mod_m[mod][str(m_th)].append(ev["boundary_leak_frac"])

                for mod, _, _ in MODELS:
                    if mod == "PL":
                        continue
                    for m_th in valid_mths:
                        bp = seed_b["PL"].get(m_th)
                        bb = seed_b[mod].get(m_th)
                        if bp is not None and bb is not None and bp > 0.0:
                            ratio_vs_pl[mod][str(m_th)].append(bb / bp)

            out_s: dict[str, Any] = {
                "b_lin": {mod: {mk: agg_stats(vals) for mk, vals in md.items()} for mod, md in res_by_mod_m.items()},
                "ratio_vs_PL": {mod: {mk: agg_stats(vals) for mk, vals in md.items()} for mod, md in ratio_vs_pl.items()},
                "boundary_leak_mean": {
                    mod: {mk: (round(float(np.mean(vals)), 4) if vals else None) for mk, vals in md.items()}
                    for mod, md in leak_by_mod_m.items()
                },
                "infeasible_seeds": infeasible_counts,
                "max_fit_rel_err_ncum": round(float(np.max(fit_errs)), 5) if fit_errs else 0.0,
            }
            return out_s

        # Evaluate parametric ablations on L=50, L=128, and stitched (keeping per-box separated!)
        parametric: dict[str, Any] = {}
        box_domains = {
            "L50": lambda m, s: all_bases.get((z_t, 50, s, m)),
            "L128": lambda m, s: all_bases.get((z_t, 128, s, m)),
            "stitched": lambda m, s: stitched_by_mod_seed.get((m, s)),
        }
        for dname, bget in box_domains.items():
            # Stage A: Duty-only (const + mass-dependent)
            stage_a = {}
            for fd in duty_grid:
                stage_a[f"const_f{fd:g}"] = eval_scenario(bget, "const", fd, "const", 0.0)
            stage_a["lowM_suppress"] = eval_scenario(bget, "lowM_suppress", 1.0, "const", 0.0)
            stage_a["bursty_lowM"] = eval_scenario(bget, "bursty_lowM", 1.0, "const", 0.0)

            # Stage B: Scatter-only (strictly re-matched + mass-dep + un-rematched diagnostic)
            stage_b = {}
            for sv in sig_grid:
                stage_b[f"const_s{sv:g}"] = eval_scenario(bget, "const", 1.0, "const", sv)
            stage_b["mass_dep_sig"] = eval_scenario(bget, "const", 1.0, "mass_dep", 0.0)
            if z_t in (6.0, 8.0, 10.0) and dname in ("L50", "stitched"):
                stage_b["diag_unrematched_s0.6"] = eval_scenario(bget, "const", 1.0, "const", 0.6, unrematched=True)
                stage_b["diag_unrematched_s1.0"] = eval_scenario(bget, "const", 1.0, "const", 1.0, unrematched=True)

            # Stage C: Joint 2D (f_duty x sigma_UV) on stitched and L50 (for full grid)
            stage_c = {}
            if dname in ("L50", "stitched"):
                for fd in duty_grid:
                    for sv in sig_grid:
                        stage_c[f"f{fd:g}_s{sv:g}"] = eval_scenario(bget, "const", fd, "const", sv)

            # Stage D: Satellites + UVLF +/-1 sigma
            stage_d = {}
            if dname in ("L50", "L128", "stitched"):
                for fs in (0.10, 0.20):
                    stage_d[f"sat_f{fs:g}_s0.6"] = eval_scenario(bget, "const", 1.0, "const", 0.6, f_sat_target=fs)
                stage_d["lf_plus1_det"] = eval_scenario(bget, "const", 1.0, "const", 0.0, lf_shift="plus1")
                stage_d["lf_minus1_det"] = eval_scenario(bget, "const", 1.0, "const", 0.0, lf_shift="minus1")
                stage_d["lf_plus1_f0.5_s0.6"] = eval_scenario(bget, "const", 0.5, "const", 0.6, lf_shift="plus1")
                stage_d["lf_minus1_f0.5_s0.6"] = eval_scenario(bget, "const", 0.5, "const", 0.6, lf_shift="minus1")

            parametric[dname] = {"stage_a_duty": stage_a, "stage_b_scatter": stage_b, "stage_c_grid2d": stage_c, "stage_d_sat_lf": stage_d}

        # 5. Nonparametric Charnes-Cooper LP Envelopes (directly on 3-seed gravityCU tables)
        lp_results: dict[str, Any] = {}
        lp_domains: dict[str, Any] = {}
        for mod, _, _ in MODELS:
            b50_l = [all_bases[(z_t, 50, s, mod)] for s in SEEDS if (z_t, 50, s, mod) in all_bases]
            b128_l = [all_bases[(z_t, 128, s, mod)] for s in SEEDS if (z_t, 128, s, mod) in all_bases]
            b25_l = [all_bases[(z_t, 25, s, mod)] for s in SEEDS if (z_t, 25, s, mod) in all_bases]
            lp_domains.setdefault("L50", {})[mod] = build_lp_table_from_bases(b50_l, 10.08, target_dex=0.15, min_pooled_count=30)
            lp_domains.setdefault("L128", {})[mod] = build_lp_table_from_bases(b128_l, 11.31, target_dex=0.15, min_pooled_count=30)
            lp_domains.setdefault("stitched_9p18", {})[mod] = build_lp_table_stitched(b25_l, b50_l, b128_l, 9.18, target_dex=0.15, min_pooled_count=30)
            lp_domains.setdefault("stitched_10p0", {})[mod] = build_lp_table_stitched(b25_l, b50_l, b128_l, 10.0, target_dex=0.15, min_pooled_count=30)

        # Observational bin +/-1 sigma abundances for multi-bin LP
        n_bin_obs = phis_obs * widths_obs
        sig_bin_obs = 0.5 * (sp_obs + sm_obs) * widths_obs
        # Add 10% cosmic variance floor matching abundance_bias_lp.py convention or pure obs +/-1sig
        n_bin_lo = np.maximum(0.0, n_bin_obs - sig_bin_obs)
        n_bin_hi = np.maximum(n_bin_lo, n_bin_obs + sig_bin_obs)

        for dname, mod_tables in lp_domains.items():
            d_lp: dict[str, Any] = {"single_threshold": {}, "multibin_joint": {}}
            for mod, _, _ in MODELS:
                m_mid, n_h, b_raw, b_sem, b_pava, cnts = mod_tables[mod]
                if m_mid.size == 0:
                    continue
                q_sat_massdep = 1.0 + (10.0 ** (m_mid - 11.5))

                st_mod: dict[str, Any] = {}
                for m_th in valid_mths:
                    n_nom = float(np.interp(m_th, m_lf_grid, n_lf_cum))
                    n_lo = float(np.interp(m_th, m_lf_grid, n_lf_minus1))
                    n_hi = float(np.interp(m_th, m_lf_grid, n_lf_plus1))

                    # Solve using PAVA isotonic b_h(M) AND record raw b_h(M) unconstrained check + SEM shift
                    uncon_q1 = solve_single_threshold_lp_cc(n_h, b_pava, n_lo, n_hi, q_max_vec=1.0, monotonic=False)
                    uncon_raw_q1 = solve_single_threshold_lp_cc(n_h, b_raw, n_lo, n_hi, q_max_vec=1.0, monotonic=False)
                    mono_q1 = solve_single_threshold_lp_cc(n_h, b_pava, n_lo, n_hi, q_max_vec=1.0, monotonic=True)
                    mono_sem_lo = solve_single_threshold_lp_cc(n_h, np.maximum(0.5, b_pava - b_sem), n_lo, n_hi, q_max_vec=1.0, monotonic=True)
                    mono_sem_hi = solve_single_threshold_lp_cc(n_h, b_pava + b_sem, n_lo, n_hi, q_max_vec=1.0, monotonic=True)
                    uncon_q15 = solve_single_threshold_lp_cc(n_h, b_pava, n_lo, n_hi, q_max_vec=1.5, monotonic=False)
                    uncon_sat_mdep = solve_single_threshold_lp_cc(n_h, b_pava, n_lo, n_hi, q_max_vec=q_sat_massdep, monotonic=False)

                    st_mod[str(m_th)] = {
                        "n_obs_nom": round(n_nom, 7),
                        "uncon_q1": uncon_q1,
                        "uncon_raw_q1": uncon_raw_q1,
                        "mono_q1": mono_q1,
                        "mono_q1_with_sim_sem": {
                            "feasible": mono_q1["feasible"],
                            "b_min": mono_sem_lo["b_min"],
                            "b_max": mono_sem_hi["b_max"],
                        },
                        "uncon_q15": uncon_q15,
                        "uncon_sat_mdep": uncon_sat_mdep,
                    }
                d_lp["single_threshold"][mod] = st_mod

                # Multi-bin joint UVLF LP (unconstrained + cumulative monotonic) on bright, mid, faint bins + cumulative cuts
                bright_idx = 0
                mid_idx = len(bins_obs) // 2
                faint_idx = len(bins_obs) - 1
                mb_targets: dict[str, list[int]] = {
                    f"bin_bright({float(bins_obs[bright_idx]['MUV']):.1f})": [bright_idx],
                    f"bin_mid({float(bins_obs[mid_idx]['MUV']):.1f})": [mid_idx],
                    f"bin_faint({float(bins_obs[faint_idx]['MUV']):.1f})": [faint_idx],
                }
                for m_th in (-20.0, -18.5, -17.5):
                    if m_sup_bright + 0.05 <= m_th <= m_sup_faint + 1e-6:
                        idxs = [j for j, b in enumerate(bins_obs) if float(b["MUV"]) <= m_th]
                        if idxs:
                            mb_targets[f"cum_lt_{m_th:g}"] = idxs

                mb_mod: dict[str, Any] = {}
                for tname, tidxs in mb_targets.items():
                    mb_mod[tname] = {
                        "uncon_q1": solve_multibin_lp_cc(n_h, b_pava, n_bin_lo, n_bin_hi, tidxs, q_max_vec=1.0, cumulative_monotonic=False),
                        "cum_mono_q1": solve_multibin_lp_cc(n_h, b_pava, n_bin_lo, n_bin_hi, tidxs, q_max_vec=1.0, cumulative_monotonic=True),
                        "uncon_q15": solve_multibin_lp_cc(n_h, b_pava, n_bin_lo, n_bin_hi, tidxs, q_max_vec=1.5, cumulative_monotonic=False),
                    }
                d_lp["multibin_joint"][mod] = mb_mod
            lp_results[dname] = d_lp

        by_z[f"{z_t:g}"] = {
            "z_target": z_t,
            "m_uv_support": [m_sup_bright, m_sup_faint],
            "valid_mths": valid_mths,
            "stitch_continuity": stitch_diag,
            "parametric": parametric,
            "lp_envelopes": lp_results,
        }
        print(f"[P2 z={z_t:g}] Completed ablations & Charnes-Cooper LPs.", flush=True)

    # 6. Build Overlap vs Separation Summary Matrix across canonical cuts
    def interval_relation(a: tuple[float, float] | None, b: tuple[float, float] | None) -> str:
        if a is None or b is None or not (np.isfinite(a[0]) and np.isfinite(b[0])):
            return "infeasible_or_missing"
        if a[1] < b[0] or b[1] < a[0]:
            return "separated"
        if (b[0] <= a[0] <= a[1] <= b[1]) or (a[0] <= b[0] <= b[1] <= a[1]):
            return "nested_overlap"
        return "partial_overlap"

    overlap_matrix: list[dict[str, Any]] = []
    canonical_checks = [
        (5.0, -20.5, "L128"),
        (5.0, -18.0, "L50"),
        (5.0, -18.0, "stitched"),
        (6.0, -20.0, "L128"),
        (6.0, -18.0, "L50"),
        (6.0, -18.0, "stitched"),
        (8.0, -19.5, "L50"),
        (8.0, -18.0, "L50"),
        (8.0, -18.0, "stitched"),
        (10.0, -18.5, "L50"),
        (10.0, -18.5, "stitched"),
    ]
    for z_c, m_c, dom_c in canonical_checks:
        zk = f"{z_c:g}"
        mk = str(float(m_c))
        if zk not in by_z or mk not in by_z[zk]["parametric"].get(dom_c, {}).get("stage_a_duty", {}).get("const_f1", {}).get("b_lin", {}).get("PL", {}):
            # fallback check for str(m_c)
            pass
        mk_s = str(m_c)
        lp_dom = "stitched_9p18" if dom_c == "stitched" else dom_c
        p_grid = by_z[zk]["parametric"].get(dom_c, {}).get("stage_c_grid2d", {})
        if not p_grid and dom_c == "L128":
            # Build parametric range from stage_a and stage_b for L128
            p_scen = {
                **{f"a_{k}": v for k, v in by_z[zk]["parametric"]["L128"]["stage_a_duty"].items() if k.startswith("const_")},
                **{f"b_{k}": v for k, v in by_z[zk]["parametric"]["L128"]["stage_b_scatter"].items() if k.startswith("const_")},
            }
        else:
            p_scen = p_grid

        def get_param_band(mod_name: str, f_min: float, s_max: float) -> tuple[float, float] | None:
            vals = []
            for sname, sdict in p_scen.items():
                if not p_grid:
                    # from stage_a/stage_b
                    if sname.startswith("a_const_f"):
                        fv = float(sname.split("_f")[1])
                        sv = 0.0
                    elif sname.startswith("b_const_s"):
                        fv = 1.0
                        sv = float(sname.split("_s")[1])
                    else:
                        continue
                else:
                    p1, p2 = sname.split("_")
                    fv = float(p1[1:])
                    sv = float(p2[1:])
                if fv < f_min - 1e-9 or sv > s_max + 1e-9:
                    continue
                entry = sdict["b_lin"].get(mod_name, {}).get(mk_s, {})
                if entry.get("mean") is not None:
                    vals.append(float(entry["mean"]))
            return (min(vals), max(vals)) if vals else None

        def get_det_val(mod_name: str) -> tuple[float, float] | None:
            e = by_z[zk]["parametric"][dom_c]["stage_a_duty"]["const_f1"]["b_lin"].get(mod_name, {}).get(mk_s, {})
            if e.get("mean") is None:
                return None
            m_v = float(e["mean"])
            sem_v = float(e["sem"] or 0.0)
            return (m_v - sem_v, m_v + sem_v)

        def get_lp_band(mod_name: str, key: str) -> tuple[float, float] | None:
            e = by_z[zk]["lp_envelopes"].get(lp_dom, {}).get("single_threshold", {}).get(mod_name, {}).get(mk_s, {}).get(key, {})
            if not e.get("feasible", False) or e.get("b_min") is None:
                return None
            return (float(e["b_min"]), float(e["b_max"]))

        row_ov: dict[str, Any] = {"z": z_c, "M_UV": m_c, "domain": dom_c}
        pl_det = get_det_val("PL")
        pl_mod = get_param_band("PL", 0.2, 0.9)
        pl_full = get_param_band("PL", 0.1, 1.2)
        pl_mono = get_lp_band("PL", "mono_q1")
        pl_uncon = get_lp_band("PL", "uncon_q1")
        pl_sat = get_lp_band("PL", "uncon_q15")
        row_ov["PL_bands"] = {
            "det_1sig": pl_det,
            "param_mod": pl_mod,
            "param_full": pl_full,
            "lp_mono_q1": pl_mono,
            "lp_uncon_q1": pl_uncon,
            "lp_q15": pl_sat,
        }
        comps = {}
        for mod_c in ("BT1", "BT10", "BT1_ms2", "BT3_ms25"):
            m_det = get_det_val(mod_c)
            m_mod = get_param_band(mod_c, 0.2, 0.9)
            m_full = get_param_band(mod_c, 0.1, 1.2)
            m_mono = get_lp_band(mod_c, "mono_q1")
            m_uncon = get_lp_band(mod_c, "uncon_q1")
            m_sat = get_lp_band(mod_c, "uncon_q15")
            comps[mod_c] = {
                "bands": {
                    "det_1sig": m_det,
                    "param_mod": m_mod,
                    "param_full": m_full,
                    "lp_mono_q1": m_mono,
                    "lp_uncon_q1": m_uncon,
                    "lp_q15": m_sat,
                },
                "vs_PL": {
                    "det_1sig": interval_relation(pl_det, m_det),
                    "param_mod": interval_relation(pl_mod, m_mod),
                    "param_full": interval_relation(pl_full, m_full),
                    "lp_mono_q1": interval_relation(pl_mono, m_mono),
                    "lp_uncon_q1": interval_relation(pl_uncon, m_uncon),
                    "lp_q15": interval_relation(pl_sat, m_sat),
                },
            }
        row_ov["models"] = comps
        overlap_matrix.append(row_ov)

    out_payload = {
        "meta": {
            "n_runs_found": len(run_paths),
            "z_list": z_list,
            "mass_bin_dex": MASS_BIN_DEX,
            "duty_grid": duty_grid,
            "sigma_grid": sig_grid,
            "muv_targets": muv_targets,
        },
        "verification": verification,
        "assembly_bias": assembly_bias,
        "overlap_matrix": overlap_matrix,
        "by_z": by_z,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[P2] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
