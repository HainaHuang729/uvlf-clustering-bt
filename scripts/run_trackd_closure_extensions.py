"""Track D local statistical & dataset closure extensions (Items 3 + 4):
3A. Joint UV LF + JADES Dalmasso+24 b(z) MCMC (both unrescaled T10 and SOAP/T10=0.933524).
3B. Explicit HMF calibration nuisance marginalization in long-chain MCMC (N_steps/tau >= 50).
3C. ext_blockcv_zevol dust ablation (none, smc, meurer, self-consistent beta(M_UV^obs)).
4A. Chabanier+19 eBOSS DR14 Lyman-alpha forest (k_p, m_s) exclusion & crossover scale.
4B. Donnan+24 z=14.5 49-point extended UV LF sensitivity along k_p=1.0 h/Mpc.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
V1_DIR = ROOT.parent / "output/lf-kpms-As-z6to10-20261120"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(V1_DIR) not in sys.path:
    sys.path.insert(0, str(V1_DIR))

import model as v1  # noqa: E402

if not v1.INPUT_SPECTRUM_CSV.exists():
    v1.INPUT_SPECTRUM_CSV = (
        ROOT.parent / "overleaf-nonlinear/public_data/figure_data/input_power_spectra/input_power_spectra.csv"
    )
    v1.load_pl_spectrum.__defaults__ = (v1.INPUT_SPECTRUM_CSV, v1.SIGMA8_PL)
    v1._BASE_PL_CACHE = v1.load_pl_spectrum(path=v1.INPUT_SPECTRUM_CSV)

import datasets as ds_mod  # noqa: E402
import physics_v2 as p2  # noqa: E402
import run_grids_and_mcmc as rgm  # noqa: E402
import refine_ext_mcmc as rem  # noqa: E402

_SHARED_EXT: dict[str, Any] = {}


def _prepare_tables_with_jades() -> dict[str, Any]:
    """Build 41x36 HMF tables across UVLF z + JADES z_mean, plus log(sigma0) table."""
    dsext = ds_mod.build_uvlf_ext_b21_d24()
    z_uv = list(dsext["unique_z"])
    z_jades = [float(r["z_mean"]) for r in ds_mod.DALMASSO24_TABLE1]
    z_all = sorted(set(z_uv + z_jades))
    growth_all = {zv: v1.growth_factor(zv, om0=p2.OM0) for zv in z_all}

    kp_dense = np.geomspace(0.5, 30.0, 41)
    ms_dense = np.linspace(0.5, 4.0, 36)
    lkp_dense = np.log10(kp_dense)

    hmf_cache = rgm.build_hmf_cache_grid(kp_dense, ms_dense, z_all)
    log_hmf_tbl = np.empty((len(kp_dense), len(ms_dense), len(z_all), len(p2.M_GRID)), dtype=float)
    log_sig0_tbl = np.empty((len(kp_dense), len(ms_dense), 1, len(p2.M_GRID)), dtype=float)
    for i in range(len(kp_dense)):
        for j in range(len(ms_dense)):
            cell = hmf_cache["grid"][i][j]
            log_sig0_tbl[i, j, 0, :] = np.log(np.maximum(cell["sig0"], 1e-300))
            for iz, zv in enumerate(z_all):
                log_hmf_tbl[i, j, iz, :] = cell["hmfs"]["despali16_soapcal"][zv][1]

    # Verify bicubic accuracy on off-grid point (kp=1.73, ms=1.87)
    k_q, P_q = v1.bt_power_spectrum(1.73, 1.87, norm="As_fixed")
    sig_ex, _ = v1.sigma_and_slope(p2.M_GRID, k_q, P_q, h=p2.H, om0=p2.OM0)
    sig_itp = np.exp(
        rgm._cubic_interp_log_hmf(
            log_sig0_tbl, lkp_dense, ms_dense, np.array([np.log10(1.73)]), np.array([1.87])
        )[0, 0]
    )
    max_sig_rel = float(np.max(np.abs(sig_itp / sig_ex - 1.0)))
    assert max_sig_rel < 1e-4, f"Bicubic sigma0 interpolation err too large: {max_sig_rel}"

    return {
        "dsext": dsext,
        "z_all": z_all,
        "z_uv_idx": [z_all.index(zv) for zv in z_uv],
        "z_jades": z_jades,
        "z_jades_idx": [z_all.index(zv) for zv in z_jades],
        "growth_jades": np.array([growth_all[zv] for zv in z_jades], dtype=float),
        "growth_uv": np.array([growth_all[zv] for zv in z_uv], dtype=float),
        "kp": kp_dense,
        "log10_kp": lkp_dense,
        "ms": ms_dense,
        "log_tbl": log_hmf_tbl,
        "log_sig0_tbl": log_sig0_tbl,
        "hmf_cache": hmf_cache,
        "max_sig0_rel_err": max_sig_rel,
    }


def _vectorized_log_prob_ext(theta_batch: np.ndarray, mode: str, bias_scale: float = 1.0) -> np.ndarray:
    """Evaluate vectorized log-posterior for joint UVLF+JADES (7D) or HMF-marginalized (8D/9D)."""
    tbl = _SHARED_EXT["tbl"]
    ds = tbl["dsext"]
    scv = _SHARED_EXT["scv"]
    z_uv_idx = tbl["z_uv_idx"]
    z_jades_idx = tbl["z_jades_idx"]
    jades_rows = ds_mod.DALMASSO24_TABLE1

    sig_prior = (0.55, 0.20)
    gam_prior = (0.0, 1.5)
    lo_base = [np.log10(0.5), 0.5, -3.5, -0.4, 8.0, 0.05, -3.5]
    hi_base = [np.log10(30.0), 4.0, 0.5, 1.0, 11.0, 1.20, 3.5]
    if mode in ("joint_T10", "joint_SOAP"):
        lo = np.array(lo_base, dtype=float)
        hi = np.array(hi_base, dtype=float)
    elif mode == "hmf_const":
        lo = np.array(lo_base + [-0.45], dtype=float)
        hi = np.array(hi_base + [0.65], dtype=float)
    elif mode == "hmf_c0c1":
        lo = np.array(lo_base + [-0.30, -0.25], dtype=float)
        hi = np.array(hi_base + [0.30, 0.25], dtype=float)
    else:
        raise ValueError(mode)

    B = theta_batch.shape[0]
    in_bounds = np.all((theta_batch > lo[None, :]) & (theta_batch < hi[None, :]), axis=1)
    logp = np.full(B, -np.inf, dtype=float)
    if not np.any(in_bounds):
        return logp

    tb = theta_batch[in_bounds]
    M_in = tb.shape[0]
    lkp, ms, eta, astar, mturn, sig_uv, gam_z = (
        tb[:, 0], tb[:, 1], tb[:, 2], tb[:, 3], tb[:, 4], tb[:, 5], tb[:, 6]
    )

    lkp_arr = tbl["log10_kp"]
    ms_arr = tbl["ms"]
    dn_uv = np.exp(rgm._cubic_interp_log_hmf(tbl["log_tbl"][:, :, z_uv_idx, :], lkp_arr, ms_arr, lkp, ms))

    hmf_prior_chi2 = np.zeros(M_in, dtype=float)
    if mode == "hmf_const":
        delta_h = tb[:, 7]
        dn_uv = dn_uv * (1.0 + delta_h)[:, None, None]
        hmf_prior_chi2 = (delta_h / 0.1056) ** 2
    elif mode == "hmf_c0c1":
        dc0, dc1 = tb[:, 7], tb[:, 8]
        sig0 = np.exp(rgm._cubic_interp_log_hmf(tbl["log_sig0_tbl"], lkp_arr, ms_arr, lkp, ms))  # (M_in, 1, 341)
        nu_uv = np.clip(p2.DELTA_C / (sig0 * tbl["growth_uv"][None, :, None]), 1.3, 5.5)
        dn_uv = dn_uv * np.exp(dc0[:, None, None] + dc1[:, None, None] * (nu_uv - 2.0))
        hmf_prior_chi2 = (dc0 / 0.06) ** 2 + (dc1 / 0.04) ** 2

    duty = np.exp(-(10.0 ** np.clip(mturn[:, None] - p2.LOG10_M_GRID[None, :], -300.0, 300.0)))
    w_hmf = dn_uv * duty[:, None, :]

    phi_pred = np.empty((M_in, ds["n_pts"]), dtype=float)
    z_list_ds = ds["unique_z"]
    ln_M = p2.LN_M_GRID
    ob_om_k = (p2.OB0 / p2.OM0) / p2.KAPPA_UV

    for iz, zv in enumerate(z_list_ds):
        msk = ds["z_masks"][zv]
        M_obs_z = ds["MUV"][msk]
        W_obs_z = ds["width"][msk]
        H_yr = float(v1.H_per_yr(zv, h=p2.H, om0=p2.OM0))
        f10_eff = (10.0 ** eta) * p2.T_STAR_CAP_REF * (((1.0 + zv) / 7.0) ** gam_z)
        f_star = np.minimum(1.0, f10_eff[:, None] * ((p2.M_GRID[None, :] / 1e10) ** astar[:, None]))
        sfr = f_star * p2.M_GRID[None, :] * (ob_om_k * H_yr / p2.T_STAR_CAP_REF)
        muv_int = p2.MUV_ZEROPOINT - 2.5 * np.log10(np.maximum(sfr, 1e-300))
        beta0 = float(np.clip(-2.00 - 0.09 * (zv - 6.0), -2.55, -1.80))
        muv_mean = muv_int + np.maximum(0.0, 1.1 * ((beta0 - 0.14 * (muv_int + 19.5)) + 2.23))
        lo_e = (M_obs_z[None, :, None] - 0.5 * W_obs_z[None, :, None] - muv_mean[:, None, :]) / sig_uv[:, None, None]
        hi_e = lo_e + (W_obs_z[None, :, None] / sig_uv[:, None, None])
        prob = np.where(lo_e > 0.0, ndtr(-lo_e) - ndtr(-hi_e), ndtr(hi_e) - ndtr(lo_e))
        phi_pred[:, msk] = np.trapezoid(prob * w_hmf[:, iz : iz + 1, :], ln_M, axis=2) / W_obs_z[None, :]

    r_raw = phi_pred - ds["phi"][None, :]
    sig_stat = np.maximum(np.where(r_raw >= 0.0, ds["sigma_plus"][None, :], ds["sigma_minus"][None, :]), 1e-30)
    chi2 = np.zeros(M_in, dtype=float)
    for zv in z_list_ds:
        msk = ds["z_masks"][zv]
        s = sig_stat[:, msk]
        rz = r_raw[:, msk]
        uz = (scv[msk] * ds["phi"][msk])[None, :]
        zs_m = rz / s
        vz_m = uz / s
        v2 = np.sum(vz_m ** 2, axis=1)
        dot_vr = np.sum(vz_m * zs_m, axis=1)
        chi2 += np.sum(zs_m ** 2, axis=1) - (dot_vr ** 2) / (1.0 + v2)

    chi2 += ((sig_uv - sig_prior[0]) / sig_prior[1]) ** 2
    chi2 += ((gam_z - gam_prior[0]) / gam_prior[1]) ** 2
    chi2 += hmf_prior_chi2

    if mode in ("joint_T10", "joint_SOAP"):
        dn_j = np.exp(rgm._cubic_interp_log_hmf(tbl["log_tbl"][:, :, z_jades_idx, :], lkp_arr, ms_arr, lkp, ms))
        sig0 = np.exp(rgm._cubic_interp_log_hmf(tbl["log_sig0_tbl"], lkp_arr, ms_arr, lkp, ms))  # (M_in, 1, 341)
        for ij, row in enumerate(jades_rows):
            zv = float(row["z_mean"])
            muv_lim = float(row["Muv_lim"])
            Dz = float(tbl["growth_jades"][ij])
            H_yr = float(v1.H_per_yr(zv, h=p2.H, om0=p2.OM0))
            f10_eff = (10.0 ** eta) * p2.T_STAR_CAP_REF * (((1.0 + zv) / 7.0) ** gam_z)
            f_star = np.minimum(1.0, f10_eff[:, None] * ((p2.M_GRID[None, :] / 1e10) ** astar[:, None]))
            sfr = f_star * p2.M_GRID[None, :] * (ob_om_k * H_yr / p2.T_STAR_CAP_REF)
            muv_int = p2.MUV_ZEROPOINT - 2.5 * np.log10(np.maximum(sfr, 1e-300))
            beta0 = float(np.clip(-2.00 - 0.09 * (zv - 6.0), -2.55, -1.80))
            muv_mean = muv_int + np.maximum(0.0, 1.1 * ((beta0 - 0.14 * (muv_int + 19.5)) + 2.23))
            p_det = ndtr((muv_lim - muv_mean) / sig_uv[:, None])
            w_j = p_det * dn_j[:, ij, :] * duty
            denom = np.trapezoid(w_j, ln_M, axis=1)
            nu_j = p2.DELTA_C / (sig0[:, 0, :] * Dz)
            b_grid = v1.halo_bias_tinker10_200m(nu_j)
            b_pred = np.where(denom > 0.0, np.trapezoid(w_j * b_grid, ln_M, axis=1) / np.maximum(denom, 1e-300), 50.0)
            b_pred *= bias_scale
            b_obs_p18 = float(row["b_obs"]) * (0.828 / p2.SIGMA8_PL)
            b_err_p18 = float(row["b_err"]) * (0.828 / p2.SIGMA8_PL)
            chi2 += ((b_pred - b_obs_p18) / b_err_p18) ** 2

    logp[in_bounds] = -0.5 * chi2
    return logp


def _run_mcmc_worker(args: tuple[str, str, float, int, int, np.ndarray | None, np.ndarray | None]) -> dict[str, Any]:
    name, mode, bias_scale, ens_idx, n_steps, init_pos, init_logp = args
    n_w = 32
    half_w = n_w // 2
    base_seed = np.array([np.log10(2.2), 1.6, -1.04, 0.40, 9.52, 0.55, 0.30], dtype=float)
    extra_dim = 1 if mode == "hmf_const" else (2 if mode == "hmf_c0c1" else 0)
    ndim = 7 + extra_dim
    rng = np.random.default_rng(77001 + 131 * ens_idx + (10000 if init_pos is not None else 0) + hash(name) % 1000)

    if init_pos is not None and init_logp is not None:
        pos = init_pos.copy()
        logp = init_logp.copy()
    else:
        pos = np.empty((n_w, ndim), dtype=float)
        for k in range(n_w):
            c7 = base_seed + rng.normal(scale=[0.40, 0.35, 0.22, 0.14, 0.35, 0.12, 0.35]) if k < 16 else np.array([
                rng.uniform(np.log10(0.55), np.log10(25.0)),
                rng.uniform(0.65, 3.70),
                base_seed[2] + rng.normal(scale=0.30),
                rng.uniform(0.05, 0.85),
                rng.uniform(8.2, 10.6),
                np.clip(rng.normal(0.55, 0.18), 0.15, 1.05),
                rng.normal(0.0, 0.7),
            ])
            if mode == "hmf_const":
                cand = np.r_[c7, np.clip(rng.normal(0.0, 0.08), -0.35, 0.45)]
            elif mode == "hmf_c0c1":
                cand = np.r_[c7, np.clip(rng.normal(0.0, 0.04), -0.20, 0.20), np.clip(rng.normal(0.0, 0.03), -0.15, 0.15)]
            else:
                cand = c7
            pos[k] = cand
        pos[:, 0] = np.clip(pos[:, 0], np.log10(0.51), np.log10(29.5))
        pos[:, 1] = np.clip(pos[:, 1], 0.52, 3.98)
        pos[:, 2] = np.clip(pos[:, 2], -3.45, 0.45)
        pos[:, 3] = np.clip(pos[:, 3], -0.38, 0.98)
        pos[:, 4] = np.clip(pos[:, 4], 8.05, 10.95)
        pos[:, 5] = np.clip(pos[:, 5], 0.06, 1.18)
        pos[:, 6] = np.clip(pos[:, 6], -3.4, 3.4)
        logp = _vectorized_log_prob_ext(pos, mode, bias_scale)

    a_stretch = 1.8
    gamma_de = 2.38 / np.sqrt(2.0 * ndim)

    def step_loop(m_steps: int, record: bool) -> np.ndarray | None:
        nonlocal pos, logp
        tr = np.empty((m_steps, n_w, ndim), dtype=float) if record else None
        for st in range(m_steps):
            for sh in (0, 1):
                ia = slice(0, half_w) if sh == 0 else slice(half_w, n_w)
                ic = slice(half_w, n_w) if sh == 0 else slice(0, half_w)
                xa, xcp = pos[ia], pos[ic]
                u = rng.random()
                if u < 0.50:
                    partners = rng.integers(0, half_w, size=half_w)
                    xc = xcp[partners]
                    zz = ((a_stretch - 1.0) * rng.random(half_w) + 1.0) ** 2 / a_stretch
                    prop = xc + zz[:, None] * (xa - xc)
                    jac = (ndim - 1) * np.log(zz)
                else:
                    g = gamma_de if u < 0.90 else 1.0
                    r1 = rng.integers(0, half_w, size=half_w)
                    r2 = (r1 + rng.integers(1, half_w, size=half_w)) % half_w
                    prop = xa + g * (xcp[r1] - xcp[r2]) + rng.normal(0.0, 1e-5, size=xa.shape)
                    jac = np.zeros(half_w)
                lp = _vectorized_log_prob_ext(prop, mode, bias_scale)
                acc = np.log(rng.random(half_w)) < (jac + lp - logp[ia])
                pos[ia] = np.where(acc[:, None], prop, xa)
                logp[ia] = np.where(acc, lp, logp[ia])
            if record and tr is not None:
                tr[st] = pos
        return tr

    if init_pos is None:
        step_loop(2500, record=False)
    trace = step_loop(n_steps, record=True)
    return {"trace": trace, "final_pos": pos, "final_logp": logp}


def run_mcmc_variant(name: str, mode: str, bias_scale: float, base_steps: int, target_ntau: float) -> dict[str, Any]:
    t0 = time.time()
    n_steps = base_steps
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("fork")) as pool:
        outs = list(pool.map(_run_mcmc_worker, [(name, mode, bias_scale, e, n_steps, None, None) for e in (0, 1)]))
    traces = np.stack([o["trace"] for o in outs], axis=0)
    ndim = traces.shape[3]

    def _stats(tr2: np.ndarray) -> tuple[float, float, float, float]:
        rhats = [rgm._rank_normalized_rhat(tr2[:, :, :, d]) for d in range(ndim)]
        pooled = np.concatenate([tr2[0], tr2[1]], axis=1)
        taus, esss = [], []
        for d in range(ndim):
            td, ed = rgm._sokal_tau_and_ess(pooled[:, :, d])
            taus.append(td)
            esss.append(ed)
        return float(max(rhats)), float(min(esss)), float(max(taus)), float(tr2.shape[1] / max(taus))

    max_rhat, min_ess, max_tau, min_ntau = _stats(traces)
    if (max_rhat > 1.015 or min_ntau < target_ntau) and n_steps < 18000:
        ext_steps = min(10000, max(base_steps, int(math.ceil(target_ntau * max_tau * 1.15)) - n_steps))
        ext_steps = max(ext_steps, 4000)
        with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("fork")) as pool:
            outs2 = list(pool.map(_run_mcmc_worker, [(name, mode, bias_scale, e, ext_steps, outs[e]["final_pos"], outs[e]["final_logp"]) for e in (0, 1)]))
        traces = np.concatenate([traces, np.stack([o["trace"] for o in outs2], axis=0)], axis=1)
        max_rhat, min_ess, max_tau, min_ntau = _stats(traces)

    flat = traces.reshape(-1, ndim)
    names = ["log10_kp", "ms", "eta_star", "alpha_star", "M_turn", "sigma_uv", "gamma_z"]
    if mode == "hmf_const":
        names.append("delta_hmf")
    elif mode == "hmf_c0c1":
        names.extend(["delta_c0", "delta_c1"])

    pstats = {}
    for d, pn in enumerate(names):
        q16, q50, q84 = np.percentile(flat[:, d], [16.0, 50.0, 84.0])
        pstats[pn] = {"q16": float(q16), "q50": float(q50), "q84": float(q84)}

    kp_s = 10.0 ** flat[:, 0]
    ms_s = flat[:, 1]
    cond = {}
    for kp_lm in rgm.LANDMARK_KPS:
        m = np.abs(np.log10(kp_s / kp_lm)) <= 0.12
        cond[str(kp_lm)] = {
            "n": int(np.sum(m)),
            "ms_68": float(np.percentile(ms_s[m], 68.0)) if np.sum(m) >= 100 else None,
            "ms_95": float(np.percentile(ms_s[m], 95.0)) if np.sum(m) >= 100 else None,
        }

    # Evaluate JADES clustering predictions on 1000 thinned draws
    tbl = _SHARED_EXT["tbl"]
    k_pl, P_pl = v1.get_base_pl_spectrum()
    sig0_pl, dlns_pl = v1.sigma_and_slope(p2.M_GRID, k_pl, P_pl, h=p2.H, om0=p2.OM0)
    rng_t = np.random.default_rng(1234)
    idx_sub = rng_t.choice(len(flat), size=min(1000, len(flat)), replace=False)
    b106 = []
    chi2_b_med_rows = []
    for k_idx in idx_sub:
        th = flat[k_idx]
        # Compute on z_jades bins
        rows_b = p2.predict_threshold_clustering_dalmasso24(
            k_pl,
            P_pl,
            sig0_pl,
            dlns_pl,
            eta_star=float(th[2]),
            alpha_star=float(th[3]),
            M_turn_log10=float(th[4]),
            sigma_uv=float(th[5]),
            gamma_z=float(th[6]),
            dust_mode="none",
            hmf="despali16_soapcal",
        )
        # Note: exact BT(kp, ms) bias vs PL bias uses sig0(kp, ms), evaluate at exact posterior draw
        k_bt, P_bt = v1.bt_power_spectrum(float(10.0 ** th[0]), float(th[1]), norm="As_fixed")
        sig0_bt, dlns_bt = v1.sigma_and_slope(p2.M_GRID, k_bt, P_bt, h=p2.H, om0=p2.OM0)
        rows_bt = p2.predict_threshold_clustering_dalmasso24(
            k_bt,
            P_bt,
            sig0_bt,
            dlns_bt,
            eta_star=float(th[2]),
            alpha_star=float(th[3]),
            M_turn_log10=float(th[4]),
            sigma_uv=float(th[5]),
            gamma_z=float(th[6]),
            dust_mode="smc",
            hmf="despali16_soapcal",
        )
        b_list = [r["b_pred_T10_sig8pl"] * (bias_scale if mode == "joint_SOAP" else 1.0) for r in rows_bt]
        b106.append(b_list[-1])
        chi2_b_med_rows.append(b_list)
    b_arr = np.asarray(chi2_b_med_rows, dtype=float)
    b_q50_bins = np.median(b_arr, axis=0)
    chi2_b = float(
        sum(
            ((b_q50_bins[i] - r["b_obs"] * (0.828 / p2.SIGMA8_PL)) / (r["b_err"] * (0.828 / p2.SIGMA8_PL))) ** 2
            for i, r in enumerate(ds_mod.DALMASSO24_TABLE1)
        )
    )
    b106_q = [float(x) for x in np.percentile(b106, [16.0, 50.0, 84.0])]

    out = {
        "name": name,
        "mode": mode,
        "bias_scale": bias_scale,
        "n_steps": int(traces.shape[1]),
        "max_rhat": max_rhat,
        "min_ess": min_ess,
        "max_tau": max_tau,
        "min_nsteps_over_tau": min_ntau,
        "param_stats": pstats,
        "cond_ms95_by_kp": cond,
        "b_z10p6_q16_50_84": b106_q,
        "chi2_b_dalmasso_med": chi2_b,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"[MCMC {name}] n_steps={out['n_steps']} Rhat={max_rhat:.4f} N/tau={min_ntau:.1f} ms95@1={cond['1.0']['ms_95']:.3f} b10.6={b106_q[1]:.2f} chi2_b={chi2_b:.2f} ({out['elapsed_s']}s)", flush=True)
    return out


# ==============================================================================
# Check 3C: Self-consistent beta(M_UV^obs) & ext_blockcv_zevol Dust Ablation
# ==============================================================================
def muv_obs_selfconsistent_smc(muv_int: np.ndarray, z: float) -> np.ndarray:
    """Exact closed-form fixed point of M_obs = M_int + max(0, 1.1 * (beta(M_obs, z) + 2.23))."""
    beta0 = float(np.clip(-2.00 - 0.09 * (z - 6.0), -2.55, -1.80))
    # Above M_crit (fainter), beta <= -2.23 so A_UV == 0 -> M_obs == M_int
    # Brighter than M_crit (M_int < M_crit): M_obs = (M_int + 1.1*(beta0 + 2.23 - 0.14*19.5)) / (1 + 1.1*0.14)
    a_slope = 0.14
    c_dust = 1.1 * (beta0 + 2.23 - a_slope * 19.5)
    m_crit = (beta0 + 2.23) / a_slope - 19.5
    m_obs_dusty = (muv_int + c_dust) / (1.0 + 1.1 * a_slope)
    m_obs = np.where(muv_int < m_crit, m_obs_dusty, muv_int)
    # Verify exact fixed point residual < 1e-12
    chk = m_obs - (muv_int + np.maximum(0.0, 1.1 * ((beta0 - a_slope * (m_obs + 19.5)) + 2.23)))
    assert float(np.max(np.abs(chk))) < 1e-12
    return m_obs


def fit_dataset_dust_aware(
    ds: dict[str, Any],
    hmf_dict: dict[float, tuple[np.ndarray, np.ndarray]],
    scv: np.ndarray,
    *,
    dust_mode: str,
    seeds: list[np.ndarray],
) -> dict[str, Any]:
    """Optimize 5 galaxy params (eta, alpha, M_turn, sigma_uv, gamma_z) with optional self-consistent beta(M_obs)."""
    bounds = p2.V2_PARK_BOUNDS
    lo = np.array([bounds["eta_star"][0], bounds["alpha_star"][0], bounds["M_turn"][0], 0.05, -3.5], dtype=float)
    hi = np.array([bounds["eta_star"][1], bounds["alpha_star"][1], bounds["M_turn"][1], 1.20, 3.5], dtype=float)
    ln_M = p2.LN_M_GRID
    ob_om_k = (p2.OB0 / p2.OM0) / p2.KAPPA_UV
    z_list = ds["unique_z"]

    def predict(theta: np.ndarray) -> np.ndarray:
        eta, astar, mturn, sig_uv, gam_z = [float(x) for x in theta]
        duty = np.exp(-(10.0 ** np.clip(mturn - p2.LOG10_M_GRID, -300.0, 300.0)))
        pred = np.empty(ds["n_pts"], dtype=float)
        for zv in z_list:
            msk = ds["z_masks"][zv]
            dn_z = hmf_dict[zv][0]
            H_yr = float(v1.H_per_yr(zv, h=p2.H, om0=p2.OM0))
            f10_eff = (10.0 ** eta) * p2.T_STAR_CAP_REF * (((1.0 + zv) / 7.0) ** gam_z)
            f_star = np.minimum(1.0, f10_eff * ((p2.M_GRID / 1e10) ** astar))
            sfr = f_star * p2.M_GRID * (ob_om_k * H_yr / p2.T_STAR_CAP_REF)
            muv_int = p2.MUV_ZEROPOINT - 2.5 * np.log10(np.maximum(sfr, 1e-300))
            if dust_mode == "none":
                muv_mean = muv_int
            elif dust_mode == "smc":
                muv_mean = muv_int + p2.dust_attenuation_auv(muv_int, zv, dust_mode="smc")
            elif dust_mode == "meurer":
                muv_mean = muv_int + p2.dust_attenuation_auv(muv_int, zv, dust_mode="meurer")
            elif dust_mode == "smc_obs_selfconsistent":
                muv_mean = muv_obs_selfconsistent_smc(muv_int, zv)
            else:
                raise ValueError(dust_mode)
            M_obs_z = ds["MUV"][msk]
            W_obs_z = ds["width"][msk]
            lo_e = (M_obs_z[:, None] - 0.5 * W_obs_z[:, None] - muv_mean[None, :]) / sig_uv
            hi_e = lo_e + W_obs_z[:, None] / sig_uv
            prob = np.where(lo_e > 0.0, ndtr(-lo_e) - ndtr(-hi_e), ndtr(hi_e) - ndtr(lo_e))
            pred[msk] = np.trapezoid(prob * (dn_z * duty)[None, :], ln_M, axis=1) / W_obs_z
        return pred

    def resid(theta: np.ndarray) -> np.ndarray:
        pr = predict(theta)
        _, rw, _ = p2.compute_chi2_and_whiten_residuals(ds, pr, asym_errors=True, sigma_cv_frac=scv)
        return np.concatenate([rw, [(theta[3] - 0.55) / 0.20, theta[4] / 1.50]])

    best_res = None
    for sd in seeds:
        x0 = np.clip(np.asarray(sd, dtype=float), lo + 1e-4, hi - 1e-4)
        res = least_squares(resid, x0, bounds=(lo, hi), method="trf", xtol=1e-7, ftol=1e-7, gtol=1e-7, max_nfev=450)
        if best_res is None or res.cost < best_res.cost:
            best_res = res
    assert best_res is not None
    chi2_tot = float(2.0 * best_res.cost)
    return {"theta": best_res.x, "chi2_total": chi2_tot}


def run_dust_and_z145_checks(tbl: dict[str, Any], scv_ext: np.ndarray) -> dict[str, Any]:
    dsext = tbl["dsext"]
    hmf_cache = tbl["hmf_cache"]
    kp_grid = tbl["kp"]
    ms_grid = tbl["ms"]
    # Evaluate PL, BT1, gmin(2.244, 2.375), plus kp=1.0 ms_grid=[0.5..4.0] every 0.25 step
    ms_eval = np.round(np.arange(0.5, 4.01, 0.25), 3)
    i_kp1 = int(np.argmin(np.abs(kp_grid - 1.0)))
    i_gm = int(np.argmin(np.abs(kp_grid - 2.244)))
    j_gm = int(np.argmin(np.abs(ms_grid - 2.375)))

    seeds = [
        np.array([-1.04, 0.40, 9.52, 0.55, 0.33]),
        np.array([-1.30, 0.58, 9.35, 0.65, 0.00]),
    ]

    def _hmf_sub(grid_cell: dict[str, Any], z_keys: list[float]) -> dict[float, tuple[np.ndarray, np.ndarray]]:
        return {zv: grid_cell["hmfs"]["despali16_soapcal"][zv] for zv in z_keys}

    # Check 3C: Dust ablation on ext_blockcv_zevol
    dust_out = {}
    for dm in ("none", "smc", "meurer", "smc_obs_selfconsistent"):
        f_pl = fit_dataset_dust_aware(dsext, _hmf_sub(hmf_cache["pl"], dsext["unique_z"]), scv_ext, dust_mode=dm, seeds=seeds)
        f_gm = fit_dataset_dust_aware(dsext, _hmf_sub(hmf_cache["grid"][i_gm][j_gm], dsext["unique_z"]), scv_ext, dust_mode=dm, seeds=seeds + [f_pl["theta"]])
        col_c = []
        last_th = f_pl["theta"]
        for ms_v in ms_eval:
            j = int(np.argmin(np.abs(ms_grid - ms_v)))
            fj = fit_dataset_dust_aware(dsext, _hmf_sub(hmf_cache["grid"][i_kp1][j], dsext["unique_z"]), scv_ext, dust_mode=dm, seeds=seeds + [last_th])
            last_th = fj["theta"]
            col_c.append(fj["chi2_total"])
        col_arr = np.asarray(col_c, dtype=float)
        j_15 = int(np.argmin(np.abs(ms_eval - 1.5)))
        dust_out[dm] = {
            "chi2_PL": f_pl["chi2_total"],
            "chi2_gmin_node": f_gm["chi2_total"],
            "chi2_BT1": float(col_arr[j_15]),
            "dchi2_BT1_vs_PL": float(col_arr[j_15] - f_pl["chi2_total"]),
            "col_chi2": col_arr.tolist(),
            "limits_vs_PL": rgm._extract_col_limits(ms_eval, col_arr, f_pl["chi2_total"]) if hasattr(rgm, "_extract_col_limits") else None,
            "limits_vs_min": _col_limits(ms_eval, col_arr, min(f_gm["chi2_total"], float(np.min(col_arr)))),
        }
        dust_out[dm]["limits_vs_PL"] = _col_limits(ms_eval, col_arr, f_pl["chi2_total"])
        print(f"[Dust {dm:22s}] PL={f_pl['chi2_total']:.2f} BT1={col_arr[j_15]:.2f} dchi2={col_arr[j_15]-f_pl['chi2_total']:+.2f} ms95_vs_min={dust_out[dm]['limits_vs_min']['1D_95']}", flush=True)

    # Check 4B: Donnan+24 z=14.5 49-point dataset under ext_blockcv_zevol
    b21 = ds_mod.parse_bouwens21_z6to8(convert_to_planck18=True)
    d24 = ds_mod.load_donnan24_full(convert_to_planck18=True)
    rows49 = [r for r in (b21 + d24) if r["z"] <= 14.5 and r["MUV"] >= -21.35 and r["phi"] > 0.0]
    ds49 = ds_mod._pack_dataset(rows49, "uvlf_ext_b21_d24_z145")
    assert ds49["n_pts"] == 49
    scv49 = p2.compute_survey_cv_template(ds49)["sigma_cv_frac"]
    z49 = ds49["unique_z"]
    g49 = {zv: v1.growth_factor(zv, om0=p2.OM0) for zv in z49}

    def _hmf49(kp: float | None, ms: float | None) -> dict[float, tuple[np.ndarray, np.ndarray]]:
        k_s, p_s = v1.get_base_pl_spectrum() if kp is None else v1.bt_power_spectrum(kp, ms, norm="As_fixed")
        sig0, dlns = v1.sigma_and_slope(p2.M_GRID, k_s, p_s, h=p2.H, om0=p2.OM0)
        return {zv: (dn := p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, sig0, dlns, hmf="despali16_soapcal", D_z=g49[zv]), np.log(np.maximum(dn, 1e-300))) for zv in z49}

    f49_pl = fit_dataset_dust_aware(ds49, _hmf49(None, None), scv49, dust_mode="smc", seeds=seeds)
    f49_gm = fit_dataset_dust_aware(ds49, _hmf49(2.244, 2.375), scv49, dust_mode="smc", seeds=seeds + [f49_pl["theta"]])
    col49 = []
    last49 = f49_pl["theta"]
    for ms_v in ms_eval:
        fj = fit_dataset_dust_aware(ds49, _hmf49(1.0, float(ms_v)), scv49, dust_mode="smc", seeds=seeds + [last49])
        last49 = fj["theta"]
        col49.append(fj["chi2_total"])
    col49_arr = np.asarray(col49, dtype=float)
    j_15 = int(np.argmin(np.abs(ms_eval - 1.5)))
    z145_out = {
        "n_pts": 49,
        "chi2_PL": f49_pl["chi2_total"],
        "chi2_gmin_node": f49_gm["chi2_total"],
        "chi2_BT1": float(col49_arr[j_15]),
        "dchi2_BT1_vs_PL": float(col49_arr[j_15] - f49_pl["chi2_total"]),
        "limits_vs_PL": _col_limits(ms_eval, col49_arr, f49_pl["chi2_total"]),
        "limits_vs_min": _col_limits(ms_eval, col49_arr, min(f49_gm["chi2_total"], float(np.min(col49_arr)))),
    }
    print(f"[z=14.5 49pt] PL={f49_pl['chi2_total']:.2f} BT1={col49_arr[j_15]:.2f} dchi2={col49_arr[j_15]-f49_pl['chi2_total']:+.2f} ms95_vs_min={z145_out['limits_vs_min']['1D_95']}", flush=True)
    return {"ms_eval": ms_eval.tolist(), "dust_ablation_blockcv_zevol": dust_out, "z145_sensitivity_49pt": z145_out}


def _col_limits(ms_grid: np.ndarray, col: np.ndarray, chi2_ref: float) -> dict[str, str]:
    j_ns = int(np.argmin(np.abs(ms_grid - p2.NS)))
    out = {}
    for label, dchi2 in [("2D_95", 5.99146), ("1D_95", 3.84146), ("1D_onesided_95", 2.70554)]:
        target = chi2_ref + dchi2
        j_start = int(np.argmin(col)) if col[j_ns] > target else j_ns
        if col[j_start] > target:
            out[label] = "outside_island"
            continue
        found = ">4.0"
        for j in range(j_start, len(ms_grid) - 1):
            if col[j] <= target < col[j + 1]:
                frac = (target - col[j]) / max(col[j + 1] - col[j], 1e-12)
                found = f"{ms_grid[j] + frac * (ms_grid[j + 1] - ms_grid[j]):.3f}"
                break
        out[label] = found
    return out


# ==============================================================================
# Check 4A: Chabanier+2019 eBOSS DR14 Lyman-alpha Forest Exclusion
# ==============================================================================
def run_chabanier19_lya(tbl: dict[str, Any]) -> dict[str, Any]:
    lya_path = RESULTS / "chabanier19_dr14_pm3d_19kbins.txt"
    arr = np.loadtxt(lya_path, dtype=float)
    assert arr.shape == (19, 3), f"Unexpected shape {arr.shape}"
    k_raw, p_raw, sig_raw = arr[:, 0], arr[:, 1], arr[:, 2]

    # Chabanier+19 DR14_pm3d_19kbins.txt convention verified in marius311/mpk_compilation/notebooks/mpk_compilation.ipynb:
    # k_lyaf is in physical Mpc^-1 (plotted as k_lyaf / h), while Pk_lyaf & sigma_Pk are in (Mpc/h)^3 (compared to h^3 * P_Mpc3).
    k_pl_h, p_pl_h3 = v1.get_base_pl_spectrum()
    k_h_of_lya = k_raw / p2.H
    p_pl_matched = np.exp(np.interp(np.log(k_h_of_lya), np.log(k_pl_h), np.log(p_pl_h3)))
    chi2_pl = float(np.sum(((p_raw - p_pl_matched) / sig_raw) ** 2))
    unit_mode = "k_in_Mpc^-1_and_P_in_(Mpc/h)^3"
    assert chi2_pl / 19.0 < 2.5, f"Chabanier+19 PL chi2/dof too large: {chi2_pl:.2f}"
    print(f"[Chabanier+19 LyA] verified units={unit_mode}, chi2_PL={chi2_pl:.2f}/19", flush=True)

    kp_grid = tbl["kp"]
    ms_grid = tbl["ms"]
    excl = []
    for kp in kp_grid:
        c_col = []
        for ms in ms_grid:
            k_h, p_h3 = v1.bt_power_spectrum(float(kp), float(ms), norm="As_fixed")
            p_th = np.exp(np.interp(np.log(k_h_of_lya), np.log(k_h), np.log(p_h3)))
            c_col.append(float(np.sum(((p_raw - p_th) / sig_raw) ** 2)))
        lim = _col_limits(ms_grid, np.asarray(c_col, dtype=float), chi2_pl)
        excl.append({"kp": float(kp), **lim})

    print(f"[Chabanier+19 LyA] k_p=1.0 1D_95={next(r['1D_95'] for r in excl if abs(r['kp']-1.0)<0.05)}, k_p=2.0 1D_95={next(r['1D_95'] for r in excl if abs(r['kp']-2.0)<0.1)}", flush=True)
    return {
        "unit_mode": unit_mode,
        "chi2_PL": chi2_pl,
        "n_kbins": 19,
        "k_min_hmpc": float(np.min(k_h_of_lya)),
        "k_max_hmpc": float(np.max(k_h_of_lya)),
        "exclusion_vs_PL": excl,
    }


def main() -> None:
    t0_all = time.time()
    tbl = _prepare_tables_with_jades()
    scv = p2.compute_survey_cv_template(tbl["dsext"])["sigma_cv_frac"]
    _SHARED_EXT["tbl"] = tbl
    _SHARED_EXT["scv"] = scv

    # Check 4A first (fast sanity gate)
    lya_res = run_chabanier19_lya(tbl)

    # Check 3A + 3B: MCMC variants
    mcmc_res = {}
    mcmc_res["joint_uvlf_jades_T10"] = run_mcmc_variant("joint_uvlf_jades_T10", "joint_T10", 1.0, 9000, 50.0)
    mcmc_res["joint_uvlf_jades_SOAPcal"] = run_mcmc_variant("joint_uvlf_jades_SOAPcal", "joint_SOAP", 0.933524, 9000, 50.0)
    mcmc_res["hmf_marg_const_10p56"] = run_mcmc_variant("hmf_marg_const_10p56", "hmf_const", 1.0, 10000, 50.0)
    mcmc_res["hmf_marg_c0c1_prior"] = run_mcmc_variant("hmf_marg_c0c1_prior", "hmf_c0c1", 1.0, 10000, 50.0)

    # Check 3C + 4B: Profile sensitivity
    prof_res = run_dust_and_z145_checks(tbl, scv)

    out = {
        "meta": {
            "bicubic_sigma0_max_rel_err": tbl["max_sig0_rel_err"],
            "total_elapsed_s": round(time.time() - t0_all, 2),
        },
        "chabanier19_lya": lya_res,
        "mcmc_extensions": mcmc_res,
        "profile_sensitivity": prof_res,
    }
    out_p = RESULTS / "trackd_closure_extensions_20261128.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved {out_p} in {out['meta']['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
