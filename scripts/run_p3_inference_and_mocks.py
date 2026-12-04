"""P3 (G5) Pure gravityCU-Calibrated Inference, Observational Audit, Mock Calibration & Forecast.

Self-contained pipeline anchored 100% on the 45 archived gravityCU 512^3 simulations:
  1. Pure gravityCU HMF & non-universal b_h(nu, n_eff) calibration + LOMO cross-validation.
  2. Nonlinear Limber R_NL(theta, z) audit + JADES Dalmasso+24 completeness/LP comparison
     + independent Harikane+22 & EIGER VI [OIII] selection checks (never double-counted).
  3. Formal normalized joint inference under unified priors across 4 configurations
     (LF-only, Clustering-only, LF+Clustering, completeness-marginalized + LP ceiling).
  4. 300 PL/BT mock injection-recovery calibration resolving Davies' problem on m_s = n_s.
  5. Quantitative next-generation survey precision & (k_p, m_s) exclusion forecast.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import interp1d
from scipy.optimize import least_squares, linprog
from scipy.spatial import cKDTree
from scipy.special import j0, ndtr

from measure_g1_fixedlf_sham import (
    DELTA_C,
    G_GRAV,
    H,
    H0,
    NS,
    OL0,
    OM0,
    bin_power_from_dk,
    cic_deposit_3d,
    compute_dk_deconv,
    growth_factor,
    halo_bias_tinker10_200m,
)

C_KM_S = 299792.458
OB0 = 0.0493
SIGMA8_PL = 0.8111
T_STAR_CAP_REF = 0.50
KAPPA_UV = 1.15e-28
MUV_ZEROPOINT = 51.63

MODELS: list[tuple[str, float | None, float | None]] = [
    ("PL", None, None),
    ("BT1", 1.0, 1.5),
    ("BT10", 10.0, 1.5),
    ("BT1_ms2", 1.0, 2.0),
    ("BT3_ms25", 3.0, 2.5),
]
BOXES = [25, 50, 128]
SEEDS = ["s1", "s2", "s3"]
LOGM_GRID = np.linspace(8.5, 14.0, 111)  # 0.05-dex grid
M_GRID_MSUN = 10.0**LOGM_GRID
LN_M_GRID = LOGM_GRID * math.log(10.0)

DALMASSO24_TABLE1: list[dict[str, float]] = [
    {"z_lo": 5.0, "z_hi": 6.0, "z_mean": 5.5, "Aw": 0.6, "Aw_err": 0.3, "b_obs": 2.1, "b_err": 0.6, "Muv_lim": -15.5},
    {"z_lo": 6.0, "z_hi": 7.0, "z_mean": 6.5, "Aw": 0.8, "Aw_err": 0.3, "b_obs": 3.1, "b_err": 0.5, "Muv_lim": -15.8},
    {"z_lo": 7.0, "z_hi": 8.0, "z_mean": 7.4, "Aw": 0.9, "Aw_err": 0.4, "b_obs": 4.1, "b_err": 0.8, "Muv_lim": -16.2},
    {"z_lo": 8.0, "z_hi": 9.0, "z_mean": 8.5, "Aw": 1.8, "Aw_err": 0.4, "b_obs": 5.2, "b_err": 0.7, "Muv_lim": -16.6},
    {"z_lo": 9.0, "z_hi": 10.0, "z_mean": 9.3, "Aw": 1.9, "Aw_err": 0.6, "b_obs": 7.2, "b_err": 1.5, "Muv_lim": -17.0},
    {"z_lo": 10.0, "z_hi": 11.0, "z_mean": 10.6, "Aw": 2.5, "Aw_err": 1.1, "b_obs": 9.6, "b_err": 1.7, "Muv_lim": -17.3},
]


def comoving_distance_mpc(z: float) -> float:
    val, _ = quad(lambda zp: C_KM_S / (H0 * math.sqrt(OM0 * (1.0 + zp) ** 3 + OL0)), 0.0, z, epsrel=1e-10)
    return float(val)


def hubble_per_yr(z: float) -> float:
    # 1 km/s/Mpc = 1.02271e-12 yr^-1
    h_kms_mpc = H0 * math.sqrt(OM0 * (1.0 + z) ** 3 + OL0)
    return h_kms_mpc * 1.022712165e-12


def despali16_dn_dlnm_mpc3(sig0: np.ndarray, dlns_dlnm: np.ndarray, z: float, dz: float) -> np.ndarray:
    """Despali+16 M200m HMF dn/dlnM in cMpc^-3."""
    nu = DELTA_C / (sig0 * dz)
    omz = OM0 * ((1.0 + z) ** 3) / (OM0 * ((1.0 + z) ** 3) + OL0)
    x_om = omz - 1.0
    dvir = 18.0 * (math.pi**2) + 82.0 * x_om - 39.0 * (x_om**2)
    x = math.log10(200.0 / dvir)
    a = 0.4332 * (x**2) + 0.2263 * x + 0.7665
    p = -0.1151 * (x**2) + 0.2554 * x + 0.2488
    A = -0.1362 * x + 0.3292
    f_nu = 2.0 * A * math.sqrt(a / (2.0 * math.pi)) * (1.0 + (a * nu**2) ** (-p)) * nu * np.exp(-0.5 * a * nu**2)
    rho_m0_msun_mpc3 = OM0 * (3.0 * (H0**2) / (8.0 * math.pi * G_GRAV)) * 1.0e10
    return (rho_m0_msun_mpc3 / M_GRID_MSUN) * np.abs(dlns_dlnm) * f_nu


def load_pl_spectrum(pl_pk_path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(pl_pk_path, dtype=np.float64)
    k_h = np.asarray(data[:, 0], dtype=np.float64)
    p_h3 = np.asarray(data[:, 1], dtype=np.float64)
    order = np.argsort(k_h)
    return k_h[order], p_h3[order]


class SpectrumEvaluator:
    """Fast vectorized top-hat sigma(M), dln(sigma)/dlnM, and n_eff(M) evaluator."""

    def __init__(self, k_h: np.ndarray, p_pl_h3: np.ndarray) -> None:
        self.k_h = k_h
        self.p_pl_h3 = p_pl_h3
        self.ln_k = np.log(k_h)
        rho_m0 = OM0 * (3.0 * (H0**2) / (8.0 * math.pi * G_GRAV)) * 1.0e10
        r_hmpc = ((3.0 * M_GRID_MSUN / (4.0 * math.pi * rho_m0)) ** (1.0 / 3.0)) * H
        x = r_hmpc[:, None] * k_h[None, :]
        w = np.where(x < 1e-4, 1.0 - 0.1 * x * x, 3.0 * (np.sin(x) - x * np.cos(x)) / (x**3))
        # Kernel matrix K_{m, k} so sigma^2(M) = trapz(K_{m, k} * P(k), ln_k)
        # Use trapezoidal weights along ln_k for ultra-fast matrix multiply!
        dlnk = np.empty_like(self.ln_k)
        dlnk[0] = 0.5 * (self.ln_k[1] - self.ln_k[0])
        dlnk[-1] = 0.5 * (self.ln_k[-1] - self.ln_k[-2])
        dlnk[1:-1] = 0.5 * (self.ln_k[2:] - self.ln_k[:-2])
        self.kern = ((k_h[None, :] ** 3) / (2.0 * math.pi * math.pi)) * (w**2) * dlnk[None, :]
        # Exact derivative d(W^2)/dlnR for analytic dlns/dlnM = (1/3) dln(sigma)/dlnR
        sin_x, cos_x = np.sin(x), np.cos(x)
        dw_dx = np.where(x < 1e-4, -0.2 * x, 3.0 * ((x * x - 3.0) * sin_x + 3.0 * x * cos_x) / (x**4))
        self.dkern_dlnr = ((k_h[None, :] ** 3) / (2.0 * math.pi * math.pi)) * (2.0 * w * x * dw_dx) * dlnk[None, :]

    def pk_h3(self, kp: float | None, ms: float | None) -> np.ndarray:
        p = self.p_pl_h3.copy()
        if kp is not None and ms is not None and abs(ms - NS) > 1e-9:
            msk = self.k_h > float(kp)
            p[msk] *= (self.k_h[msk] / float(kp)) ** (float(ms) - NS)
        return p

    def sigma_dlns_neff(self, kp: float | None, ms: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = self.pk_h3(kp, ms)
        sig2 = np.maximum(self.kern @ p, 1e-30)
        sig0 = np.sqrt(sig2)
        dsig2_dlnr = self.dkern_dlnr @ p
        dlns_dlnm = (1.0 / 6.0) * (dsig2_dlnr / sig2)
        n_eff = -3.0 - 2.0 * dlns_dlnm
        return sig0, dlns_dlnm, n_eff


# ==============================================================================
# SECTION 1: Differential b_h & HMF Extraction + gravityCU Calibration & LOMO
# ==============================================================================


def find_run_dir(run_id: str, search_dirs: list[Path]) -> Path | None:
    for d in search_dirs:
        p = d / run_id
        if (p / "summary.json").exists():
            return p
    return None


def _extract_diff_bh_worker(task: tuple[str, int, str, str, float, str]) -> tuple[tuple[str, int, str, float], list[dict[str, Any]]]:
    """Extract 0.25-dex differential b_h(M) for complete halos (>=100*mp) from one snapshot."""
    mod, L, sname, rp_str, z_t, z_tag = task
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
    if m_comp.size == 0:
        return (mod, L, sname, z_t), []
    lm_comp = np.log10(m_comp)

    dk_m, kmag, mult = compute_dk_deconv(dm, box_mpc, 1)
    k_mm_mpc, p_mm, modes_mm = bin_power_from_dk(dk_m, None, kmag, mult, box_mpc, k_edges_mpc)
    k_mm_h = k_mm_mpc / H
    del dm

    lin_hi = 0.16 if box_hmpc >= 100.0 else (0.30 if box_hmpc >= 45.0 else 0.55)
    sel_lin = np.isfinite(p_mm) & np.isfinite(k_mm_h) & (modes_mm > 0) & (k_mm_h <= lin_hi)
    if not np.any(sel_lin):
        sel_lin = np.where(np.isfinite(p_mm) & (modes_mm > 0))[0][:2]
    w_k = modes_mm[sel_lin]

    edges = np.arange(math.floor(math.log10(100.0 * m_part) / 0.25) * 0.25, math.ceil(float(np.max(lm_comp)) / 0.25) * 0.25 + 0.01, 0.25)
    rows: list[dict[str, Any]] = []
    for b in range(len(edges) - 1):
        lo_e, hi_e = float(edges[b]), float(edges[b + 1])
        # Keep only strictly complete bins
        if lo_e < math.log10(100.0 * m_part) - 1e-6:
            continue
        msk = (lm_comp >= lo_e) & (lm_comp < hi_e)
        cnt = int(np.sum(msk))
        if cnt < 10:
            continue
        delta_g = cic_deposit_3d(com_comp[msk], box_mpc, mesh_grid)
        dk_g, _, _ = compute_dk_deconv(delta_g, box_mpc, 1)
        _, p_gm, _ = bin_power_from_dk(dk_g, dk_m, kmag, mult, box_mpc, k_edges_mpc)
        b_of_k = p_gm / p_mm
        b_lin = float(np.sum(w_k * b_of_k[sel_lin]) / np.sum(w_k))
        rows.append(
            {
                "logm_lo": round(lo_e, 3),
                "logm_hi": round(hi_e, 3),
                "m_mean": float(np.mean(m_comp[msk])),
                "count": cnt,
                "dn_dlnM_mpc3": float(cnt) / (vol_mpc3 * 0.25 * math.log(10.0)),
                "b_lin": b_lin,
            }
        )
    return (mod, L, sname, z_t), rows


def build_and_calibrate_gravitycu(
    run_paths: dict[tuple[str, int, str], Path],
    spec_eval: SpectrumEvaluator,
    workers: int,
) -> dict[str, Any]:
    """Calibrate HMF and non-universal halo bias strictly from 45 gravityCU runs + LOMO CV."""
    z_cal_list = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 10.6, 11.0]
    tasks = []
    for z_t in z_cal_list:
        z_tag = f"{z_t:05.2f}".replace(".", "p")
        for L in BOXES:
            for sname in SEEDS:
                for mod, _, _ in MODELS:
                    rp = run_paths.get((mod, L, sname))
                    if rp is not None:
                        tasks.append((mod, L, sname, str(rp), z_t, z_tag))

    raw_bins: dict[tuple[str, int, str, float], list[dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, v in ex.map(_extract_diff_bh_worker, tasks, chunksize=4):
            raw_bins[k] = v

    # Precompute sig0, dlns, n_eff curves per simulated model
    mod_spec_curves = {m: spec_eval.sigma_dlns_neff(kp, ms) for m, kp, ms in MODELS}
    dz_map = {z: growth_factor(z) for z in z_cal_list}

    # Pool across 3 seeds per (mod, L, z, logm_lo)
    hmf_records: list[dict[str, Any]] = []
    bias_records: list[dict[str, Any]] = []

    for mod, _, _ in MODELS:
        sig0_g, dlns_g, neff_g = mod_spec_curves[mod]
        sig_fn = interp1d(LOGM_GRID, sig0_g, kind="cubic", bounds_error=False, fill_value="extrapolate")
        dlns_fn = interp1d(LOGM_GRID, dlns_g, kind="cubic", bounds_error=False, fill_value="extrapolate")
        neff_fn = interp1d(LOGM_GRID, neff_g, kind="cubic", bounds_error=False, fill_value="extrapolate")

        for L in BOXES:
            for z_t in z_cal_list:
                dz = dz_map[z_t]
                by_bin: dict[float, list[dict[str, Any]]] = {}
                for sname in SEEDS:
                    for r in raw_bins.get((mod, L, sname, z_t), []):
                        by_bin.setdefault(r["logm_lo"], []).append(r)

                for lo_e, rlist in sorted(by_bin.items()):
                    tot_cnt = sum(r["count"] for r in rlist)
                    if tot_cnt < 30:
                        continue
                    m_mean = float(np.average([r["m_mean"] for r in rlist], weights=[r["count"] for r in rlist]))
                    logm_m = math.log10(m_mean)
                    dn_mean = float(np.mean([r["dn_dlnM_mpc3"] for r in rlist]))
                    # For bias, weight seed measurements by count (only seeds with >=10 halos were recorded)
                    b_mean = float(np.average([r["b_lin"] for r in rlist], weights=[r["count"] for r in rlist]))
                    s0 = float(sig_fn(logm_m))
                    dl = float(dlns_fn(logm_m))
                    ne = float(neff_fn(logm_m))
                    nu = DELTA_C / (s0 * dz)

                    # Exact Despali16 at m_mean
                    omz = OM0 * ((1.0 + z_t) ** 3) / (OM0 * ((1.0 + z_t) ** 3) + OL0)
                    x_om = omz - 1.0
                    dvir = 18.0 * (math.pi**2) + 82.0 * x_om - 39.0 * (x_om**2)
                    xd = math.log10(200.0 / dvir)
                    ad = 0.4332 * (xd**2) + 0.2263 * xd + 0.7665
                    pd = -0.1151 * (xd**2) + 0.2554 * xd + 0.2488
                    Ad = -0.1362 * xd + 0.3292
                    f_nu = 2.0 * Ad * math.sqrt(ad / (2.0 * math.pi)) * (1.0 + (ad * nu**2) ** (-pd)) * nu * math.exp(-0.5 * ad * nu**2)
                    rho_m0 = OM0 * (3.0 * (H0**2) / (8.0 * math.pi * G_GRAV)) * 1.0e10
                    dn_d16 = (rho_m0 / m_mean) * abs(dl) * f_nu
                    bt10 = float(halo_bias_tinker10_200m(np.array([nu]))[0])

                    if dn_mean > 0.0 and dn_d16 > 0.0:
                        hmf_records.append(
                            {"mod": mod, "L": L, "z": z_t, "logm": logm_m, "nu": nu, "neff": ne, "cnt": tot_cnt, "log_rat": math.log(dn_mean / dn_d16)}
                        )
                    if b_mean > 0.2 and bt10 > 0.2:
                        bias_records.append(
                            {"mod": mod, "L": L, "z": z_t, "logm": logm_m, "nu": nu, "neff": ne, "cnt": tot_cnt, "log_rat": math.log(b_mean / bt10)}
                        )

    def fit_cal(records: list[dict[str, Any]]) -> dict[str, Any]:
        mods = np.array([r["mod"] for r in records])
        nus = np.clip(np.array([r["nu"] for r in records]), 1.2, 5.2)
        neffs = np.clip(np.array([r["neff"] for r in records]), -3.0, -1.2)
        y = np.array([r["log_rat"] for r in records])
        w = np.minimum(np.sqrt(np.array([r["cnt"] for r in records], dtype=np.float64)), math.sqrt(800.0))

        def solve_sub(msk: np.ndarray) -> np.ndarray:
            X = np.c_[np.ones(np.sum(msk)), nus[msk] - 2.0, neffs[msk] + 2.5]
            return np.linalg.lstsq(X * w[msk, None], y[msk] * w[msk], rcond=None)[0]

        coef = solve_sub(np.ones(len(records), dtype=bool))
        X_all = np.c_[np.ones(len(records)), nus - 2.0, neffs + 2.5]
        pred = X_all @ coef
        raw_rms = float(np.sqrt(np.mean((np.exp(y) - 1.0) ** 2)))
        cal_rms = float(np.sqrt(np.mean((np.exp(y - pred) - 1.0) ** 2)))

        per_mod = {}
        for m, _, _ in MODELS:
            mk = mods == m
            c_lo = solve_sub(~mk)
            p_lo = X_all[mk] @ c_lo
            per_mod[m] = {
                "n_bins": int(np.sum(mk)),
                "raw_rms": round(float(np.sqrt(np.mean((np.exp(y[mk]) - 1.0) ** 2))), 4),
                "cal_rms": round(float(np.sqrt(np.mean((np.exp(y[mk] - pred[mk]) - 1.0) ** 2))), 4),
                "lomo_rms": round(float(np.sqrt(np.mean((np.exp(y[mk] - p_lo) - 1.0) ** 2))), 4),
                "lomo_median_ratio": round(float(np.median(np.exp(y[mk] - p_lo))), 4),
            }
        return {
            "coef": [round(float(c), 5) for c in coef],
            "raw_rms": round(raw_rms, 4),
            "cal_rms": round(cal_rms, 4),
            "per_model_lomo": per_mod,
            "nu_vals": nus.tolist(),
            "neff_vals": neffs.tolist(),
            "raw_ratios": np.exp(y).tolist(),
            "cal_ratios": np.exp(y - pred).tolist(),
            "mods": mods.tolist(),
        }

    hmf_cal = fit_cal(hmf_records)
    bias_cal = fit_cal(bias_records)
    return {"hmf_cal": hmf_cal, "bias_cal": bias_cal, "raw_bins": raw_bins}


def calibrated_hmf_and_bias(
    spec_eval: SpectrumEvaluator,
    kp: float | None,
    ms: float | None,
    z: float,
    hmf_coef: list[float],
    bias_coef: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute gravityCU-calibrated dn/dlnM [cMpc^-3], b_h(M), and nu(M) on LOGM_GRID."""
    sig0, dlns, neff = spec_eval.sigma_dlns_neff(kp, ms)
    dz = growth_factor(z)
    nu = DELTA_C / (sig0 * dz)
    nu_c = np.clip(nu, 1.2, 5.2)
    ne_c = np.clip(neff, -3.0, -1.2)
    dn_base = despali16_dn_dlnm_mpc3(sig0, dlns, z, dz)
    dn_cal = dn_base * np.exp(hmf_coef[0] + hmf_coef[1] * (nu_c - 2.0) + hmf_coef[2] * (ne_c + 2.5))
    bt10 = halo_bias_tinker10_200m(nu)
    bh_cal = bt10 * np.exp(bias_coef[0] + bias_coef[1] * (nu_c - 2.0) + bias_coef[2] * (ne_c + 2.5))
    return dn_cal, bh_cal, nu


# ==============================================================================
# SECTION 2: R_NL Audit, Dalmasso+24 Fixed-LF & LP Check, Harikane+22, EIGER VI
# ==============================================================================


def run_nonlinear_limber_audit(
    run_paths: dict[tuple[str, int, str], Path],
    spec_eval: SpectrumEvaluator,
) -> dict[str, Any]:
    """Measure nonlinear P_mm/P_lin and w_NL(theta)/w_lin(theta) directly from 3-seed gravityCU runs."""
    thetas_arcsec = [5.0, 10.0, 20.0, 30.0, 60.0, 100.0, 150.0]
    arcsec_to_rad = math.pi / (180.0 * 3600.0)
    z_bins = [(5.5, 5.0, 6.0), (6.5, 6.0, 7.0), (7.4, 7.0, 8.0), (8.5, 8.0, 9.0), (9.3, 9.0, 10.0), (10.6, 10.0, 11.0)]
    mods_audit = [("PL", None, None), ("BT1", 1.0, 1.5), ("BT1_ms2", 1.0, 2.0), ("BT3_ms25", 3.0, 2.5)]

    # Preload 3-seed stitched nonlinear P_mm(k_h, z) for snap z in {5, 6, 7, 8, 9, 10, 10.6, 11}
    snap_zs = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 10.6, 11.0]
    z_key_map = {5.0: "z5", 6.0: "z6", 7.0: "z7", 8.0: "z8", 9.0: "z9", 10.0: "z10", 10.6: "z10.6", 11.0: "z11"}

    pmm_nl_cache: dict[tuple[str, float], tuple[np.ndarray, np.ndarray]] = {}
    for mod, kp, ms in mods_audit:
        p0_lin = spec_eval.pk_h3(kp, ms)
        for zs in snap_zs:
            dz = growth_factor(zs)
            # Load 3-seed box P_mm
            pts_k, pts_p = [], []
            for L, k_lo, k_hi in [(128, 0.045, 0.45), (50, 0.45, 1.5), (25, 1.5, 25.0)]:
                k_list, p_list = [], []
                for sname in SEEDS:
                    rp = run_paths.get((mod, L, sname))
                    if rp is None:
                        continue
                    summ = json.loads((rp / "summary.json").read_text(encoding="utf-8"))
                    pm = summ["snapshots"][z_key_map[zs]]["pmm"]
                    k_list.append(np.asarray(pm["k_hmpc"], dtype=np.float64))
                    p_list.append(np.asarray(pm["p_h3"], dtype=np.float64))
                k_arr = k_list[0]
                p_mean = np.mean(p_list, axis=0)
                sel = (k_arr >= k_lo) & (k_arr < k_hi)
                pts_k.append(k_arr[sel])
                pts_p.append(p_mean[sel])
            k_sim = np.concatenate(pts_k)
            p_sim = np.concatenate(pts_p)
            ord_s = np.argsort(k_sim)
            k_sim, p_sim = k_sim[ord_s], p_sim[ord_s]

            # Splice linear CosmoCU P(k, z) below k_sim[0] smoothly onto nonlinear gravityCU P_mm(k, z)
            k_grid = np.geomspace(1e-3, 40.0, 900)
            p_lin_grid = np.exp(np.interp(np.log(k_grid), np.log(spec_eval.k_h), np.log(p0_lin))) * (dz**2)
            p_nl_grid = p_lin_grid.copy()
            nl_mask = k_grid >= k_sim[0]
            p_nl_grid[nl_mask] = np.exp(np.interp(np.log(k_grid[nl_mask]), np.log(k_sim), np.log(p_sim)))
            pmm_nl_cache[(mod, zs)] = (p_lin_grid, p_nl_grid)

    k_grid = np.geomspace(1e-3, 40.0, 900)
    ln_k = np.log(k_grid)
    out: dict[str, Any] = {"thetas_arcsec": thetas_arcsec, "by_z": {}}

    for z_m, z_lo, z_hi in z_bins:
        zs_int = np.linspace(z_lo, z_hi, 11)
        chis_h = np.array([comoving_distance_mpc(z) * H for z in zs_int])
        Hz_c_h = np.array([100.0 * math.sqrt(OM0 * (1.0 + z) ** 3 + OL0) / C_KM_S for z in zs_int])
        # Flat-top N(z) over dz=1 bin for clean pure matter-projection kernel comparison
        Nz = np.ones_like(zs_int) / (z_hi - z_lo)

        z_snap_lo = float(math.floor(z_lo))
        z_snap_hi = 10.6 if z_hi == 11.0 else float(math.ceil(z_hi))
        # Wait: map smoothly across snap_zs
        z_out: dict[str, Any] = {}
        for mod, _, _ in mods_audit:
            # Interpolate log P(k, z) between bracketing snapshots
            i_hi = min(len(snap_zs) - 1, max(1, int(np.searchsorted(snap_zs, z_m))))
            i_lo = i_hi - 1
            z0_s, z1_s = snap_zs[i_lo], snap_zs[i_hi]
            w_z = np.clip((zs_int - z0_s) / max(z1_s - z0_s, 1e-6), 0.0, 1.0)
            pl0, pnl0 = pmm_nl_cache[(mod, z0_s)]
            pl1, pnl1 = pmm_nl_cache[(mod, z1_s)]

            w_lin_th, w_nl_th, r_nl_th = [], [], []
            for th in thetas_arcsec:
                th_rad = th * arcsec_to_rad
                args = (chis_h[:, None] * th_rad) * k_grid[None, :]
                j0_mat = j0(args)
                p_l_z = np.exp((1.0 - w_z[:, None]) * np.log(pl0[None, :]) + w_z[:, None] * np.log(pl1[None, :]))
                p_n_z = np.exp((1.0 - w_z[:, None]) * np.log(pnl0[None, :]) + w_z[:, None] * np.log(pnl1[None, :]))
                wp_l = np.trapezoid((k_grid[None, :] ** 2 / (2.0 * math.pi)) * p_l_z * j0_mat, ln_k, axis=1)
                wp_n = np.trapezoid((k_grid[None, :] ** 2 / (2.0 * math.pi)) * p_n_z * j0_mat, ln_k, axis=1)
                wl = float(np.trapezoid((Nz**2) * Hz_c_h * wp_l, zs_int))
                wn = float(np.trapezoid((Nz**2) * Hz_c_h * wp_n, zs_int))
                w_lin_th.append(wl)
                w_nl_th.append(wn)
                r_nl_th.append(wn / wl if wl > 0 else np.nan)

            z_out[mod] = {
                "w_lin": w_lin_th,
                "w_nl": w_nl_th,
                "R_NL": [round(x, 4) for x in r_nl_th],
                "R_NL_5_60": round(float(np.mean(r_nl_th[:5])), 4),
                "R_NL_30_150": round(float(np.mean(r_nl_th[3:])), 4),
            }
        # Ratio of matter-only w_NL vs PL at each theta
        for mod in ("BT1", "BT1_ms2", "BT3_ms25"):
            z_out[mod]["w_nl_matter_ratio_vs_PL"] = [
                round(z_out[mod]["w_nl"][i] / z_out["PL"]["w_nl"][i], 4) for i in range(len(thetas_arcsec))
            ]
        out["by_z"][f"{z_m:g}"] = z_out
    return out


def run_eiger_and_harikane_audits(
    run_paths: dict[tuple[str, int, str], Path],
    eiger_json: Path,
    harikane_csv: Path,
    spec_eval: SpectrumEvaluator,
    hmf_coef: list[float],
    bias_coef: list[float],
) -> dict[str, Any]:
    """Direct 3D halo cKDTree clustering vs EIGER VI [OIII] & Harikane+22 bright-end check."""
    eiger = json.loads(eiger_json.read_text(encoding="utf-8"))
    logm_min_oiii = float(eiger["flamingo_log10_Mhalo_min_OIII"]["median"])  # 10.56 Msun
    m_cut = 10.0**logm_min_oiii
    r_edges = np.array(
        [[b["R_min_hmpc"], b["R_max_hmpc"]] for b in eiger["chi_GG_table2"] if b["R_min_hmpc"] >= 0.30],
        dtype=np.float64,
    )

    eiger_comp: dict[str, Any] = {}
    for mod in ("PL", "BT1", "BT1_ms2", "BT3_ms25"):
        chi_seeds = []
        n_halos_s = []
        for sname in SEEDS:
            rp = run_paths.get((mod, 128, sname))
            # Check L=50 because L=128 completeness is 10^11.31 (> 10^10.56)! L=50 has completeness 10^10.08 (< 10^10.56)!
            rp50 = run_paths.get((mod, 50, sname))
            if rp50 is None:
                continue
            hz = np.load(rp50 / "snap_z06p00_halos.npz")
            m200m = np.asarray(hz["m200m_msun"], dtype=np.float64)
            com_h = np.asarray(hz["com_mpc"], dtype=np.float64) * H
            sel = m200m >= m_cut
            pos = np.mod(com_h[sel], 50.0)
            n_h = int(pos.shape[0])
            n_halos_s.append(n_h)
            tree = cKDTree(pos, boxsize=50.0)
            # Cumulative spherical pairs <= R
            chi_r = []
            for r_lo, r_hi in r_edges:
                c_hi = tree.count_neighbors(tree, r_hi) - n_h
                c_lo = tree.count_neighbors(tree, r_lo) - n_h
                dd = float(c_hi - c_lo)
                dvol = (4.0 / 3.0) * math.pi * (r_hi**3 - r_lo**3)
                rr = float(n_h * (n_h - 1)) * (dvol / (50.0**3))
                chi_r.append((dd / max(rr, 1.0)) - 1.0)
            chi_seeds.append(chi_r)

        arr = np.asarray(chi_seeds, dtype=np.float64)
        eiger_comp[mod] = {
            "r_bins_hmpc": r_edges.tolist(),
            "chi_mean_z6": [round(float(x), 3) for x in np.mean(arr, axis=0)],
            "chi_sem_z6": [round(float(x), 3) for x in (np.std(arr, axis=0, ddof=1) / math.sqrt(len(arr)))],
            "mean_n_halos_L50": round(float(np.mean(n_halos_s)), 1),
        }

    # Compare z=6.25 linear bias above 10^10.56 Msun
    eiger_table = [b for b in eiger["chi_GG_table2"] if b["R_min_hmpc"] >= 0.30]

    # Harikane+22 single non-nested bright-end points (z=4.9 M<-20.4, z=5.9 M<-21.2)
    with harikane_csv.open(newline="") as f:
        hrows = list(csv.DictReader(f))
    h_sel = [r for r in hrows if (float(r["z_mean"]) == 4.9 and float(r["MUV_threshold"]) == -20.4) or (float(r["z_mean"]) == 5.9 and float(r["MUV_threshold"]) == -21.2)]

    return {
        "eiger_vi": {
            "z_obs": eiger["z_mean"],
            "log10_M_min_oiii": logm_min_oiii,
            "obs_table": eiger_table,
            "gravitycu_L50_z6": eiger_comp,
            "note": "Excluded from UVLF-conditioned likelihood because [OIII] EW selection depends on ionizing flux & metallicity rather than M_UV alone.",
        },
        "harikane22_bright_check": h_sel,
    }


# ==============================================================================
# SECTION 3: Normalized Forward Model, Unified Inference, LP Ceilings & Mocks
# ==============================================================================


def build_uvlf_dataset(uvlf_json_path: Path) -> dict[str, Any]:
    """Load real observed Planck-18 Bouwens+21 (z=4.9..7.9) + Donnan+24 (z=9..12.5) bins."""
    raw = json.loads(uvlf_json_path.read_text(encoding="utf-8"))
    k_pl_dummy_z = ["5.0", "6.0", "7.0", "8.0", "9.0", "10.0", "11.0", "12.5"]
    rows = []
    for zk in k_pl_dummy_z:
        entry = raw[zk]
        zv = float(entry["z_obs"])
        for b in entry["bins"]:
            muv = float(b["MUV"])
            if muv < -21.35:
                continue
            if zv <= 8.5:
                area = 890.0 if muv <= -20.5 else (210.0 if muv <= -18.5 else 14.0)
            else:
                area = 369.2 if muv <= -19.0 else 50.5
            rows.append(
                {
                    "z": zv,
                    "MUV": muv,
                    "width": float(b["width"]),
                    "phi": float(b["phi"]),
                    "sigma_minus": float(b["sigma_minus"]),
                    "sigma_plus": float(b["sigma_plus"]),
                    "area_arcmin2": area,
                }
            )
    rows.sort(key=lambda r: (r["z"], r["MUV"]))
    z_arr = np.array([r["z"] for r in rows], dtype=np.float64)
    muv_arr = np.array([r["MUV"] for r in rows], dtype=np.float64)
    w_arr = np.array([r["width"] for r in rows], dtype=np.float64)
    phi_arr = np.array([r["phi"] for r in rows], dtype=np.float64)
    sm_arr = np.array([r["sigma_minus"] for r in rows], dtype=np.float64)
    sp_arr = np.array([r["sigma_plus"] for r in rows], dtype=np.float64)
    area_arr = np.array([r["area_arcmin2"] for r in rows], dtype=np.float64)
    unique_z = sorted(np.unique(z_arr).tolist())
    z_masks = {zv: (z_arr == zv) for zv in unique_z}
    return {
        "z": z_arr,
        "unique_z": unique_z,
        "z_masks": z_masks,
        "MUV": muv_arr,
        "width": w_arr,
        "phi": phi_arr,
        "sigma_minus": sm_arr,
        "sigma_plus": sp_arr,
        "sigma": 0.5 * (sm_arr + sp_arr),
        "area_arcmin2": area_arr,
        "n_pts": len(rows),
    }


def compute_block_cv_frac(ds: dict[str, Any], spec_eval: SpectrumEvaluator) -> np.ndarray:
    """Compute Planck-18 survey cosmic-variance fractional error per UVLF bin."""
    sig0_pl, _, _ = spec_eval.sigma_dlns_neff(None, None)
    arcmin2_to_sr = (math.pi / (180.0 * 60.0)) ** 2
    p_pl = spec_eval.pk_h3(None, None)
    ln_k = spec_eval.ln_k
    k_h = spec_eval.k_h

    sigma_cv = np.zeros(ds["n_pts"], dtype=np.float64)
    for zv in ds["unique_z"]:
        dz = 2.0 if zv >= 12.0 else 1.0
        chi_lo = comoving_distance_mpc(max(0.1, zv - 0.5 * dz)) * H
        chi_hi = comoving_distance_mpc(zv + 0.5 * dz) * H
        vol_sr = (chi_hi**3 - chi_lo**3) / 3.0
        Dz = growth_factor(zv)
        for i in np.where(ds["z_masks"][zv])[0]:
            nf = 3.0 if ds["area_arcmin2"][i] >= 150.0 else 2.0
            vol_h = vol_sr * (ds["area_arcmin2"][i] / nf) * arcmin2_to_sr
            r_eff = (3.0 * vol_h / (4.0 * math.pi)) ** (1.0 / 3.0)
            x = k_h * r_eff
            w = np.where(x < 1e-4, 1.0 - 0.1 * x * x, 3.0 * (np.sin(x) - x * np.cos(x)) / (x**3))
            sig_m = math.sqrt(max(float(np.trapezoid(((k_h**3) / (2.0 * math.pi * math.pi)) * p_pl * (w**2), ln_k)), 0.0)) * Dz
            logm_est = 10.5 - 0.35 * (ds["MUV"][i] + 18.0) - 0.08 * (zv - 6.0)
            s0 = float(np.interp(np.clip(logm_est, 8.5, 13.0), LOGM_GRID, sig0_pl))
            b_est = float(halo_bias_tinker10_200m(np.array([DELTA_C / (s0 * Dz)]))[0])
            sigma_cv[i] = float(np.clip(1.10 * b_est * sig_m / math.sqrt(nf), 0.10, 0.30))
    return sigma_cv


def whiten_uvlf_residuals(ds: dict[str, Any], phi_pred: np.ndarray, sigma_cv: np.ndarray) -> np.ndarray:
    r_raw = phi_pred - ds["phi"]
    sig_stat = np.maximum(np.where(r_raw >= 0.0, ds["sigma_plus"], ds["sigma_minus"]), 1e-30)
    r_white = np.empty_like(r_raw)
    for zv in ds["unique_z"]:
        msk = ds["z_masks"][zv]
        s = sig_stat[msk]
        u = sigma_cv[msk] * ds["phi"][msk]
        z_s = r_raw[msk] / s
        v = u / s
        v2 = float(np.dot(v, v))
        if v2 > 0.0:
            alpha = 1.0 - 1.0 / math.sqrt(1.0 + v2)
            r_white[msk] = z_s - alpha * (float(np.dot(v, z_s)) / v2) * v
        else:
            r_white[msk] = z_s
    return r_white


def muv_mean_model(z: float, eta: float, astar: float, gam_z: float) -> np.ndarray:
    f10 = (10.0**eta) * T_STAR_CAP_REF * (((1.0 + z) / 7.0) ** gam_z)
    fstar = np.minimum(1.0, f10 * ((M_GRID_MSUN / 1.0e10) ** astar))
    sfr = fstar * M_GRID_MSUN * ((OB0 / OM0) / T_STAR_CAP_REF) * hubble_per_yr(z)
    muv_int = MUV_ZEROPOINT - 2.5 * np.log10(np.maximum(sfr / KAPPA_UV, 1e-300))
    beta0 = float(np.clip(-2.00 - 0.09 * (z - 6.0), -2.55, -1.80))
    beta = beta0 - 0.14 * (muv_int + 19.5)
    return muv_int + np.maximum(0.0, 1.1 * (beta + 2.23))


def precompute_cosmo_tables(
    spec_eval: SpectrumEvaluator,
    kp: float | None,
    ms: float | None,
    z_uvlf: list[float],
    z_dal: list[float],
    hmf_coef: list[float],
    bias_coef: list[float],
) -> dict[str, Any]:
    uvlf_hmf = {z: calibrated_hmf_and_bias(spec_eval, kp, ms, z, hmf_coef, bias_coef)[0] for z in z_uvlf}
    dal_tabs = {z: calibrated_hmf_and_bias(spec_eval, kp, ms, z, hmf_coef, bias_coef)[:2] for z in z_dal}
    return {"uvlf_hmf": uvlf_hmf, "dal_tabs": dal_tabs}


def eval_forward_model(
    ds_uvlf: dict[str, Any],
    dal_obs: list[dict[str, float]],
    cosmo_tab: dict[str, Any],
    theta: np.ndarray,
    *,
    fix_fduty_one: bool = False,
    muv_lim_shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict normalized UVLF [cMpc^-3 mag^-1] and Dalmasso+24 6-bin linear bias."""
    eta, astar, mturn, sig_uv, gam_z = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3]), float(theta[4])
    f_duty = 1.0 if fix_fduty_one else (10.0 ** float(theta[5]))
    duty_base = f_duty * np.exp(-(10.0 ** np.clip(mturn - LOGM_GRID, -300.0, 300.0)))

    phi_pred = np.empty(ds_uvlf["n_pts"], dtype=np.float64)
    for zv in ds_uvlf["unique_z"]:
        msk = ds_uvlf["z_masks"][zv]
        dn = cosmo_tab["uvlf_hmf"][zv]
        muv_m = muv_mean_model(zv, eta, astar, gam_z)
        m_bins = ds_uvlf["MUV"][msk]
        w_bins = ds_uvlf["width"][msk]
        m_lo = m_bins - 0.5 * w_bins
        m_hi = m_bins + 0.5 * w_bins
        low_z = (m_lo[:, None] - muv_m[None, :]) / sig_uv
        high_z = low_z + (w_bins[:, None] / sig_uv)
        p_in_bin = np.where(low_z > 0.0, ndtr(-low_z) - ndtr(-high_z), ndtr(high_z) - ndtr(low_z))
        phi_pred[msk] = np.trapezoid(p_in_bin * (dn * duty_base)[None, :], LN_M_GRID, axis=1) / w_bins

    b_pred = np.empty(len(dal_obs), dtype=np.float64)
    for i, row in enumerate(dal_obs):
        zv = row["z_mean"]
        dn, bh = cosmo_tab["dal_tabs"][zv]
        muv_m = muv_mean_model(zv, eta, astar, gam_z)
        p_det = ndtr(((row["Muv_lim"] + muv_lim_shift) - muv_m) / sig_uv)
        w = p_det * dn * duty_base
        denom = float(np.trapezoid(w, LN_M_GRID))
        b_pred[i] = float(np.trapezoid(w * bh, LN_M_GRID) / denom) if denom > 1e-30 else float(bh[-1])

    return phi_pred, b_pred


def fit_profile_point(
    ds_uvlf: dict[str, Any],
    sigma_cv: np.ndarray,
    dal_obs: list[dict[str, float]],
    cosmo_tab: dict[str, Any],
    *,
    use_lf: bool,
    use_clust: bool,
    fix_fduty_one: bool = False,
    fit_dmlim: bool = False,
    seeds_init: list[np.ndarray] | None = None,
    max_nfev: int = 120,
    b_obs_override: np.ndarray | None = None,
    phi_obs_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Optimize unified-prior astro (+ nuisance) parameters for one (k_p, m_s) cosmology."""
    # Bounds: [eta, astar, mturn, sig_uv, gam_z, (log10_fduty), (dm_lim)]
    lo = [-3.5, -0.2, 8.5, 0.15, -3.0]
    hi = [0.5, 1.2, 10.8, 1.20, 3.0]
    if not fix_fduty_one:
        lo.append(-1.0)
        hi.append(0.0)
    if fit_dmlim:
        lo.append(-1.5)
        hi.append(0.3)
    lo_a, hi_a = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)

    b_target = np.array([r["b_obs"] * (0.828 / SIGMA8_PL) for r in dal_obs], dtype=np.float64) if b_obs_override is None else b_obs_override
    b_err_p18 = np.array([r["b_err"] * (0.828 / SIGMA8_PL) for r in dal_obs], dtype=np.float64)
    # Add 3% gravityCU calibration systematic floor in quadrature
    b_sig_tot = np.sqrt(b_err_p18**2 + (0.03 * b_target) ** 2)

    ds_use = ds_uvlf if phi_obs_override is None else {**ds_uvlf, "phi": phi_obs_override}

    def residuals(th: np.ndarray) -> np.ndarray:
        idx_dm = 5 if fix_fduty_one else 6
        dm_shift = float(th[idx_dm]) if fit_dmlim else 0.0
        phi_p, b_p = eval_forward_model(ds_use, dal_obs, cosmo_tab, th, fix_fduty_one=fix_fduty_one, muv_lim_shift=dm_shift)
        parts = []
        if use_lf:
            parts.append(whiten_uvlf_residuals(ds_use, phi_p, sigma_cv))
        if use_clust:
            parts.append((b_p - b_target) / b_sig_tot)
        # Unified priors: sigma_UV ~ N(0.55, 0.25^2), gamma_z ~ N(0, 1.5^2), dm_lim ~ N(-0.5, 0.4^2)
        priors = [(th[3] - 0.55) / 0.25, th[4] / 1.5]
        if fit_dmlim:
            priors.append((dm_shift - (-0.5)) / 0.4)
        parts.append(np.asarray(priors, dtype=np.float64))
        return np.concatenate(parts)

    if seeds_init is None:
        base_5 = [
            [-1.3, 0.55, 9.2, 0.50, 0.0],
            [-1.0, 0.65, 9.8, 0.40, 0.3],
            [-1.8, 0.40, 8.9, 0.70, -0.3],
        ]
        seeds = []
        for s5 in base_5:
            s = list(s5)
            if not fix_fduty_one:
                s.append(-0.2)
            if fit_dmlim:
                s.append(-0.5)
            seeds.append(np.asarray(s, dtype=np.float64))
    else:
        seeds = seeds_init

    best = None
    for s in seeds:
        sc = np.clip(s, lo_a + 1e-4, hi_a - 1e-4)
        res = least_squares(residuals, sc, bounds=(lo_a, hi_a), method="trf", ftol=1e-6, xtol=1e-6, max_nfev=max_nfev)
        if best is None or res.cost < best.cost:
            best = res

    th = best.x
    idx_dm = 5 if fix_fduty_one else 6
    dm_shift = float(th[idx_dm]) if fit_dmlim else 0.0
    phi_p, b_p = eval_forward_model(ds_use, dal_obs, cosmo_tab, th, fix_fduty_one=fix_fduty_one, muv_lim_shift=dm_shift)
    rw_lf = whiten_uvlf_residuals(ds_use, phi_p, sigma_cv)
    chi2_lf = float(np.dot(rw_lf, rw_lf))
    chi2_cl = float(np.sum(((b_p - b_target) / b_sig_tot) ** 2))
    chi2_pr = float(((th[3] - 0.55) / 0.25) ** 2 + (th[4] / 1.5) ** 2 + (((dm_shift + 0.5) / 0.4) ** 2 if fit_dmlim else 0.0))
    chi2_tot = (chi2_lf if use_lf else 0.0) + (chi2_cl if use_clust else 0.0) + chi2_pr
    return {
        "chi2_tot": chi2_tot,
        "chi2_lf": chi2_lf,
        "chi2_cl": chi2_cl,
        "chi2_prior": chi2_pr,
        "theta": th.tolist(),
        "b_pred": b_p.tolist(),
        "phi_pred": phi_p.tolist(),
    }


def eval_lp_ceiling_chi2(
    spec_eval: SpectrumEvaluator,
    kp: float | None,
    ms: float | None,
    dal_obs: list[dict[str, float]],
    ds_uvlf: dict[str, Any],
    hmf_coef: list[float],
    bias_coef: list[float],
    *,
    muv_lim_shift: float = 0.0,
    m_floor_log10: float = 9.18,
) -> dict[str, Any]:
    """Compute nonparametric central-only (q_max=1, monotonic) upper ceiling b_max(k_p, m_s, z) on Dalmasso+24 bins."""
    # Evaluate n_gal_obs(< M_UV,lim + shift) from smooth observed UVLF cumulative interpolation
    dlnm = (LOGM_GRID[1] - LOGM_GRID[0]) * math.log(10.0)
    m_mask = LOGM_GRID >= m_floor_log10
    b_target = np.array([r["b_obs"] * (0.828 / SIGMA8_PL) for r in dal_obs], dtype=np.float64)
    b_err_p18 = np.array([r["b_err"] * (0.828 / SIGMA8_PL) for r in dal_obs], dtype=np.float64)
    b_sig_tot = np.sqrt(b_err_p18**2 + (0.03 * b_target) ** 2)

    b_max_list = []
    chi2_ceil = 0.0
    for i, row in enumerate(dal_obs):
        zv = row["z_mean"]
        # Nearest observed UVLF cumulative density curve at M_lim
        z_near = min(ds_uvlf["unique_z"], key=lambda zu: abs(zu - zv))
        msk_z = ds_uvlf["z_masks"][z_near]
        m_b = ds_uvlf["MUV"][msk_z]
        p_b = ds_uvlf["phi"][msk_z]
        w_b = ds_uvlf["width"][msk_z]
        # Log-linear extrapolation at faintest end if M_lim is ~0.5 mag fainter than Bouwens/Donnan center
        ord_b = np.argsort(m_b)
        m_b, p_b, w_b = m_b[ord_b], p_b[ord_b], w_b[ord_b]
        # Cumulative density up to faintest edge
        cum_hi = np.cumsum(p_b * w_b)
        m_hi_edges = m_b + 0.5 * w_b
        m_lim = row["Muv_lim"] + muv_lim_shift
        if m_lim <= m_hi_edges[-1]:
            n_obs = float(np.interp(m_lim, np.r_[m_b[0] - 0.5 * w_b[0], m_hi_edges], np.r_[0.0, cum_hi]))
        else:
            # Gentle faint-end slope continuation ~10^(0.4*(m - m_last)) * 0.5 for shallow excess
            slope = 0.35
            extra = (p_b[-1] / (slope * math.log(10.0))) * (10.0 ** (slope * (m_lim - m_hi_edges[-1])) - 1.0)
            n_obs = float(cum_hi[-1] + max(0.0, extra))

        dn, bh, _ = calibrated_hmf_and_bias(spec_eval, kp, ms, zv, hmf_coef, bias_coef)
        n_h = dn[m_mask] * dlnm
        b_h = bh[m_mask]
        # Exact monotonic central-only upper bound: top n_obs halos (fill from massive end down -> greedy max!)
        cap = float(np.sum(n_h))
        if n_obs >= cap or n_obs <= 0.0:
            b_max = float(np.sum(n_h * b_h) / max(cap, 1e-30))
        else:
            rem = n_obs
            num = 0.0
            for j in range(len(n_h) - 1, -1, -1):
                take = min(float(n_h[j]), rem)
                num += take * float(b_h[j])
                rem -= take
                if rem <= 1e-15 * n_obs:
                    break
            b_max = num / n_obs
        b_max_list.append(round(b_max, 4))
        excess = max(0.0, float(b_target[i]) - b_max)
        chi2_ceil += (excess / float(b_sig_tot[i])) ** 2

    return {"b_max_central": b_max_list, "chi2_lp_ceiling": round(chi2_ceil, 4)}


def _grid_eval_worker(args_t: tuple) -> tuple[int, int, dict[str, Any]]:
    idx_k, idx_m, kp, ms, shared = args_t
    ds_uvlf = shared["ds_uvlf"]
    sigma_cv = shared["sigma_cv"]
    dal_obs = shared["dal_obs"]
    spec_eval = shared["spec_eval"]
    hmf_c = shared["hmf_c"]
    bias_c = shared["bias_c"]
    z_dal = [r["z_mean"] for r in dal_obs]

    ctab = precompute_cosmo_tables(spec_eval, kp, ms, ds_uvlf["unique_z"], z_dal, hmf_c, bias_c)
    r_lf = fit_profile_point(ds_uvlf, sigma_cv, dal_obs, ctab, use_lf=True, use_clust=False, max_nfev=90)
    r_cl = fit_profile_point(ds_uvlf, sigma_cv, dal_obs, ctab, use_lf=False, use_clust=True, max_nfev=90)
    r_jt = fit_profile_point(ds_uvlf, sigma_cv, dal_obs, ctab, use_lf=True, use_clust=True, max_nfev=100)
    r_dm = fit_profile_point(ds_uvlf, sigma_cv, dal_obs, ctab, use_lf=True, use_clust=True, fit_dmlim=True, max_nfev=100)
    r_f1 = fit_profile_point(ds_uvlf, sigma_cv, dal_obs, ctab, use_lf=True, use_clust=True, fix_fduty_one=True, max_nfev=90)
    lp_nom = eval_lp_ceiling_chi2(spec_eval, kp, ms, dal_obs, ds_uvlf, hmf_c, bias_c, muv_lim_shift=0.0)
    lp_sh = eval_lp_ceiling_chi2(spec_eval, kp, ms, dal_obs, ds_uvlf, hmf_c, bias_c, muv_lim_shift=-0.5)
    return idx_k, idx_m, {
        "chi2_lf": r_lf["chi2_tot"],
        "chi2_cl": r_cl["chi2_tot"],
        "chi2_joint": r_jt["chi2_tot"],
        "chi2_joint_dmlim": r_dm["chi2_tot"],
        "chi2_joint_fd1": r_f1["chi2_tot"],
        "chi2_lp_ceil_nom": lp_nom["chi2_lp_ceiling"],
        "chi2_lp_ceil_m05": lp_sh["chi2_lp_ceiling"],
    }


def _mock_worker(args_t: tuple) -> dict[str, float]:
    mock_id, phi_m, b_m, shared = args_t
    ds_uvlf = shared["ds_uvlf"]
    sigma_cv = shared["sigma_cv"]
    dal_obs = shared["dal_obs"]
    cosmo_grid_tabs = shared["cosmo_grid_tabs"]  # list of (kp, ms, ctab)
    pl_ctab = shared["pl_ctab"]

    r_pl = fit_profile_point(
        ds_uvlf, sigma_cv, dal_obs, pl_ctab, use_lf=True, use_clust=True, max_nfev=75,
        b_obs_override=b_m, phi_obs_override=phi_m,
    )
    chi2_min = r_pl["chi2_tot"]
    for _kp, _ms, ctab in cosmo_grid_tabs:
        r_g = fit_profile_point(
            ds_uvlf, sigma_cv, dal_obs, ctab, use_lf=True, use_clust=True, max_nfev=55,
            b_obs_override=b_m, phi_obs_override=phi_m,
        )
        if r_g["chi2_tot"] < chi2_min:
            chi2_min = r_g["chi2_tot"]
    return {"dchi2": max(0.0, float(r_pl["chi2_tot"] - chi2_min)), "chi2_pl": float(r_pl["chi2_tot"])}


def run_precision_forecast(
    spec_eval: SpectrumEvaluator,
    ds_uvlf: dict[str, Any],
    sigma_cv: np.ndarray,
    hmf_coef: list[float],
    bias_coef: list[float],
    p2_json_path: Path | None = None,
) -> dict[str, Any]:
    """Compute required sigma(b_g)/b_g & benchmark future survey (k_p, m_s) 95% contours."""
    # 1. Required precision table at z in {6, 8, 10} for M_UV < -18, -19.5
    p2_path = p2_json_path if p2_json_path is not None else (Path(__file__).resolve().parents[1] / "results/p2_ablation_20261204/p2_ablation_and_lp_results.json")
    req_table = []
    if p2_path.exists():
        p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        for zk, mk in [("6", "-18.0"), ("6", "-19.5"), ("8", "-18.0"), ("8", "-19.5"), ("10", "-18.5")]:
            sa = p2["by_z"][zk]["parametric"]["stitched"]["stage_a_duty"]["const_f1"]
            sc = p2["by_z"][zk]["parametric"]["stitched"]["stage_c_grid2d"]
            lp9 = p2["by_z"][zk]["lp_envelopes"]["stitched_9p18"]["single_threshold"]
            b_pl = sa["b_lin"]["PL"].get(mk, {}).get("mean")
            if b_pl is None:
                continue
            row = {"z": float(zk), "M_UV": float(mk), "b_PL_det": b_pl, "models": {}}
            for mod in ("BT1", "BT1_ms2", "BT3_ms25"):
                b_m = sa["b_lin"][mod].get(mk, {}).get("mean")
                if b_m is None:
                    continue
                det_frac = abs(b_pl - b_m) / b_pl
                #LP ceiling gap (model-independent!)
                b_ceil = lp9[mod].get(mk, {}).get("mono_q1", {}).get("b_max")
                lp_gap = max(0.0, b_pl - b_ceil) / b_pl if b_ceil is not None else 0.0
                # Moderate astro parametric gap (PL at f=0.5, s=0.6 vs BT) -> 2sigma/3sigma req
                row["models"][mod] = {
                    "b_det": b_m,
                    "det_diff_frac": round(det_frac, 4),
                    "req_sig_2sig_fixed_astro": round(det_frac / 2.0, 4),
                    "req_sig_3sig_fixed_astro": round(det_frac / 3.0, 4),
                    "lp_ceil_gap_frac": round(lp_gap, 4),
                    "req_sig_2sig_lp_ceil": round(lp_gap / 2.0, 4) if lp_gap > 0 else None,
                }
            req_table.append(row)

    # 2. Benchmark future 5-bin clustering survey at z = [6, 7, 8, 9, 10] with M_UV < -18.0
    # Inject fiducial Planck 2018 galaxy bias with sigma(b_g)/b_g = 5% and 10% across (k_p, m_s)
    fut_bins = [{"z_lo": z - 0.5, "z_hi": z + 0.5, "z_mean": float(z), "Muv_lim": -18.0, "b_obs": 1.0, "b_err": 0.1} for z in (6, 7, 8, 9, 10)]
    pl_tab = precompute_cosmo_tables(spec_eval, None, None, ds_uvlf["unique_z"], [float(z) for z in (6, 7, 8, 9, 10)], hmf_coef, bias_coef)
    th_fid = np.array([-1.3, 0.55, 9.0, 0.55, 0.0, -0.2], dtype=np.float64)
    # Fit PL to UVLF only first to get realistic fiducial UVLF-consistent PL bias predictions
    r_pl_uv = fit_profile_point(ds_uvlf, sigma_cv, fut_bins, pl_tab, use_lf=True, use_clust=False, max_nfev=120)
    th_fid = np.array(r_pl_uv["theta"], dtype=np.float64)
    phi_fid, b_fid_pl = eval_forward_model(ds_uvlf, fut_bins, pl_tab, th_fid)

    k_p_grid = np.geomspace(0.5, 20.0, 13)
    m_s_grid = np.linspace(0.9649, 2.8, 11)
    dchi2_5pct = np.zeros((len(k_p_grid), len(m_s_grid)))
    dchi2_10pct = np.zeros((len(k_p_grid), len(m_s_grid)))

    for ik, kp in enumerate(k_p_grid):
        for im, ms in enumerate(m_s_grid):
            ctab = precompute_cosmo_tables(spec_eval, float(kp), float(ms), ds_uvlf["unique_z"], [float(z) for z in (6, 7, 8, 9, 10)], hmf_coef, bias_coef)
            # Fit UVLF + clustering for 10% and 5% precision benchmarks
            for frac, arr_out in [(0.10, dchi2_10pct), (0.05, dchi2_5pct)]:
                fut_b_err = [{**fb, "b_obs": float(b_fid_pl[j] * (SIGMA8_PL / 0.828)), "b_err": float(frac * b_fid_pl[j] * (SIGMA8_PL / 0.828))} for j, fb in enumerate(fut_bins)]
                rf = fit_profile_point(ds_uvlf, sigma_cv, fut_b_err, ctab, use_lf=True, use_clust=True, max_nfev=70, b_obs_override=b_fid_pl, phi_obs_override=phi_fid)
                # Baseline PL chi2 on exact noiseless fiducial injection is chi2_prior(th_fid) -> compare against exact PL fit!
                r_pl_b = fit_profile_point(ds_uvlf, sigma_cv, fut_b_err, pl_tab, use_lf=True, use_clust=True, max_nfev=70, b_obs_override=b_fid_pl, phi_obs_override=phi_fid)
                arr_out[ik, im] = max(0.0, float(rf["chi2_tot"] - r_pl_b["chi2_tot"]))

    return {
        "required_precision_table": req_table,
        "future_survey_z6to10_M18": {
            "b_fid_pl": [round(float(x), 3) for x in b_fid_pl],
            "kp_grid": [round(float(x), 4) for x in k_p_grid],
            "ms_grid": [round(float(x), 4) for x in m_s_grid],
            "dchi2_10pct": np.round(dchi2_10pct, 3).tolist(),
            "dchi2_5pct": np.round(dchi2_5pct, 3).tolist(),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="P3 (G5) inference, observational audit, mock calibration & forecast.")
    ap.add_argument("--g1-dir", type=Path, required=True)
    ap.add_argument("--g2-dir", type=Path, required=True)
    ap.add_argument("--uvlf-json", type=Path, required=True)
    ap.add_argument("--pl-pk", type=Path, required=True)
    ap.add_argument("--eiger-json", type=Path, required=True)
    ap.add_argument("--harikane-csv", type=Path, required=True)
    ap.add_argument("--p2-json", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-pl-mocks", type=int, default=200)
    ap.add_argument("--n-bt-mocks", type=int, default=50)
    args = ap.parse_args()

    search_dirs = [args.g2_dir, args.g1_dir]
    run_paths: dict[tuple[str, int, str], Path] = {}
    for mod, _, _ in MODELS:
        for L in BOXES:
            for sname in SEEDS:
                rp = find_run_dir(f"{mod}_L{L}_N512_{sname}", search_dirs)
                if rp is not None:
                    run_paths[(mod, L, sname)] = rp
    print(f"[P3] Found {len(run_paths)} / 45 simulation runs.", flush=True)

    k_h_pl, p_h3_pl = load_pl_spectrum(args.pl_pk)
    spec_eval = SpectrumEvaluator(k_h_pl, p_h3_pl)

    # 1. Calibrate HMF & non-universal bias strictly from gravityCU + LOMO
    print("[P3] Extracting 0.25-dex differential b_h & HMF across 45 runs + running LOMO...", flush=True)
    cal = build_and_calibrate_gravitycu(run_paths, spec_eval, args.workers)
    hmf_c = cal["hmf_cal"]["coef"]
    bias_c = cal["bias_cal"]["coef"]
    print(
        f"[P3] HMF cal: raw_rms={cal['hmf_cal']['raw_rms']} -> cal_rms={cal['hmf_cal']['cal_rms']} | "
        f"Bias cal: raw_rms={cal['bias_cal']['raw_rms']} -> cal_rms={cal['bias_cal']['cal_rms']}",
        flush=True,
    )

    # 2. Observational Clustering Audits
    print("[P3] Running R_NL Limber projection audit & EIGER/Harikane checks...", flush=True)
    rnl_audit = run_nonlinear_limber_audit(run_paths, spec_eval)
    ext_audits = run_eiger_and_harikane_audits(run_paths, args.eiger_json, args.harikane_csv, spec_eval, hmf_c, bias_c)

    # Dalmasso+24 Fixed-UVLF controlled comparison + completeness sensitivity + LP bounds
    ds_uvlf = build_uvlf_dataset(args.uvlf_json)
    sigma_cv = compute_block_cv_frac(ds_uvlf, spec_eval)
    z_dal = [r["z_mean"] for r in DALMASSO24_TABLE1]

    dal_controlled: dict[str, Any] = {}
    for mod, kp, ms in MODELS:
        ctab = precompute_cosmo_tables(spec_eval, kp, ms, ds_uvlf["unique_z"], z_dal, hmf_c, bias_c)
        # Fit UVLF-only under nominal astro model (f_duty=1.0 vs free) to get LF-matched galaxy bias on Dalmasso+24 bins
        r_lf_f1 = fit_profile_point(ds_uvlf, sigma_cv, DALMASSO24_TABLE1, ctab, use_lf=True, use_clust=False, fix_fduty_one=True, max_nfev=120)
        _, b_nom = eval_forward_model(ds_uvlf, DALMASSO24_TABLE1, ctab, np.array(r_lf_f1["theta"]), fix_fduty_one=True, muv_lim_shift=0.0)
        _, b_m05 = eval_forward_model(ds_uvlf, DALMASSO24_TABLE1, ctab, np.array(r_lf_f1["theta"]), fix_fduty_one=True, muv_lim_shift=-0.5)
        _, b_m10 = eval_forward_model(ds_uvlf, DALMASSO24_TABLE1, ctab, np.array(r_lf_f1["theta"]), fix_fduty_one=True, muv_lim_shift=-1.0)
        lp_0 = eval_lp_ceiling_chi2(spec_eval, kp, ms, DALMASSO24_TABLE1, ds_uvlf, hmf_c, bias_c, muv_lim_shift=0.0)
        lp_05 = eval_lp_ceiling_chi2(spec_eval, kp, ms, DALMASSO24_TABLE1, ds_uvlf, hmf_c, bias_c, muv_lim_shift=-0.5)
        b_obs_p18 = np.array([r["b_obs"] * (0.828 / SIGMA8_PL) for r in DALMASSO24_TABLE1])
        b_err_p18 = np.array([r["b_err"] * (0.828 / SIGMA8_PL) for r in DALMASSO24_TABLE1])
        b_sig = np.sqrt(b_err_p18**2 + (0.03 * b_obs_p18) ** 2)
        dal_controlled[mod] = {
            "b_pred_nom": [round(float(x), 3) for x in b_nom],
            "b_pred_m05": [round(float(x), 3) for x in b_m05],
            "b_pred_m10": [round(float(x), 3) for x in b_m10],
            "b_max_lp_nom": lp_0["b_max_central"],
            "b_max_lp_m05": lp_05["b_max_central"],
            "chi2_bobs_nom": round(float(np.sum(((b_nom - b_obs_p18) / b_sig) ** 2)), 3),
            "chi2_bobs_m05": round(float(np.sum(((b_m05 - b_obs_p18) / b_sig) ** 2)), 3),
            "chi2_lp_ceil_nom": lp_0["chi2_lp_ceiling"],
            "chi2_lp_ceil_m05": lp_05["chi2_lp_ceiling"],
        }

    # 3. 2D (k_p, m_s) Joint Inference Grid (21 x 19) under unified priors
    kp_grid = np.geomspace(0.5, 20.0, 21)
    ms_grid = np.linspace(NS, 2.80, 19)
    print(f"[P3] Running 2D {len(kp_grid)}x{len(ms_grid)} unified-prior inference grid on {args.workers} workers...", flush=True)
    shared = {
        "ds_uvlf": ds_uvlf,
        "sigma_cv": sigma_cv,
        "dal_obs": DALMASSO24_TABLE1,
        "spec_eval": spec_eval,
        "hmf_c": hmf_c,
        "bias_c": bias_c,
    }
    grid_tasks = [(ik, im, float(kp), float(ms), shared) for ik, kp in enumerate(kp_grid) for im, ms in enumerate(ms_grid)]

    nk, nm = len(kp_grid), len(ms_grid)
    grids = {
        k: np.zeros((nk, nm), dtype=np.float64)
        for k in ("chi2_lf", "chi2_cl", "chi2_joint", "chi2_joint_dmlim", "chi2_joint_fd1", "chi2_lp_ceil_nom", "chi2_lp_ceil_m05")
    }
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for ik, im, vals in ex.map(_grid_eval_worker, grid_tasks, chunksize=8):
            for k, arr in grids.items():
                arr[ik, im] = vals[k]

    # Evaluate exact PL best-fit point (m_s = NS)
    pl_ctab = precompute_cosmo_tables(spec_eval, None, None, ds_uvlf["unique_z"], z_dal, hmf_c, bias_c)
    pl_lf = fit_profile_point(ds_uvlf, sigma_cv, DALMASSO24_TABLE1, pl_ctab, use_lf=True, use_clust=False, max_nfev=150)
    pl_cl = fit_profile_point(ds_uvlf, sigma_cv, DALMASSO24_TABLE1, pl_ctab, use_lf=False, use_clust=True, max_nfev=150)
    pl_jt = fit_profile_point(ds_uvlf, sigma_cv, DALMASSO24_TABLE1, pl_ctab, use_lf=True, use_clust=True, max_nfev=150)
    pl_dm = fit_profile_point(ds_uvlf, sigma_cv, DALMASSO24_TABLE1, pl_ctab, use_lf=True, use_clust=True, fit_dmlim=True, max_nfev=150)
    pl_f1 = fit_profile_point(ds_uvlf, sigma_cv, DALMASSO24_TABLE1, pl_ctab, use_lf=True, use_clust=True, fix_fduty_one=True, max_nfev=150)

    print(
        f"[P3] Data chi2_min: LF={np.min(grids['chi2_lf']):.2f} (PL={pl_lf['chi2_tot']:.2f}), "
        f"Clust={np.min(grids['chi2_cl']):.2f} (PL={pl_cl['chi2_tot']:.2f}), "
        f"Joint={np.min(grids['chi2_joint']):.2f} (PL={pl_jt['chi2_tot']:.2f}, dchi2={pl_jt['chi2_tot']-np.min(grids['chi2_joint']):.2f})",
        flush=True,
    )

    # 4. PL & BT Mock Injection-Recovery Calibration (11x11 fast search grid)
    print(f"[P3] Running {args.n_pl_mocks} PL null mocks + {2*args.n_bt_mocks} BT mocks...", flush=True)
    kp_mk = np.geomspace(0.5, 20.0, 11)
    ms_mk = np.linspace(1.15, 2.80, 10)
    cosmo_mock_tabs = [
        (float(kp), float(ms), precompute_cosmo_tables(spec_eval, float(kp), float(ms), ds_uvlf["unique_z"], z_dal, hmf_c, bias_c))
        for kp in kp_mk
        for ms in ms_mk
    ]
    shared_mock = {**shared, "cosmo_grid_tabs": cosmo_mock_tabs, "pl_ctab": pl_ctab}

    # Covariance matrices for generating correlated block-CV UVLF mocks + Dalmasso+24 clustering mocks
    rng = np.random.default_rng(20261204)
    b_err_p18 = np.array([r["b_err"] * (0.828 / SIGMA8_PL) for r in DALMASSO24_TABLE1])

    def gen_mocks(phi_truth: np.ndarray, b_truth: np.ndarray, n_m: int, err_scale: float = 1.0) -> list[tuple[int, np.ndarray, np.ndarray, Any]]:
        out_m = []
        for idx in range(n_m):
            phi_m = phi_truth.copy()
            for zv in ds_uvlf["unique_z"]:
                msk = ds_uvlf["z_masks"][zv]
                s_stat = ds_uvlf["sigma"][msk]
                u_cv = sigma_cv[msk] * ds_uvlf["phi"][msk]
                # Draw stat + coherent rank-1 CV mode
                noise_stat = rng.normal(0.0, s_stat)
                noise_cv = float(rng.normal(0.0, 1.0)) * u_cv
                phi_m[msk] = np.maximum(phi_truth[msk] + noise_stat + noise_cv, 0.05 * ds_uvlf["phi"][msk])
            b_m = np.maximum(b_truth + rng.normal(0.0, b_err_p18 * err_scale), 0.5)
            out_m.append((idx, phi_m, b_m, shared_mock))
        return out_m

    pl_phi0 = np.asarray(pl_jt["phi_pred"], dtype=np.float64)
    pl_b0 = np.asarray(pl_jt["b_pred"], dtype=np.float64)
    mocks_pl = gen_mocks(pl_phi0, pl_b0, args.n_pl_mocks, 1.0)

    # BT1(1, 1.5) & BT1_ms2(1, 2.0) truths
    bt1_ctab = precompute_cosmo_tables(spec_eval, 1.0, 1.5, ds_uvlf["unique_z"], z_dal, hmf_c, bias_c)
    bt1_fit = fit_profile_point(ds_uvlf, sigma_cv, DALMASSO24_TABLE1, bt1_ctab, use_lf=True, use_clust=False, max_nfev=120)
    mocks_bt1 = gen_mocks(np.asarray(bt1_fit["phi_pred"]), np.asarray(bt1_fit["b_pred"]), args.n_bt_mocks, 1.0)

    bt1m2_ctab = precompute_cosmo_tables(spec_eval, 1.0, 2.0, ds_uvlf["unique_z"], z_dal, hmf_c, bias_c)
    bt1m2_fit = fit_profile_point(ds_uvlf, sigma_cv, DALMASSO24_TABLE1, bt1m2_ctab, use_lf=True, use_clust=False, max_nfev=120)
    mocks_bt1m2 = gen_mocks(np.asarray(bt1m2_fit["phi_pred"]), np.asarray(bt1m2_fit["b_pred"]), args.n_bt_mocks, 1.0)
    mocks_bt1m2_3x = gen_mocks(np.asarray(bt1m2_fit["phi_pred"]), np.asarray(bt1m2_fit["b_pred"]), args.n_bt_mocks, 1.0 / 3.0)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res_pl_m = list(ex.map(_mock_worker, mocks_pl, chunksize=4))
        res_bt1_m = list(ex.map(_mock_worker, mocks_bt1, chunksize=4))
        res_bt1m2_m = list(ex.map(_mock_worker, mocks_bt1m2, chunksize=4))
        res_bt1m2_3x_m = list(ex.map(_mock_worker, mocks_bt1m2_3x, chunksize=4))

    dchi2_pl_null = np.sort(np.array([r["dchi2"] for r in res_pl_m], dtype=np.float64))
    crit68 = float(np.quantile(dchi2_pl_null, 0.6827))
    crit90 = float(np.quantile(dchi2_pl_null, 0.90))
    crit95 = float(np.quantile(dchi2_pl_null, 0.95))
    crit99 = float(np.quantile(dchi2_pl_null, 0.99))
    obs_dchi2_jt = max(0.0, float(pl_jt["chi2_tot"] - np.min(grids["chi2_joint"])))
    obs_p_cal = float(np.mean(dchi2_pl_null >= obs_dchi2_jt))
    print(
        f"[P3] PL Mock crit (68/90/95/99%): {crit68:.2f} / {crit90:.2f} / {crit95:.2f} / {crit99:.2f} | "
        f"Data dchi2={obs_dchi2_jt:.2f}, p_cal={obs_p_cal:.3f}",
        flush=True,
    )

    # 5. Quantitative Next-Generation Forecast
    print("[P3] Computing next-generation clustering precision forecast...", flush=True)
    forecast = run_precision_forecast(spec_eval, ds_uvlf, sigma_cv, hmf_c, bias_c, p2_json_path=args.p2_json)

    # 6. Verify calibrated model fixed-UVLF b_g vs G2 3-seed gravityCU direct measurements
    fixed_bg_check = []
    if args.p2_json is not None and args.p2_json.exists():
        p2_data = json.loads(args.p2_json.read_text(encoding="utf-8"))
        k_check_mods = [("PL", None, None), ("BT1", 1.0, 1.5), ("BT1_ms2", 1.0, 2.0), ("BT3_ms25", 3.0, 2.5)]
        rel_diffs_all = []
        for z_t, mk in [(6.0, "-18.0"), (8.0, "-18.0"), (10.0, "-18.5")]:
            z_near = min(ds_uvlf["unique_z"], key=lambda zu: abs(zu - z_t))
            msk_z = ds_uvlf["z_masks"][z_near]
            m_b = ds_uvlf["MUV"][msk_z]
            p_b = ds_uvlf["phi"][msk_z]
            w_b = ds_uvlf["width"][msk_z]
            ord_b = np.argsort(m_b)
            m_b, p_b, w_b = m_b[ord_b], p_b[ord_b], w_b[ord_b]
            n_obs_cut = float(np.interp(float(mk), np.r_[m_b[0] - 0.5 * w_b[0], m_b + 0.5 * w_b], np.r_[0.0, np.cumsum(p_b * w_b)]))
            dlnm = (LOGM_GRID[1] - LOGM_GRID[0]) * math.log(10.0)
            for mod, kp, ms in k_check_mods:
                dn, bh, _ = calibrated_hmf_and_bias(spec_eval, kp, ms, z_t, hmf_c, bias_c)
                n_h = dn * dlnm
                # Deterministic cumulative SHAM down from high mass
                rem = n_obs_cut
                num = 0.0
                for j in range(len(n_h) - 1, -1, -1):
                    take = min(float(n_h[j]), rem)
                    num += take * float(bh[j])
                    rem -= take
                    if rem <= 1e-15 * n_obs_cut:
                        break
                b_cal_pred = num / n_obs_cut
                b_sim = p2_data["by_z"][f"{z_t:g}"]["parametric"]["stitched"]["stage_a_duty"]["const_f1"]["b_lin"][mod][mk]["mean"]
                rel = abs(b_cal_pred - b_sim) / b_sim
                rel_diffs_all.append(rel)
                fixed_bg_check.append({"z": z_t, "M_UV": float(mk), "model": mod, "b_cal": round(b_cal_pred, 3), "b_sim_3seed": round(b_sim, 3), "rel_diff": round(rel, 4)})
        print(f"[P3] Calibrated fixed-UVLF b_g vs 3-seed gravityCU RMS={math.sqrt(float(np.mean(np.square(rel_diffs_all))))*100:.2f}%", flush=True)

    # Strip huge raw point arrays in cal to keep output compact
    cal_out = {
        "hmf_cal": {k: v for k, v in cal["hmf_cal"].items() if k not in ("nu_vals", "neff_vals", "raw_ratios", "cal_ratios", "mods")},
        "bias_cal": {k: v for k, v in cal["bias_cal"].items() if k not in ("nu_vals", "neff_vals", "raw_ratios", "cal_ratios", "mods")},
        "lomo_scatter_sample": {
            "hmf": {"nu": cal["hmf_cal"]["nu_vals"], "mods": cal["hmf_cal"]["mods"], "raw": cal["hmf_cal"]["raw_ratios"], "cal": cal["hmf_cal"]["cal_ratios"]},
            "bias": {"nu": cal["bias_cal"]["nu_vals"], "mods": cal["bias_cal"]["mods"], "raw": cal["bias_cal"]["raw_ratios"], "cal": cal["bias_cal"]["cal_ratios"]},
        },
    }

    payload = {
        "meta": {"n_runs": len(run_paths), "n_uvlf_pts": ds_uvlf["n_pts"], "n_dalmasso_bins": len(DALMASSO24_TABLE1)},
        "gravitycu_calibration": cal_out,
        "fixed_uvlf_cal_vs_sim": fixed_bg_check,
        "r_nl_audit": rnl_audit,
        "external_selection_audits": ext_audits,
        "dalmasso24_controlled_comparison": {
            "b_obs_p18": [round(float(r["b_obs"] * (0.828 / SIGMA8_PL)), 3) for r in DALMASSO24_TABLE1],
            "b_err_p18": [round(float(r["b_err"] * (0.828 / SIGMA8_PL)), 3) for r in DALMASSO24_TABLE1],
            "by_model": dal_controlled,
        },
        "unified_inference_2d": {
            "kp_grid": kp_grid.tolist(),
            "ms_grid": ms_grid.tolist(),
            "grids": {k: np.round(v, 4).tolist() for k, v in grids.items()},
            "pl_baseline": {
                "lf_only": pl_lf["chi2_tot"],
                "clust_only": pl_cl["chi2_tot"],
                "joint": pl_jt["chi2_tot"],
                "joint_dmlim": pl_dm["chi2_tot"],
                "joint_fd1": pl_f1["chi2_tot"],
                "joint_theta": pl_jt["theta"],
                "joint_b_pred": pl_jt["b_pred"],
            },
            "data_dchi2_joint": round(obs_dchi2_jt, 4),
            "data_p_calibrated": round(obs_p_cal, 4),
        },
        "mock_calibration": {
            "n_pl_mocks": args.n_pl_mocks,
            "n_bt_mocks": args.n_bt_mocks,
            "pl_null_dchi2_sorted": np.round(dchi2_pl_null, 4).tolist(),
            "crit_68": round(crit68, 3),
            "crit_90": round(crit90, 3),
            "crit_95": round(crit95, 3),
            "crit_99": round(crit99, 3),
            "naive_wilks_chi2_2_95": 5.991,
            "naive_wilks_chi2_1_95": 3.841,
            "bt1_power_at_95": round(float(np.mean([r["dchi2"] >= crit95 for r in res_bt1_m])), 3),
            "bt1ms2_power_at_95": round(float(np.mean([r["dchi2"] >= crit95 for r in res_bt1m2_m])), 3),
            "bt1ms2_3x_prec_power_at_95": round(float(np.mean([r["dchi2"] >= crit95 for r in res_bt1m2_3x_m])), 3),
        },
        "forecast": forecast,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[P3] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
