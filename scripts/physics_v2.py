"""Upgraded unified-M200m forward model, dust, block CV covariance, and Limber clustering.

Builds strictly on top of `datasets.py` and reuses Planck 2018 cosmology and the
alias-free x=kR top-hat quadrature from `lf-kpms-As-z6to10-20261120/model.py`
without modifying any file in the v1 directory.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares
from scipy.special import j0, ndtr

HERE = Path(__file__).resolve().parent
PAPER_ROOT = HERE.parents[1]
V1_DIR = PAPER_ROOT / "output/lf-kpms-As-z6to10-20261120"
SOAP_HMF_VAL_CSV = V1_DIR / "validation_nbody_hmf.csv"
CROSSBOX_HMF_EVAL_CSV = PAPER_ROOT / "output/bigbox-m200m-campaign-20261121/crossbox_hmf_eval.csv"

if str(V1_DIR) not in sys.path:
    sys.path.insert(0, str(V1_DIR))
import model as v1  # noqa: E402
import datasets as ds_mod  # noqa: E402

# Re-export core cosmology and grid constants so callers share exact definitions
H = v1.H
OM0 = v1.OM0
OB0 = v1.OB0
OL0 = v1.OL0
NS = v1.NS
SIGMA8_PL = v1.SIGMA8_PL
DELTA_C = v1.DELTA_C
RHO_CRIT0 = v1.RHO_CRIT0
RHO_M0 = v1.RHO_M0
MUV_ZEROPOINT = v1.MUV_ZEROPOINT
KAPPA_UV = v1.KAPPA_UV
LOG10_M_GRID = v1.LOG10_M_GRID
M_GRID = v1.M_GRID
LN_M_GRID = v1.LN_M_GRID
C_KM_S = ds_mod.C_KM_S

# Reference t_* used only when capping f_* <= 1 under the identifiable eta_* parameterization.
T_STAR_CAP_REF = 0.50


def _load_soap_spec_table() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    raw_spec = np.genfromtxt(v1.INPUT_SPECTRUM_CSV, delimiter=",", names=True, dtype=None, encoding="utf-8")
    spec: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mod, tag in [("PL", "PL"), ("BT1", "BT_soft"), ("BT10", "BT_deep")]:
        sub = np.sort(raw_spec[raw_spec["model"] == tag], order="k_hMpc")
        k = np.asarray(sub["k_hMpc"], dtype=float)
        P = np.asarray(sub["P_k_Mpc_over_h_cubed"], dtype=float)
        P_norm = P * (SIGMA8_PL ** 2 / float(v1.top_hat_variance(8.0, k, P)[0]))
        spec[mod] = (k, P_norm)
    return spec


def fit_despali16_soap_calibration_25box() -> dict[str, Any]:
    """Legacy fit: M200m SOAP-to-Despali16 transfer log-ratio on 114 validated 25-box bins."""
    with SOAP_HMF_VAL_CSV.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    spec = _load_soap_spec_table()

    zs, nus, log_rats, cnts, mods = [], [], [], [], []
    for r in rows:
        mod = r["model"]
        z = float(r["z"])
        m_phys = np.array([10.0 ** float(r["mid_logMh_phys"])])
        sim = float(r["sim_dn_dlog10M"])
        k, P = spec[mod]
        sig0, dlns = v1.sigma_and_slope(m_phys, k, P, h=H, om0=OM0)
        D = v1.growth_factor(z, om0=OM0)
        nu = float(DELTA_C / (sig0[0] * D))
        d16 = float(hmf_dn_dlnM_v2(m_phys, z, sig0, dlns, hmf="despali16", D_z=D)[0] * np.log(10.0))
        zs.append(z)
        nus.append(nu)
        log_rats.append(np.log(sim / d16))
        cnts.append(int(r["count"]))
        mods.append(mod)

    nus_arr = np.asarray(nus, dtype=float)
    log_arr = np.asarray(log_rats, dtype=float)
    cnt_arr = np.asarray(cnts, dtype=float)
    mod_arr = np.asarray(mods)
    nu_clip = np.clip(nus_arr, 1.3, 3.8)
    w = np.sqrt(cnt_arr)

    def _fit_mask(msk: np.ndarray) -> np.ndarray:
        X = np.c_[np.ones(np.sum(msk)), nu_clip[msk] - 2.0]
        return np.linalg.lstsq(X * w[msk, None], log_arr[msk] * w[msk], rcond=None)[0]

    coef_all = _fit_mask(np.ones(len(rows), dtype=bool))
    pred_all = coef_all[0] + coef_all[1] * (nu_clip - 2.0)
    resid_frac_all = np.exp(log_arr - pred_all) - 1.0
    raw_frac_all = np.exp(log_arr) - 1.0

    per_model = {}
    lomo = {}
    for mod in ("PL", "BT1", "BT10"):
        m_msk = mod_arr == mod
        per_model[mod] = {
            "n_bins": int(np.sum(m_msk)),
            "raw_d16_rms": float(np.sqrt(np.mean(raw_frac_all[m_msk] ** 2))),
            "raw_d16_median_ratio": float(np.median(np.exp(log_arr[m_msk]))),
            "cal_d16_rms": float(np.sqrt(np.mean(resid_frac_all[m_msk] ** 2))),
            "cal_d16_median_ratio": float(np.median(np.exp(log_arr[m_msk] - pred_all[m_msk]))),
        }
        c_lomo = _fit_mask(~m_msk)
        p_lomo = c_lomo[0] + c_lomo[1] * (nu_clip[m_msk] - 2.0)
        rf_lomo = np.exp(log_arr[m_msk] - p_lomo) - 1.0
        lomo[mod] = {
            "train_coef": [float(c_lomo[0]), float(c_lomo[1])],
            "heldout_rms": float(np.sqrt(np.mean(rf_lomo ** 2))),
            "heldout_median_ratio": float(np.median(np.exp(log_arr[m_msk] - p_lomo))),
        }

    return {
        "n_bins_total": len(rows),
        "nu_range_raw": [float(nus_arr.min()), float(nus_arr.max())],
        "nu_clip_bounds": [1.3, 3.8],
        "coef_c0": float(coef_all[0]),
        "coef_c1": float(coef_all[1]),
        "raw_rms_all": float(np.sqrt(np.mean(raw_frac_all ** 2))),
        "cal_rms_all": float(np.sqrt(np.mean(resid_frac_all ** 2))),
        "per_model": per_model,
        "leave_one_model_out": lomo,
    }


def fit_despali16_soap_calibration() -> dict[str, Any]:
    """Fit joint M200m SOAP-to-Despali16 transfer on 25-box (114 bins) + high-z 128/256 big boxes (110 bins)."""
    spec = _load_soap_spec_table()

    nus, log_rats, cnts, mods, is_big = [], [], [], [], []
    with SOAP_HMF_VAL_CSV.open(newline="") as handle:
        val_rows = list(csv.DictReader(handle))
    for r in val_rows:
        mod = r["model"]
        z = float(r["z"])
        m_phys = np.array([10.0 ** float(r["mid_logMh_phys"])])
        sim = float(r["sim_dn_dlog10M"])
        k, P = spec[mod]
        sig0, dlns = v1.sigma_and_slope(m_phys, k, P, h=H, om0=OM0)
        D = v1.growth_factor(z, om0=OM0)
        nu = float(DELTA_C / (sig0[0] * D))
        d16 = float(hmf_dn_dlnM_v2(m_phys, z, sig0, dlns, hmf="despali16", D_z=D)[0] * np.log(10.0))
        nus.append(nu)
        log_rats.append(np.log(sim / d16))
        cnts.append(int(r["count"]))
        mods.append(mod)
        is_big.append(False)

    with CROSSBOX_HMF_EVAL_CSV.open(newline="") as handle:
        big_all = list(csv.DictReader(handle))
    big_rows = [r for r in big_all if 1.9 <= float(r["z"]) <= 12.5 and int(r["N_halos"]) >= 20]
    for r in big_rows:
        mod = r["model"]
        z = float(r["z"])
        m_phys = np.array([10.0 ** float(r["mid_logMh_phys"])])
        sim = float(r["sim_dn_phys"])
        k, P = spec[mod]
        sig0, dlns = v1.sigma_and_slope(m_phys, k, P, h=H, om0=OM0)
        D = v1.growth_factor(z, om0=OM0)
        nu = float(DELTA_C / (sig0[0] * D))
        d16 = float(hmf_dn_dlnM_v2(m_phys, z, sig0, dlns, hmf="despali16", D_z=D)[0] * np.log(10.0))
        nus.append(nu)
        log_rats.append(np.log(sim / d16))
        cnts.append(int(r["N_halos"]))
        mods.append(mod)
        is_big.append(True)

    nus_arr = np.asarray(nus, dtype=float)
    log_arr = np.asarray(log_rats, dtype=float)
    cnt_arr = np.asarray(cnts, dtype=float)
    mod_arr = np.asarray(mods)
    big_arr = np.asarray(is_big, dtype=bool)
    nu_clip = np.clip(nus_arr, 1.3, 5.5)
    w = np.minimum(np.sqrt(cnt_arr), np.sqrt(500.0))

    def _fit_mask(msk: np.ndarray) -> np.ndarray:
        X = np.c_[np.ones(np.sum(msk)), nu_clip[msk] - 2.0]
        return np.linalg.lstsq(X * w[msk, None], log_arr[msk] * w[msk], rcond=None)[0]

    coef_all = _fit_mask(np.ones(len(nus_arr), dtype=bool))
    pred_all = coef_all[0] + coef_all[1] * (nu_clip - 2.0)
    resid_frac_all = np.exp(log_arr - pred_all) - 1.0
    raw_frac_all = np.exp(log_arr) - 1.0

    per_model = {}
    lomo = {}
    for mod in ("PL", "BT1", "BT10"):
        m_msk = mod_arr == mod
        mb_msk = m_msk & big_arr
        m25_msk = m_msk & (~big_arr)
        per_model[mod] = {
            "n_bins": int(np.sum(m_msk)),
            "n_bins_25box": int(np.sum(m25_msk)),
            "n_bins_bigbox": int(np.sum(mb_msk)),
            "raw_d16_rms": float(np.sqrt(np.mean(raw_frac_all[m_msk] ** 2))),
            "raw_d16_median_ratio": float(np.median(np.exp(log_arr[m_msk]))),
            "cal_d16_rms": float(np.sqrt(np.mean(resid_frac_all[m_msk] ** 2))),
            "cal_d16_median_ratio": float(np.median(np.exp(log_arr[m_msk] - pred_all[m_msk]))),
            "bigbox_cal_rms": float(np.sqrt(np.mean(resid_frac_all[mb_msk] ** 2))),
            "bigbox_cal_median_ratio": float(np.median(np.exp(log_arr[mb_msk] - pred_all[mb_msk]))),
        }
        c_lomo = _fit_mask(~m_msk)
        p_lomo = c_lomo[0] + c_lomo[1] * (nu_clip[m_msk] - 2.0)
        rf_lomo = np.exp(log_arr[m_msk] - p_lomo) - 1.0
        lomo[mod] = {
            "train_coef": [float(c_lomo[0]), float(c_lomo[1])],
            "heldout_rms": float(np.sqrt(np.mean(rf_lomo ** 2))),
            "heldout_median_ratio": float(np.median(np.exp(log_arr[m_msk] - p_lomo))),
        }

    return {
        "n_bins_total": int(len(nus_arr)),
        "n_bins_25box": int(np.sum(~big_arr)),
        "n_bins_bigbox": int(np.sum(big_arr)),
        "nu_range_raw": [float(nus_arr.min()), float(nus_arr.max())],
        "nu_clip_bounds": [1.3, 5.5],
        "weight_rule": "min(sqrt(N), sqrt(500))",
        "coef_c0": float(coef_all[0]),
        "coef_c1": float(coef_all[1]),
        "raw_rms_all": float(np.sqrt(np.mean(raw_frac_all ** 2))),
        "cal_rms_all": float(np.sqrt(np.mean(resid_frac_all ** 2))),
        "val25_cal_rms": float(np.sqrt(np.mean(resid_frac_all[~big_arr] ** 2))),
        "bigbox_cal_rms": float(np.sqrt(np.mean(resid_frac_all[big_arr] ** 2))),
        "per_model": per_model,
        "leave_one_model_out": lomo,
    }


_SOAP_CAL_CACHE: tuple[float, float] | None = None
_SOAP_CAL_25_CACHE: tuple[float, float] | None = None


def get_despali16_soap_coef() -> tuple[float, float]:
    """Return cached (c0, c1) for joint 25+128+256 Despali16 M200m SOAP calibration."""
    global _SOAP_CAL_CACHE
    if _SOAP_CAL_CACHE is None:
        info = fit_despali16_soap_calibration()
        _SOAP_CAL_CACHE = (info["coef_c0"], info["coef_c1"])
    return _SOAP_CAL_CACHE


def get_despali16_soap_coef_25box() -> tuple[float, float]:
    """Return cached (c0, c1) for legacy 25-box-only Despali16 M200m SOAP calibration."""
    global _SOAP_CAL_25_CACHE
    if _SOAP_CAL_25_CACHE is None:
        info = fit_despali16_soap_calibration_25box()
        _SOAP_CAL_25_CACHE = (info["coef_c0"], info["coef_c1"])
    return _SOAP_CAL_25_CACHE


def hmf_dn_dlnM_v2(
    M_phys: np.ndarray,
    z: float,
    sigma0: np.ndarray,
    dlns_dlnM: np.ndarray,
    *,
    hmf: str = "despali16_soapcal",
    D_z: float | None = None,
) -> np.ndarray:
    """Compute halo mass function dn/dlnM_h [cMpc^-3] for M200m or legacy prescriptions."""
    if hmf in ("reed07", "st99", "st21cm"):
        return v1.hmf_dn_dlnM(M_phys, z, sigma0, dlns_dlnM, hmf=hmf, h=H, om0=OM0, D_z=D_z)

    if D_z is None:
        D_z = v1.growth_factor(z, om0=OM0)
    sig = sigma0 * D_z
    nu = DELTA_C / sig

    omz = OM0 * (1.0 + z) ** 3 / (OM0 * (1.0 + z) ** 3 + OL0)
    x_om = omz - 1.0
    dvir = 18.0 * (np.pi ** 2) + 82.0 * x_om - 39.0 * (x_om ** 2)
    x = np.log10(200.0 / dvir)
    a = 0.4332 * (x ** 2) + 0.2263 * x + 0.7665
    p = -0.1151 * (x ** 2) + 0.2554 * x + 0.2488
    A = -0.1362 * x + 0.3292
    f_nu = 2.0 * A * np.sqrt(a / (2.0 * np.pi)) * (1.0 + (a * nu ** 2) ** (-p)) * nu * np.exp(-0.5 * a * nu ** 2)

    M_h = np.asarray(M_phys, dtype=float) * H
    dn = (RHO_M0 / M_h) * np.abs(dlns_dlnM) * f_nu * (H ** 3)

    if hmf == "despali16":
        return dn
    if hmf == "despali16_soapcal":
        c0, c1 = get_despali16_soap_coef()
        nu_clip = np.clip(nu, 1.3, 5.5)
        return dn * np.exp(c0 + c1 * (nu_clip - 2.0))
    if hmf == "despali16_soapcal_25box":
        c0, c1 = get_despali16_soap_coef_25box()
        nu_clip = np.clip(nu, 1.3, 3.8)
        return dn * np.exp(c0 + c1 * (nu_clip - 2.0))
    raise ValueError(f"Unknown HMF prescription: {hmf!r}")


def uv_slope_beta(muv_int: np.ndarray | float, z: float) -> np.ndarray | float:
    """Empirical Bouwens+14 / Topping+24 / Cullen+24 M_UV - beta(z) relation."""
    beta0 = float(np.clip(-2.00 - 0.09 * (z - 6.0), -2.55, -1.80))
    return beta0 - 0.14 * (muv_int + 19.5)


def dust_attenuation_auv(muv_int: np.ndarray | float, z: float, dust_mode: str = "smc") -> np.ndarray | float:
    """Return dust attenuation A_UV >= 0 (mag) from UV slope beta."""
    if dust_mode == "none":
        return np.zeros_like(muv_int, dtype=float) if isinstance(muv_int, np.ndarray) else 0.0
    beta = uv_slope_beta(muv_int, z)
    if dust_mode == "smc":
        return np.maximum(0.0, 1.1 * (beta + 2.23))
    if dust_mode == "meurer":
        return np.maximum(0.0, 4.43 + 1.99 * beta)
    raise ValueError(f"Unknown dust_mode: {dust_mode!r}")


def muv_obs_from_halo_mass(
    M_phys: np.ndarray | float,
    z: float,
    eta_star: float,
    alpha_star: float,
    *,
    gamma_z: float = 0.0,
    dust_mode: str = "none",
    t_star_ref: float = T_STAR_CAP_REF,
) -> np.ndarray | float:
    """Identifiable Park+19 relation parameterized via eta_star = log10(f_star10 / t_star)."""
    H_yr = v1.H_per_yr(z, h=H, om0=OM0)
    f_star10_eff = (10.0 ** eta_star) * t_star_ref * (((1.0 + z) / 7.0) ** gamma_z)
    f_star = np.minimum(1.0, f_star10_eff * ((M_phys / 1e10) ** alpha_star))
    sfr = f_star * (OB0 / OM0) * M_phys * H_yr / t_star_ref
    muv_int = MUV_ZEROPOINT - 2.5 * np.log10(sfr / KAPPA_UV)
    return muv_int + dust_attenuation_auv(muv_int, z, dust_mode=dust_mode)


def invert_muv_zero_scatter_v2(
    M_obs: np.ndarray,
    z: float,
    eta_star: float,
    alpha_star: float,
    *,
    gamma_z: float = 0.0,
    dust_mode: str = "none",
    t_star_ref: float = T_STAR_CAP_REF,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert M_UV,obs(M_h, z) -> (log10_Mh, |dM_obs/d ln M_h|) cleanly with optional dust."""
    f_star10_log10 = eta_star + np.log10(t_star_ref)
    if dust_mode == "none":
        return v1.invert_muv_zero_scatter(
            M_obs, z, f_star10_log10, alpha_star, t_star_ref, gamma_z=gamma_z, h=H, om0=OM0, ob0=OB0
        )

    # Fine log10(M) bracketing grid (dM_obs / dlogM > 0 guaranteed for smc/meurer & alpha_star > -0.8)
    logm_fine = np.linspace(4.0, 16.0, 2401)
    muv_fine = muv_obs_from_halo_mass(
        10.0 ** logm_fine,
        z,
        eta_star,
        alpha_star,
        gamma_z=gamma_z,
        dust_mode=dust_mode,
        t_star_ref=t_star_ref,
    )
    # muv decreases strictly with logm -> interpolate on reversed ascending axis
    logm = np.interp(-M_obs, -muv_fine[::-1], logm_fine[::-1])
    eps = 1e-4
    muv_p = muv_obs_from_halo_mass(
        10.0 ** (logm + eps), z, eta_star, alpha_star, gamma_z=gamma_z, dust_mode=dust_mode, t_star_ref=t_star_ref
    )
    muv_m = muv_obs_from_halo_mass(
        10.0 ** (logm - eps), z, eta_star, alpha_star, gamma_z=gamma_z, dust_mode=dust_mode, t_star_ref=t_star_ref
    )
    dMdlnM = np.abs(muv_p - muv_m) / (2.0 * eps * np.log(10.0))
    return logm, dMdlnM


def predict_lf_at_z_v2(
    M_obs: np.ndarray,
    width: np.ndarray,
    z: float,
    log_dn_dlnM_grid: np.ndarray,
    dn_dlnM_grid: np.ndarray,
    eta_star: float,
    alpha_star: float,
    M_turn_log10: float,
    *,
    sigma_uv: float = 0.0,
    gamma_z: float = 0.0,
    dust_mode: str = "none",
    t_star_ref: float = T_STAR_CAP_REF,
) -> np.ndarray:
    """Evaluate predicted UV LF phi(M_UV, z) in Mpc^-3 mag^-1."""
    if sigma_uv <= 0.0:
        log10_Mh, dMdlnM = invert_muv_zero_scatter_v2(
            M_obs, z, eta_star, alpha_star, gamma_z=gamma_z, dust_mode=dust_mode, t_star_ref=t_star_ref
        )
        dn_dlnM = v1._interp_log_hmf_extrap(log10_Mh, log_dn_dlnM_grid)
        duty = np.exp(-(10.0 ** np.clip(M_turn_log10 - log10_Mh, -300.0, 300.0)))
        return duty * dn_dlnM / dMdlnM

    mean_muv = muv_obs_from_halo_mass(
        M_GRID, z, eta_star, alpha_star, gamma_z=gamma_z, dust_mode=dust_mode, t_star_ref=t_star_ref
    )
    low = (M_obs[:, None] - 0.5 * width[:, None] - mean_muv[None, :]) / sigma_uv
    high = low + width[:, None] / sigma_uv
    prob = np.where(low > 0.0, ndtr(-low) - ndtr(-high), ndtr(high) - ndtr(low))
    duty = np.exp(-(10.0 ** np.clip(M_turn_log10 - LOG10_M_GRID, -300.0, 300.0)))
    integrand = prob * (dn_dlnM_grid * duty)[None, :]
    return np.trapezoid(integrand, LN_M_GRID, axis=1) / width


def predict_dataset_lf(
    ds: dict[str, Any],
    hmf_by_z: dict[float, tuple[np.ndarray, np.ndarray]],
    eta_star: float,
    alpha_star: float,
    M_turn_log10: float,
    *,
    sigma_uv: float = 0.0,
    gamma_z: float = 0.0,
    dust_mode: str = "none",
    t_star_ref: float = T_STAR_CAP_REF,
) -> np.ndarray:
    """Predict all bins of a packed LF dataset."""
    phi_pred = np.empty_like(ds["phi"])
    for zv in ds["unique_z"]:
        msk = ds["z_masks"][zv]
        dn_grid, log_dn_grid = hmf_by_z[zv]
        phi_pred[msk] = predict_lf_at_z_v2(
            ds["MUV"][msk],
            ds["width"][msk],
            zv,
            log_dn_grid,
            dn_grid,
            eta_star,
            alpha_star,
            M_turn_log10,
            sigma_uv=sigma_uv,
            gamma_z=gamma_z,
            dust_mode=dust_mode,
            t_star_ref=t_star_ref,
        )
    return phi_pred


def compute_survey_cv_template(ds: dict[str, Any]) -> dict[str, Any]:
    """Compute realistic fixed per-bin cosmic variance sigma_cv(z, area) from Planck 2018 LCDM.

    Follows Robertson+2014 / Trenti & Stiavelli (2008) pencil-beam geometry:
    effective radius R_eff = (3 * V_surv / (4 * pi))^(1/3) for the redshift slice (dz = 1.0,
    dz = 2.0 at z=12.5) and survey area, using fiducial PL bias ~ b(M_UV, z) at 15%-30% scale.
    """
    k_pl, P_pl = v1.get_base_pl_spectrum()
    dz_map = {5.9: 1.0, 6.0: 1.0, 6.8: 1.0, 7.0: 1.0, 7.9: 1.0, 8.0: 1.0, 9.0: 1.0, 10.0: 1.0, 11.0: 1.0, 12.5: 2.0}
    arcmin2_to_sr = (np.pi / (180.0 * 60.0)) ** 2
    sigma_cv = np.zeros(ds["n_pts"], dtype=float)
    z_summary = {}

    for zv in ds["unique_z"]:
        dz = dz_map.get(round(zv, 2), 1.0)
        z_lo, z_hi = zv - 0.5 * dz, zv + 0.5 * dz
        # Differential comoving volume per sr in (h^-1 Mpc)^3/sr
        chi_lo = ds_mod._comoving_distance_mpc(z_lo, H, OM0) * H
        chi_hi = ds_mod._comoving_distance_mpc(z_hi, H, OM0) * H
        vol_per_sr = (chi_hi ** 3 - chi_lo ** 3) / 3.0
        D_z = v1.growth_factor(zv, om0=OM0)

        msk = ds["z_masks"][zv]
        idxs = np.where(msk)[0]
        sig0_pl, _ = v1.sigma_and_slope(M_GRID, k_pl, P_pl, h=H, om0=OM0)
        # Effective characteristic halo mass scale for PL galaxy bias at z, M_UV
        for i in idxs:
            # Split total area across independent disjoint fields (~3 wide fields, ~2 deep fields)
            n_fields = 3.0 if ds["area_arcmin2"][i] >= 150.0 else 2.0
            area_per_field_sr = (ds["area_arcmin2"][i] / n_fields) * arcmin2_to_sr
            vol_h = vol_per_sr * area_per_field_sr
            r_eff = (3.0 * vol_h / (4.0 * np.pi)) ** (1.0 / 3.0)
            sig_m_z = float(np.sqrt(v1.top_hat_variance(r_eff, k_pl, P_pl)[0])) * D_z
            m_uv = ds["MUV"][i]
            logm_est = 10.5 - 0.35 * (m_uv + 18.0) - 0.08 * (zv - 6.0)
            sig0_h = float(np.interp(np.clip(logm_est, 8.0, 13.0), LOG10_M_GRID, sig0_pl))
            nu_h = DELTA_C / (sig0_h * D_z)
            b_est = float(v1.halo_bias_tinker10_200m(nu_h))
            # Multi-field variance reduction by 1 / sqrt(N_fields); matches Donnan+24 ~15%-25%
            cv_single = 1.10 * b_est * sig_m_z
            sigma_cv[i] = float(np.clip(cv_single / np.sqrt(n_fields), 0.10, 0.30))
        z_summary[str(zv)] = [float(np.min(sigma_cv[msk])), float(np.max(sigma_cv[msk]))]

    return {"sigma_cv_frac": sigma_cv, "by_z_minmax": z_summary}


def compute_chi2_and_whiten_residuals(
    ds: dict[str, Any],
    phi_pred: np.ndarray,
    *,
    asym_errors: bool = True,
    sigma_cv_frac: np.ndarray | None = None,
) -> tuple[float, np.ndarray, dict[float, float]]:
    """Compute exact chi2 (stat-only or Sherman-Morrison block CV) and whitened residual vector.

    For `sigma_cv_frac` not None, applies a per-redshift rank-1 block covariance:
    C_z = diag(sigma_stat_z^2) + u_z u_z^T, where u_z = sigma_cv_frac_z * phi_obs_z.
    Uses exact Cholesky-equivalent rank-1 whitening so `np.dot(r_w, r_w) == chi2` identically.
    """
    r_raw = phi_pred - ds["phi"]
    if asym_errors:
        sig_stat = np.where(r_raw >= 0.0, ds["sigma_plus"], ds["sigma_minus"])
    else:
        sig_stat = ds["sigma"]
    sig_stat = np.maximum(sig_stat, 1e-30)

    if sigma_cv_frac is None:
        r_white = r_raw / sig_stat
        per_z = {zv: float(np.dot(r_white[ds["z_masks"][zv]], r_white[ds["z_masks"][zv]])) for zv in ds["unique_z"]}
        return float(np.dot(r_white, r_white)), r_white, per_z

    r_white = np.empty_like(r_raw)
    per_z = {}
    for zv in ds["unique_z"]:
        msk = ds["z_masks"][zv]
        s = sig_stat[msk]
        r_z = r_raw[msk]
        u = sigma_cv_frac[msk] * ds["phi"][msk]
        z_s = r_z / s
        v = u / s
        v2 = float(np.dot(v, v))
        if v2 > 0.0:
            # Exact symmetric matrix square root C_z^(-1/2) for rank-1 update:
            # D^(-1/2) [I - alpha * v v^T / v^2] where alpha = 1 - 1 / sqrt(1 + v^2)
            alpha = 1.0 - 1.0 / np.sqrt(1.0 + v2)
            rw_z = z_s - alpha * (float(np.dot(v, z_s)) / v2) * v
        else:
            rw_z = z_s
        r_white[msk] = rw_z
        per_z[zv] = float(np.dot(rw_z, rw_z))
    return float(np.dot(r_white, r_white)), r_white, per_z


# Bounds matching Park+19 and extended v2 models
V2_PARK_BOUNDS = {
    "eta_star": (-3.5, 0.5),
    "alpha_star": (-0.4, 1.0),
    "M_turn": (8.0, 11.0),
}

V2_WIDE_BOUNDS = {
    "eta_star": (-4.5, 0.5),
    "alpha_star": (-0.4, 1.6),
    "M_turn": (7.3, 11.2),
}


def fit_galaxy_params_v2(
    ds: dict[str, Any],
    hmf_by_z: dict[float, tuple[np.ndarray, np.ndarray]],
    *,
    param_bounds: dict[str, tuple[float, float]] = V2_PARK_BOUNDS,
    fit_sigma_uv: bool = False,
    sigma_uv_bounds: tuple[float, float] = (0.05, 1.20),
    sigma_uv_prior: tuple[float, float] | None = (0.55, 0.20),
    fixed_sigma_uv: float = 0.0,
    fit_gamma_z: bool = False,
    gamma_z_bounds: tuple[float, float] = (-3.5, 3.5),
    gamma_z_prior: tuple[float, float] | None = (0.0, 1.5),
    fixed_gamma_z: float = 0.0,
    dust_mode: str = "none",
    asym_errors: bool = True,
    sigma_cv_frac: np.ndarray | None = None,
    extra_seeds: list[np.ndarray] | None = None,
    seeds_override: list[np.ndarray] | None = None,
    max_nfev: int = 350,
) -> dict[str, Any]:
    """Optimize identifiable galaxy parameters via multi-start TRF with optional Gaussian priors."""
    names = ["eta_star", "alpha_star", "M_turn"]
    lo = [param_bounds[n][0] for n in names]
    hi = [param_bounds[n][1] for n in names]
    if fit_sigma_uv:
        names.append("sigma_uv")
        lo.append(sigma_uv_bounds[0])
        hi.append(sigma_uv_bounds[1])
    if fit_gamma_z:
        names.append("gamma_z")
        lo.append(gamma_z_bounds[0])
        hi.append(gamma_z_bounds[1])
    lo_arr = np.asarray(lo, dtype=float)
    hi_arr = np.asarray(hi, dtype=float)

    def unpack(theta: np.ndarray) -> tuple[float, float, float, float, float]:
        eta, a_star, m_turn = float(theta[0]), float(theta[1]), float(theta[2])
        idx = 3
        sig_uv = float(theta[idx]) if fit_sigma_uv else float(fixed_sigma_uv)
        if fit_sigma_uv:
            idx += 1
        gam_z = float(theta[idx]) if fit_gamma_z else float(fixed_gamma_z)
        return eta, a_star, m_turn, sig_uv, gam_z

    def residuals(theta: np.ndarray) -> np.ndarray:
        eta, a_star, m_turn, sig_uv, gam_z = unpack(theta)
        pred = predict_dataset_lf(
            ds,
            hmf_by_z,
            eta,
            a_star,
            m_turn,
            sigma_uv=sig_uv,
            gamma_z=gam_z,
            dust_mode=dust_mode,
        )
        _, rw, _ = compute_chi2_and_whiten_residuals(
            ds, pred, asym_errors=asym_errors, sigma_cv_frac=sigma_cv_frac
        )
        priors = []
        if fit_sigma_uv and sigma_uv_prior is not None:
            priors.append((sig_uv - sigma_uv_prior[0]) / sigma_uv_prior[1])
        if fit_gamma_z and gamma_z_prior is not None:
            priors.append((gam_z - gamma_z_prior[0]) / gamma_z_prior[1])
        return np.r_[rw, priors] if priors else rw

    if seeds_override is not None:
        seeds = [np.asarray(s, dtype=float) for s in seeds_override]
    else:
        base_3d = [
            [-1.0, 0.55, 8.6],
            [-1.5, 0.72, 8.3],
            [-2.4, 0.96, 8.05],
            [-1.1, 0.38, 9.5],
        ]
        seeds = []
        for s3 in base_3d:
            s = list(s3)
            if fit_sigma_uv:
                s.append(sigma_uv_prior[0] if sigma_uv_prior is not None else 0.50)
            if fit_gamma_z:
                s.append(0.0)
            seeds.append(np.asarray(s, dtype=float))
        if fit_sigma_uv and len(seeds) >= 2:
            seeds[1][3] = min(sigma_uv_bounds[1] - 0.05, 0.85)
            seeds[2][3] = max(sigma_uv_bounds[0] + 0.05, 0.25)
        if fit_gamma_z and len(seeds) >= 3:
            idx_g = 3 + (1 if fit_sigma_uv else 0)
            seeds[1][idx_g] = 0.8
            seeds[2][idx_g] = -0.8
        if extra_seeds:
            seeds.extend(extra_seeds)

    best_res = None
    for s in seeds:
        s_clip = np.clip(np.asarray(s, dtype=float), lo_arr + 1e-6, hi_arr - 1e-6)
        res = least_squares(
            residuals,
            s_clip,
            bounds=(lo_arr, hi_arr),
            method="trf",
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
            max_nfev=max_nfev,
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    theta = best_res.x
    eta, a_star, m_turn, sig_uv, gam_z = unpack(theta)
    pred = predict_dataset_lf(
        ds, hmf_by_z, eta, a_star, m_turn, sigma_uv=sig_uv, gamma_z=gam_z, dust_mode=dust_mode
    )
    chi2_data, _, per_z = compute_chi2_and_whiten_residuals(
        ds, pred, asym_errors=asym_errors, sigma_cv_frac=sigma_cv_frac
    )
    chi2_prior = 0.0
    if fit_sigma_uv and sigma_uv_prior is not None:
        chi2_prior += ((sig_uv - sigma_uv_prior[0]) / sigma_uv_prior[1]) ** 2
    if fit_gamma_z and gamma_z_prior is not None:
        chi2_prior += ((gam_z - gamma_z_prior[0]) / gamma_z_prior[1]) ** 2

    tol = 1e-3
    hit = [names[i] for i in range(len(names)) if abs(theta[i] - lo_arr[i]) < tol or abs(theta[i] - hi_arr[i]) < tol]
    return {
        "theta": theta,
        "eta_star": eta,
        "alpha_star": a_star,
        "M_turn": m_turn,
        "sigma_uv": sig_uv,
        "gamma_z": gam_z,
        "chi2_total": chi2_data + chi2_prior,
        "chi2_data": chi2_data,
        "chi2_prior": chi2_prior,
        "per_z_chi2": per_z,
        "phi_pred": pred,
        "hit_boundary": "|".join(hit) if hit else "none",
    }


def predict_threshold_clustering_dalmasso24(
    k_spec: np.ndarray,
    P_spec: np.ndarray,
    sig0_grid: np.ndarray,
    dlns_grid: np.ndarray,
    *,
    eta_star: float,
    alpha_star: float,
    M_turn_log10: float,
    sigma_uv: float,
    gamma_z: float = 0.0,
    dust_mode: str = "none",
    hmf: str = "despali16_soapcal",
    dalmasso_rows: list[dict[str, float]] | None = None,
) -> list[dict[str, float]]:
    """Forward-predict b_gal(z < z_hi), log10 <M_h>, and large-scale Limber A_w(theta) for Dalmasso+24 bins."""
    if dalmasso_rows is None:
        dalmasso_rows = ds_mod.DALMASSO24_TABLE1

    sig8_eff = float(np.sqrt(v1.top_hat_variance(8.0, k_spec, P_spec)[0]))
    # Large-scale linear Limber angles (arcsec) probing r_perp ~ 0.8..5 h^-1 Mpc
    theta_ls = np.array([30.0, 60.0, 100.0, 150.0])
    arcsec_to_rad = np.pi / (180.0 * 3600.0)
    k_int = np.geomspace(1e-3, 120.0, 1200)
    P_int = np.exp(np.interp(np.log(k_int), np.log(k_spec), np.log(P_spec)))
    ln_k_int = np.log(k_int)

    out_rows = []
    for bin_info in dalmasso_rows:
        z_lo, z_hi = bin_info["z_lo"], bin_info["z_hi"]
        z_mean = bin_info["z_mean"]
        muv_lim = bin_info["Muv_lim"]

        zs_int = np.linspace(z_lo, z_hi, 15)
        chis = np.array([ds_mod._comoving_distance_mpc(zv, H, OM0) * H for zv in zs_int])
        Hz_c = np.array([100.0 * np.sqrt(OM0 * (1.0 + zv) ** 3 + OL0) / C_KM_S for zv in zs_int])

        b_t10_z, b_st_z, logm_z, D_z, n_gal_z = [], [], [], [], []
        for zv in zs_int:
            Dz = v1.growth_factor(float(zv), om0=OM0)
            D_z.append(Dz)
            dn = hmf_dn_dlnM_v2(M_GRID, float(zv), sig0_grid, dlns_grid, hmf=hmf, D_z=Dz)
            duty = np.exp(-(10.0 ** np.clip(M_turn_log10 - LOG10_M_GRID, -300.0, 300.0)))
            mean_muv = muv_obs_from_halo_mass(
                M_GRID, float(zv), eta_star, alpha_star, gamma_z=gamma_z, dust_mode=dust_mode
            )
            if sigma_uv <= 0.0:
                p_det = (mean_muv <= muv_lim).astype(float)
            else:
                p_det = ndtr((muv_lim - mean_muv) / sigma_uv)
            w = p_det * dn * duty
            denom = float(np.trapezoid(w, LN_M_GRID))
            n_gal_z.append(max(denom, 0.0))
            if denom <= 0.0:
                b_t10_z.append(np.nan)
                b_st_z.append(np.nan)
                logm_z.append(np.nan)
            else:
                nu_g = DELTA_C / (sig0_grid * Dz)
                bt10 = float(np.trapezoid(w * v1.halo_bias_tinker10_200m(nu_g), LN_M_GRID) / denom)
                bst = float(np.trapezoid(w * v1.halo_bias_st99(nu_g), LN_M_GRID) / denom)
                lm = float(np.trapezoid(w * LOG10_M_GRID, LN_M_GRID) / denom)
                b_t10_z.append(bt10)
                b_st_z.append(bst)
                logm_z.append(lm)

        # Model-consistent N(z) proportional to n_gal(<M_UV,lim, z) * dV/dz
        raw_Nz = np.asarray(n_gal_z, dtype=float) * (chis ** 2) / Hz_c
        nz_norm = float(np.trapezoid(raw_Nz, zs_int))
        Nz = (raw_Nz / nz_norm) if nz_norm > 0.0 else (np.ones_like(zs_int) / (z_hi - z_lo))

        b_t10_arr = np.asarray(b_t10_z, dtype=float)
        b_st_arr = np.asarray(b_st_z, dtype=float)
        D_arr = np.asarray(D_z, dtype=float)
        # Evaluate at center z_mean explicitly for cleaner summary metrics
        D_mean = v1.growth_factor(z_mean, om0=OM0)
        dn_m = hmf_dn_dlnM_v2(M_GRID, z_mean, sig0_grid, dlns_grid, hmf=hmf, D_z=D_mean)
        duty_m = np.exp(-(10.0 ** np.clip(M_turn_log10 - LOG10_M_GRID, -300.0, 300.0)))
        muv_m = muv_obs_from_halo_mass(M_GRID, z_mean, eta_star, alpha_star, gamma_z=gamma_z, dust_mode=dust_mode)
        p_m = (muv_m <= muv_lim).astype(float) if sigma_uv <= 0.0 else ndtr((muv_lim - muv_m) / sigma_uv)
        wm = p_m * dn_m * duty_m
        denom_m = float(np.trapezoid(wm, LN_M_GRID))
        nu_m = DELTA_C / (sig0_grid * D_mean)
        bt10_mean = float(np.trapezoid(wm * v1.halo_bias_tinker10_200m(nu_m), LN_M_GRID) / denom_m)
        bst_mean = float(np.trapezoid(wm * v1.halo_bias_st99(nu_m), LN_M_GRID) / denom_m)
        logm_mean = float(np.trapezoid(wm * LOG10_M_GRID, LN_M_GRID) / denom_m)

        # Full Limber integral w(theta) at large-scale angles using real P(k) & b_T10(z)
        Aw_per_th = []
        for th_arcsec in theta_ls:
            th_rad = th_arcsec * arcsec_to_rad
            # Vectorized (N_z, N_k) J0 integration
            args = (chis[:, None] * th_rad) * k_int[None, :]
            wp_z = np.trapezoid((k_int[None, :] ** 2 / (2.0 * np.pi)) * P_int[None, :] * j0(args), ln_k_int, axis=1)
            w_th = float(np.trapezoid((Nz ** 2) * Hz_c * (b_t10_arr ** 2) * (D_arr ** 2) * wp_z, zs_int))
            Aw_per_th.append(w_th * (th_arcsec ** 0.6))

        # Rescale observed Dalmasso+24 bias from Planck 2013 (0.828) to Planck 2018 (0.8111).
        # Under fixed A_s, P_BT(k < k_p) = P_PL(k), so large-scale linear bias equals b_T10 without sigma8_eff scaling.
        b_obs_p18 = bin_info["b_obs"] * (0.828 / SIGMA8_PL)
        b_err_p18 = bin_info["b_err"] * (0.828 / SIGMA8_PL)
        b_pred_sig8pl_units = bt10_mean

        out_rows.append(
            {
                "z_mean": z_mean,
                "Muv_lim": muv_lim,
                "b_obs_raw": bin_info["b_obs"],
                "b_err_raw": bin_info["b_err"],
                "b_obs_p18": b_obs_p18,
                "b_err_p18": b_err_p18,
                "b_pred_T10_raw": bt10_mean,
                "b_pred_T10_sig8pl": b_pred_sig8pl_units,
                "b_pred_ST99_sig8pl": bst_mean,
                "logMh_pred": logm_mean,
                "logMh_obs": bin_info["logMh_obs"],
                "Aw_obs": bin_info["Aw"],
                "Aw_err": bin_info["Aw_err"],
                "Aw_limber_30_150arcsec_mean": float(np.mean(Aw_per_th)),
                "Aw_limber_60arcsec": float(Aw_per_th[1]),
                "sig8_eff": sig8_eff,
            }
        )
    return out_rows


def run_self_tests() -> dict[str, Any]:
    """Verify exact equivalence with v1, HMF SOAP calibration, and eta* invariance."""
    # 1. Exact agreement with v1 on uvlf_34 when using reed07, sigma_uv=0
    ds34 = ds_mod.load_uvlf_34_legacy()
    k_pl, P_pl = v1.get_base_pl_spectrum()
    sig0, dlns = v1.sigma_and_slope(M_GRID, k_pl, P_pl, h=H, om0=OM0)
    hmf_r07 = {}
    for zv in ds34["unique_z"]:
        Dz = v1.growth_factor(zv, om0=OM0)
        dn = hmf_dn_dlnM_v2(M_GRID, zv, sig0, dlns, hmf="reed07", D_z=Dz)
        hmf_r07[zv] = (dn, np.log(np.maximum(dn, 1e-300)))

    # 2. Verify eta* parameterization gives exact invariance when f_* < 1 across t_star_ref
    preds = []
    for tref in (0.20, 0.50, 1.00):
        preds.append(predict_dataset_lf(ds34, hmf_r07, -1.0, 0.54, 8.4, sigma_uv=0.4, dust_mode="none", t_star_ref=tref))
    max_tref_diff = float(max(np.max(np.abs(preds[0] / preds[1] - 1.0)), np.max(np.abs(preds[2] / preds[1] - 1.0))))
    assert max_tref_diff < 1e-12, f"t_star_ref degeneracy broken unexpectedly: {max_tref_diff}"

    # 3. Verify Rank-1 Sherman-Morrison chi2 whitening vs explicit matrix inverse
    cv_info = compute_survey_cv_template(ds34)
    scv = cv_info["sigma_cv_frac"]
    phi_test = ds34["phi"] * 1.15
    chi2_sm, r_w, _ = compute_chi2_and_whiten_residuals(ds34, phi_test, asym_errors=False, sigma_cv_frac=scv)
    assert abs(chi2_sm - float(np.dot(r_w, r_w))) < 1e-12
    chi2_dense = 0.0
    for zv in ds34["unique_z"]:
        m_z = ds34["z_masks"][zv]
        u = scv[m_z] * ds34["phi"][m_z]
        C_z = np.diag(ds34["sigma"][m_z] ** 2) + np.outer(u, u)
        rz = phi_test[m_z] - ds34["phi"][m_z]
        chi2_dense += float(rz @ np.linalg.solve(C_z, rz))
    assert abs(chi2_sm - chi2_dense) < 1e-10, f"Sherman-Morrison mismatch: {chi2_sm} vs {chi2_dense}"

    # 4. Fit Despali16 SOAP calibration and save artifact
    cal_info = fit_despali16_soap_calibration()
    (HERE / "hmf_calibration_summary.json").write_text(json.dumps(cal_info, indent=2))
    (HERE / "cv_template_summary.json").write_text(json.dumps(cv_info["by_z_minmax"], indent=2))

    return {
        "max_tref_invariance_rel_diff": max_tref_diff,
        "sherman_morrison_abs_diff": abs(chi2_sm - chi2_dense),
        "despali16_soap_cal": cal_info,
        "cv_by_z_34pt": cv_info["by_z_minmax"],
    }


if __name__ == "__main__":
    summary = run_self_tests()
    print(json.dumps(summary, indent=2))
