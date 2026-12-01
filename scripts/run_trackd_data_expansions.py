"""Track D 9-item data & physical closure expansions (Local CPU Items 1-7 + Item 7 NL refresh).

Preserves manuscript TeX, original figures, and archived results untouched.
Writes outputs to:
  results/trackd_data_expansions_20261201.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import multiprocessing as mp
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAPER_ROOT = ROOT.parent
RESULTS = ROOT / "results"
EXT_DIR = RESULTS / "ext_datasets_20261201"
V1_DIR = PAPER_ROOT / "output/lf-kpms-As-z6to10-20261120"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(V1_DIR) not in sys.path:
    sys.path.insert(0, str(V1_DIR))

import model as v1  # noqa: E402

if not v1.INPUT_SPECTRUM_CSV.exists():
    v1.INPUT_SPECTRUM_CSV = (
        PAPER_ROOT / "overleaf-nonlinear/public_data/figure_data/input_power_spectra/input_power_spectra.csv"
    )
    v1.load_pl_spectrum.__defaults__ = (v1.INPUT_SPECTRUM_CSV, v1.SIGMA8_PL)
    v1._BASE_PL_CACHE = v1.load_pl_spectrum(path=v1.INPUT_SPECTRUM_CSV)

import datasets as ds_mod  # noqa: E402
import physics_v2 as p2  # noqa: E402
import run_grids_and_mcmc as rgm  # noqa: E402

SOAP_OVER_T10 = 0.933524
SCRATCH_DIR = Path("/Users/amadeus/.gemini/antigravity/brain/3f315641-2394-46af-aa0f-8b8962189f01/scratch")
HMF_CACHE_NPZ = SCRATCH_DIR / "trackd_41x36_hmf_allz_20261201.npz"

# Precomputed trapezoidal quadrature weights matching np.trapezoid(..., p2.LN_M_GRID, axis=-1)
_DLN = np.diff(p2.LN_M_GRID)
_DLNM_W = np.empty(len(p2.LN_M_GRID), dtype=float)
_DLNM_W[0] = 0.5 * _DLN[0]
_DLNM_W[-1] = 0.5 * _DLN[-1]
_DLNM_W[1:-1] = 0.5 * (_DLN[:-1] + _DLN[1:])
_M_OVER_1E10 = p2.M_GRID / 1e10
_OB_OM_K = (p2.OB0 / p2.OM0) / p2.KAPPA_UV

_SHARED: dict[str, Any] = {}


# ==============================================================================
# Shared HMF/sigma0 41x36 bicubic table & generic vectorized UVLF+Clustering MCMC
# ==============================================================================
def build_or_load_allz_table() -> dict[str, Any]:
    dsext = ds_mod.build_uvlf_ext_b21_d24()
    z_uv = list(dsext["unique_z"])
    z_jades = [float(r["z_mean"]) for r in ds_mod.DALMASSO24_TABLE1]
    z_extra = [4.9, 6.25, 14.0]
    z_all = sorted({round(float(z), 4) for z in (z_uv + z_jades + z_extra)})

    kp_dense = np.geomspace(0.5, 30.0, 41)
    ms_dense = np.linspace(0.5, 4.0, 36)
    lkp_dense = np.log10(kp_dense)

    if HMF_CACHE_NPZ.exists():
        dat = np.load(HMF_CACHE_NPZ)
        z_saved = [round(float(z), 4) for z in dat["z_all"]]
        if z_saved == z_all and dat["log_tbl"].shape[:2] == (len(kp_dense), len(ms_dense)):
            log_hmf_tbl = np.ascontiguousarray(dat["log_tbl"])
            log_sig0_tbl = np.ascontiguousarray(dat["log_sig0_tbl"])
            max_sig_rel = float(dat["max_sig_rel"])
            print(f"[HMF Table] loaded cached {HMF_CACHE_NPZ} ({len(z_all)} z, max_sig_rel={max_sig_rel:.2e})", flush=True)
            return {
                "dsext": dsext,
                "z_all": z_all,
                "z_index": {zv: i for i, zv in enumerate(z_all)},
                "growth_all": {zv: float(v1.growth_factor(zv, om0=p2.OM0)) for zv in z_all},
                "kp": kp_dense,
                "log10_kp": lkp_dense,
                "ms": ms_dense,
                "log_tbl": log_hmf_tbl,
                "log_sig0_tbl": log_sig0_tbl,
                "max_sig0_rel_err": max_sig_rel,
            }

    t0 = time.time()
    hmf_cache = rgm.build_hmf_cache_grid(kp_dense, ms_dense, z_all)
    log_hmf_tbl = np.empty((len(kp_dense), len(ms_dense), len(z_all), len(p2.M_GRID)), dtype=float)
    log_sig0_tbl = np.empty((len(kp_dense), len(ms_dense), 1, len(p2.M_GRID)), dtype=float)
    for i in range(len(kp_dense)):
        for j in range(len(ms_dense)):
            cell = hmf_cache["grid"][i][j]
            log_sig0_tbl[i, j, 0, :] = np.log(np.maximum(cell["sig0"], 1e-300))
            for iz, zv in enumerate(z_all):
                log_hmf_tbl[i, j, iz, :] = cell["hmfs"]["despali16_soapcal"][zv][1]

    k_q, P_q = v1.bt_power_spectrum(1.73, 1.87, norm="As_fixed")
    sig_ex, _ = v1.sigma_and_slope(p2.M_GRID, k_q, P_q, h=p2.H, om0=p2.OM0)
    sig_itp = np.exp(
        rgm._cubic_interp_log_hmf(
            log_sig0_tbl, lkp_dense, ms_dense, np.array([np.log10(1.73)]), np.array([1.87])
        )[0, 0]
    )
    max_sig_rel = float(np.max(np.abs(sig_itp / sig_ex - 1.0)))
    assert max_sig_rel < 1e-4
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        HMF_CACHE_NPZ,
        z_all=np.asarray(z_all, dtype=float),
        log_tbl=log_hmf_tbl,
        log_sig0_tbl=log_sig0_tbl,
        max_sig_rel=np.array(max_sig_rel, dtype=float),
    )
    print(f"[HMF Table] built {len(kp_dense)}x{len(ms_dense)}x{len(z_all)} in {time.time()-t0:.1f}s (max_sig_rel={max_sig_rel:.2e})", flush=True)
    return {
        "dsext": dsext,
        "z_all": z_all,
        "z_index": {zv: i for i, zv in enumerate(z_all)},
        "growth_all": {zv: float(v1.growth_factor(zv, om0=p2.OM0)) for zv in z_all},
        "kp": kp_dense,
        "log10_kp": lkp_dense,
        "ms": ms_dense,
        "log_tbl": np.ascontiguousarray(log_hmf_tbl),
        "log_sig0_tbl": np.ascontiguousarray(log_sig0_tbl),
        "max_sig0_rel_err": max_sig_rel,
    }


def _pack_uvlf_spec(
    records: list[dict[str, Any]],
    cv_frac: np.ndarray,
    cv_block_keys: list[tuple[str, float]],
    tbl: dict[str, Any] | None = None,
    ul_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pack detections + block-CV masks + pre-sliced HMF table + optional upper-limit bins."""
    z_arr = np.array([round(float(r["z"]), 4) for r in records], dtype=float)
    muv = np.array([float(r["MUV"]) for r in records], dtype=float)
    width = np.array([float(r["width"]) for r in records], dtype=float)
    phi = np.array([float(r["phi"]) for r in records], dtype=float)
    sig_m = np.array([float(r["sigma_minus"]) for r in records], dtype=float)
    sig_p = np.array([float(r["sigma_plus"]) for r in records], dtype=float)

    blocks_by_key: dict[tuple[str, float], list[int]] = {}
    for idx, key in enumerate(cv_block_keys):
        blocks_by_key.setdefault((str(key[0]), round(float(key[1]), 4)), []).append(idx)

    blocks = []
    for (src, zv), idxs in blocks_by_key.items():
        idx_arr = np.asarray(idxs, dtype=int)
        blocks.append({
            "source": src,
            "z": zv,
            "idx": idx_arr,
            "u": (np.asarray(cv_frac, dtype=float)[idx_arr] * phi[idx_arr])[None, :],
        })

    z_groups: dict[float, dict[str, Any]] = {}
    for zv in sorted({float(x) for x in z_arr}):
        idx = np.where(np.abs(z_arr - zv) < 1e-3)[0]
        z_groups[zv] = {
            "idx": idx,
            "MUV": muv[idx],
            "width": width[idx],
        }

    ul_by_z: dict[float, dict[str, Any]] = {}
    if ul_records:
        for zv in sorted({round(float(r["z"]), 4) for r in ul_records}):
            sub = [r for r in ul_records if abs(float(r["z"]) - zv) < 1e-3]
            ul_by_z[zv] = {
                "MUV": np.array([float(r["MUV"]) for r in sub], dtype=float),
                "width": np.array([float(r["width"]) for r in sub], dtype=float),
                "upper_1sigma": np.array([float(r["upper_1sigma"]) for r in sub], dtype=float),
            }

    z_eval_list = sorted(set(z_groups.keys()) | set(ul_by_z.keys()))
    z_meta = [
        {
            "z": zv,
            "H_yr": float(v1.H_per_yr(zv, h=p2.H, om0=p2.OM0)),
            "beta0": float(np.clip(-2.00 - 0.09 * (zv - 6.0), -2.55, -1.80)),
            "z1p_7": (1.0 + zv) / 7.0,
            "det": z_groups.get(zv),
            "ul": ul_by_z.get(zv),
        }
        for zv in z_eval_list
    ]
    log_tbl_uv = None
    if tbl is not None:
        z_idx_map = tbl["z_index"]
        z_tbl_idx = [z_idx_map[round(zv, 4)] for zv in z_eval_list]
        log_tbl_uv = np.ascontiguousarray(tbl["log_tbl"][:, :, z_tbl_idx, :])

    return {
        "n_pts": len(records),
        "z": z_arr,
        "MUV": muv,
        "width": width,
        "phi": phi,
        "sigma_minus": sig_m,
        "sigma_plus": sig_p,
        "cv_frac": np.asarray(cv_frac, dtype=float),
        "blocks": blocks,
        "z_eval_list": z_eval_list,
        "z_meta": z_meta,
        "log_tbl_uv": log_tbl_uv,
    }


def _pack_clust_spec(clust_rows: list[dict[str, Any]], tbl: dict[str, Any]) -> dict[str, Any] | None:
    if not clust_rows:
        return None
    z_idx_map = tbl["z_index"]
    z_c_idx = [z_idx_map[round(float(r["z"]), 4)] for r in clust_rows]
    rows_pre = []
    for r in clust_rows:
        zv = float(r["z"])
        rows_pre.append({
            "z": zv,
            "Muv_lim": float(r["Muv_lim"]),
            "Dz": tbl["growth_all"][round(zv, 4)],
            "H_yr": float(v1.H_per_yr(zv, h=p2.H, om0=p2.OM0)),
            "beta0": float(np.clip(-2.00 - 0.09 * (zv - 6.0), -2.55, -1.80)),
            "z1p_7": (1.0 + zv) / 7.0,
            "b_obs_p18": float(r["b_obs_p18"]),
            "b_err_tot": float(r["b_err_tot"]),
        })
    return {
        "rows": rows_pre,
        "log_tbl_c": np.ascontiguousarray(tbl["log_tbl"][:, :, z_c_idx, :]),
    }


def _dsext_to_records_and_cv() -> tuple[list[dict[str, Any]], np.ndarray, list[tuple[str, float]]]:
    dsext = ds_mod.build_uvlf_ext_b21_d24()
    scv = p2.compute_survey_cv_template(dsext)["sigma_cv_frac"]
    recs, blocks = [], []
    for i in range(dsext["n_pts"]):
        zv = round(float(dsext["z"][i]), 4)
        src = str(dsext["source_id"][i])
        recs.append({
            "z": zv,
            "MUV": float(dsext["MUV"][i]),
            "width": float(dsext["width"][i]),
            "phi": float(dsext["phi"][i]),
            "sigma_minus": float(dsext["sigma_minus"][i]),
            "sigma_plus": float(dsext["sigma_plus"][i]),
            "area_arcmin2": float(dsext["area_arcmin2"][i]),
            "source_id": src,
        })
        blocks.append(("ext_b21_d24", zv))
    return recs, scv, blocks


def _eval_uvlf_chi2_batch(
    tb: np.ndarray,
    spec: dict[str, Any],
    tbl: dict[str, Any],
) -> np.ndarray:
    """Evaluate exact block-CV UV LF chi2 for a batch of 7D parameter vectors (pre-sliced)."""
    M_in = tb.shape[0]
    lkp, ms, eta, astar, mturn, sig_uv, gam_z = (
        tb[:, 0], tb[:, 1], tb[:, 2], tb[:, 3], tb[:, 4], tb[:, 5], tb[:, 6]
    )
    lkp_arr, ms_arr = tbl["log10_kp"], tbl["ms"]
    duty_w = np.exp(-(10.0 ** np.clip(mturn[:, None] - p2.LOG10_M_GRID[None, :], -300.0, 300.0))) * _DLNM_W[None, :]
    m_pow = _M_OVER_1E10[None, :] ** astar[:, None]
    f10_base = (10.0 ** eta) * p2.T_STAR_CAP_REF
    inv_sig = 1.0 / sig_uv

    log_tbl_uv = spec["log_tbl_uv"]
    if log_tbl_uv is None:
        z_tbl_idx = [tbl["z_index"][round(zv, 4)] for zv in spec["z_eval_list"]]
        log_tbl_uv = tbl["log_tbl"][:, :, z_tbl_idx, :]

    dn_uv = np.exp(rgm._cubic_interp_log_hmf(log_tbl_uv, lkp_arr, ms_arr, lkp, ms))
    phi_pred = np.empty((M_in, spec["n_pts"]), dtype=float)
    ul_chi2 = np.zeros(M_in, dtype=float)

    for iz, zm in enumerate(spec["z_meta"]):
        f10_eff = f10_base * (zm["z1p_7"] ** gam_z)
        f_star = np.minimum(1.0, f10_eff[:, None] * m_pow)
        sfr = f_star * p2.M_GRID[None, :] * (_OB_OM_K * zm["H_yr"] / p2.T_STAR_CAP_REF)
        muv_int = p2.MUV_ZEROPOINT - 2.5 * np.log10(np.maximum(sfr, 1e-300))
        muv_mean = muv_int + np.maximum(0.0, 1.1 * ((zm["beta0"] - 0.14 * (muv_int + 19.5)) + 2.23))
        w_z = dn_uv[:, iz, :] * duty_w

        det = zm["det"]
        if det is not None:
            M_obs_z = det["MUV"]
            W_obs_z = det["width"]
            lo_e = (M_obs_z[None, :, None] - 0.5 * W_obs_z[None, :, None] - muv_mean[:, None, :]) * inv_sig[:, None, None]
            hi_e = lo_e + (W_obs_z[None, :] * inv_sig[:, None])[:, :, None]
            sgn = np.where(lo_e > 0.0, -1.0, 1.0)
            prob = np.abs(ndtr(sgn * hi_e) - ndtr(sgn * lo_e))
            phi_pred[:, det["idx"]] = np.einsum("mjk,mk->mj", prob, w_z) / W_obs_z[None, :]

        ul = zm["ul"]
        if ul is not None:
            M_ul = ul["MUV"]
            W_ul = ul["width"]
            sig_ul = ul["upper_1sigma"]
            lo_e = (M_ul[None, :, None] - 0.5 * W_ul[None, :, None] - muv_mean[:, None, :]) * inv_sig[:, None, None]
            hi_e = lo_e + (W_ul[None, :] * inv_sig[:, None])[:, :, None]
            sgn = np.where(lo_e > 0.0, -1.0, 1.0)
            prob = np.abs(ndtr(sgn * hi_e) - ndtr(sgn * lo_e))
            phi_ul = np.einsum("mjk,mk->mj", prob, w_z) / W_ul[None, :]
            ul_chi2 += np.sum((phi_ul / sig_ul[None, :]) ** 2, axis=1)

    r_raw = phi_pred - spec["phi"][None, :]
    sig_stat = np.maximum(np.where(r_raw >= 0.0, spec["sigma_plus"][None, :], spec["sigma_minus"][None, :]), 1e-30)
    chi2 = ul_chi2
    for blk in spec["blocks"]:
        idx = blk["idx"]
        s = sig_stat[:, idx]
        rz = r_raw[:, idx]
        zs_m = rz / s
        vz_m = blk["u"] / s
        v2 = np.sum(vz_m ** 2, axis=1)
        dot_vr = np.sum(vz_m * zs_m, axis=1)
        chi2 += np.sum(zs_m ** 2, axis=1) - (dot_vr ** 2) / (1.0 + v2)
    return chi2


def _eval_clustering_chi2_batch(
    tb: np.ndarray,
    clust_spec: dict[str, Any],
    tbl: dict[str, Any],
    bias_scale: float = 1.0,
) -> np.ndarray:
    """Vectorized clustering chi2 using pre-sliced HMF table and quadrature weights."""
    M_in = tb.shape[0]
    lkp, ms, eta, astar, mturn, sig_uv, gam_z = (
        tb[:, 0], tb[:, 1], tb[:, 2], tb[:, 3], tb[:, 4], tb[:, 5], tb[:, 6]
    )
    lkp_arr, ms_arr = tbl["log10_kp"], tbl["ms"]
    dn_c = np.exp(rgm._cubic_interp_log_hmf(clust_spec["log_tbl_c"], lkp_arr, ms_arr, lkp, ms))
    sig0 = np.exp(rgm._cubic_interp_log_hmf(tbl["log_sig0_tbl"], lkp_arr, ms_arr, lkp, ms))
    duty_w = np.exp(-(10.0 ** np.clip(mturn[:, None] - p2.LOG10_M_GRID[None, :], -300.0, 300.0))) * _DLNM_W[None, :]
    m_pow = _M_OVER_1E10[None, :] ** astar[:, None]
    f10_base = (10.0 ** eta) * p2.T_STAR_CAP_REF
    inv_sig = 1.0 / sig_uv

    chi2 = np.zeros(M_in, dtype=float)
    for ic, row in enumerate(clust_spec["rows"]):
        f10_eff = f10_base * (row["z1p_7"] ** gam_z)
        f_star = np.minimum(1.0, f10_eff[:, None] * m_pow)
        sfr = f_star * p2.M_GRID[None, :] * (_OB_OM_K * row["H_yr"] / p2.T_STAR_CAP_REF)
        muv_int = p2.MUV_ZEROPOINT - 2.5 * np.log10(np.maximum(sfr, 1e-300))
        muv_mean = muv_int + np.maximum(0.0, 1.1 * ((row["beta0"] - 0.14 * (muv_int + 19.5)) + 2.23))
        p_det = ndtr((row["Muv_lim"] - muv_mean) * inv_sig[:, None])
        w_j = p_det * dn_c[:, ic, :] * duty_w
        denom = np.sum(w_j, axis=1)
        nu_j = p2.DELTA_C / (sig0[:, 0, :] * row["Dz"])
        b_grid = v1.halo_bias_tinker10_200m(nu_j)
        b_pred = np.where(denom > 0.0, np.sum(w_j * b_grid, axis=1) / np.maximum(denom, 1e-300), 50.0)
        b_pred *= bias_scale
        chi2 += ((b_pred - row["b_obs_p18"]) / row["b_err_tot"]) ** 2
    return chi2


def _generic_log_prob(theta_batch: np.ndarray, cfg_key: str) -> np.ndarray:
    cfg = _SHARED[cfg_key]
    tbl = _SHARED["tbl"]
    lo = np.array([np.log10(0.5), 0.5, -3.5, -0.4, 8.0, 0.05, -3.5], dtype=float)
    hi = np.array([np.log10(30.0), 4.0, 0.5, 1.0, 11.0, 1.20, 3.5], dtype=float)
    in_b = np.all((theta_batch > lo[None, :]) & (theta_batch < hi[None, :]), axis=1)
    logp = np.full(theta_batch.shape[0], -np.inf, dtype=float)
    if not np.any(in_b):
        return logp
    tb = theta_batch[in_b]
    chi2 = _eval_uvlf_chi2_batch(tb, cfg["uvlf_spec"], tbl)
    chi2 += ((tb[:, 5] - 0.55) / 0.20) ** 2
    chi2 += (tb[:, 6] / 1.50) ** 2
    if cfg.get("clust_spec") is not None:
        chi2 += _eval_clustering_chi2_batch(tb, cfg["clust_spec"], tbl, bias_scale=float(cfg["bias_scale"]))
    logp[in_b] = -0.5 * chi2
    return logp


def _mcmc_worker(args: tuple[str, int, int, np.ndarray | None, np.ndarray | None]) -> tuple[str, int, dict[str, Any]]:
    cfg_key, ens_idx, n_steps, init_pos, init_logp = args
    n_w, half_w, ndim = 32, 16, 7
    base_seed = np.array([np.log10(2.2), 1.6, -1.04, 0.40, 9.52, 0.55, 0.30], dtype=float)
    rng = np.random.default_rng(88101 + 137 * ens_idx + (10000 if init_pos is not None else 0) + (abs(hash(cfg_key)) % 997))

    if init_pos is not None and init_logp is not None:
        pos = init_pos.copy()
        logp = init_logp.copy()
    else:
        pos = np.empty((n_w, ndim), dtype=float)
        for k in range(n_w):
            if k < 16:
                pos[k] = base_seed + rng.normal(scale=[0.40, 0.35, 0.22, 0.14, 0.35, 0.12, 0.35])
            else:
                pos[k] = np.array([
                    rng.uniform(np.log10(0.55), np.log10(25.0)),
                    rng.uniform(0.65, 3.70),
                    base_seed[2] + rng.normal(scale=0.30),
                    rng.uniform(0.05, 0.85),
                    rng.uniform(8.2, 10.6),
                    np.clip(rng.normal(0.55, 0.18), 0.15, 1.05),
                    rng.normal(0.0, 0.7),
                ])
        pos[:, 0] = np.clip(pos[:, 0], np.log10(0.51), np.log10(29.5))
        pos[:, 1] = np.clip(pos[:, 1], 0.52, 3.98)
        pos[:, 2] = np.clip(pos[:, 2], -3.45, 0.45)
        pos[:, 3] = np.clip(pos[:, 3], -0.38, 0.98)
        pos[:, 4] = np.clip(pos[:, 4], 8.05, 10.95)
        pos[:, 5] = np.clip(pos[:, 5], 0.06, 1.18)
        pos[:, 6] = np.clip(pos[:, 6], -3.4, 3.4)
        logp = _generic_log_prob(pos, cfg_key)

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
                    xc = xcp[rng.integers(0, half_w, size=half_w)]
                    zz = ((a_stretch - 1.0) * rng.random(half_w) + 1.0) ** 2 / a_stretch
                    prop = xc + zz[:, None] * (xa - xc)
                    jac = (ndim - 1) * np.log(zz)
                else:
                    g = gamma_de if u < 0.90 else 1.0
                    r1 = rng.integers(0, half_w, size=half_w)
                    r2 = (r1 + rng.integers(1, half_w, size=half_w)) % half_w
                    prop = xa + g * (xcp[r1] - xcp[r2]) + rng.normal(0.0, 1e-5, size=xa.shape)
                    jac = np.zeros(half_w)
                lp = _generic_log_prob(prop, cfg_key)
                acc = np.log(rng.random(half_w)) < (jac + lp - logp[ia])
                pos[ia] = np.where(acc[:, None], prop, xa)
                logp[ia] = np.where(acc, lp, logp[ia])
            if record and tr is not None:
                tr[st] = pos
        return tr

    if init_pos is None:
        step_loop(2500, record=False)
    trace = step_loop(n_steps, record=True)
    return cfg_key, ens_idx, {"trace": trace, "final_pos": pos, "final_logp": logp}


def run_mcmc_batch(
    cfg_keys: list[str],
    *,
    base_steps: int = 8000,
    target_ntau: float = 45.0,
    max_total: int = 18000,
    max_workers: int = 8,
) -> dict[str, dict[str, Any]]:
    """Run all variants x 2 ensembles concurrently across max_workers fork workers."""
    t0 = time.time()
    tasks = [(k, e, base_steps, None, None) for k in cfg_keys for e in (0, 1)]
    ctx = mp.get_context("fork")
    traces_by_key: dict[str, np.ndarray] = {}
    state_by_key: dict[str, list[dict[str, Any]]] = {k: [{}, {}] for k in cfg_keys}

    with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks)), mp_context=ctx) as pool:
        for k, e, res in pool.map(_mcmc_worker, tasks):
            state_by_key[k][e] = res
    for k in cfg_keys:
        traces_by_key[k] = np.stack([state_by_key[k][0]["trace"], state_by_key[k][1]["trace"]], axis=0)

    def _stats(tr2: np.ndarray) -> tuple[float, float, float, float]:
        ndim = tr2.shape[3]
        rhats = [rgm._rank_normalized_rhat(tr2[:, :, :, d]) for d in range(ndim)]
        pooled = np.concatenate([tr2[0], tr2[1]], axis=1)
        taus, esss = [], []
        for d in range(ndim):
            td, ed = rgm._sokal_tau_and_ess(pooled[:, :, d])
            taus.append(td)
            esss.append(ed)
        return float(max(rhats)), float(min(esss)), float(max(taus)), float(tr2.shape[1] / max(taus))

    # Extend any variants not yet converged
    stats_map = {k: _stats(traces_by_key[k]) for k in cfg_keys}
    while True:
        need = [
            k for k in cfg_keys
            if (stats_map[k][0] > 1.015 or stats_map[k][3] < target_ntau or stats_map[k][1] < 500.0)
            and traces_by_key[k].shape[1] < max_total
        ]
        if not need:
            break
        ext_tasks = []
        for k in need:
            ext = min(5000, max_total - traces_by_key[k].shape[1])
            for e in (0, 1):
                ext_tasks.append((k, e, ext, state_by_key[k][e]["final_pos"], state_by_key[k][e]["final_logp"]))
        with ProcessPoolExecutor(max_workers=min(max_workers, len(ext_tasks)), mp_context=ctx) as pool:
            for k, e, res in pool.map(_mcmc_worker, ext_tasks):
                state_by_key[k][e] = res
        for k in need:
            tr_add = np.stack([state_by_key[k][0]["trace"], state_by_key[k][1]["trace"]], axis=0)
            traces_by_key[k] = np.concatenate([traces_by_key[k], tr_add], axis=1)
            stats_map[k] = _stats(traces_by_key[k])

    elapsed_all = round(time.time() - t0, 2)
    out: dict[str, dict[str, Any]] = {}
    names = ["log10_kp", "ms", "eta_star", "alpha_star", "M_turn", "sigma_uv", "gamma_z"]
    for k in cfg_keys:
        tr2 = traces_by_key[k]
        max_rhat, min_ess, max_tau, min_ntau = stats_map[k]
        flat = tr2.reshape(-1, tr2.shape[3])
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
        ms_q = [float(x) for x in np.percentile(ms_s, [16.0, 50.0, 84.0, 95.0])]
        out[k] = {
            "name": k,
            "n_steps": int(tr2.shape[1]),
            "max_rhat": max_rhat,
            "min_ess": min_ess,
            "max_tau": max_tau,
            "min_nsteps_over_tau": min_ntau,
            "param_stats": pstats,
            "ms_global_q16_50_84_95": ms_q,
            "cond_ms95_by_kp": cond,
            "batch_elapsed_s": elapsed_all,
        }
        print(
            f"[MCMC {k}] steps={tr2.shape[1]} Rhat={max_rhat:.4f} N/tau={min_ntau:.1f} ESS={min_ess:.0f} "
            f"ms95@(1,3,10)=({cond['1.0']['ms_95']:.3f}, {cond['3.0']['ms_95']:.3f}, {cond['10.0']['ms_95']:.3f}) "
            f"Mturn={pstats['M_turn']['q50']:.2f}",
            flush=True,
        )
    return out


# ==============================================================================
# Item 1: Harikane+22 wide-field bright-end clustering + Dalmasso+24 joint MCMC
# ==============================================================================
def run_item1_harikane22(tbl: dict[str, Any]) -> dict[str, Any]:
    h22_rows_raw = []
    with open(ds_mod.HARIKANE_CSV) as f:
        lines = [l for l in f if l.strip() and not l.strip().startswith("#")]
        for r in csv.DictReader(lines):
            zv = float(r["z_mean"])
            if abs(zv - 4.9) < 0.05 or abs(zv - 5.9) < 0.05:
                h_ref, om_ref, sig8_ref = float(r["cosmology_h"]), float(r["cosmology_Om"]), float(r["cosmology_sigma8"])
                dc_ref = ds_mod._comoving_distance_mpc(zv, h_ref, om_ref)
                dc_new = ds_mod._comoving_distance_mpc(zv, p2.H, p2.OM0)
                muv_shift = -5.0 * np.log10(((1.0 + zv) * dc_new) / ((1.0 + zv) * dc_ref))
                b_obs = float(r["bias_effective"])
                b_err_sym = 0.5 * (float(r["bias_err_minus"]) + float(r["bias_err_plus"]))
                scale_sig8 = sig8_ref / p2.SIGMA8_PL
                b_p18 = b_obs * scale_sig8
                err_p18 = b_err_sym * scale_sig8
                h22_rows_raw.append({
                    "source": "Harikane2022",
                    "z": zv,
                    "Muv_lim_orig": float(r["MUV_threshold"]),
                    "Muv_lim": float(r["MUV_threshold"]) + muv_shift,
                    "b_obs_orig": b_obs,
                    "b_obs_p18": b_p18,
                    "b_err_stat_p18": err_p18,
                    "b_err_7pct": math.hypot(err_p18, 0.07 * b_p18),
                    "b_err_10pct": math.hypot(err_p18, 0.10 * b_p18),
                })

    jades_rows = [
        {
            "source": "Dalmasso24_JADES",
            "z": float(r["z_mean"]),
            "Muv_lim": float(r["Muv_lim"]),
            "b_obs_p18": float(r["b_obs"]) * (0.828 / p2.SIGMA8_PL),
            "b_err_tot": float(r["b_err"]) * (0.828 / p2.SIGMA8_PL),
        }
        for r in ds_mod.DALMASSO24_TABLE1
    ]

    anchor_z59 = dict(next(x for x in h22_rows_raw if abs(x["z"] - 5.9) < 0.05 and abs(x["Muv_lim_orig"] - (-21.2)) < 0.05))
    anchor_z59["b_err_tot"] = anchor_z59["b_err_7pct"]

    anchor_z49 = dict(next(x for x in h22_rows_raw if abs(x["z"] - 4.9) < 0.05 and abs(x["Muv_lim_orig"] - (-20.4)) < 0.05))
    anchor_z49["b_err_tot"] = anchor_z49["b_err_7pct"]

    all_z59_10pct = []
    for x in h22_rows_raw:
        if abs(x["z"] - 5.9) < 0.05:
            xc = dict(x)
            xc["b_err_tot"] = xc["b_err_10pct"]
            all_z59_10pct.append(xc)

    recs_ext, cv_ext, blks_ext = _dsext_to_records_and_cv()
    spec_ext = _pack_uvlf_spec(recs_ext, cv_ext, blks_ext, tbl=tbl)

    variants = [
        ("uvlf_jades_h22_z59anchor_T10", jades_rows + [anchor_z59], 1.0),
        ("uvlf_jades_h22_z59anchor_SOAP", jades_rows + [anchor_z59], SOAP_OVER_T10),
        ("uvlf_jades_h22_z49z59anchors_SOAP", jades_rows + [anchor_z49, anchor_z59], SOAP_OVER_T10),
        ("uvlf_jades_h22_allz59_10pct_SOAP", jades_rows + all_z59_10pct, SOAP_OVER_T10),
    ]
    vnames = []
    for vname, crows, bscale in variants:
        _SHARED[vname] = {"uvlf_spec": spec_ext, "clust_spec": _pack_clust_spec(crows, tbl), "bias_scale": bscale}
        vnames.append(vname)
    mcmc_out = run_mcmc_batch(vnames, base_steps=7000, target_ntau=25.0, max_total=12000, max_workers=8)

    return {
        "harikane22_p18_rows": h22_rows_raw,
        "jades_p18_rows": jades_rows,
        "mcmc_variants": mcmc_out,
    }


# ==============================================================================
# Item 2 & Item 3: Shared runner (HFF faint-end + CEERS cross-check concurrently!)
# ==============================================================================
def run_item2_and_item3_uvlf(tbl: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    # --- Prepare Item 2: Bouwens+22b HFF ---
    b22 = json.loads((EXT_DIR / "bouwens22b_hff_faint.json").read_text())
    recs_ext, cv_ext, blks_ext = _dsext_to_records_and_cv()
    dsext = tbl["dsext"]
    faintest_ext = {zv: float(np.max(dsext["MUV"][dsext["z_masks"][zv]])) for zv in [5.9, 6.8, 7.9]}

    hff_det_converted = []
    for zv in [5.9, 6.8, 7.9]:
        sub = [r for r in b22["records"] if abs(float(r["z"]) - zv) < 0.05 and not r["is_upper_limit"]]
        muv_in = np.array([float(r["MUV"]) for r in sub], dtype=float)
        phi_in = np.array([float(r["phi"]) for r in sub], dtype=float)
        sm_in = np.array([float(r["sigma_minus"]) for r in sub], dtype=float)
        sp_in = np.array([float(r["sigma_plus"]) for r in sub], dtype=float)
        muv_p, phi_p, sm_p, sp_p = ds_mod.convert_lf_cosmology(zv, muv_in, phi_in, sm_in, sp_in, h_ref=0.70, om_ref=0.30)
        for idx, r in enumerate(sub):
            if float(muv_p[idx]) > faintest_ext[zv] + 0.30:
                hff_det_converted.append({
                    "z": zv,
                    "MUV": float(muv_p[idx]),
                    "MUV_orig": float(r["MUV"]),
                    "width": float(r["width"]),
                    "phi": float(phi_p[idx]),
                    "sigma_minus": float(sm_p[idx]),
                    "sigma_plus": float(sp_p[idx]),
                    "area_arcmin2": float(r["area_arcmin2"]),
                    "source_id": "bouwens22b_hff",
                })
    print(f"[Item 2 HFF] selected {len(hff_det_converted)} non-overlapping faint bins across z=5.9,6.8,7.9 (faintest M_UV={max(r['MUV'] for r in hff_det_converted):.2f})", flush=True)

    k_pl, P_pl = v1.get_base_pl_spectrum()
    sig0_pl, _ = v1.sigma_and_slope(p2.M_GRID, k_pl, P_pl, h=p2.H, om0=p2.OM0)
    arcmin2_to_sr = (np.pi / (180.0 * 60.0)) ** 2
    hff_cv = []
    for r in hff_det_converted:
        zv = r["z"]
        chi_lo = ds_mod._comoving_distance_mpc(zv - 0.5, p2.H, p2.OM0) * p2.H
        chi_hi = ds_mod._comoving_distance_mpc(zv + 0.5, p2.H, p2.OM0) * p2.H
        vol_h = ((chi_hi ** 3 - chi_lo ** 3) / 3.0) * ((29.4 / 6.0) * arcmin2_to_sr)
        r_eff = (3.0 * vol_h / (4.0 * np.pi)) ** (1.0 / 3.0)
        Dz = tbl["growth_all"][zv]
        sig_m_z = float(np.sqrt(v1.top_hat_variance(r_eff, k_pl, P_pl)[0])) * Dz
        logm_est = 10.5 - 0.35 * (r["MUV"] + 18.0) - 0.08 * (zv - 6.0)
        sig0_h = float(np.interp(np.clip(logm_est, 8.0, 13.0), p2.LOG10_M_GRID, sig0_pl))
        b_est = float(v1.halo_bias_tinker10_200m(p2.DELTA_C / (sig0_h * Dz)))
        hff_cv.append(float(np.clip(1.10 * b_est * sig_m_z / math.sqrt(6.0), 0.10, 0.30)))

    recs_joint = recs_ext + hff_det_converted
    cv_joint_sep = np.concatenate([cv_ext, np.asarray(hff_cv, dtype=float)])
    blks_joint_sep = blks_ext + [("bouwens22b_hff", r["z"]) for r in hff_det_converted]
    spec_sep_cv = _pack_uvlf_spec(recs_joint, cv_joint_sep, blks_joint_sep, tbl=tbl)
    spec_stat_hff = _pack_uvlf_spec(recs_joint, np.concatenate([cv_ext, np.zeros(len(hff_det_converted))]), blks_joint_sep, tbl=tbl)
    spec_ext_only = _pack_uvlf_spec(recs_ext, cv_ext, blks_ext, tbl=tbl)

    # --- Prepare Item 3: Finkelstein+24 CEERS ---
    f24 = json.loads((EXT_DIR / "finkelstein24_ceers_uvlf.json").read_text())
    scv_ext = cv_ext
    recs_b21, cv_b21, blks_b21 = [], [], []
    for i in range(dsext["n_pts"]):
        if str(dsext["source_id"][i]) == "bouwens21_t4":
            zv = round(float(dsext["z"][i]), 4)
            recs_b21.append({
                "z": zv, "MUV": float(dsext["MUV"][i]), "width": float(dsext["width"][i]),
                "phi": float(dsext["phi"][i]), "sigma_minus": float(dsext["sigma_minus"][i]),
                "sigma_plus": float(dsext["sigma_plus"][i]), "area_arcmin2": float(dsext["area_arcmin2"][i]),
            })
            cv_b21.append(float(scv_ext[i]))
            blks_b21.append(("bouwens21", zv))

    ceers_det = [r for r in f24["records"] if not r["is_upper_limit"]]
    ceers_ul = [r for r in f24["records"] if r["is_upper_limit"]]
    ceers_ds_tmp = {
        "n_pts": len(ceers_det),
        "z": np.array([float(r["z"]) for r in ceers_det], dtype=float),
        "unique_z": sorted({float(r["z"]) for r in ceers_det}),
        "MUV": np.array([float(r["MUV"]) for r in ceers_det], dtype=float),
        "area_arcmin2": np.array([float(r["area_arcmin2"]) for r in ceers_det], dtype=float),
        "z_masks": {},
    }
    for zv in ceers_ds_tmp["unique_z"]:
        ceers_ds_tmp["z_masks"][zv] = np.abs(ceers_ds_tmp["z"] - zv) < 1e-3
    cv_ceers = p2.compute_survey_cv_template(ceers_ds_tmp)["sigma_cv_frac"]

    recs_b21_ceers = recs_b21 + ceers_det
    cv_b21_ceers = np.concatenate([np.asarray(cv_b21, dtype=float), cv_ceers])
    blks_b21_ceers = blks_b21 + [("ceers24", round(float(r["z"]), 4)) for r in ceers_det]
    spec_ceers_det = _pack_uvlf_spec(recs_b21_ceers, cv_b21_ceers, blks_b21_ceers, tbl=tbl, ul_records=None)
    spec_ceers_det_ul = _pack_uvlf_spec(recs_b21_ceers, cv_b21_ceers, blks_b21_ceers, tbl=tbl, ul_records=ceers_ul)

    lm_pl = next(x for x in json.loads((RESULTS / "trackd_21cmcu_targets_20261128.json").read_text())["landmarks"] if x["name"] == "PL")
    th_pl = np.array([[np.log10(1.0), p2.NS, lm_pl["eta_star"], lm_pl["alpha_star"], lm_pl["M_turn"], lm_pl["sigma_uv"], lm_pl["gamma_z"]]], dtype=float)
    chi2_pl_ext = float(_eval_uvlf_chi2_batch(th_pl, spec_ext_only, tbl)[0])
    chi2_pl_joint = float(_eval_uvlf_chi2_batch(th_pl, spec_sep_cv, tbl)[0])
    chi2_pl_ceers_det = float(_eval_uvlf_chi2_batch(th_pl, spec_ceers_det, tbl)[0])
    chi2_pl_ceers_ul = float(_eval_uvlf_chi2_batch(th_pl, spec_ceers_det_ul, tbl)[0])
    assert chi2_pl_joint / spec_sep_cv["n_pts"] < 3.0
    assert chi2_pl_ceers_det / spec_ceers_det["n_pts"] < 3.0

    # Run all 5 UV LF MCMC chains concurrently (5*2 = 10 ensembles across 8 workers)
    _SHARED["ext_only_check"] = {"uvlf_spec": spec_ext_only, "clust_spec": None, "bias_scale": 1.0}
    _SHARED["ext_plus_hff_sep_cv"] = {"uvlf_spec": spec_sep_cv, "clust_spec": None, "bias_scale": 1.0}
    _SHARED["ext_plus_hff_stat"] = {"uvlf_spec": spec_stat_hff, "clust_spec": None, "bias_scale": 1.0}
    _SHARED["b21_ceers_det"] = {"uvlf_spec": spec_ceers_det, "clust_spec": None, "bias_scale": 1.0}
    _SHARED["b21_ceers_det_ul"] = {"uvlf_spec": spec_ceers_det_ul, "clust_spec": None, "bias_scale": 1.0}

    m_all = run_mcmc_batch(
        ["ext_only_check", "ext_plus_hff_sep_cv", "ext_plus_hff_stat", "b21_ceers_det", "b21_ceers_det_ul"],
        base_steps=7000, target_ntau=25.0, max_total=12000, max_workers=8,
    )

    item2 = {
        "n_hff_bins": len(hff_det_converted),
        "hff_bins": hff_det_converted,
        "hff_cv_frac": hff_cv,
        "chi2_PL_at_ext_best": {"ext_only_48bins": chi2_pl_ext, "joint_67bins": chi2_pl_joint, "delta_chi2_hff": chi2_pl_joint - chi2_pl_ext},
        "mcmc_ext_only": m_all["ext_only_check"],
        "mcmc_ext_plus_hff_sep_cv": m_all["ext_plus_hff_sep_cv"],
        "mcmc_ext_plus_hff_stat": m_all["ext_plus_hff_stat"],
    }
    item3 = {
        "n_b21_bins": len(recs_b21),
        "n_ceers_det": len(ceers_det),
        "n_ceers_ul": len(ceers_ul),
        "chi2_PL_at_ext_best": {"det_only": chi2_pl_ceers_det, "det_plus_ul": chi2_pl_ceers_ul, "n_det_total": spec_ceers_det["n_pts"]},
        "mcmc_b21_ceers_det": m_all["b21_ceers_det"],
        "mcmc_b21_ceers_det_ul": m_all["b21_ceers_det_ul"],
    }
    return item2, item3


# ==============================================================================
# Item 4: EIGER VI (Eilers+24) z=6.25 [OIII] 3D Clustering Cross-Check
# ==============================================================================
def run_item4_eiger(tbl: dict[str, Any]) -> dict[str, Any]:
    e24 = json.loads((EXT_DIR / "eiger_eilers24_clustering.json").read_text())
    z_e = float(e24["z_mean"])
    r0 = float(e24["r0_GG_hmpc"])
    r0_err = float(e24["r0_GG_err_hmpc"])
    gam = float(e24["gamma_GG_fixed"])

    k_pl, P_pl = v1.get_base_pl_spectrum()
    Dz = tbl["growth_all"][z_e]

    def xi_mm(r_hmpc: float, k_arr: np.ndarray, p_z0: np.ndarray) -> float:
        kr = k_arr * r_hmpc
        j0 = np.where(kr < 1e-4, 1.0 - kr**2 / 6.0, np.sin(kr) / kr)
        damp = np.exp(-(k_arr / 40.0) ** 2)
        integ = (k_arr ** 3) * (p_z0 * (Dz ** 2)) / (2.0 * np.pi ** 2) * j0 * damp
        return float(np.trapezoid(integ, np.log(k_arr)))

    xi_mm_r0 = xi_mm(r0, k_pl, P_pl)
    b_eiger_pl = math.sqrt(1.0 / xi_mm_r0)
    b_eiger_lo = ((r0 - r0_err) / r0) ** (0.5 * gam) * b_eiger_pl
    b_eiger_hi = ((r0 + r0_err) / r0) ** (0.5 * gam) * b_eiger_pl
    b_eiger_err = 0.5 * (b_eiger_hi - b_eiger_lo)

    sig0_pl, dlns_pl = v1.sigma_and_slope(p2.M_GRID, k_pl, P_pl, h=p2.H, om0=p2.OM0)
    dn_e = p2.hmf_dn_dlnM_v2(p2.M_GRID, z_e, sig0_pl, dlns_pl, hmf="despali16_soapcal", D_z=Dz)

    def thresh_b(logm_cut: float, sig0_arr: np.ndarray, dn_arr: np.ndarray) -> float:
        m = p2.LOG10_M_GRID >= logm_cut
        bg = v1.halo_bias_tinker10_200m(p2.DELTA_C / (sig0_arr[m] * Dz))
        return float(np.trapezoid(dn_arr[m] * bg, p2.LN_M_GRID[m]) / np.trapezoid(dn_arr[m], p2.LN_M_GRID[m]))

    mmin = e24["flamingo_log10_Mhalo_min_OIII"]
    med_m = float(mmin["median"])
    b_t10_1056 = thresh_b(med_m, sig0_pl, dn_e)
    b_t10_lo = thresh_b(med_m - float(mmin["err_minus"]), sig0_pl, dn_e)
    b_t10_hi = thresh_b(med_m + float(mmin["err_plus"]), sig0_pl, dn_e)

    orig_lms = json.loads((RESULTS / "trackd_21cmcu_targets_20261128.json").read_text())["landmarks"]
    bt_compare = []
    for lm in orig_lms:
        if lm["name"] in ("PL", "BT1", "BT1_ms2", "BT1_ms25", "gmin_ext"):
            k_b, p_b = (k_pl, P_pl) if lm["name"] == "PL" else v1.bt_power_spectrum(lm["kp"], lm["ms"], norm="As_fixed")
            s0_b, dl_b = v1.sigma_and_slope(p2.M_GRID, k_b, p_b, h=p2.H, om0=p2.OM0)
            dn_b = p2.hmf_dn_dlnM_v2(p2.M_GRID, z_e, s0_b, dl_b, hmf="despali16_soapcal", D_z=Dz)
            b_thresh = thresh_b(med_m, s0_b, dn_b)
            muv_g = p2.muv_obs_from_halo_mass(p2.M_GRID, z_e, lm["eta_star"], lm["alpha_star"], gamma_z=lm["gamma_z"], dust_mode="smc")
            duty = np.exp(-(10.0 ** np.clip(lm["M_turn"] - p2.LOG10_M_GRID, -300.0, 300.0)))
            b_bg = v1.halo_bias_tinker10_200m(p2.DELTA_C / (s0_b * Dz))
            b_uv19 = float(np.trapezoid(ndtr((-19.0 - muv_g) / lm["sigma_uv"]) * dn_b * duty * b_bg, p2.LN_M_GRID) /
                           np.trapezoid(ndtr((-19.0 - muv_g) / lm["sigma_uv"]) * dn_b * duty, p2.LN_M_GRID))
            bt_compare.append({
                "model": lm["name"], "kp": lm["kp"], "ms": lm["ms"],
                "b_thresh_10p56_T10": b_thresh,
                "b_thresh_10p56_SOAP": b_thresh * SOAP_OVER_T10,
                "b_uv_lt_m19_T10": b_uv19,
                "b_uv_lt_m19_SOAP": b_uv19 * SOAP_OVER_T10,
            })

    print(
        f"[Item 4 EIGER VI z=6.25] b_EIGER(r0=4.1)={b_eiger_pl:.2f}+/-{b_eiger_err:.2f}; "
        f"T10(M>=10^10.56)={b_t10_1056:.2f} (SOAP={b_t10_1056*SOAP_OVER_T10:.2f}); "
        f"BT1_ms25(10^10.56)={next(x['b_thresh_10p56_T10'] for x in bt_compare if x['model']=='BT1_ms25'):.2f}",
        flush=True,
    )
    return {
        "z_mean": z_e,
        "r0_GG_hmpc": r0,
        "r0_GG_err_hmpc": r0_err,
        "xi_mm_PL_at_r0": xi_mm_r0,
        "b_EIGER_r0": b_eiger_pl,
        "b_EIGER_err": b_eiger_err,
        "b_T10_Mge10p56": {"med": b_t10_1056, "lo": b_t10_lo, "hi": b_t10_hi, "SOAP": b_t10_1056 * SOAP_OVER_T10},
        "bt_model_comparison_z625": bt_compare,
    }


# ==============================================================================
# Item 5: Multi-Probe Complementarity (Chluba+12 mu-distortion + Ly-a + MW sats)
# ==============================================================================
def run_item5_multiprobe() -> dict[str, Any]:
    ssp = json.loads((EXT_DIR / "smallscale_probes_lit.json").read_text())
    ext_close = json.loads((RESULTS / "trackd_closure_extensions_20261128.json").read_text())
    chab_excl = ext_close["chabanier19_lya"]["exclusion_vs_PL"]

    As_pl = 2.100e-9
    k_mpc = np.geomspace(1.0, 1.0e5, 6000)
    ln_k = np.log(k_mpc)
    khat = k_mpc
    w_mu = 2.27 * (np.exp(-(khat / 1360.0) ** 2 / (1.0 + (khat / 260.0) ** 0.3 + khat / 340.0)) - np.exp(-(khat / 32.0) ** 2))
    p_zeta_pl = As_pl * (k_mpc / 0.05) ** (p2.NS - 1.0)
    mu_pl = float(np.trapezoid(p_zeta_pl * w_mu, ln_k))
    assert 1.7e-8 <= mu_pl <= 2.4e-8, f"Unexpected LCDM mu_PL: {mu_pl}"

    kp_grid = np.geomspace(0.5, 30.0, 41)
    ms_scan = np.linspace(0.5, 4.0, 351)

    def solve_ms_limit(kp_hmpc: float, mu_cap: float) -> float:
        kp_mpc = kp_hmpc * p2.H
        ratio_k = np.maximum(1.0, k_mpc / kp_mpc)
        log_rk = np.log(ratio_k)
        p_grid = p_zeta_pl[None, :] * np.exp((ms_scan[:, None] - p2.NS) * log_rk[None, :])
        mu_vals = np.trapezoid(p_grid * w_mu[None, :], ln_k, axis=1)
        if mu_vals[-1] < mu_cap:
            return float("nan")
        if mu_vals[0] >= mu_cap:
            return float(ms_scan[0])
        return float(np.interp(mu_cap, mu_vals, ms_scan))

    firas_cap = float(ssp["cobe_firas_and_pixie_mu"]["firas_95_abs_mu"])
    bian_cap = float(ssp["cobe_firas_and_pixie_mu"]["bianchini22_firas_reanalysis_95_abs_mu"])
    pixie_excess_cap = float(ssp["cobe_firas_and_pixie_mu"]["pixie_forecast_95_abs_mu"])

    mu_curves = []
    for kp in kp_grid:
        mu_curves.append({
            "kp": float(kp),
            "ms_FIRAS_9e5": solve_ms_limit(float(kp), firas_cap),
            "ms_Bianchini22_4p7e5": solve_ms_limit(float(kp), bian_cap),
            "ms_PIXIE_total_4e8": solve_ms_limit(float(kp), mu_pl + pixie_excess_cap),
        })

    boera_k_ranges = {}
    for zb in ssp["boera19_hires_lya"]["z_bins"]:
        Hz = ds_mod._hubble_km_s_mpc(zb, p2.H, p2.OM0)
        conv = Hz / ((1.0 + zb) * p2.H)
        boera_k_ranges[str(zb)] = {"k_min_hmpc": float((10.0 ** (-2.2)) * conv), "k_max_hmpc": float((10.0 ** (-0.7)) * conv)}

    def _lookup_chab(kp_t: float) -> str | None:
        return min(chab_excl, key=lambda r: abs(r["kp"] - kp_t))["1D_95"]

    summary_table = []
    for kp_t in [0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0]:
        mr = min(mu_curves, key=lambda r: abs(r["kp"] - kp_t))
        summary_table.append({
            "kp": kp_t,
            "Chabanier19_95": _lookup_chab(kp_t),
            "FIRAS_95": round(mr["ms_FIRAS_9e5"], 3) if not math.isnan(mr["ms_FIRAS_9e5"]) else None,
            "Bianchini22_95": round(mr["ms_Bianchini22_4p7e5"], 3) if not math.isnan(mr["ms_Bianchini22_4p7e5"]) else None,
            "PIXIE_forecast_95": round(mr["ms_PIXIE_total_4e8"], 3) if not math.isnan(mr["ms_PIXIE_total_4e8"]) else None,
        })

    print(
        f"[Item 5 Multi-probe] mu_PL={mu_pl:.3e}; at kp=1,3,10 -> "
        f"FIRAS=({summary_table[1]['FIRAS_95']},{summary_table[3]['FIRAS_95']},{summary_table[5]['FIRAS_95']}), "
        f"PIXIE=({summary_table[1]['PIXIE_forecast_95']},{summary_table[3]['PIXIE_forecast_95']},{summary_table[5]['PIXIE_forecast_95']})",
        flush=True,
    )
    return {
        "mu_PL_lcdm": mu_pl,
        "As_PL": As_pl,
        "mu_exclusion_grid": mu_curves,
        "boera19_k_hmpc_ranges": boera_k_ranges,
        "nadler21_reference": ssp["nadler21_mw_sats"],
        "landmark_table": summary_table,
    }


# ==============================================================================
# Item 6: 21cmCU Observational Reweighting (Planck tau_e + McGreer+15 xHI(5.9))
# ==============================================================================
def run_item6_21cmcu_reweight() -> dict[str, Any]:
    reion = json.loads((RESULTS / "reion_21cmcu_trackd_20261128.json").read_text())

    def weighted_q(vals: np.ndarray, w: np.ndarray, qs: list[float]) -> list[float]:
        idx = np.argsort(vals)
        v_s, w_s = vals[idx], w[idx]
        cdf = (np.cumsum(w_s) - 0.5 * w_s) / np.sum(w_s)
        return [float(np.interp(q, cdf, v_s)) for q in qs]

    def eval_branch(samples: list[dict[str, Any]], label: str) -> dict[str, Any]:
        tau_arr = np.array([float(s["tau_e"]) for s in samples], dtype=float)
        x59_arr = np.empty(len(samples), dtype=float)
        kp_arr = np.array([float(s["kp"]) for s in samples], dtype=float)
        ms_arr = np.array([float(s["ms"]) for s in samples], dtype=float)
        d21_z8, d21_z9, d21_z10 = [], [], []
        logL_tau = np.empty(len(samples), dtype=float)
        logL_x59 = np.empty(len(samples), dtype=float)

        for i, s in enumerate(samples):
            zs = [float(z) for z in s["redshifts"]]
            xhi = [float(x) for x in s["x_HI"]]
            i60, i55 = zs.index(6.0), zs.index(5.5)
            x59 = xhi[i60] + (5.9 - 6.0) / (5.5 - 6.0) * (xhi[i55] - xhi[i60])
            x59_arr[i] = x59

            t = tau_arr[i]
            sig_t = 0.0070 if t >= 0.0544 else 0.0081
            logL_tau[i] = -0.5 * ((t - 0.0544) / sig_t) ** 2
            logL_x59[i] = -0.5 * (max(0.0, x59 - 0.06) / 0.05) ** 2

            for zkey, lst in [("8.0", d21_z8), ("9.0", d21_z9), ("10.0", d21_z10)]:
                k_m = np.asarray(s["ps_1d"][zkey]["k_mpc"], dtype=float)
                d_m = np.asarray(s["ps_1d"][zkey]["delta2_mk2"], dtype=float)
                lst.append(float(np.interp(0.20, k_m, d_m)))

        logw = logL_tau + logL_x59
        w_rw = np.exp(logw - np.max(logw))
        w_rw /= np.sum(w_rw)
        w_uni = np.ones_like(w_rw) / len(w_rw)
        ess_rw = float((np.sum(w_rw) ** 2) / np.sum(w_rw ** 2))
        qs = [0.16, 0.50, 0.84]
        res = {
            "n_draws": len(samples),
            "ess_rw": ess_rw,
            "n_effective_gt_1pct": int(np.sum(w_rw > 0.01)),
            "tau_e_raw_q16_50_84": weighted_q(tau_arr, w_uni, qs),
            "tau_e_rw_q16_50_84": weighted_q(tau_arr, w_rw, qs),
            "xHI_5p9_raw_q16_50_84": weighted_q(x59_arr, w_uni, qs),
            "xHI_5p9_rw_q16_50_84": weighted_q(x59_arr, w_rw, qs),
            "ms_raw_q16_50_84_95": weighted_q(ms_arr, w_uni, [0.16, 0.50, 0.84, 0.95]),
            "ms_rw_q16_50_84_95": weighted_q(ms_arr, w_rw, [0.16, 0.50, 0.84, 0.95]),
            "kp_raw_q16_50_84": weighted_q(kp_arr, w_uni, qs),
            "kp_rw_q16_50_84": weighted_q(kp_arr, w_rw, qs),
            "delta2_21_k0p2_raw_med": {
                "z8": weighted_q(np.asarray(d21_z8), w_uni, [0.5])[0],
                "z9": weighted_q(np.asarray(d21_z9), w_uni, [0.5])[0],
                "z10": weighted_q(np.asarray(d21_z10), w_uni, [0.5])[0],
            },
            "delta2_21_k0p2_rw_q16_50_84": {
                "z8": weighted_q(np.asarray(d21_z8), w_rw, qs),
                "z9": weighted_q(np.asarray(d21_z9), w_rw, qs),
                "z10": weighted_q(np.asarray(d21_z10), w_rw, qs),
            },
        }
        print(
            f"[Item 6 21cmCU {label}] ESS_rw={ess_rw:.2f}/{len(samples)}, "
            f"tau_raw={res['tau_e_raw_q16_50_84'][1]:.4f} -> tau_rw={res['tau_e_rw_q16_50_84'][1]:.4f}, "
            f"xHI59_raw={res['xHI_5p9_raw_q16_50_84'][1]:.3f} -> rw={res['xHI_5p9_rw_q16_50_84'][1]:.3f}, "
            f"ms95_raw={res['ms_raw_q16_50_84_95'][3]:.2f} -> rw={res['ms_rw_q16_50_84_95'][3]:.2f}",
            flush=True,
        )
        return res

    return {
        "fixed_fesc": eval_branch(reion["posterior_fixed_fesc"], "fixed_fesc"),
        "marg_fesc": eval_branch(reion["posterior_marg_fesc"], "marg_fesc"),
    }


# ==============================================================================
# Item 7: Nonlinear 1h+2h R_NL(m_s, z) Transfer Ratio Feedback into JADES A_w
# ==============================================================================
def run_item7_nl_feedback() -> dict[str, Any]:
    s512 = json.loads((RESULTS / "trackd_colab512_summary_20261128.json").read_text())
    nl = s512["nonlinear_clustering_512"]

    ext384_path = RESULTS / "hmf_gravitycu_ext_384_20261201.json"
    ext384 = json.loads(ext384_path.read_text()) if ext384_path.exists() else None

    ladder = []
    specs = [
        ("PL_z100", 1.0, p2.NS, 384, nl["PL_z100"], False),
        ("BT1", 1.0, 1.5, 512, nl["BT1"], True),
        ("BT1_ms2", 1.0, 2.0, 384, nl["BT1_ms2"], False),
        ("BT1_ms25", 1.0, 2.5, 384, nl["BT1_ms25"], False),
    ]
    if ext384 and "models" in ext384:
        if "BT1_uv384" in ext384["models"]:
            sn_bt1 = ext384["models"]["BT1_uv384"]["snapshots"]
            specs[1] = ("BT1_uv384", 1.0, 1.5, 384, {
                zk: sn_bt1[zk]["nonlinear_clustering"] for zk in ("z10", "z8", "z6")
            }, False)
        if "BT3_ms25" in ext384["models"]:
            sn_bt3 = ext384["models"]["BT3_ms25"]["snapshots"]
            specs.append(("BT3_ms25", 3.0, 2.5, 384, {
                zk: sn_bt3[zk]["nonlinear_clustering"] for zk in ("z10", "z8", "z6")
            }, False))

    for mname, kp_v, ms_v, nside, mod_nl, is_legacy in specs:
        row_m = {"model": mname, "kp": kp_v, "ms": ms_v, "n_side": nside, "is_legacy_512_proxy": is_legacy, "by_z": {}}
        for zk in ("z10", "z8", "z6"):
            z_blk = mod_nl[zk]
            uv_blk = z_blk.get("uv_dalmasso_lim") or z_blk.get("Mge_10.0")
            th = np.asarray(uv_blk["theta_arcsec"], dtype=float)
            aw_sp = np.asarray(uv_blk.get("aw_spliced") or uv_blk["aw_spliced_mean"], dtype=float)
            aw_ln = np.asarray(uv_blk.get("aw_lin_ref") or uv_blk["aw_lin_ref_mean"], dtype=float)
            r_all = aw_sp / np.maximum(aw_ln, 1e-12)
            r_5_60 = float(np.mean(r_all[(th >= 5.0) & (th <= 60.0)]))
            row_m["by_z"][zk] = {
                "R_NL_1_10as": float(np.mean(r_all[(th >= 1.0) & (th <= 10.0)])),
                "R_NL_5_60as": r_5_60,
                "R_NL_30_150as": float(np.mean(r_all[(th >= 30.0) & (th <= 150.0)])),
                "b_eff_scale_5_60as": math.sqrt(max(r_5_60, 0.0)),
                "b_sim_linear": float(uv_blk.get("b_sim") if uv_blk.get("b_sim") is not None else uv_blk["b_sim_mean"]),
                "used_uv_proxy_Mge10": z_blk.get("uv_dalmasso_lim") is None,
            }
        ladder.append(row_m)

    kp1_ladder = [r for r in ladder if abs(r["kp"] - 1.0) < 0.05]
    ms_l = np.array([r["ms"] for r in kp1_ladder], dtype=float)
    z_nums = np.array([6.0, 8.0, 10.0], dtype=float)
    rnl_grid_5_60 = np.array([[r["by_z"][f"z{int(zv)}"]["R_NL_5_60as"] for zv in z_nums] for r in kp1_ladder], dtype=float)
    rnl_grid_1_10 = np.array([[r["by_z"][f"z{int(zv)}"]["R_NL_1_10as"] for zv in z_nums] for r in kp1_ladder], dtype=float)

    orig_lms = {lm["name"]: lm for lm in json.loads((RESULTS / "trackd_21cmcu_targets_20261128.json").read_text())["landmarks"]}
    k_pl, P_pl = v1.get_base_pl_spectrum()
    chi2_jades_scan = []
    for lm_name, ms_v in [("PL", p2.NS), ("BT1", 1.5), ("BT1_ms2", 2.0), ("BT1_ms25", 2.5)]:
        lm = orig_lms[lm_name]
        k_m, p_m = (k_pl, P_pl) if lm_name == "PL" else v1.bt_power_spectrum(1.0, ms_v, norm="As_fixed")
        s0_m, dl_m = v1.sigma_and_slope(p2.M_GRID, k_m, p_m, h=p2.H, om0=p2.OM0)
        rows = p2.predict_threshold_clustering_dalmasso24(
            k_m, p_m, s0_m, dl_m,
            eta_star=lm["eta_star"], alpha_star=lm["alpha_star"], M_turn_log10=lm["M_turn"],
            sigma_uv=lm["sigma_uv"], gamma_z=lm["gamma_z"], dust_mode="smc", hmf="despali16_soapcal",
        )
        c_lin_t10, c_lin_soap, c_nl_5_60, c_nl_1_10 = 0.0, 0.0, 0.0, 0.0
        for row_d in rows:
            zc = float(np.clip(float(row_d["z_mean"]), 6.0, 10.0))
            im = min(range(len(ms_l)), key=lambda ii: abs(ms_l[ii] - ms_v))
            r560 = float(np.interp(zc, z_nums, rnl_grid_5_60[im]))
            r110 = float(np.interp(zc, z_nums, rnl_grid_1_10[im]))
            b_obs = float(row_d["b_obs_p18"])
            b_err = float(row_d["b_err_p18"])
            bt10 = float(row_d["b_pred_T10_sig8pl"])
            c_lin_t10 += ((bt10 - b_obs) / b_err) ** 2
            c_lin_soap += ((bt10 * SOAP_OVER_T10 - b_obs) / b_err) ** 2
            c_nl_5_60 += ((bt10 * math.sqrt(r560) - b_obs) / b_err) ** 2
            c_nl_1_10 += ((bt10 * math.sqrt(r110) - b_obs) / b_err) ** 2
        chi2_jades_scan.append({
            "ms": float(ms_v),
            "chi2_jades_lin_T10": c_lin_t10,
            "chi2_jades_lin_SOAP": c_lin_soap,
            "chi2_jades_NL_5_60as": c_nl_5_60,
            "chi2_jades_NL_1_10as": c_nl_1_10,
        })

    print(
        f"[Item 7 NL Transfer ext384={'YES' if ext384 else 'NO'}] "
        f"z=10 R_NL(5-60''): PL={rnl_grid_5_60[0,2]:.3f}, ms1.5={rnl_grid_5_60[1,2]:.3f}, ms2.0={rnl_grid_5_60[2,2]:.3f}, ms2.5={rnl_grid_5_60[3,2]:.3f}; "
        f"JADES chi2(ms=2.5): linT10={chi2_jades_scan[-1]['chi2_jades_lin_T10']:.2f} vs NL_5_60={chi2_jades_scan[-1]['chi2_jades_NL_5_60as']:.2f}",
        flush=True,
    )
    return {
        "ext384_included": ext384 is not None,
        "ladder_by_model": ladder,
        "jades_chi2_vs_ms_kp1": chi2_jades_scan,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-nl-only", action="store_true", help="Only recompute Item 7 after Item 8 finishes")
    parser.add_argument("--fast-items-only", action="store_true", help="Run only Items 4, 5, 6, 7 and save checkpoint")
    parser.add_argument("--resume", action="store_true", help="Skip already saved sections in output JSON")
    args = parser.parse_args()

    out_p = RESULTS / "trackd_data_expansions_20261201.json"
    if args.refresh_nl_only:
        doc = json.loads(out_p.read_text())
        doc["item7_nonlinear_aw_feedback"] = run_item7_nl_feedback()
        doc["meta"]["nl_refreshed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        out_p.write_text(json.dumps(doc, indent=2))
        print(f"[DONE] Refreshed Item 7 in {out_p}", flush=True)
        return

    t0 = time.time()
    tbl = build_or_load_allz_table()
    _SHARED["tbl"] = tbl

    doc = json.loads(out_p.read_text()) if (args.resume or args.fast_items_only) and out_p.exists() else {}
    doc["meta"] = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bicubic_sigma0_max_rel_err": tbl["max_sig0_rel_err"],
        "cosmology": {"H": p2.H, "OM0": p2.OM0, "OB0": p2.OB0, "OL0": p2.OL0, "NS": p2.NS, "SIGMA8_PL": p2.SIGMA8_PL},
    }

    if "item4_eiger_eilers24" not in doc or not args.resume:
        doc["item4_eiger_eilers24"] = run_item4_eiger(tbl)
    if "item5_multiprobe" not in doc or not args.resume:
        doc["item5_multiprobe"] = run_item5_multiprobe()
    if "item6_21cmcu_reweighting" not in doc or not args.resume:
        doc["item6_21cmcu_reweighting"] = run_item6_21cmcu_reweight()
    if "item7_nonlinear_aw_feedback" not in doc or not args.resume:
        doc["item7_nonlinear_aw_feedback"] = run_item7_nl_feedback()
    out_p.write_text(json.dumps(doc, indent=2))
    print(f"[Checkpoint] wrote Items 4-7 to {out_p}", flush=True)

    if args.fast_items_only:
        return

    if not args.resume or "item1_harikane22_jades" not in doc:
        doc["item1_harikane22_jades"] = run_item1_harikane22(tbl)
        out_p.write_text(json.dumps(doc, indent=2))
        print(f"[Checkpoint] wrote Item 1 to {out_p}", flush=True)

    if not args.resume or "item2_bouwens22b_hff" not in doc or "item3_finkelstein24_ceers" not in doc:
        item2, item3 = run_item2_and_item3_uvlf(tbl)
        doc["item2_bouwens22b_hff"] = item2
        doc["item3_finkelstein24_ceers"] = item3
        out_p.write_text(json.dumps(doc, indent=2))
        print(f"[Checkpoint] wrote Items 2-3 to {out_p}", flush=True)

    doc["meta"]["total_elapsed_s"] = round(time.time() - t0, 2)
    out_p.write_text(json.dumps(doc, indent=2))
    print(f"[DONE] Wrote {out_p} in {doc['meta']['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
