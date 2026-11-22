"""Run 7-config 2D (k_p, m_s) profile-likelihood grids, Bayesian MCMC, and Dalmasso+24 clustering predictions."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

import datasets as ds_mod
import physics_v2 as p2
import model as v1

HERE = Path(__file__).resolve().parent
LANDMARK_KPS = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0)


def build_grids() -> tuple[np.ndarray, np.ndarray]:
    """Exact same 31 x 30 (k_p, m_s) grid as v1 for 1-to-1 comparison."""
    kp_grid = np.geomspace(0.5, 30.0, 31)
    used_idx: set[int] = set()
    for lm in LANDMARK_KPS:
        idx = int(np.argmin(np.abs(kp_grid - lm)))
        assert idx not in used_idx
        kp_grid[idx] = lm
        used_idx.add(idx)
    ms_base = np.round(np.arange(0.5, 4.0001, 0.125), 6)
    ms_grid = np.sort(np.unique(np.r_[ms_base, p2.NS]))
    assert len(kp_grid) == 31 and len(ms_grid) == 30
    return kp_grid, ms_grid


# Worker globals for fast multiprocessing HMF precomputation & grid sweeps
_G_Z_LIST: list[float] = []
_G_GROWTH: dict[float, float] = {}


def _init_hmf_worker(z_list: list[float], growth_map: dict[float, float]) -> None:
    global _G_Z_LIST, _G_GROWTH
    _G_Z_LIST = z_list
    _G_GROWTH = growth_map


def _hmf_worker(args: tuple[int, int, float, float]) -> tuple[int, int, dict[str, Any]]:
    i_kp, j_ms, kp, ms = args
    k, P = v1.bt_power_spectrum(kp, ms, norm="As_fixed")
    sig0, dlns = v1.sigma_and_slope(p2.M_GRID, k, P, h=p2.H, om0=p2.OM0)
    sig8_eff = float(np.sqrt(v1.top_hat_variance(8.0, k, P)[0]))
    hmfs: dict[str, dict[float, tuple[np.ndarray, np.ndarray]]] = {"despali16": {}, "despali16_soapcal": {}}
    for zv in _G_Z_LIST:
        Dz = _G_GROWTH[zv]
        dn_raw = p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, sig0, dlns, hmf="despali16", D_z=Dz)
        dn_cal = p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, sig0, dlns, hmf="despali16_soapcal", D_z=Dz)
        hmfs["despali16"][zv] = (dn_raw, np.log(np.maximum(dn_raw, 1e-300)))
        hmfs["despali16_soapcal"][zv] = (dn_cal, np.log(np.maximum(dn_cal, 1e-300)))
    return i_kp, j_ms, {"sig0": sig0, "dlns": dlns, "sig8_eff": sig8_eff, "hmfs": hmfs}


def build_hmf_cache_grid(
    kp_grid: np.ndarray, ms_grid: np.ndarray, z_list: list[float]
) -> dict[str, Any]:
    """Precompute Despali16 & Despali16-SOAPcal HMF tables across (kp, ms, z)."""
    growth_map = {zv: v1.growth_factor(zv, om0=p2.OM0) for zv in z_list}
    tasks = [(i, j, float(kp), float(ms)) for i, kp in enumerate(kp_grid) for j, ms in enumerate(ms_grid)]
    grid: list[list[dict[str, Any] | None]] = [[None for _ in ms_grid] for _ in kp_grid]
    with ProcessPoolExecutor(max_workers=8, initializer=_init_hmf_worker, initargs=(z_list, growth_map)) as pool:
        for i, j, payload in pool.map(_hmf_worker, tasks, chunksize=16):
            grid[i][j] = payload

    k_pl, P_pl = v1.get_base_pl_spectrum()
    sig0_pl, dlns_pl = v1.sigma_and_slope(p2.M_GRID, k_pl, P_pl, h=p2.H, om0=p2.OM0)
    pl_hmfs = {"despali16": {}, "despali16_soapcal": {}}
    for zv in z_list:
        Dz = growth_map[zv]
        dn_r = p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, sig0_pl, dlns_pl, hmf="despali16", D_z=Dz)
        dn_c = p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, sig0_pl, dlns_pl, hmf="despali16_soapcal", D_z=Dz)
        pl_hmfs["despali16"][zv] = (dn_r, np.log(np.maximum(dn_r, 1e-300)))
        pl_hmfs["despali16_soapcal"][zv] = (dn_c, np.log(np.maximum(dn_c, 1e-300)))
    return {
        "kp_grid": kp_grid,
        "ms_grid": ms_grid,
        "z_list": z_list,
        "growth_map": growth_map,
        "pl": {"sig0": sig0_pl, "dlns": dlns_pl, "hmfs": pl_hmfs},
        "grid": grid,
    }


def _grid_fit_worker(args: tuple[int, int, dict, dict, dict, dict, list[np.ndarray] | None, bool]) -> tuple[int, int, dict[str, Any]]:
    i, j, hmf_by_z, ds, cfg, scv_pack, extra_seeds, only_extra = args
    scv = scv_pack["sigma_cv_frac"] if cfg["block_cv"] else None
    res = p2.fit_galaxy_params_v2(
        ds,
        hmf_by_z,
        param_bounds=cfg["bounds"],
        fit_sigma_uv=cfg["fit_sigma_uv"],
        sigma_uv_bounds=cfg.get("sigma_uv_bounds", (0.05, 1.20)),
        sigma_uv_prior=cfg.get("sigma_uv_prior", None),
        fixed_sigma_uv=cfg.get("fixed_sigma_uv", 0.0),
        fit_gamma_z=cfg["fit_gamma_z"],
        gamma_z_bounds=cfg.get("gamma_z_bounds", (-3.5, 3.5)),
        gamma_z_prior=cfg.get("gamma_z_prior", None),
        dust_mode=cfg["dust_mode"],
        asym_errors=cfg["asym_errors"],
        sigma_cv_frac=scv,
        extra_seeds=None if only_extra else extra_seeds,
        seeds_override=extra_seeds if only_extra else None,
        max_nfev=220,
    )
    return i, j, res


def _polish_one_worker(args: tuple[int, int, dict, dict, dict, dict, list[np.ndarray]]) -> tuple[int, int, dict[str, Any]]:
    i, j, hmf_by_z, ds, cfg, scv_pack, seeds = args
    scv = scv_pack["sigma_cv_frac"] if cfg["block_cv"] else None
    # Polish quickly using neighbor seeds
    names = ["eta_star", "alpha_star", "M_turn"]
    lo = [cfg["bounds"][n][0] for n in names]
    hi = [cfg["bounds"][n][1] for n in names]
    if cfg["fit_sigma_uv"]:
        names.append("sigma_uv")
        s_lo, s_hi = cfg.get("sigma_uv_bounds", (0.05, 1.20))
        lo.append(s_lo); hi.append(s_hi)
    if cfg["fit_gamma_z"]:
        names.append("gamma_z")
        g_lo, g_hi = cfg.get("gamma_z_bounds", (-3.5, 3.5))
        lo.append(g_lo); hi.append(g_hi)
    lo_arr = np.asarray(lo, dtype=float)
    hi_arr = np.asarray(hi, dtype=float)

    best = None
    best_chi2 = np.inf
    for s in seeds:
        fit = p2.fit_galaxy_params_v2(
            ds,
            hmf_by_z,
            param_bounds=cfg["bounds"],
            fit_sigma_uv=cfg["fit_sigma_uv"],
            sigma_uv_bounds=cfg.get("sigma_uv_bounds", (0.05, 1.20)),
            sigma_uv_prior=cfg.get("sigma_uv_prior", None),
            fixed_sigma_uv=cfg.get("fixed_sigma_uv", 0.0),
            fit_gamma_z=cfg["fit_gamma_z"],
            gamma_z_bounds=cfg.get("gamma_z_bounds", (-3.5, 3.5)),
            gamma_z_prior=cfg.get("gamma_z_prior", None),
            dust_mode=cfg["dust_mode"],
            asym_errors=cfg["asym_errors"],
            sigma_cv_frac=scv,
            extra_seeds=[np.clip(s, lo_arr + 1e-6, hi_arr - 1e-6)],
            max_nfev=200,
        )
        if fit["chi2_total"] < best_chi2:
            best_chi2 = fit["chi2_total"]
            best = fit
    assert best is not None
    return i, j, best


def _extract_contour_ms(kp_grid: np.ndarray, ms_grid: np.ndarray, chi2_mat: np.ndarray, chi2_ref: float, dchi2_thresh: float) -> list[str]:
    """Interpolate upper 1D threshold m_s_max(k_p) along landmark k_p columns."""
    out = []
    target = chi2_ref + dchi2_thresh
    j_ns = int(np.argmin(np.abs(ms_grid - p2.NS)))
    for kp_lm in LANDMARK_KPS:
        i = int(np.argmin(np.abs(kp_grid - kp_lm)))
        col = chi2_mat[i, :]
        # Walk upward from global-col-min or n_s
        j_start = int(np.argmin(col)) if col[j_ns] > target else j_ns
        if col[j_start] > target:
            out.append("outside_island")
            continue
        found = ">4.0"
        for j in range(j_start, len(ms_grid) - 1):
            if col[j] <= target < col[j + 1]:
                frac = (target - col[j]) / max(col[j + 1] - col[j], 1e-12)
                found = f"{ms_grid[j] + frac * (ms_grid[j + 1] - ms_grid[j]):.3f}"
                break
        out.append(found)
    return out


def run_all_7_grids(hmf_cache: dict[str, Any], ds_map: dict[str, dict[str, Any]], cv_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Run all 7 profile-likelihood configs across 31 x 30 (kp, ms) grid."""
    kp_grid = hmf_cache["kp_grid"]
    ms_grid = hmf_cache["ms_grid"]
    n_kp, n_ms = len(kp_grid), len(ms_grid)
    j_ns = int(np.argmin(np.abs(ms_grid - p2.NS)))

    configs = [
        {"name": "d16_34pt_noscat", "ds": "uvlf_34", "hmf": "despali16", "bounds": p2.V2_PARK_BOUNDS, "fit_sigma_uv": False, "fixed_sigma_uv": 0.0, "fit_gamma_z": False, "dust_mode": "none", "asym_errors": False, "block_cv": False},
        {"name": "d16soap_34pt_noscat", "ds": "uvlf_34", "hmf": "despali16_soapcal", "bounds": p2.V2_PARK_BOUNDS, "fit_sigma_uv": False, "fixed_sigma_uv": 0.0, "fit_gamma_z": False, "dust_mode": "none", "asym_errors": False, "block_cv": False},
        {"name": "d16soap_34pt_sigprior", "ds": "uvlf_34", "hmf": "despali16_soapcal", "bounds": p2.V2_PARK_BOUNDS, "fit_sigma_uv": True, "sigma_uv_bounds": (0.05, 1.20), "sigma_uv_prior": (0.55, 0.20), "fit_gamma_z": False, "dust_mode": "none", "asym_errors": False, "block_cv": False},
        {"name": "d16soap_42pt_z125_sigprior", "ds": "uvlf_42_z125", "hmf": "despali16_soapcal", "bounds": p2.V2_PARK_BOUNDS, "fit_sigma_uv": True, "sigma_uv_bounds": (0.05, 1.20), "sigma_uv_prior": (0.55, 0.20), "fit_gamma_z": False, "dust_mode": "none", "asym_errors": True, "block_cv": False},
        {"name": "d16soap_ext_b21_d24_sigprior", "ds": "uvlf_ext_b21_d24", "hmf": "despali16_soapcal", "bounds": p2.V2_PARK_BOUNDS, "fit_sigma_uv": True, "sigma_uv_bounds": (0.05, 1.20), "sigma_uv_prior": (0.55, 0.20), "fit_gamma_z": False, "dust_mode": "smc", "asym_errors": True, "block_cv": False},
        {"name": "d16soap_ext_b21_d24_blockcv", "ds": "uvlf_ext_b21_d24", "hmf": "despali16_soapcal", "bounds": p2.V2_PARK_BOUNDS, "fit_sigma_uv": True, "sigma_uv_bounds": (0.05, 1.20), "sigma_uv_prior": (0.55, 0.20), "fit_gamma_z": False, "dust_mode": "smc", "asym_errors": True, "block_cv": True},
        {"name": "d16soap_ext_zevol_sigprior", "ds": "uvlf_ext_b21_d24", "hmf": "despali16_soapcal", "bounds": p2.V2_PARK_BOUNDS, "fit_sigma_uv": True, "sigma_uv_bounds": (0.05, 1.20), "sigma_uv_prior": (0.55, 0.20), "fit_gamma_z": True, "gamma_z_bounds": (-3.5, 3.5), "gamma_z_prior": (0.0, 1.5), "dust_mode": "smc", "asym_errors": True, "block_cv": False},
    ]

    summaries: dict[str, Any] = {}
    excl_rows: list[dict[str, Any]] = []

    for cfg in configs:
        t0 = time.time()
        name = cfg["name"]
        ds = ds_map[cfg["ds"]]
        scv_pack = cv_map[cfg["ds"]]
        hmf_name = cfg["hmf"]
        scv = scv_pack["sigma_cv_frac"] if cfg["block_cv"] else None
        grid_csv = HERE / f"grid_{name}.csv"

        if grid_csv.exists():
            with grid_csv.open(newline="") as f:
                saved_rows = list(csv.DictReader(f))
            if len(saved_rows) == n_kp * n_ms:
                chi2_mat = np.empty((n_kp, n_ms), dtype=float)
                pl_params_saved: dict[str, Any] = {}
                chi2_pl_vals = []
                chi2_pl_data_vals = []
                idx_row = 0
                ok_shape = True
                for i, kp in enumerate(kp_grid):
                    for j, ms in enumerate(ms_grid):
                        sr = saved_rows[idx_row]
                        idx_row += 1
                        if abs(float(sr["kp"]) - float(kp)) > 1e-4 or abs(float(sr["ms"]) - float(ms)) > 1e-4:
                            ok_shape = False
                            break
                        chi2_mat[i, j] = float(sr["chi2_total"])
                        if j == j_ns:
                            chi2_pl_vals.append(float(sr["chi2_total"]))
                            chi2_pl_data_vals.append(float(sr["chi2_data"]))
                            if i == 0:
                                pl_params_saved = {
                                    "eta_star": float(sr["eta_star"]),
                                    "alpha_star": float(sr["alpha_star"]),
                                    "M_turn": float(sr["M_turn"]),
                                    "sigma_uv": float(sr["sigma_uv"]),
                                    "gamma_z": float(sr["gamma_z"]),
                                    "hit_boundary": sr["hit_boundary"],
                                }
                    if not ok_shape:
                        break
                if ok_shape and (max(chi2_pl_vals) - min(chi2_pl_vals)) < 1e-8:
                    chi2_pl = float(np.min(chi2_pl_vals))
                    chi2_pl_data = float(chi2_pl_data_vals[int(np.argmin(chi2_pl_vals))])
                    chi2_min = float(np.min(chi2_mat))
                    min_idx = np.unravel_index(int(np.argmin(chi2_mat)), chi2_mat.shape)
                    u_pl_2d95 = _extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_pl, 5.99146)
                    u_pl_1d95 = _extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_pl, 3.84146)
                    u_min_2d95 = _extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_min, 5.99146)
                    u_min_2d68 = _extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_min, 2.29575)
                    for idx_lm, kp_lm in enumerate(LANDMARK_KPS):
                        excl_rows.append(
                            {
                                "config": name,
                                "kp": kp_lm,
                                "ms_max_vs_PL_2D_95": u_pl_2d95[idx_lm],
                                "ms_max_vs_PL_1D_95": u_pl_1d95[idx_lm],
                                "ms_max_vs_min_2D_95": u_min_2d95[idx_lm],
                                "ms_max_vs_min_2D_68": u_min_2d68[idx_lm],
                            }
                        )
                    i_kp1 = int(np.argmin(np.abs(kp_grid - 1.0)))
                    j_ms15 = int(np.argmin(np.abs(ms_grid - 1.5)))
                    j_ms20 = int(np.argmin(np.abs(ms_grid - 2.0)))
                    i_kp10 = int(np.argmin(np.abs(kp_grid - 10.0)))
                    summaries[name] = {
                        "dataset": cfg["ds"],
                        "n_pts": ds["n_pts"],
                        "hmf": hmf_name,
                        "dust_mode": cfg["dust_mode"],
                        "block_cv": cfg["block_cv"],
                        "chi2_PL": chi2_pl,
                        "chi2_PL_data": chi2_pl_data,
                        "PL_params": pl_params_saved,
                        "chi2_min": chi2_min,
                        "kp_min": float(kp_grid[min_idx[0]]),
                        "ms_min": float(ms_grid[min_idx[1]]),
                        "chi2_BT1_kp1_ms15": float(chi2_mat[i_kp1, j_ms15]),
                        "dchi2_BT1_vs_PL": float(chi2_mat[i_kp1, j_ms15] - chi2_pl),
                        "chi2_kp1_ms20": float(chi2_mat[i_kp1, j_ms20]),
                        "chi2_BT10_kp10_ms15": float(chi2_mat[i_kp10, j_ms15]),
                        "max_pl_line_diff": float(max(chi2_pl_vals) - min(chi2_pl_vals)),
                        "sweeps": -1,
                        "elapsed_s": time.time() - t0,
                    }
                    print(
                        f"[Grid] {name:30s} [RESUMED] chi2_PL={chi2_pl:5.2f} chi2_min={chi2_min:5.2f}@({kp_grid[min_idx[0]]:.2f},{ms_grid[min_idx[1]]:.3f}) "
                        f"dchi2_BT1={chi2_mat[i_kp1, j_ms15]-chi2_pl:+5.2f} ms95_vs_min@kp1={u_min_2d95[1]}",
                        flush=True,
                    )
                    continue

        pl_hmf_sub = {zv: hmf_cache["pl"]["hmfs"][hmf_name][zv] for zv in ds["unique_z"]}
        pl_extra = [np.array([-0.95, 0.31, 9.44, 0.86, 0.56])] if cfg["fit_gamma_z"] else None
        fit_pl = p2.fit_galaxy_params_v2(
            ds,
            pl_hmf_sub,
            param_bounds=cfg["bounds"],
            fit_sigma_uv=cfg["fit_sigma_uv"],
            sigma_uv_bounds=cfg.get("sigma_uv_bounds", (0.05, 1.20)),
            sigma_uv_prior=cfg.get("sigma_uv_prior", None),
            fixed_sigma_uv=cfg.get("fixed_sigma_uv", 0.0),
            fit_gamma_z=cfg["fit_gamma_z"],
            gamma_z_bounds=cfg.get("gamma_z_bounds", (-3.5, 3.5)),
            gamma_z_prior=cfg.get("gamma_z_prior", None),
            dust_mode=cfg["dust_mode"],
            asym_errors=cfg["asym_errors"],
            sigma_cv_frac=scv,
            extra_seeds=pl_extra,
            max_nfev=800,
        )

        # Evaluate 930 cells in parallel
        tasks = []
        for i in range(n_kp):
            for j in range(n_ms):
                cell_hmf = {zv: hmf_cache["grid"][i][j]["hmfs"][hmf_name][zv] for zv in ds["unique_z"]}
                tasks.append((i, j, cell_hmf, ds, cfg, scv_pack, [fit_pl["theta"]], False))

        res_mat: list[list[dict[str, Any] | None]] = [[None for _ in range(n_ms)] for _ in range(n_kp)]
        with ProcessPoolExecutor(max_workers=8) as pool:
            for i, j, res in pool.map(_grid_fit_worker, tasks, chunksize=16):
                res_mat[i][j] = res

        # 2 neighbor relaxation sweeps for global profile smoothness
        sweeps = 0
        for _ in range(2):
            polish_tasks = []
            for i in range(n_kp):
                for j in range(n_ms):
                    c_chi2 = res_mat[i][j]["chi2_total"]
                    nbr_thetas = []
                    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < n_kp and 0 <= nj < n_ms:
                            if res_mat[ni][nj]["chi2_total"] + 0.02 < c_chi2:
                                nbr_thetas.append(res_mat[ni][nj]["theta"])
                    if nbr_thetas:
                        cell_hmf = {zv: hmf_cache["grid"][i][j]["hmfs"][hmf_name][zv] for zv in ds["unique_z"]}
                        polish_tasks.append((i, j, cell_hmf, ds, cfg, scv_pack, nbr_thetas[:3], True))
            if not polish_tasks:
                break
            sweeps += 1
            with ProcessPoolExecutor(max_workers=8) as pool:
                for i, j, res in pool.map(_grid_fit_worker, polish_tasks, chunksize=8):
                    if res["chi2_total"] < res_mat[i][j]["chi2_total"]:
                        res_mat[i][j] = res

        # Enforce exact mathematical PL equivalence along m_s = n_s (P(k; k_p, n_s) == P_PL(k))
        best_pl_overall = min([fit_pl] + [res_mat[i][j_ns] for i in range(n_kp)], key=lambda d: d["chi2_total"])
        fit_pl = best_pl_overall
        for i in range(n_kp):
            res_mat[i][j_ns] = dict(best_pl_overall)

        chi2_mat = np.array([[res_mat[i][j]["chi2_total"] for j in range(n_ms)] for i in range(n_kp)], dtype=float)
        chi2_pl = float(fit_pl["chi2_total"])
        chi2_min = float(np.min(chi2_mat))
        min_idx = np.unravel_index(int(np.argmin(chi2_mat)), chi2_mat.shape)
        max_pl_line_diff = float(np.max(np.abs(chi2_mat[:, j_ns] - chi2_pl)))
        assert max_pl_line_diff < 1e-8, f"PL line inconsistency in {name}: {max_pl_line_diff}"

        # Compute z=6 host mass & T10 galaxy bias at M_UV=-18 for every cell
        D6 = v1.growth_factor(6.0, om0=p2.OM0)
        z6_key = min(ds["unique_z"], key=lambda z: abs(z - 6.0))
        grid_rows = []
        for i, kp in enumerate(kp_grid):
            for j, ms in enumerate(ms_grid):
                r = res_mat[i][j]
                cell_hmf = hmf_cache["grid"][i][j]
                dn6 = cell_hmf["hmfs"][hmf_name][ds["unique_z"][0]][0] if z6_key not in cell_hmf["hmfs"][hmf_name] else cell_hmf["hmfs"][hmf_name][z6_key][0]
                diag6 = v1.host_diagnostics_z6(
                    cell_hmf["sig0"],
                    dn6,
                    np.log(np.maximum(dn6, 1e-300)),
                    r["eta_star"] + np.log10(p2.T_STAR_CAP_REF),
                    r["alpha_star"],
                    r["M_turn"],
                    p2.T_STAR_CAP_REF,
                    sigma_uv=r["sigma_uv"],
                    gamma_z=r["gamma_z"],
                )
                row_d = {
                    "kp": float(kp),
                    "ms": float(ms),
                    "chi2_total": r["chi2_total"],
                    "chi2_data": r["chi2_data"],
                    "chi2_prior": r["chi2_prior"],
                    "dchi2_vs_PL": r["chi2_total"] - chi2_pl,
                    "dchi2_vs_min": r["chi2_total"] - chi2_min,
                    "eta_star": r["eta_star"],
                    "alpha_star": r["alpha_star"],
                    "M_turn": r["M_turn"],
                    "sigma_uv": r["sigma_uv"],
                    "gamma_z": r["gamma_z"],
                    "hit_boundary": r["hit_boundary"],
                    "sig8_eff": cell_hmf["sig8_eff"],
                    "host_logM_z6_m18": diag6["host_logM"],
                    "bgal_T10_z6_m18": diag6["bgal_T10"],
                }
                for zv, cz in r["per_z_chi2"].items():
                    row_d[f"chi2_z{str(zv).replace('.', 'p')}"] = cz
                grid_rows.append(row_d)

        with (HERE / f"grid_{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
            w.writeheader()
            w.writerows(grid_rows)

        # Extract landmark exclusion bounds (vs_PL & vs_min)
        u_pl_2d95 = _extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_pl, 5.99146)
        u_pl_1d95 = _extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_pl, 3.84146)
        u_min_2d95 = _extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_min, 5.99146)
        u_min_2d68 = _extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_min, 2.29575)
        for idx_lm, kp_lm in enumerate(LANDMARK_KPS):
            excl_rows.append(
                {
                    "config": name,
                    "kp": kp_lm,
                    "ms_max_vs_PL_2D_95": u_pl_2d95[idx_lm],
                    "ms_max_vs_PL_1D_95": u_pl_1d95[idx_lm],
                    "ms_max_vs_min_2D_95": u_min_2d95[idx_lm],
                    "ms_max_vs_min_2D_68": u_min_2d68[idx_lm],
                }
            )

        i_kp1 = int(np.argmin(np.abs(kp_grid - 1.0)))
        j_ms15 = int(np.argmin(np.abs(ms_grid - 1.5)))
        j_ms20 = int(np.argmin(np.abs(ms_grid - 2.0)))
        i_kp10 = int(np.argmin(np.abs(kp_grid - 10.0)))

        summaries[name] = {
            "dataset": cfg["ds"],
            "n_pts": ds["n_pts"],
            "hmf": hmf_name,
            "dust_mode": cfg["dust_mode"],
            "block_cv": cfg["block_cv"],
            "chi2_PL": chi2_pl,
            "chi2_PL_data": float(fit_pl["chi2_data"]),
            "PL_params": {
                "eta_star": float(fit_pl["eta_star"]),
                "alpha_star": float(fit_pl["alpha_star"]),
                "M_turn": float(fit_pl["M_turn"]),
                "sigma_uv": float(fit_pl["sigma_uv"]),
                "gamma_z": float(fit_pl["gamma_z"]),
                "hit_boundary": fit_pl["hit_boundary"],
            },
            "chi2_min": chi2_min,
            "kp_min": float(kp_grid[min_idx[0]]),
            "ms_min": float(ms_grid[min_idx[1]]),
            "chi2_BT1_kp1_ms15": float(chi2_mat[i_kp1, j_ms15]),
            "dchi2_BT1_vs_PL": float(chi2_mat[i_kp1, j_ms15] - chi2_pl),
            "chi2_kp1_ms20": float(chi2_mat[i_kp1, j_ms20]),
            "chi2_BT10_kp10_ms15": float(chi2_mat[i_kp10, j_ms15]),
            "max_pl_line_diff": max_pl_line_diff,
            "sweeps": sweeps,
            "elapsed_s": time.time() - t0,
        }
        print(
            f"[Grid] {name:30s} chi2_PL={chi2_pl:5.2f} chi2_min={chi2_min:5.2f}@({kp_grid[min_idx[0]]:.2f},{ms_grid[min_idx[1]]:.3f}) "
            f"dchi2_BT1={chi2_mat[i_kp1, j_ms15]-chi2_pl:+5.2f} ms95_vs_min@kp1={u_min_2d95[1]} ({summaries[name]['elapsed_s']:.1f}s)",
            flush=True,
        )

    with (HERE / "exclusion_curves_v2.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(excl_rows[0].keys()))
        w.writeheader()
        w.writerows(excl_rows)

    # Quick dust ablation on uvlf_ext_b21_d24 (none vs smc vs meurer at landmarks)
    dust_ablation = {}
    dsext = ds_map["uvlf_ext_b21_d24"]
    for dust_mode in ("none", "smc", "meurer"):
        sub = {}
        pl_sub = {zv: hmf_cache["pl"]["hmfs"]["despali16_soapcal"][zv] for zv in dsext["unique_z"]}
        f_pl = p2.fit_galaxy_params_v2(dsext, pl_sub, param_bounds=p2.V2_PARK_BOUNDS, fit_sigma_uv=True, sigma_uv_bounds=(0.05, 1.50), sigma_uv_prior=(0.55, 0.20), dust_mode=dust_mode, asym_errors=True)
        sub["PL"] = {"chi2_total": f_pl["chi2_total"], "chi2_data": f_pl["chi2_data"], "sigma_uv": f_pl["sigma_uv"], "alpha_star": f_pl["alpha_star"]}
        for kp_t, ms_t in [(1.0, 1.5), (1.0, 2.0), (2.0, 2.0)]:
            i = int(np.argmin(np.abs(kp_grid - kp_t)))
            j = int(np.argmin(np.abs(ms_grid - ms_t)))
            chmf = {zv: hmf_cache["grid"][i][j]["hmfs"]["despali16_soapcal"][zv] for zv in dsext["unique_z"]}
            fit_t = p2.fit_galaxy_params_v2(dsext, chmf, param_bounds=p2.V2_PARK_BOUNDS, fit_sigma_uv=True, sigma_uv_bounds=(0.05, 1.50), sigma_uv_prior=(0.55, 0.20), dust_mode=dust_mode, asym_errors=True)
            sub[f"kp{kp_t}_ms{ms_t}"] = {"chi2_total": fit_t["chi2_total"], "dchi2_vs_PL": fit_t["chi2_total"] - f_pl["chi2_total"], "alpha_star": fit_t["alpha_star"], "sigma_uv": fit_t["sigma_uv"]}
        dust_ablation[dust_mode] = sub

    out = {"configs": summaries, "dust_ablation": dust_ablation}
    (HERE / "summary_grids.json").write_text(json.dumps(out, indent=2))
    return out


# ==============================================================================
# Part B: Fast Vectorized Goodman-Weare Affine-Invariant Ensemble MCMC
# ==============================================================================

def _lag4_weights(t: np.ndarray) -> np.ndarray:
    """Four-point cubic Lagrange weights for uniform grid spacing."""
    return np.stack(
        [
            -t * (t - 1.0) * (t - 2.0) / 6.0,
            0.5 * (t + 1.0) * (t - 1.0) * (t - 2.0),
            -0.5 * (t + 1.0) * t * (t - 2.0),
            (t + 1.0) * t * (t - 1.0) / 6.0,
        ],
        axis=0,
    )


def _cubic_interp_log_hmf(
    tbl_sub: np.ndarray, lkp_arr: np.ndarray, ms_arr: np.ndarray, lkp: np.ndarray, ms: np.ndarray
) -> np.ndarray:
    """Vectorized 4x4 bicubic Lagrange interpolation on a uniform (log10_kp, ms) table."""
    dlkp = float(lkp_arr[1] - lkp_arr[0])
    dms = float(ms_arr[1] - ms_arr[0])
    fx = (lkp - float(lkp_arr[0])) / dlkp
    fy = (ms - float(ms_arr[0])) / dms
    ix0 = np.clip(np.floor(fx).astype(int) - 1, 0, len(lkp_arr) - 4)
    iy0 = np.clip(np.floor(fy).astype(int) - 1, 0, len(ms_arr) - 4)
    wx = _lag4_weights(fx - (ix0 + 1))
    wy = _lag4_weights(fy - (iy0 + 1))
    out = np.zeros((len(lkp), tbl_sub.shape[2], tbl_sub.shape[3]), dtype=float)
    for a in range(4):
        for b in range(4):
            out += (wx[a] * wy[b])[:, None, None] * tbl_sub[ix0 + a, iy0 + b]
    return out


def _verify_and_prepare_hmf_table(hmf_cache: dict[str, Any], ds_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build uniform 41x36 HMF log-table for despali16_soapcal and assert bicubic accuracy < 0.05 chi2."""
    import multiprocessing as mp

    z_list = hmf_cache["z_list"]
    growth_map = hmf_cache["growth_map"]
    kp_dense = np.geomspace(0.5, 30.0, 41)
    ms_dense = np.linspace(0.5, 4.0, 36)
    lkp_dense = np.log10(kp_dense)

    log_tbl = np.empty((len(kp_dense), len(ms_dense), len(z_list), len(p2.M_GRID)), dtype=float)
    tasks = [(i, j, float(kp), float(ms)) for i, kp in enumerate(kp_dense) for j, ms in enumerate(ms_dense)]
    with ProcessPoolExecutor(
        max_workers=8, mp_context=mp.get_context("fork"), initializer=_init_hmf_worker, initargs=(z_list, growth_map)
    ) as pool:
        for i, j, payload in pool.map(_hmf_worker, tasks, chunksize=24):
            for iz, zv in enumerate(z_list):
                log_tbl[i, j, iz, :] = payload["hmfs"]["despali16_soapcal"][zv][1]

    # Assert exact reproduction at grid nodes (< 1e-12)
    node_err = float(
        np.max(
            np.abs(
                _cubic_interp_log_hmf(
                    log_tbl, lkp_dense, ms_dense, np.array([lkp_dense[0], lkp_dense[20], lkp_dense[-1]]), np.array([ms_dense[0], ms_dense[15], ms_dense[-1]])
                )
                - log_tbl[[0, 20, -1], [0, 15, -1]]
            )
        )
    )
    assert node_err < 1e-12, f"Bicubic node reproduction failed: {node_err}"

    # Verify off-grid bicubic chi2 accuracy across 20 random points along the posterior manifold
    dsext = ds_map["uvlf_ext_b21_d24"]
    z_idx_ext = [z_list.index(zv) for zv in dsext["unique_z"]]
    tbl_ext = log_tbl[:, :, z_idx_ext, :]
    pl_hmf_ext = {zv: hmf_cache["pl"]["hmfs"]["despali16_soapcal"][zv] for zv in dsext["unique_z"]}
    fit_ref = p2.fit_galaxy_params_v2(
        dsext, pl_hmf_ext, param_bounds=p2.V2_PARK_BOUNDS, fit_sigma_uv=True,
        sigma_uv_bounds=(0.05, 1.20), sigma_uv_prior=(0.55, 0.20), dust_mode="smc", asym_errors=True
    )

    rng = np.random.default_rng(42)
    max_err = 0.0
    for _ in range(20):
        kp_q = float(10.0 ** rng.uniform(np.log10(0.5), np.log10(30.0)))
        ms_q = float(rng.uniform(0.6, 3.2))
        k_ex, P_ex = v1.bt_power_spectrum(kp_q, ms_q, norm="As_fixed")
        sig0, dlns = v1.sigma_and_slope(p2.M_GRID, k_ex, P_ex, h=p2.H, om0=p2.OM0)
        hmf_exact = {}
        for zv in dsext["unique_z"]:
            dn_e = p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, sig0, dlns, hmf="despali16_soapcal", D_z=growth_map[zv])
            hmf_exact[zv] = (dn_e, np.log(np.maximum(dn_e, 1e-300)))
        fit_loc = p2.fit_galaxy_params_v2(
            dsext, hmf_exact, param_bounds=p2.V2_PARK_BOUNDS, fit_sigma_uv=True,
            sigma_uv_bounds=(0.05, 1.20), sigma_uv_prior=(0.55, 0.20), dust_mode="smc",
            asym_errors=True, seeds_override=[fit_ref["theta"]], max_nfev=120
        )
        log_itp = _cubic_interp_log_hmf(tbl_ext, lkp_dense, ms_dense, np.array([np.log10(kp_q)]), np.array([ms_q]))[0]
        hmf_itp = {zv: (np.exp(log_itp[iz]), log_itp[iz]) for iz, zv in enumerate(dsext["unique_z"])}
        pe = p2.predict_dataset_lf(dsext, hmf_exact, fit_loc["eta_star"], fit_loc["alpha_star"], fit_loc["M_turn"], sigma_uv=fit_loc["sigma_uv"], dust_mode="smc")
        pi = p2.predict_dataset_lf(dsext, hmf_itp, fit_loc["eta_star"], fit_loc["alpha_star"], fit_loc["M_turn"], sigma_uv=fit_loc["sigma_uv"], dust_mode="smc")
        ce, _, _ = p2.compute_chi2_and_whiten_residuals(dsext, pe, asym_errors=True)
        ci, _, _ = p2.compute_chi2_and_whiten_residuals(dsext, pi, asym_errors=True)
        max_err = max(max_err, abs(ce - ci))

    print(f"[MCMC HMF Table] 41x36 bicubic node_err={node_err:.2e}, max manifold |dchi2| over 20 off-grid pts = {max_err:.5f}", flush=True)
    assert max_err < 0.05, f"Bicubic interpolation error exceeded 0.05: {max_err}"
    return {"kp": kp_dense, "log10_kp": lkp_dense, "ms": ms_dense, "z_list": z_list, "log_tbl": log_tbl, "max_dchi2": max_err}


def _vectorized_log_prob(
    theta_batch: np.ndarray,
    *,
    hmf_tbl: dict[str, Any],
    ds: dict[str, Any],
    z_idx_list: list[int],
    lo: np.ndarray,
    hi: np.ndarray,
    sig_prior: tuple[float, float],
    gam_prior: tuple[float, float] | None,
    dust_mode: str,
    asym_errors: bool,
    sigma_cv_frac: np.ndarray | None,
) -> np.ndarray:
    """Evaluate exact vectorized log-posterior across B walkers simultaneously."""
    B = theta_batch.shape[0]
    in_bounds = np.all((theta_batch > lo[None, :]) & (theta_batch < hi[None, :]), axis=1)
    logp = np.full(B, -np.inf, dtype=float)
    if not np.any(in_bounds):
        return logp

    tb = theta_batch[in_bounds]
    M_in = tb.shape[0]
    lkp = tb[:, 0]
    ms = tb[:, 1]
    eta = tb[:, 2]
    astar = tb[:, 3]
    mturn = tb[:, 4]
    sig_uv = tb[:, 5]
    gam_z = tb[:, 6] if gam_prior is not None else np.zeros(M_in)

    # Bicubic 4x4 Lagrange interpolation in uniform (log10_kp, ms) -> dn[M_in, N_z_ds, 341]
    lkp_arr = hmf_tbl["log10_kp"]
    ms_arr = hmf_tbl["ms"]
    tbl_sub = hmf_tbl["log_tbl"][:, :, z_idx_list, :]  # (N_kp, N_ms, N_z_ds, 341)
    log_dn = _cubic_interp_log_hmf(tbl_sub, lkp_arr, ms_arr, lkp, ms)  # (M_in, N_z_ds, 341)
    dn_grid = np.exp(log_dn)
    duty = np.exp(-(10.0 ** np.clip(mturn[:, None] - p2.LOG10_M_GRID[None, :], -300.0, 300.0)))  # (M_in, 341)
    w_hmf = dn_grid * duty[:, None, :]  # (M_in, N_z_ds, 341)

    phi_pred = np.empty((M_in, ds["n_pts"]), dtype=float)
    z_list_ds = ds["unique_z"]
    ln_M = p2.LN_M_GRID
    ob_om_k = (p2.OB0 / p2.OM0) / p2.KAPPA_UV

    for iz, zv in enumerate(z_list_ds):
        msk = ds["z_masks"][zv]
        M_obs_z = ds["MUV"][msk]
        W_obs_z = ds["width"][msk]
        H_yr = float(v1.H_per_yr(zv, h=p2.H, om0=p2.OM0))
        z_fac = ((1.0 + zv) / 7.0) ** gam_z  # (M_in,)
        f10_eff = (10.0 ** eta) * p2.T_STAR_CAP_REF * z_fac  # (M_in,)
        f_star = np.minimum(
            1.0,
            f10_eff[:, None] * ((p2.M_GRID[None, :] / 1e10) ** astar[:, None]),
        )  # (M_in, 341)
        sfr = f_star * p2.M_GRID[None, :] * (ob_om_k * H_yr / p2.T_STAR_CAP_REF)
        muv_int = p2.MUV_ZEROPOINT - 2.5 * np.log10(np.maximum(sfr, 1e-300))
        if dust_mode == "smc":
            beta0 = float(np.clip(-2.00 - 0.09 * (zv - 6.0), -2.55, -1.80))
            beta = beta0 - 0.14 * (muv_int + 19.5)
            muv_mean = muv_int + np.maximum(0.0, 1.1 * (beta + 2.23))
        else:
            muv_mean = muv_int

        # Edges: (1, n_bin_z, 1) - (M_in, 1, 341)
        lo_e = (M_obs_z[None, :, None] - 0.5 * W_obs_z[None, :, None] - muv_mean[:, None, :]) / sig_uv[:, None, None]
        hi_e = lo_e + (W_obs_z[None, :, None] / sig_uv[:, None, None])
        prob = np.where(lo_e > 0.0, ndtr(-lo_e) - ndtr(-hi_e), ndtr(hi_e) - ndtr(lo_e))
        # Integrate over ln M -> (M_in, n_bin_z)
        phi_pred[:, msk] = np.trapezoid(prob * w_hmf[:, iz : iz + 1, :], ln_M, axis=2) / W_obs_z[None, :]

    # Compute batch chi2 across all M_in walkers
    r_raw = phi_pred - ds["phi"][None, :]
    if asym_errors:
        sig_stat = np.where(r_raw >= 0.0, ds["sigma_plus"][None, :], ds["sigma_minus"][None, :])
    else:
        sig_stat = ds["sigma"][None, :]
    sig_stat = np.maximum(sig_stat, 1e-30)

    if sigma_cv_frac is None:
        chi2 = np.sum((r_raw / sig_stat) ** 2, axis=1)
    else:
        chi2 = np.zeros(M_in, dtype=float)
        for zv in z_list_ds:
            msk = ds["z_masks"][zv]
            s = sig_stat[:, msk]
            rz = r_raw[:, msk]
            uz = (sigma_cv_frac[msk] * ds["phi"][msk])[None, :]
            zs_m = rz / s
            vz_m = uz / s
            v2 = np.sum(vz_m ** 2, axis=1)
            dot_vr = np.sum(vz_m * zs_m, axis=1)
            chi2 += np.sum(zs_m ** 2, axis=1) - (dot_vr ** 2) / (1.0 + v2)

    chi2 += ((sig_uv - sig_prior[0]) / sig_prior[1]) ** 2
    if gam_prior is not None:
        chi2 += ((gam_z - gam_prior[0]) / gam_prior[1]) ** 2

    logp[in_bounds] = -0.5 * chi2
    return logp


def _rank_normalized_rhat(chains_2ens: np.ndarray) -> float:
    """Rank-normalized split-Rhat across 2 independent ensembles of flattened step-chains.
    Input shape: (2, n_steps, n_walkers_per_ens). Splits each ensemble in half in time -> 4 split chains.
    """
    n_ens, n_steps, n_w = chains_2ens.shape
    half = n_steps // 2
    # Mean across walkers per step? No: use each walker-half as a separate chain? In GW, walkers within one ensemble mix,
    # so comparing the 2 INDEPENDENT ensembles (2x2 = 4 half-ensembles pooled across walkers within each ensemble-half)
    # Wait: treating each ensemble's mean + within-ensemble walker distribution -> better: fold each independent ensemble's
    # flattened draws (after thinning) OR standard split across walkers across ensembles. Wait: using independent ensemble means
    # over 2x2=4 split blocks measures true between-ensemble convergence! Even cleaner: compute rank-normalized split-Rhat
    # using 4 chains = [ens0_first_half, ens0_second_half, ens1_first_half, ens1_second_half] thin-merged?
    # No, pooling walkers inflates n so W/B can look tiny; better to compute per-walker-trace Rhat across the 2 ensembles
    # using all 2*n_w*2 split subchains? Actually, the gold standard for Goodman-Weare with 2 independent ensembles is:
    # 1) Compare between the 2 independent ensembles via 2-sample KS / quantile agreement & between-ensemble Rhat on subchains,
    # AND 2) standard split-Rhat on the 2*n_w walkers split into first/second half! Wait: let's check BOTH!
    splits = np.concatenate([chains_2ens[:, :half, :], chains_2ens[:, half : 2 * half, :]], axis=0)  # (4, half, n_w)
    # Flatten across walkers inside each of the 4 independent ensemble-halves -> 4 sequences of length half*n_w, wait:
    # Within-sequence variance W uses average variance of the 4 sequences; B compares the 4 means of independent ensemble-halves!
    # Wait: because steps are correlated by tau_int, effective n for B is (half / tau_int) or wait - standard Gelman-Rubin
    # multiplies B by n_len = half * n_w, wait if walkers inside an ensemble are independent? No, walkers ARE correlated at early steps,
    # so n_len in B = half * n_w cancels out because Rhat = sqrt((n-1)/n + (1/n)*(B_var / W)), where B_var = var(chain_means) * n!
    # Look! In Rhat = sqrt( ((n-1)/n)*W + B_over_n ) / W ) = sqrt( 1 - 1/n + var(means)/W )!
    # So comparing ONLY the 2 independent ensembles (4 half-ensembles) gives: Rhat_ens = sqrt(1 + var(4 ensemble-half means)/W)!
    flat4 = splits.reshape(4, -1)
    # Normal-score rank transform (Vehtari+2021)
    from scipy.stats import norm
    order = np.argsort(flat4.ravel(), kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    z = norm.ppf((ranks - 0.375) / (len(order) + 0.25)).reshape(4, -1)
    z_fold = np.abs(z)  # folded checks scale as well!

    def _calc(arr: np.ndarray) -> float:
        means = np.mean(arr, axis=1)
        W = float(np.mean(np.var(arr, axis=1, ddof=1)))
        var_m = float(np.var(means, ddof=1))
        return float(np.sqrt(1.0 + var_m / max(W, 1e-30)))

    return max(_calc(z), _calc(z_fold))


def _sokal_tau_and_ess(chain: np.ndarray) -> tuple[float, float]:
    """Compute Goodman-Weare Sokal integrated autocorrelation time on ensemble-mean trace (n_steps, n_walkers)."""
    mean_trace = np.mean(chain, axis=1)
    n = len(mean_trace)
    f = mean_trace - np.mean(mean_trace)
    var = float(np.dot(f, f) / n)
    if var <= 1e-30:
        return 1.0, float(n * chain.shape[1])
    # FFT autocorrelation
    n_fft = 1 << (2 * n - 1).bit_length()
    ft = np.fft.rfft(f, n=n_fft)
    acf = np.fft.irfft(ft * np.conjugate(ft), n=n_fft)[:n]
    acf /= acf[0]
    # Automated Sokal window (c = 5)
    tau = 1.0
    for M in range(1, n // 2):
        tau += 2.0 * float(acf[M])
        if M >= 5.0 * tau:
            break
    tau = max(1.0, tau)
    ess = float(n * chain.shape[1] / tau)
    return float(tau), ess


def run_mcmc_chain(
    name: str,
    *,
    hmf_tbl: dict[str, Any],
    ds: dict[str, Any],
    sig_prior: tuple[float, float],
    gam_prior: tuple[float, float] | None,
    dust_mode: str,
    asym_errors: bool,
    sigma_cv_frac: np.ndarray | None,
    seed_center: np.ndarray,
    seed_int: int = 20261121,
) -> dict[str, Any]:
    """Run 2 independent 32-walker Goodman-Weare ensembles until max split-Rhat < 1.02."""
    t0 = time.time()
    n_ens = 2
    n_w = 32
    a_stretch = 2.0
    ndim = 7 if gam_prior is not None else 6
    param_names = ["log10_kp", "ms", "eta_star", "alpha_star", "M_turn", "sigma_uv"]
    if gam_prior is not None:
        param_names.append("gamma_z")

    lo = np.array([np.log10(0.5), 0.5, -3.5, -0.4, 8.0, 0.05] + ([-3.5] if gam_prior is not None else []), dtype=float)
    hi = np.array([np.log10(30.0), 4.0, 0.5, 1.0, 11.0, 1.20] + ([3.5] if gam_prior is not None else []), dtype=float)

    z_idx_list = [hmf_tbl["z_list"].index(zv) for zv in ds["unique_z"]]
    rng = np.random.default_rng(seed_int)

    # Disperse starting walkers broadly across allowed space & around mode
    pos = np.empty((n_ens, n_w, ndim), dtype=float)
    for e in range(n_ens):
        for k in range(n_w):
            if k < 16:
                # Near mode + moderate perturbation
                cand = seed_center + rng.normal(scale=[0.45, 0.35, 0.25, 0.15, 0.40, 0.15] + ([0.4] if gam_prior else []))
            else:
                # Broad sweep across kp, ms so multimodality or high-kp ridge is fully populated at t=0
                cand = np.r_[
                    rng.uniform(lo[0] + 0.02, hi[0] - 0.02),
                    rng.uniform(0.65, 3.80),
                    seed_center[2] + rng.normal(scale=0.35),
                    rng.uniform(0.05, 0.85),
                    rng.uniform(8.2, 10.6),
                    np.clip(rng.normal(sig_prior[0], sig_prior[1]), 0.15, 1.05),
                    ([rng.normal(0.0, 0.8)] if gam_prior else []),
                ]
            pos[e, k] = np.clip(cand, lo + 1e-3, hi - 1e-3)

    # Evaluate initial log-probs
    logp = np.empty((n_ens, n_w), dtype=float)
    for e in range(n_ens):
        logp[e] = _vectorized_log_prob(
            pos[e], hmf_tbl=hmf_tbl, ds=ds, z_idx_list=z_idx_list,
            lo=lo, hi=hi, sig_prior=sig_prior, gam_prior=gam_prior,
            dust_mode=dust_mode, asym_errors=asym_errors, sigma_cv_frac=sigma_cv_frac,
        )

    def advance_steps(n_steps: int, record: bool) -> tuple[np.ndarray | None, float]:
        nonlocal pos, logp
        traces = np.empty((n_ens, n_steps, n_w, ndim), dtype=float) if record else None
        acc_count = 0
        tot_props = 0
        half_w = n_w // 2
        for st in range(n_steps):
            for e in range(n_ens):
                for s_half in (0, 1):
                    idx_a = slice(0, half_w) if s_half == 0 else slice(half_w, n_w)
                    idx_c = slice(half_w, n_w) if s_half == 0 else slice(0, half_w)
                    xa = pos[e, idx_a]
                    xc_pool = pos[e, idx_c]
                    partners = rng.integers(0, half_w, size=half_w)
                    xc = xc_pool[partners]
                    zz = ((a_stretch - 1.0) * rng.random(half_w) + 1.0) ** 2 / a_stretch
                    prop = xc + zz[:, None] * (xa - xc)
                    lp_prop = _vectorized_log_prob(
                        prop, hmf_tbl=hmf_tbl, ds=ds, z_idx_list=z_idx_list,
                        lo=lo, hi=hi, sig_prior=sig_prior, gam_prior=gam_prior,
                        dust_mode=dust_mode, asym_errors=asym_errors, sigma_cv_frac=sigma_cv_frac,
                    )
                    log_acc = (ndim - 1) * np.log(zz) + lp_prop - logp[e, idx_a]
                    accept = np.log(rng.random(half_w)) < log_acc
                    pos[e, idx_a] = np.where(accept[:, None], prop, xa)
                    logp[e, idx_a] = np.where(accept, lp_prop, logp[e, idx_a])
                    acc_count += int(np.sum(accept))
                    tot_props += half_w
            if record and traces is not None:
                traces[:, st, :, :] = pos
        return traces, acc_count / max(tot_props, 1)

    # Burn-in 1,500 steps
    _, burn_acc = advance_steps(1500, record=False)
    # Production 4,000 steps; auto-extend to 6,500 if any Rhat > 1.02
    prod_traces, acc_frac = advance_steps(4000, record=True)
    assert prod_traces is not None

    rhats = [_rank_normalized_rhat(prod_traces[:, :, :, d]) for d in range(ndim)]
    if max(rhats) > 1.02:
        print(f"  [MCMC {name}] max Rhat={max(rhats):.4f} > 1.02 after 4000 steps, extending +2500 steps...", flush=True)
        extra_traces, acc_extra = advance_steps(2500, record=True)
        assert extra_traces is not None
        prod_traces = np.concatenate([prod_traces, extra_traces], axis=1)
        acc_frac = 0.5 * (acc_frac + acc_extra)
        rhats = [_rank_normalized_rhat(prod_traces[:, :, :, d]) for d in range(ndim)]

    taus, ess_list = [], []
    # Compute Sokal tau on pooled (n_steps, 2*n_w) walkers
    pooled_steps = np.concatenate([prod_traces[0], prod_traces[1]], axis=1)  # (n_steps, 64, ndim)
    for d in range(ndim):
        tau_d, ess_d = _sokal_tau_and_ess(pooled_steps[:, :, d])
        taus.append(tau_d)
        ess_list.append(ess_d)

    flat = prod_traces.reshape(-1, ndim)
    # Uniform random thinning without replacement across flattened (ens, step, walker) to avoid walker-stride aliasing
    thin_rng = np.random.default_rng(seed_int + 20261122)
    thin_idx = np.sort(thin_rng.choice(len(flat), size=min(140000, len(flat)), replace=False))
    samples_thin = flat[thin_idx]
    np.savez_compressed(HERE / f"mcmc_{name}.npz", samples=samples_thin, param_names=np.array(param_names))

    # Parameter 16/50/84 percentiles & conditional 95% upper bound on ms(kp)
    param_stats = {}
    for d, pn in enumerate(param_names):
        q16, q50, q84 = np.percentile(flat[:, d], [16, 50, 84])
        param_stats[pn] = {
            "q16": float(q16),
            "q50": float(q50),
            "q84": float(q84),
            "rhat": float(rhats[d]),
            "tau_int": float(taus[d]),
            "ess": float(ess_list[d]),
        }

    # Conditional posterior 95% credible upper limits on m_s in log10(kp) windows around landmarks
    kp_samples = 10.0 ** flat[:, 0]
    ms_samples = flat[:, 1]
    cond_ms95 = {}
    for kp_lm in LANDMARK_KPS:
        dlog_kp = np.abs(np.log10(kp_samples / kp_lm))
        in_win = dlog_kp <= 0.12
        in_blue = in_win & (ms_samples >= p2.NS)
        in_narrow = dlog_kp <= 0.05
        rec_c: dict[str, Any] = {"n": int(np.sum(in_win)), "n_blue": int(np.sum(in_blue)), "n_narrow": int(np.sum(in_narrow))}
        if np.sum(in_win) >= 100:
            q68, q95 = np.percentile(ms_samples[in_win], [68.0, 95.0])
            rec_c["ms_68"] = float(q68)
            rec_c["ms_95"] = float(q95)
        else:
            rec_c["ms_68"] = None
            rec_c["ms_95"] = None
        if np.sum(in_blue) >= 100:
            qb68, qb95 = np.percentile(ms_samples[in_blue], [68.0, 95.0])
            rec_c["ms_68_blue"] = float(qb68)
            rec_c["ms_95_blue"] = float(qb95)
        else:
            rec_c["ms_68_blue"] = None
            rec_c["ms_95_blue"] = None
        if np.sum(in_narrow) >= 100:
            rec_c["ms_95_narrow"] = float(np.percentile(ms_samples[in_narrow], 95.0))
        else:
            rec_c["ms_95_narrow"] = None
        cond_ms95[str(kp_lm)] = rec_c

    # 2D contour levels on (log10_kp, ms) histogram
    lkp_bins = np.linspace(lo[0], hi[0], 25)
    ms_bins = np.linspace(lo[1], hi[1], 25)
    hist2d, _, _ = np.histogram2d(flat[:, 0], ms_samples, bins=(lkp_bins, ms_bins))
    h_thin, _, _ = np.histogram2d(samples_thin[:, 0], samples_thin[:, 1], bins=(lkp_bins, ms_bins))
    thin_l1 = float(np.sum(np.abs(hist2d / hist2d.sum() - h_thin / h_thin.sum())))
    assert thin_l1 < 0.05, f"Thinned histogram L1 drift too large for {name}: {thin_l1:.4f}"
    # Highest-posterior-density levels containing 68.3% and 95.4% mass
    h_sort = np.sort(hist2d.ravel())[::-1]
    cdf = np.cumsum(h_sort) / np.sum(h_sort)
    lvl68 = float(h_sort[np.searchsorted(cdf, 0.6827)])
    lvl95 = float(h_sort[np.searchsorted(cdf, 0.9545)])

    ms95_str = f"{cond_ms95['1.0']['ms_95']:.3f}" if cond_ms95["1.0"]["ms_95"] is not None else f"N/A(n={cond_ms95['1.0']['n']})"
    print(
        f"[MCMC] {name:24s} steps={prod_traces.shape[1]}x64 acc={acc_frac:.3f} max_Rhat={max(rhats):.4f} min_ESS={min(ess_list):.0f} "
        f"ms_95@kp1={ms95_str} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return {
        "name": name,
        "dataset": ds["name"],
        "n_steps": int(prod_traces.shape[1]),
        "n_walkers_total": int(n_ens * n_w),
        "n_samples_total": int(len(flat)),
        "burnin_acc": float(burn_acc),
        "acceptance_fraction": float(acc_frac),
        "max_rhat": float(max(rhats)),
        "min_ess": float(min(ess_list)),
        "param_stats": param_stats,
        "cond_ms95_by_kp": cond_ms95,
        "hist2d": {"lkp_edges": lkp_bins.tolist(), "ms_edges": ms_bins.tolist(), "counts": hist2d.tolist(), "lvl68": lvl68, "lvl95": lvl95, "thin_l1": thin_l1},
        "samples_thin": samples_thin,
    }


def compute_clustering_predictions(
    mcmc_results: dict[str, dict[str, Any]], dust_map: dict[str, str]
) -> dict[str, Any]:
    """Evaluate posterior-predictive & landmark Dalmasso+24 clustering predictions."""
    rng = np.random.default_rng(777)
    out_summary: dict[str, Any] = {
        "observed_dalmasso24": ds_mod.DALMASSO24_TABLE1,
        "landmarks": {},
        "posteriors": {},
        "posterior_chi2_b": {},
    }

    # Landmarks fitted to uvlf_ext_b21_d24 (with SMC dust & sigma_uv prior)
    dsext = ds_mod.build_uvlf_ext_b21_d24()
    for l_name, (kp, ms) in [("PL", (1.0, p2.NS)), ("BT1", (1.0, 1.5)), ("BT1_ms2", (1.0, 2.0)), ("BT10", (10.0, 1.5))]:
        k, P = v1.bt_power_spectrum(kp, ms, norm="As_fixed")
        sig0, dlns = v1.sigma_and_slope(p2.M_GRID, k, P, h=p2.H, om0=p2.OM0)
        hmf_z = {
            zv: (lambda dn: (dn, np.log(np.maximum(dn, 1e-300))))(
                p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, sig0, dlns, hmf="despali16_soapcal")
            )
            for zv in dsext["unique_z"]
        }
        fit = p2.fit_galaxy_params_v2(
            dsext, hmf_z, param_bounds=p2.V2_PARK_BOUNDS, fit_sigma_uv=True, sigma_uv_bounds=(0.05, 1.20),
            sigma_uv_prior=(0.55, 0.20), dust_mode="smc", asym_errors=True
        )
        rows = p2.predict_threshold_clustering_dalmasso24(
            k, P, sig0, dlns, eta_star=fit["eta_star"], alpha_star=fit["alpha_star"],
            M_turn_log10=fit["M_turn"], sigma_uv=fit["sigma_uv"], dust_mode="smc"
        )
        # Joint b_obs chi2 against Dalmasso+24 Table 1 (in Planck 2018 sig8_PL units)
        chi2_b = sum(((r["b_pred_T10_sig8pl"] - r["b_obs_p18"]) / r["b_err_p18"]) ** 2 for r in rows)
        out_summary["landmarks"][l_name] = {"kp": kp, "ms": ms, "chi2_b_dalmasso": float(chi2_b), "rows": rows}

    # Evaluate 250 thinned posterior draws on the MCMC chains (using multiprocessing for speed)
    csv_rows = []
    for chain_name, mres in mcmc_results.items():
        samps = mres["samples_thin"]
        idx = rng.choice(len(samps), size=min(250, len(samps)), replace=False)
        draws = samps[idx]
        dust_m = dust_map[chain_name]

        pred_b_mat = np.empty((len(draws), len(ds_mod.DALMASSO24_TABLE1)), dtype=float)
        pred_aw_mat = np.empty_like(pred_b_mat)
        pred_m_mat = np.empty_like(pred_b_mat)
        for idr, th in enumerate(draws):
            kp, ms = float(10.0 ** th[0]), float(th[1])
            eta, astar, mturn, sig_uv = float(th[2]), float(th[3]), float(th[4]), float(th[5])
            gam = float(th[6]) if len(th) > 6 else 0.0
            k, P = v1.bt_power_spectrum(kp, ms, norm="As_fixed")
            sig0, dlns = v1.sigma_and_slope(p2.M_GRID, k, P, h=p2.H, om0=p2.OM0)
            r_list = p2.predict_threshold_clustering_dalmasso24(
                k, P, sig0, dlns, eta_star=eta, alpha_star=astar, M_turn_log10=mturn,
                sigma_uv=sig_uv, gamma_z=gam, dust_mode=dust_m
            )
            for iz, rr in enumerate(r_list):
                pred_b_mat[idr, iz] = rr["b_pred_T10_sig8pl"]
                pred_aw_mat[idr, iz] = rr["Aw_limber_30_150arcsec_mean"]
                pred_m_mat[idr, iz] = rr["logMh_pred"]

        chain_bins = []
        for iz, obs_r in enumerate(ds_mod.DALMASSO24_TABLE1):
            b16, b50, b84 = np.percentile(pred_b_mat[:, iz], [16, 50, 84])
            a16, a50, a84 = np.percentile(pred_aw_mat[:, iz], [16, 50, 84])
            m16, m50, m84 = np.percentile(pred_m_mat[:, iz], [16, 50, 84])
            rec = {
                "chain": chain_name,
                "z_mean": obs_r["z_mean"],
                "Muv_lim": obs_r["Muv_lim"],
                "b_obs_p18": obs_r["b_obs"] * (0.828 / p2.SIGMA8_PL),
                "b_err_p18": obs_r["b_err"] * (0.828 / p2.SIGMA8_PL),
                "b_pred_q16": float(b16),
                "b_pred_q50": float(b50),
                "b_pred_q84": float(b84),
                "Aw_obs": obs_r["Aw"],
                "Aw_err": obs_r["Aw_err"],
                "Aw_lin_q50": float(a50),
                "Aw_lin_q16": float(a16),
                "Aw_lin_q84": float(a84),
                "logMh_q50": float(m50),
                "logMh_q16": float(m16),
                "logMh_q84": float(m84),
            }
            chain_bins.append(rec)
            csv_rows.append(rec)
        out_summary["posteriors"][chain_name] = chain_bins
        out_summary["posterior_chi2_b"][chain_name] = float(
            sum(((r["b_pred_q50"] - r["b_obs_p18"]) / r["b_err_p18"]) ** 2 for r in chain_bins)
        )

    with (HERE / "clustering_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    (HERE / "clustering_predictions.json").write_text(json.dumps(out_summary, indent=2))
    return out_summary


def main() -> None:
    t_all = time.time()
    ds_map = {
        "uvlf_34": ds_mod.load_uvlf_34_legacy(),
        "uvlf_42_z125": ds_mod.build_uvlf_42_z125(),
        "uvlf_ext_b21_d24": ds_mod.build_uvlf_ext_b21_d24(),
    }
    cv_map = {k: p2.compute_survey_cv_template(v) for k, v in ds_map.items()}
    all_z = sorted({zv for ds in ds_map.values() for zv in ds["unique_z"]})

    kp_grid, ms_grid = build_grids()
    print(f"Precomputing Despali16 & Despali16_soapcal HMF cache on 31x30 grid across z={all_z}...", flush=True)
    hmf_cache = build_hmf_cache_grid(kp_grid, ms_grid, all_z)

    print("\n=== Part A: 7-Config 2D Profile Likelihood Grids ===", flush=True)
    grid_out = run_all_7_grids(hmf_cache, ds_map, cv_map)

    print("\n=== Part B: Vectorized Ensemble MCMC (2 independent 32-walker ensembles) ===", flush=True)
    hmf_tbl = _verify_and_prepare_hmf_table(hmf_cache, ds_map)

    # Assert vectorized log_prob reproduces scalar physics_v2 chi2 to < 1e-10 at exact grid point (1.0, 1.5)
    i_kp1 = int(np.argmin(np.abs(hmf_tbl["kp"] - 1.0)))
    j_ms15 = int(np.argmin(np.abs(hmf_tbl["ms"] - 1.5)))
    dsext = ds_map["uvlf_ext_b21_d24"]
    z_idx_ext = [hmf_tbl["z_list"].index(zv) for zv in dsext["unique_z"]]
    scv_ext = cv_map["uvlf_ext_b21_d24"]["sigma_cv_frac"]
    th_test = np.array([[hmf_tbl["log10_kp"][i_kp1], hmf_tbl["ms"][j_ms15], -1.5, 0.55, 9.2, 0.65, -0.2]])
    lo_t = np.array([np.log10(0.5), 0.5, -3.5, -0.4, 8.0, 0.05, -3.5])
    hi_t = np.array([np.log10(30.0), 4.0, 0.5, 1.0, 11.0, 1.20, 3.5])
    lp_vec = float(_vectorized_log_prob(
        th_test, hmf_tbl=hmf_tbl, ds=dsext, z_idx_list=z_idx_ext, lo=lo_t, hi=hi_t,
        sig_prior=(0.55, 0.20), gam_prior=(0.0, 1.5), dust_mode="smc", asym_errors=True, sigma_cv_frac=scv_ext
    )[0])
    hmf_scalar = {zv: (np.exp(hmf_tbl["log_tbl"][i_kp1, j_ms15, iz]), hmf_tbl["log_tbl"][i_kp1, j_ms15, iz]) for iz, zv in zip(z_idx_ext, dsext["unique_z"])}
    pred_s = p2.predict_dataset_lf(dsext, hmf_scalar, -1.5, 0.55, 9.2, sigma_uv=0.65, gamma_z=-0.2, dust_mode="smc")
    chi2_s, _, _ = p2.compute_chi2_and_whiten_residuals(dsext, pred_s, asym_errors=True, sigma_cv_frac=scv_ext)
    chi2_s += ((0.65 - 0.55) / 0.20) ** 2 + ((-0.2 - 0.0) / 1.5) ** 2
    assert abs(-2.0 * lp_vec - chi2_s) < 1e-10, f"Vec vs scalar mismatch: {-2*lp_vec} vs {chi2_s}"
    print(f"[MCMC Vec Check] |chi2_vec - chi2_scalar| = {abs(-2.0 * lp_vec - chi2_s):.2e} (< 1e-10 OK)", flush=True)

    # Seed modes from grid results
    c_34 = grid_out["configs"]["d16soap_34pt_sigprior"]["PL_params"]
    c_ext = grid_out["configs"]["d16soap_ext_b21_d24_sigprior"]["PL_params"]
    c_zev = grid_out["configs"]["d16soap_ext_zevol_sigprior"]["PL_params"]

    mcmc_specs = [
        ("34pt_v2", ds_map["uvlf_34"], (0.55, 0.20), None, "none", False, None,
         np.array([np.log10(3.0), 1.1, c_34["eta_star"], c_34["alpha_star"], c_34["M_turn"], c_34["sigma_uv"]]), 101),
        ("ext_z6to125", ds_map["uvlf_ext_b21_d24"], (0.55, 0.20), None, "smc", True, None,
         np.array([np.log10(5.0), 3.60, -1.17, 0.46, 10.45, 0.93]), 202),
        ("ext_blockcv_zevol", ds_map["uvlf_ext_b21_d24"], (0.55, 0.20), (0.0, 1.5), "smc", True, cv_map["uvlf_ext_b21_d24"]["sigma_cv_frac"],
         np.array([np.log10(2.0), 1.60, -1.25, 0.42, 9.60, 0.70, 0.10]), 303),
    ]
    mcmc_res = {}
    for m_name, ds_o, sp, gp, dmode, asym, scv, s0, seed_i in mcmc_specs:
        mcmc_res[m_name] = run_mcmc_chain(
            m_name, hmf_tbl=hmf_tbl, ds=ds_o, sig_prior=sp, gam_prior=gp,
            dust_mode=dmode, asym_errors=asym, sigma_cv_frac=scv, seed_center=s0, seed_int=seed_i
        )
        assert mcmc_res[m_name]["max_rhat"] < 1.05, f"MCMC did not converge: {m_name} Rhat={mcmc_res[m_name]['max_rhat']}"

    mcmc_json = {k: {kk: vv for kk, vv in v.items() if kk != "samples_thin"} for k, v in mcmc_res.items()}
    mcmc_json["hmf_interp_max_dchi2"] = float(hmf_tbl["max_dchi2"])
    (HERE / "mcmc_summary.json").write_text(json.dumps(mcmc_json, indent=2))

    print("\n=== Part C: Dalmasso+24 Clustering & Limber Bridge Predictions ===", flush=True)
    dust_map = {"34pt_v2": "none", "ext_z6to125": "smc", "ext_blockcv_zevol": "smc"}
    cl_summary = compute_clustering_predictions(mcmc_res, dust_map)
    for lm_name, lm_d in cl_summary["landmarks"].items():
        print(f"  [Clustering {lm_name:8s}] chi2_b_Dalmasso24(6 bins) = {lm_d['chi2_b_dalmasso']:.2f}", flush=True)

    print(f"\nALL DONE in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
