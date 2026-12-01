"""Compare Track D's analytical spherical block-CV template against 3D 21cmCU
pencil-beam measurements and quantify the impact on Grid #8 kp=1.0 limits.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results"
V1_DIR = ROOT.parent / "output/lf-kpms-As-z6to10-20261120"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(V1_DIR) not in sys.path:
    sys.path.insert(0, str(V1_DIR))

import datasets as ds_mod  # noqa: E402
import model as v1  # noqa: E402

if not v1.INPUT_SPECTRUM_CSV.exists():
    v1.INPUT_SPECTRUM_CSV = (
        ROOT.parent / "overleaf-nonlinear/public_data/figure_data/input_power_spectra/input_power_spectra.csv"
    )
    v1.load_pl_spectrum.__defaults__ = (v1.INPUT_SPECTRUM_CSV, v1.SIGMA8_PL)
    v1._BASE_PL_CACHE = v1.load_pl_spectrum(path=v1.INPUT_SPECTRUM_CSV)

import physics_v2 as p2  # noqa: E402
import run_grids_and_mcmc as rgm  # noqa: E402


def _hmf_table_for(
    kp: float | None, ms: float | None, z_list: list[float], growth_map: dict[float, float]
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    if kp is None:
        k, P = v1.get_base_pl_spectrum()
    else:
        assert ms is not None
        k, P = v1.bt_power_spectrum(kp, ms, norm="As_fixed")
    sig0, dlns = v1.sigma_and_slope(p2.M_GRID, k, P, h=p2.H, om0=p2.OM0)
    out = {}
    for zv in z_list:
        dn = p2.hmf_dn_dlnM_v2(
            p2.M_GRID, zv, sig0, dlns, hmf="despali16_soapcal", D_z=growth_map[zv]
        )
        out[zv] = (dn, np.log(np.maximum(dn, 1e-300)))
    return out


def compute_b_est_vector(ds: dict[str, Any]) -> np.ndarray:
    """Exact Tinker+10 characteristic bias vector matching physics_v2.compute_survey_cv_template."""
    k_pl, P_pl = v1.get_base_pl_spectrum()
    sig0_pl, _ = v1.sigma_and_slope(p2.M_GRID, k_pl, P_pl, h=p2.H, om0=p2.OM0)
    b_est = np.zeros(ds["n_pts"], dtype=float)
    for zv in ds["unique_z"]:
        d_z = v1.growth_factor(zv, om0=p2.OM0)
        for i in np.where(ds["z_masks"][zv])[0]:
            m_uv = ds["MUV"][i]
            logm_est = 10.5 - 0.35 * (m_uv + 18.0) - 0.08 * (zv - 6.0)
            sig0_h = float(np.interp(np.clip(logm_est, 8.0, 13.0), p2.LOG10_M_GRID, sig0_pl))
            nu_h = p2.DELTA_C / (sig0_h * d_z)
            b_est[i] = float(v1.halo_bias_tinker10_200m(nu_h))
    return b_est


def compute_chi2_general_blockcv(
    ds: dict[str, Any],
    phi_pred: np.ndarray,
    sigma_cv_frac: np.ndarray,
    corr_by_z: dict[float, np.ndarray],
    *,
    asym_errors: bool = True,
) -> tuple[float, np.ndarray, dict[float, float]]:
    """Exact Cholesky whitening for per-z general positive-semidefinite block CV."""
    r_raw = phi_pred - ds["phi"]
    if asym_errors:
        sig_stat = np.where(r_raw >= 0.0, ds["sigma_plus"], ds["sigma_minus"])
    else:
        sig_stat = ds["sigma"]
    sig_stat = np.maximum(sig_stat, 1e-30)

    r_white = np.empty_like(r_raw)
    per_z: dict[float, float] = {}
    for zv in ds["unique_z"]:
        msk = ds["z_masks"][zv]
        s = sig_stat[msk]
        r_z = r_raw[msk]
        u = sigma_cv_frac[msk] * ds["phi"][msk]
        z_s = r_z / s
        v = u / s
        r_mat = corr_by_z[zv]
        # Dimensionless SPD matrix A_z = I + diag(v) @ R_z @ diag(v)
        a_mat = np.eye(len(v), dtype=float) + (v[:, None] * r_mat) * v[None, :]
        chol_l = np.linalg.cholesky(a_mat)
        rw_z = solve_triangular(chol_l, z_s, lower=True, check_finite=False)
        r_white[msk] = rw_z
        per_z[zv] = float(np.dot(rw_z, rw_z))
    return float(np.dot(r_white, r_white)), r_white, per_z


def fit_galaxy_params_general_cv(
    ds: dict[str, Any],
    hmf_by_z: dict[float, tuple[np.ndarray, np.ndarray]],
    *,
    sigma_cv_frac: np.ndarray,
    corr_by_z: dict[float, np.ndarray],
    extra_seeds: list[np.ndarray] | None = None,
    max_nfev: int = 450,
) -> dict[str, Any]:
    """Optimize 5 galaxy parameters matching Grid #8 setup with general block CV."""
    bounds = p2.V2_PARK_BOUNDS
    names = ["eta_star", "alpha_star", "M_turn", "sigma_uv", "gamma_z"]
    lo = [bounds["eta_star"][0], bounds["alpha_star"][0], bounds["M_turn"][0], 0.05, -3.5]
    hi = [bounds["eta_star"][1], bounds["alpha_star"][1], bounds["M_turn"][1], 1.20, 3.5]
    lo_arr = np.asarray(lo, dtype=float)
    hi_arr = np.asarray(hi, dtype=float)
    sig_prior = (0.55, 0.20)
    gam_prior = (0.0, 1.5)

    def residuals(theta: np.ndarray) -> np.ndarray:
        eta, a_star, m_turn, sig_uv, gam_z = [float(x) for x in theta]
        pred = p2.predict_dataset_lf(
            ds,
            hmf_by_z,
            eta,
            a_star,
            m_turn,
            sigma_uv=sig_uv,
            gamma_z=gam_z,
            dust_mode="smc",
        )
        _, rw, _ = compute_chi2_general_blockcv(
            ds, pred, sigma_cv_frac, corr_by_z, asym_errors=True
        )
        p_sig = (sig_uv - sig_prior[0]) / sig_prior[1]
        p_gam = (gam_z - gam_prior[0]) / gam_prior[1]
        return np.r_[rw, p_sig, p_gam]

    seeds = [
        np.array([-1.0, 0.55, 8.6, 0.55, 0.0]),
        np.array([-1.5, 0.72, 8.3, 0.85, 0.8]),
        np.array([-2.4, 0.96, 8.05, 0.25, -0.8]),
        np.array([-1.1, 0.38, 9.5, 0.55, 0.0]),
    ]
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
    eta, a_star, m_turn, sig_uv, gam_z = [float(x) for x in theta]
    pred = p2.predict_dataset_lf(
        ds, hmf_by_z, eta, a_star, m_turn, sigma_uv=sig_uv, gamma_z=gam_z, dust_mode="smc"
    )
    chi2_data, _, _ = compute_chi2_general_blockcv(
        ds, pred, sigma_cv_frac, corr_by_z, asym_errors=True
    )
    chi2_prior = ((sig_uv - sig_prior[0]) / sig_prior[1]) ** 2 + (
        (gam_z - gam_prior[0]) / gam_prior[1]
    ) ** 2
    tol = 1e-3
    hit = [
        names[i]
        for i in range(len(names))
        if abs(theta[i] - lo_arr[i]) < tol or abs(theta[i] - hi_arr[i]) < tol
    ]
    return {
        "theta": theta,
        "chi2_total": float(chi2_data + chi2_prior),
        "chi2_data": float(chi2_data),
        "chi2_prior": float(chi2_prior),
        "hit_boundary": "|".join(hit) if hit else "none",
    }


def _extract_col_limits(ms_grid: np.ndarray, col: np.ndarray, chi2_ref: float) -> dict[str, str]:
    j_ns = int(np.argmin(np.abs(ms_grid - p2.NS)))
    out = {}
    for label, dchi2 in [
        ("ms_max_vs_ref_2D_95", 5.99146),
        ("ms_max_vs_ref_1D_95", 3.84146),
        ("ms_max_vs_ref_1D_onesided", 2.70554),
    ]:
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


def main() -> None:
    t0 = time.time()
    dsext = ds_mod.build_uvlf_ext_b21_d24()
    cv_sph = p2.compute_survey_cv_template(dsext)
    cv_21_path = RESULTS_DIR / "cv_21cmcu_pencilbeam_20261128.json"
    cv_21 = json.loads(cv_21_path.read_text())

    b_est = compute_b_est_vector(dsext)
    n_pts = dsext["n_pts"]
    sig_pb_unclipped = np.zeros(n_pts, dtype=float)
    sig_pb_clipped = np.zeros(n_pts, dtype=float)
    area_idx_vec = np.zeros(n_pts, dtype=int)
    comparison_table: list[dict[str, Any]] = []

    corr_rank1: dict[float, np.ndarray] = {}
    corr_nested: dict[float, np.ndarray] = {}
    corr_disjoint: dict[float, np.ndarray] = {}

    for zv in dsext["unique_z"]:
        z_key = str(zv)
        z_entry = cv_21["by_z"][z_key]
        areas_cv = z_entry["areas"]
        rho_mf = np.asarray(z_entry["rho_multifield_nested_total"], dtype=float)
        msk = dsext["z_masks"][zv]
        idxs = np.where(msk)[0]

        for i in idxs:
            a_bin = float(dsext["area_arcmin2"][i])
            match_idx = [k for k, ac in enumerate(areas_cv) if abs(ac["area_arcmin2"] - a_bin) < 1e-3]
            assert len(match_idx) == 1, f"Area match failed at z={zv}, area={a_bin}"
            ia = match_idx[0]
            area_idx_vec[i] = ia
            ac = areas_cv[ia]
            val_unclip = b_est[i] * ac["sigma_m_pb_total"] / math.sqrt(ac["n_fields"])
            sig_pb_unclipped[i] = val_unclip
            sig_pb_clipped[i] = float(np.clip(val_unclip, 0.10, 0.30))

        # Per-bin correlation matrices for redshift slice zv
        nz = len(idxs)
        a_local = area_idx_vec[idxs]
        r_r1 = np.ones((nz, nz), dtype=float)
        r_ns = rho_mf[np.ix_(a_local, a_local)].copy()
        r_dj = (a_local[:, None] == a_local[None, :]).astype(float)

        # Verify positive semidefinite (tiny 1e-12 jitter if degenerate)
        for mat_name, mat in [("nested", r_ns), ("disjoint", r_dj)]:
            eigs = np.linalg.eigvalsh(mat)
            assert np.min(eigs) > -1e-10, f"Non-PSD {mat_name} matrix at z={zv}: min_eig={np.min(eigs)}"

        corr_rank1[zv] = r_r1
        corr_nested[zv] = r_ns
        corr_disjoint[zv] = r_dj

        for ia, ac in enumerate(areas_cv):
            sub = [i for i in idxs if area_idx_vec[i] == ia]
            sph_vals = cv_sph["sigma_cv_frac"][sub]
            pb_u_vals = sig_pb_unclipped[sub]
            pb_c_vals = sig_pb_clipped[sub]
            comparison_table.append(
                {
                    "z": float(zv),
                    "area_arcmin2": float(ac["area_arcmin2"]),
                    "n_fields": int(ac["n_fields"]),
                    "l_perp_mpc": float(ac["l_perp_mpc"]),
                    "l_los_mpc": float(ac["l_los_mpc"]),
                    "r_eff_mpc": float(ac["r_eff_mpc"]),
                    "sigma_m_sph_class_lin": float(ac["sigma_m_sph_class_lin"]),
                    "sigma_m_sph_box": float(ac["sigma_m_sph_box"]),
                    "sigma_m_pb_box": float(ac["sigma_m_pb_box"]),
                    "sigma_m_pb_total": float(ac["sigma_m_pb_total"]),
                    "pb_over_sph_total": float(ac["pb_over_sph_total"]),
                    "b_est_range": [float(np.min(b_est[sub])), float(np.max(b_est[sub]))],
                    "sigma_cv_trackd_sph_clipped": [float(np.min(sph_vals)), float(np.max(sph_vals))],
                    "sigma_cv_21cmcu_pb_unclipped": [float(np.min(pb_u_vals)), float(np.max(pb_u_vals))],
                    "sigma_cv_21cmcu_pb_clipped": [float(np.min(pb_c_vals)), float(np.max(pb_c_vals))],
                    "rho_multifield_nested_vs_first": [float(x) for x in rho_mf[ia]],
                }
            )

    # Assert exact < 1e-12 match between Cholesky whitening (R=1) and physics_v2 Sherman-Morrison
    z_list = list(dsext["unique_z"])
    growth_map = {zv: v1.growth_factor(zv, om0=p2.OM0) for zv in z_list}
    hmf_pl = _hmf_table_for(None, None, z_list, growth_map)
    pred_test = p2.predict_dataset_lf(
        dsext, hmf_pl, -0.98, 0.37, 9.60, sigma_uv=0.64, gamma_z=0.33, dust_mode="smc"
    )
    chi2_sm, _, _ = p2.compute_chi2_and_whiten_residuals(
        dsext, pred_test, asym_errors=True, sigma_cv_frac=cv_sph["sigma_cv_frac"]
    )
    chi2_ch, _, _ = compute_chi2_general_blockcv(
        dsext, pred_test, cv_sph["sigma_cv_frac"], corr_rank1, asym_errors=True
    )
    chol_vs_sm_diff = abs(chi2_ch - chi2_sm)
    assert chol_vs_sm_diff < 1e-12, f"Cholesky vs SM mismatch: {chol_vs_sm_diff}"

    # Load Grid #8 seeds from saved CSV
    _, ms_grid = rgm.build_grids()
    hmf_col = [_hmf_table_for(1.0, float(ms), z_list, growth_map) for ms in ms_grid]
    seeds_col: list[list[np.ndarray]] = [[] for _ in ms_grid]
    global_min_row: dict[str, Any] | None = None
    grid_csv_kp1_chi2: dict[float, float] = {}
    with (RESULTS_DIR / "grid_d16soap_ext_b21_d24_blockcv_zevol.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if global_min_row is None or float(r["chi2_total"]) < float(global_min_row["chi2_total"]):
                global_min_row = r
            if abs(float(r["kp"]) - 1.0) < 1e-6:
                j = int(np.argmin(np.abs(ms_grid - float(r["ms"]))))
                grid_csv_kp1_chi2[float(ms_grid[j])] = float(r["chi2_total"])
                seeds_col[j].append(
                    np.array(
                        [
                            float(r["eta_star"]),
                            float(r["alpha_star"]),
                            float(r["M_turn"]),
                            float(r["sigma_uv"]),
                            float(r["gamma_z"]),
                        ]
                    )
                )
    assert global_min_row is not None
    hmf_gmin = _hmf_table_for(
        float(global_min_row["kp"]), float(global_min_row["ms"]), z_list, growth_map
    )
    seed_gmin = np.array(
        [
            float(global_min_row["eta_star"]),
            float(global_min_row["alpha_star"]),
            float(global_min_row["M_turn"]),
            float(global_min_row["sigma_uv"]),
            float(global_min_row["gamma_z"]),
        ]
    )
    j_15 = int(np.argmin(np.abs(ms_grid - 1.5)))
    j_ns = int(np.argmin(np.abs(ms_grid - p2.NS)))

    def run_variant(sig_vec: np.ndarray, corr_map: dict[float, np.ndarray]) -> dict[str, Any]:
        fit_pl = fit_galaxy_params_general_cv(
            dsext,
            hmf_pl,
            sigma_cv_frac=sig_vec,
            corr_by_z=corr_map,
            extra_seeds=[np.array([-1.0, 0.38, 9.60, 0.64, 0.30])],
            max_nfev=600,
        )
        fit_gmin = fit_galaxy_params_general_cv(
            dsext,
            hmf_gmin,
            sigma_cv_frac=sig_vec,
            corr_by_z=corr_map,
            extra_seeds=[seed_gmin],
            max_nfev=600,
        )
        col_fits = []
        for j, hmf_j in enumerate(hmf_col):
            extra = list(seeds_col[j]) + ([col_fits[-1]["theta"]] if col_fits else [])
            col_fits.append(
                fit_galaxy_params_general_cv(
                    dsext,
                    hmf_j,
                    sigma_cv_frac=sig_vec,
                    corr_by_z=corr_map,
                    extra_seeds=extra,
                    max_nfev=450,
                )
            )
        col_chi2 = np.array([f["chi2_total"] for f in col_fits], dtype=float)
        for j in range(len(ms_grid) - 1, -1, -1):
            nbrs = []
            if j > 0:
                nbrs.append(col_fits[j - 1]["theta"])
            if j + 1 < len(ms_grid):
                nbrs.append(col_fits[j + 1]["theta"])
            fit_p = fit_galaxy_params_general_cv(
                dsext,
                hmf_col[j],
                sigma_cv_frac=sig_vec,
                corr_by_z=corr_map,
                extra_seeds=nbrs,
                max_nfev=350,
            )
            if fit_p["chi2_total"] < col_fits[j]["chi2_total"]:
                col_fits[j] = fit_p
                col_chi2[j] = fit_p["chi2_total"]

        hits = [f["hit_boundary"] for f in col_fits if f["hit_boundary"] != "none"]
        return {
            "chi2_PL": float(fit_pl["chi2_total"]),
            "chi2_PL_col_ns": float(col_chi2[j_ns]),
            "chi2_gmin_node": float(fit_gmin["chi2_total"]),
            "chi2_BT1": float(col_chi2[j_15]),
            "dchi2_BT1_vs_PL": float(col_chi2[j_15] - fit_pl["chi2_total"]),
            "chi2_col_min": float(np.min(col_chi2)),
            "ms_col_min": float(ms_grid[int(np.argmin(col_chi2))]),
            "n_col_hits": int(len(hits)),
            "limits_vs_PL": _extract_col_limits(ms_grid, col_chi2, float(fit_pl["chi2_total"])),
            "limits_vs_gmin_node": _extract_col_limits(
                ms_grid, col_chi2, float(fit_gmin["chi2_total"])
            ),
            "col_chi2": [float(x) for x in col_chi2],
        }

    # Verify direct evaluation at all 30 Grid #8 CSV kp=1.0 rows matches < 1e-12
    direct_eval_diffs = []
    for j, hmf_j in enumerate(hmf_col):
        th = seeds_col[j][0]
        pred_j = p2.predict_dataset_lf(
            dsext, hmf_j, float(th[0]), float(th[1]), float(th[2]),
            sigma_uv=float(th[3]), gamma_z=float(th[4]), dust_mode="smc",
        )
        c_data, _, _ = compute_chi2_general_blockcv(
            dsext, pred_j, cv_sph["sigma_cv_frac"], corr_rank1, asym_errors=True
        )
        c_tot = c_data + ((float(th[3]) - 0.55) / 0.20) ** 2 + (float(th[4]) / 1.5) ** 2
        direct_eval_diffs.append(abs(c_tot - grid_csv_kp1_chi2[float(ms_grid[j])]))
    direct_eval_max_diff = float(max(direct_eval_diffs))
    assert direct_eval_max_diff < 1e-12, f"Direct eval mismatch vs CSV: {direct_eval_max_diff}"

    variants = {
        "baseline_rank1_sph": run_variant(cv_sph["sigma_cv_frac"], corr_rank1),
        "21cmcu_pb_nested_unclipped": run_variant(sig_pb_unclipped, corr_nested),
        "21cmcu_pb_nested_clipped": run_variant(sig_pb_clipped, corr_nested),
        "21cmcu_pb_disjoint_unclipped": run_variant(sig_pb_unclipped, corr_disjoint),
    }

    # Verify baseline optimization is at least as good as Grid #8 CSV at every kp=1.0 node
    base_col = variants["baseline_rank1_sph"]["col_chi2"]
    max_worse = float(
        max(base_col[j] - grid_csv_kp1_chi2[float(ms_grid[j])] for j in range(len(ms_grid)))
    )
    max_better = float(
        max(grid_csv_kp1_chi2[float(ms_grid[j])] - base_col[j] for j in range(len(ms_grid)))
    )
    assert max_worse < 1e-4, f"Baseline worse than Grid #8 CSV: {max_worse}"

    out = {
        "chol_vs_sm_rank1_diff": float(chol_vs_sm_diff),
        "direct_eval_vs_grid8_csv_max_diff": direct_eval_max_diff,
        "baseline_max_worse_than_csv": max_worse,
        "baseline_max_better_than_csv": max_better,
        "grid8_csv_gmin_chi2": float(global_min_row["chi2_total"]),
        "comparison_table": comparison_table,
        "variants": {
            k: {kk: vv for kk, vv in v.items() if kk != "col_chi2"} for k, v in variants.items()
        },
        "elapsed_s": round(time.time() - t0, 3),
    }
    out_path = RESULTS_DIR / "cv_21cmcu_impact_20261128.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
