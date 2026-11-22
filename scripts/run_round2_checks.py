"""Targeted Round-2 referee checks for Track D:
1. HMF 10.56% fractional floor added in quadrature along k_p = 1.0 h/Mpc (Grid #8 setup).
2. V2_WIDE_BOUNDS re-optimization along k_p = 1.0 h/Mpc + PL/global-min (Grid #8 setup) + CSV hit audit.
3. SOAP/T10 = 0.933524 bias rescaling impact on 6-bin chi2_b and z=10.6 b(z) in clustering_predictions.json.
"""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

import datasets as ds_mod
import model as v1
import physics_v2 as p2
import run_grids_and_mcmc as rgm

HERE = Path(__file__).resolve().parent


def _hmf_table_for(kp: float | None, ms: float | None, z_list: list[float], growth_map: dict[float, float]) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    if kp is None:
        k, P = v1.get_base_pl_spectrum()
    else:
        assert ms is not None
        k, P = v1.bt_power_spectrum(kp, ms, norm="As_fixed")
    sig0, dlns = v1.sigma_and_slope(p2.M_GRID, k, P, h=p2.H, om0=p2.OM0)
    out = {}
    for zv in z_list:
        dn = p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, sig0, dlns, hmf="despali16_soapcal", D_z=growth_map[zv])
        out[zv] = (dn, np.log(np.maximum(dn, 1e-300)))
    return out


def _extract_col_limits(ms_grid: np.ndarray, col: np.ndarray, chi2_ref: float) -> dict[str, str]:
    j_ns = int(np.argmin(np.abs(ms_grid - p2.NS)))
    out = {}
    for label, dchi2 in [("ms_max_vs_ref_2D_95", 5.99146), ("ms_max_vs_ref_1D_95", 3.84146), ("ms_max_vs_ref_1D_onesided", 2.70554)]:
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
    scv = p2.compute_survey_cv_template(dsext)["sigma_cv_frac"]
    z_list = list(dsext["unique_z"])
    growth_map = {zv: v1.growth_factor(zv, om0=p2.OM0) for zv in z_list}

    _, ms_grid = rgm.build_grids()
    hmf_pl = _hmf_table_for(None, None, z_list, growth_map)
    hmf_col = [_hmf_table_for(1.0, float(ms), z_list, growth_map) for ms in ms_grid]

    # Seed from Grid #8 CSV along k_p = 1.0 (plus global min)
    seeds_col: list[list[np.ndarray]] = [[] for _ in ms_grid]
    global_min_row: dict[str, Any] | None = None
    park_hit_counts: dict[str, int] = {}
    total_rows = 0
    total_hits = 0
    with (HERE / "grid_d16soap_ext_b21_d24_blockcv_zevol.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            total_rows += 1
            hb = r["hit_boundary"]
            if hb != "none":
                total_hits += 1
            park_hit_counts[hb] = park_hit_counts.get(hb, 0) + 1
            if global_min_row is None or float(r["chi2_total"]) < float(global_min_row["chi2_total"]):
                global_min_row = r
            if abs(float(r["kp"]) - 1.0) < 1e-6:
                j = int(np.argmin(np.abs(ms_grid - float(r["ms"]))))
                seeds_col[j].append(
                    np.array([float(r["eta_star"]), float(r["alpha_star"]), float(r["M_turn"]), float(r["sigma_uv"]), float(r["gamma_z"])])
                )

    assert global_min_row is not None
    hmf_gmin = _hmf_table_for(float(global_min_row["kp"]), float(global_min_row["ms"]), z_list, growth_map)
    seed_gmin = np.array([
        float(global_min_row["eta_star"]),
        float(global_min_row["alpha_star"]),
        float(global_min_row["M_turn"]),
        float(global_min_row["sigma_uv"]),
        float(global_min_row["gamma_z"]),
    ])

    def run_kp1_sweep(ds_use: dict[str, Any], bounds: dict[str, tuple[float, float]]) -> dict[str, Any]:
        fit_pl = p2.fit_galaxy_params_v2(
            ds_use, hmf_pl, param_bounds=bounds,
            fit_sigma_uv=True, sigma_uv_bounds=(0.05, 1.20), sigma_uv_prior=(0.55, 0.20),
            fit_gamma_z=True, gamma_z_bounds=(-3.5, 3.5), gamma_z_prior=(0.0, 1.5),
            dust_mode="smc", asym_errors=True, sigma_cv_frac=scv,
            extra_seeds=[np.array([-1.25, 0.55, 9.40, 0.60, 0.30])], max_nfev=600,
        )
        fit_gmin = p2.fit_galaxy_params_v2(
            ds_use, hmf_gmin, param_bounds=bounds,
            fit_sigma_uv=True, sigma_uv_bounds=(0.05, 1.20), sigma_uv_prior=(0.55, 0.20),
            fit_gamma_z=True, gamma_z_bounds=(-3.5, 3.5), gamma_z_prior=(0.0, 1.5),
            dust_mode="smc", asym_errors=True, sigma_cv_frac=scv,
            extra_seeds=[seed_gmin], max_nfev=600,
        )
        col_fits = []
        for j, hmf_j in enumerate(hmf_col):
            extra = list(seeds_col[j]) + ([col_fits[-1]["theta"]] if col_fits else [])
            fit_j = p2.fit_galaxy_params_v2(
                ds_use, hmf_j, param_bounds=bounds,
                fit_sigma_uv=True, sigma_uv_bounds=(0.05, 1.20), sigma_uv_prior=(0.55, 0.20),
                fit_gamma_z=True, gamma_z_bounds=(-3.5, 3.5), gamma_z_prior=(0.0, 1.5),
                dust_mode="smc", asym_errors=True, sigma_cv_frac=scv,
                extra_seeds=extra, max_nfev=450,
            )
            col_fits.append(fit_j)
        col_chi2 = np.array([f["chi2_total"] for f in col_fits], dtype=float)
        # Forward/backward neighbor polish along ms column
        for j in range(len(ms_grid) - 1, -1, -1):
            nbrs = []
            if j > 0:
                nbrs.append(col_fits[j - 1]["theta"])
            if j + 1 < len(ms_grid):
                nbrs.append(col_fits[j + 1]["theta"])
            fit_p = p2.fit_galaxy_params_v2(
                ds_use, hmf_col[j], param_bounds=bounds,
                fit_sigma_uv=True, sigma_uv_bounds=(0.05, 1.20), sigma_uv_prior=(0.55, 0.20),
                fit_gamma_z=True, gamma_z_bounds=(-3.5, 3.5), gamma_z_prior=(0.0, 1.5),
                dust_mode="smc", asym_errors=True, sigma_cv_frac=scv,
                extra_seeds=nbrs, max_nfev=350,
            )
            if fit_p["chi2_total"] < col_fits[j]["chi2_total"]:
                col_fits[j] = fit_p
                col_chi2[j] = fit_p["chi2_total"]

        hits = [f["hit_boundary"] for f in col_fits if f["hit_boundary"] != "none"]
        j_15 = int(np.argmin(np.abs(ms_grid - 1.5)))
        return {
            "chi2_PL": float(fit_pl["chi2_total"]),
            "chi2_gmin_node": float(fit_gmin["chi2_total"]),
            "chi2_BT1": float(col_chi2[j_15]),
            "dchi2_BT1_vs_PL": float(col_chi2[j_15] - fit_pl["chi2_total"]),
            "n_col_hits": int(len(hits)),
            "col_hit_details": hits,
            "limits_vs_PL": _extract_col_limits(ms_grid, col_chi2, float(fit_pl["chi2_total"])),
            "limits_vs_gmin_node": _extract_col_limits(ms_grid, col_chi2, float(fit_gmin["chi2_total"])),
        }

    # 1. Baseline Grid #8 kp=1 check + HMF 10.56% floor in quadrature
    ds_hmf = copy.copy(dsext)
    hmf_floor_frac = 0.1056
    ds_hmf["sigma_plus"] = np.sqrt(dsext["sigma_plus"] ** 2 + (hmf_floor_frac * dsext["phi"]) ** 2)
    ds_hmf["sigma_minus"] = np.sqrt(dsext["sigma_minus"] ** 2 + (hmf_floor_frac * dsext["phi"]) ** 2)
    ds_hmf["sigma"] = 0.5 * (ds_hmf["sigma_plus"] + ds_hmf["sigma_minus"])

    hmf_floor_res = run_kp1_sweep(ds_hmf, p2.V2_PARK_BOUNDS)
    wide_bounds_res = run_kp1_sweep(dsext, p2.V2_WIDE_BOUNDS)

    # 3. SOAP/T10 = 0.933524 bias rescaling on clustering_predictions.json
    cpred = json.loads((HERE / "clustering_predictions.json").read_text())
    rchecks = json.loads((HERE / "referee_checks_20261122.json").read_text())
    soap_over_t10 = float(rchecks["soap_large_scale_bias_vs_t10"]["median_sim_over_t10"])

    bias_rescaled: dict[str, Any] = {"soap_over_t10_median": soap_over_t10, "landmarks": {}, "posteriors": {}}
    for l_name in ("PL", "BT1", "BT1_ms2", "BT10"):
        lm = cpred["landmarks"][l_name]
        rows = lm["rows"]
        chi2_orig = float(lm["chi2_b_dalmasso"])
        chi2_cal = float(sum(((r["b_pred_T10_sig8pl"] * soap_over_t10 - r["b_obs_p18"]) / r["b_err_p18"]) ** 2 for r in rows))
        z106 = rows[-1]
        bias_rescaled["landmarks"][l_name] = {
            "chi2_b_T10": chi2_orig,
            "chi2_b_SOAPcal": chi2_cal,
            "b_z10p6_T10": float(z106["b_pred_T10_sig8pl"]),
            "b_z10p6_SOAPcal": float(z106["b_pred_T10_sig8pl"] * soap_over_t10),
        }
    for ch_name in ("34pt_v2", "ext_z6to125", "ext_blockcv_zevol"):
        bins = cpred["posteriors"][ch_name]
        chi2_orig = float(cpred["posterior_chi2_b"][ch_name])
        chi2_cal = float(sum(((b["b_pred_q50"] * soap_over_t10 - b["b_obs_p18"]) / b["b_err_p18"]) ** 2 for b in bins))
        z106 = bins[-1]
        bias_rescaled["posteriors"][ch_name] = {
            "chi2_b_T10": chi2_orig,
            "chi2_b_SOAPcal": chi2_cal,
            "b_z10p6_T10_q16_50_84": [float(z106["b_pred_q16"]), float(z106["b_pred_q50"]), float(z106["b_pred_q84"])],
            "b_z10p6_SOAPcal_q16_50_84": [
                float(z106["b_pred_q16"] * soap_over_t10),
                float(z106["b_pred_q50"] * soap_over_t10),
                float(z106["b_pred_q84"] * soap_over_t10),
            ],
        }

    out = {
        "grid8_csv_boundary_audit": {
            "total_rows": total_rows,
            "total_hits": total_hits,
            "hit_fraction": total_hits / max(total_rows, 1),
            "counts_by_type": park_hit_counts,
        },
        "hmf_10p56_floor_kp1": hmf_floor_res,
        "wide_bounds_kp1": wide_bounds_res,
        "soap_t10_bias_rescaling": bias_rescaled,
        "elapsed_s": time.time() - t0,
    }
    out_path = HERE / "referee_checks_round2_20261122.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
