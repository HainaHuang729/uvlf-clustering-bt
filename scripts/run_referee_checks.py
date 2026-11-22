"""Run matched BlockCV+gamma_z grid, fixed-thinning 34pt_v2 MCMC, and referee checks."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import glob
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

import datasets as ds_mod
import model as v1
import physics_v2 as p2
import run_grids_and_mcmc as rgm

HERE = Path(__file__).resolve().parent
BIGBOX_BIAS_DIR = (
    p2.PAPER_ROOT / "output/bigbox-m200m-campaign-20261121/measurements/bias"
)


def _convert_dataset_to_planck18(ds: dict[str, Any], name: str) -> dict[str, Any]:
    """Convert any legacy (h=0.70, Om=0.30) points inside ds (z <= 10 for 42pt) to Planck 2018."""
    rows: list[dict[str, Any]] = []
    for i in range(ds["n_pts"]):
        zv = float(ds["z"][i])
        muv = float(ds["MUV"][i])
        phi = float(ds["phi"][i])
        sm = float(ds["sigma_minus"][i])
        sp = float(ds["sigma_plus"][i])
        src = str(ds["source_id"][i])
        # Legacy uvlf_34 points at z <= 10 are in (0.70, 0.30); Donnan+24 z >= 11 in 42pt are already Planck18
        if zv <= 10.05:
            m_arr, p_arr, sm_arr, sp_arr = ds_mod.convert_lf_cosmology(
                zv, np.array([muv]), np.array([phi]), np.array([sm]), np.array([sp])
            )
            muv, phi, sm, sp = float(m_arr[0]), float(p_arr[0]), float(sm_arr[0]), float(sp_arr[0])
        rows.append(
            {
                "z": zv,
                "MUV": muv,
                "width": float(ds["width"][i]),
                "phi": phi,
                "sigma_minus": sm,
                "sigma_plus": sp,
                "area_arcmin2": float(ds["area_arcmin2"][i]),
                "source_id": src,
            }
        )
    return ds_mod._pack_dataset(rows, name)


def _run_matched_blockcv_zevol_grid(
    hmf_cache: dict[str, Any], ds_map: dict[str, dict[str, Any]], cv_map: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Run the 8th 31x30 grid: d16soap_ext_b21_d24_blockcv_zevol (matching fiducial MCMC)."""
    t0 = time.time()
    name = "d16soap_ext_b21_d24_blockcv_zevol"
    ds = ds_map["uvlf_ext_b21_d24"]
    scv_pack = cv_map["uvlf_ext_b21_d24"]
    scv = scv_pack["sigma_cv_frac"]
    cfg = {
        "name": name,
        "ds": "uvlf_ext_b21_d24",
        "hmf": "despali16_soapcal",
        "bounds": p2.V2_PARK_BOUNDS,
        "fit_sigma_uv": True,
        "sigma_uv_bounds": (0.05, 1.20),
        "sigma_uv_prior": (0.55, 0.20),
        "fit_gamma_z": True,
        "gamma_z_bounds": (-3.5, 3.5),
        "gamma_z_prior": (0.0, 1.5),
        "dust_mode": "smc",
        "asym_errors": True,
        "block_cv": True,
    }
    kp_grid = hmf_cache["kp_grid"]
    ms_grid = hmf_cache["ms_grid"]
    n_kp, n_ms = len(kp_grid), len(ms_grid)
    j_ns = int(np.argmin(np.abs(ms_grid - p2.NS)))
    hmf_name = "despali16_soapcal"

    pl_hmf_sub = {zv: hmf_cache["pl"]["hmfs"][hmf_name][zv] for zv in ds["unique_z"]}
    fit_pl = p2.fit_galaxy_params_v2(
        ds,
        pl_hmf_sub,
        param_bounds=cfg["bounds"],
        fit_sigma_uv=True,
        sigma_uv_bounds=cfg["sigma_uv_bounds"],
        sigma_uv_prior=cfg["sigma_uv_prior"],
        fit_gamma_z=True,
        gamma_z_bounds=cfg["gamma_z_bounds"],
        gamma_z_prior=cfg["gamma_z_prior"],
        dust_mode="smc",
        asym_errors=True,
        sigma_cv_frac=scv,
        extra_seeds=[np.array([-1.25, 0.55, 9.40, 0.60, 0.30])],
        max_nfev=800,
    )

    tasks = []
    for i in range(n_kp):
        for j in range(n_ms):
            cell_hmf = {zv: hmf_cache["grid"][i][j]["hmfs"][hmf_name][zv] for zv in ds["unique_z"]}
            tasks.append((i, j, cell_hmf, ds, cfg, scv_pack, [fit_pl["theta"]], False))

    res_mat: list[list[dict[str, Any] | None]] = [[None for _ in range(n_ms)] for _ in range(n_kp)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, j, res in pool.map(rgm._grid_fit_worker, tasks, chunksize=16):
            res_mat[i][j] = res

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
        with ProcessPoolExecutor(max_workers=8) as pool:
            for i, j, res in pool.map(rgm._grid_fit_worker, polish_tasks, chunksize=8):
                if res["chi2_total"] < res_mat[i][j]["chi2_total"]:
                    res_mat[i][j] = res

    best_pl = min([fit_pl] + [res_mat[i][j_ns] for i in range(n_kp)], key=lambda d: d["chi2_total"])
    for i in range(n_kp):
        res_mat[i][j_ns] = dict(best_pl)

    chi2_mat = np.array([[res_mat[i][j]["chi2_total"] for j in range(n_ms)] for i in range(n_kp)], dtype=float)
    chi2_pl = float(best_pl["chi2_total"])
    chi2_min = float(np.min(chi2_mat))
    min_idx = np.unravel_index(int(np.argmin(chi2_mat)), chi2_mat.shape)

    grid_rows = []
    for i, kp in enumerate(kp_grid):
        for j, ms in enumerate(ms_grid):
            r = res_mat[i][j]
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
            }
            for zv, cz in r["per_z_chi2"].items():
                row_d[f"chi2_z{str(zv).replace('.', 'p')}"] = cz
            grid_rows.append(row_d)

    with (HERE / f"grid_{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
        w.writeheader()
        w.writerows(grid_rows)

    u_pl_2d95 = rgm._extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_pl, 5.99146)
    u_pl_1d95 = rgm._extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_pl, 3.84146)
    u_pl_1d95_onesided = rgm._extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_pl, 2.70554)
    u_min_2d95 = rgm._extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_min, 5.99146)

    i_kp1 = int(np.argmin(np.abs(kp_grid - 1.0)))
    i_kp2 = int(np.argmin(np.abs(kp_grid - 2.0)))
    j_ms15 = int(np.argmin(np.abs(ms_grid - 1.5)))
    j_ms20 = int(np.argmin(np.abs(ms_grid - 2.0)))

    excl = {}
    for idx_lm, kp_lm in enumerate(rgm.LANDMARK_KPS):
        excl[str(kp_lm)] = {
            "ms_max_vs_PL_2D_95": u_pl_2d95[idx_lm],
            "ms_max_vs_PL_1D_95": u_pl_1d95[idx_lm],
            "ms_max_vs_PL_1D_95_onesided": u_pl_1d95_onesided[idx_lm],
            "ms_max_vs_min_2D_95": u_min_2d95[idx_lm],
        }

    print(
        f"[Grid 8] {name} chi2_PL={chi2_pl:.2f} chi2_min={chi2_min:.2f}@({kp_grid[min_idx[0]]:.2f},{ms_grid[min_idx[1]]:.3f}) "
        f"ms95@1={excl['1.0']} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return {
        "name": name,
        "n_pts": ds["n_pts"],
        "chi2_PL": chi2_pl,
        "chi2_PL_data": float(best_pl["chi2_data"]),
        "chi2_min": chi2_min,
        "kp_min": float(kp_grid[min_idx[0]]),
        "ms_min": float(ms_grid[min_idx[1]]),
        "dchi2_BT1_vs_PL": float(chi2_mat[i_kp1, j_ms15] - chi2_pl),
        "chi2_kp1_ms20": float(chi2_mat[i_kp1, j_ms20]),
        "excl": excl,
        "elapsed_s": time.time() - t0,
    }


def _compute_soap_bias_vs_t10() -> dict[str, Any]:
    """Compare direct SOAP large-scale bias measurements (128/256 PL, z>=1.9, N>=20) to Tinker+10."""
    k_pl, P_pl = v1.get_base_pl_spectrum()
    files = [
        f
        for f in sorted(glob.glob(str(BIGBOX_BIAS_DIR / "*_PL_*.csv")))
        if "_25_PL_" not in f
    ]
    rows_out = []
    seen: set[tuple[int, int, float]] = set()
    for fn in files:
        with open(fn, newline="") as f:
            for r in csv.DictReader(f):
                z = float(r["redshift"])
                nh = int(r["N_halos"])
                if z >= 1.9 and nh >= 20 and r.get("window") == "large_scale":
                    box = int(r["box_hMpc"])
                    snap = int(r["snap"])
                    m_med_h = float(r["mass_median"])
                    key = (box, snap, round(np.log10(float(r["mass_lo"])), 2))
                    if key in seen:
                        continue
                    seen.add(key)
                    m_phys = m_med_h / p2.H
                    sig0, _ = v1.sigma_and_slope(np.array([m_phys]), k_pl, P_pl, h=p2.H, om0=p2.OM0)
                    nu = float(p2.DELTA_C / (sig0[0] * v1.growth_factor(z, om0=p2.OM0)))
                    bt10 = float(v1.halo_bias_tinker10_200m(np.array([nu]))[0])
                    bsim = float(r["bias"])
                    rows_out.append({"box": box, "z": z, "nu": nu, "N_halos": nh, "b_sim": bsim, "b_t10": bt10, "ratio": bsim / bt10})
    ratios = np.array([x["ratio"] for x in rows_out], dtype=float)
    assert len(ratios) > 0, "No SOAP PL large_scale bias rows matched filter!"
    return {
        "n_bins": int(len(ratios)),
        "median_sim_over_t10": float(np.median(ratios)),
        "p16_sim_over_t10": float(np.percentile(ratios, 16)),
        "p84_sim_over_t10": float(np.percentile(ratios, 84)),
        "min_ratio_high_nu": min(rows_out, key=lambda x: x["ratio"]),
        "max_ratio": max(rows_out, key=lambda x: x["ratio"]),
    }


def _load_existing_grid8(kp_grid: np.ndarray, ms_grid: np.ndarray) -> dict[str, Any]:
    """Reconstruct grid8 summary dict from just-written grid_d16soap_ext_b21_d24_blockcv_zevol.csv."""
    name = "d16soap_ext_b21_d24_blockcv_zevol"
    with (HERE / f"grid_{name}.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    n_kp, n_ms = len(kp_grid), len(ms_grid)
    j_ns = int(np.argmin(np.abs(ms_grid - p2.NS)))
    idx_map = {(round(float(r["kp"]), 8), round(float(r["ms"]), 8)): r for r in rows}
    chi2_mat = np.array(
        [[float(idx_map[(round(float(kp), 8), round(float(ms), 8))]["chi2_total"]) for ms in ms_grid] for kp in kp_grid],
        dtype=float,
    )
    pl_row = idx_map[(round(float(kp_grid[0]), 8), round(float(ms_grid[j_ns]), 8))]
    chi2_pl = float(pl_row["chi2_total"])
    chi2_pl_data = float(pl_row["chi2_data"])
    chi2_min = float(np.min(chi2_mat))
    min_idx = np.unravel_index(int(np.argmin(chi2_mat)), chi2_mat.shape)
    u_pl_2d95 = rgm._extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_pl, 5.99146)
    u_pl_1d95 = rgm._extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_pl, 3.84146)
    u_pl_1d95_onesided = rgm._extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_pl, 2.70554)
    u_min_2d95 = rgm._extract_contour_ms(kp_grid, ms_grid, chi2_mat, chi2_min, 5.99146)
    i_kp1 = int(np.argmin(np.abs(kp_grid - 1.0)))
    j_ms15 = int(np.argmin(np.abs(ms_grid - 1.5)))
    j_ms20 = int(np.argmin(np.abs(ms_grid - 2.0)))
    excl = {
        str(kp_lm): {
            "ms_max_vs_PL_2D_95": u_pl_2d95[idx_lm],
            "ms_max_vs_PL_1D_95": u_pl_1d95[idx_lm],
            "ms_max_vs_PL_1D_95_onesided": u_pl_1d95_onesided[idx_lm],
            "ms_max_vs_min_2D_95": u_min_2d95[idx_lm],
        }
        for idx_lm, kp_lm in enumerate(rgm.LANDMARK_KPS)
    }
    return {
        "name": name,
        "n_pts": 48,
        "chi2_PL": chi2_pl,
        "chi2_PL_data": chi2_pl_data,
        "chi2_min": chi2_min,
        "kp_min": float(kp_grid[min_idx[0]]),
        "ms_min": float(ms_grid[min_idx[1]]),
        "dchi2_BT1_vs_PL": float(chi2_mat[i_kp1, j_ms15] - chi2_pl),
        "chi2_kp1_ms20": float(chi2_mat[i_kp1, j_ms20]),
        "excl": excl,
        "elapsed_s": 0.0,
    }


def main() -> None:
    import sys
    reuse_heavy = "--reuse-34-grid8" in sys.argv
    t0 = time.time()
    ds34 = ds_mod.load_uvlf_34_legacy()
    ds42 = ds_mod.build_uvlf_42_z125()
    dsext = ds_mod.build_uvlf_ext_b21_d24()
    ds34_p18 = _convert_dataset_to_planck18(ds34, "uvlf_34_p18")
    ds42_p18 = _convert_dataset_to_planck18(ds42, "uvlf_42_p18")

    ds_map = {"uvlf_34": ds34, "uvlf_42_z125": ds42, "uvlf_ext_b21_d24": dsext}
    cv_map = {k: p2.compute_survey_cv_template(v) for k, v in ds_map.items()}
    scv_ext = cv_map["uvlf_ext_b21_d24"]["sigma_cv_frac"]

    kp_grid, ms_grid = rgm.build_grids()
    if reuse_heavy:
        grid8 = _load_existing_grid8(kp_grid, ms_grid)
        print(f"[Reuse Grid 8] chi2_PL={grid8['chi2_PL']:.2f} ms95@1={grid8['excl']['1.0']}", flush=True)
    else:
        all_z = sorted({zv for ds in ds_map.values() for zv in ds["unique_z"]})
        hmf_cache = rgm.build_hmf_cache_grid(kp_grid, ms_grid, all_z)

        # 1. Re-run 34pt_v2 MCMC cleanly with fixed uniform thinning and update mcmc_summary.json
        grid_out = json.loads((HERE / "summary_grids.json").read_text())
        c_34 = grid_out["configs"]["d16soap_34pt_sigprior"]["PL_params"]
        hmf_tbl_34 = rgm._verify_and_prepare_hmf_table(hmf_cache, ds_map)
        res_34 = rgm.run_mcmc_chain(
            "34pt_v2",
            hmf_tbl=hmf_tbl_34,
            ds=ds34,
            sig_prior=(0.55, 0.20),
            gam_prior=None,
            dust_mode="none",
            asym_errors=False,
            sigma_cv_frac=None,
            seed_center=np.array([np.log10(3.0), 1.1, c_34["eta_star"], c_34["alpha_star"], c_34["M_turn"], c_34["sigma_uv"]]),
            seed_int=101,
        )
        mcmc_summary = json.loads((HERE / "mcmc_summary.json").read_text())
        max_tau_34 = max(v["tau_int"] for v in res_34["param_stats"].values())
        res_34["max_tau"] = float(max_tau_34)
        res_34["min_nsteps_over_tau"] = float(res_34["n_steps"] / max_tau_34)
        mcmc_summary["34pt_v2"] = {k: v for k, v in res_34.items() if k != "samples_thin"}
        (HERE / "mcmc_summary.json").write_text(json.dumps(mcmc_summary, indent=2))

        # 2. Run 8th matched grid (Block CV + gamma_z)
        grid8 = _run_matched_blockcv_zevol_grid(hmf_cache, ds_map, cv_map)

    # 3. Landmark checks for cosmology homogenization, dust under BlockCV+zevol, wide bounds, & high-z-only BlockCV
    def _eval_pts(ds_o, scv_o, *, dust="smc", fit_gz=False, asym=True, bounds=p2.V2_PARK_BOUNDS):
        res = {}
        for tag, (kp, ms) in [("PL", (1.0, p2.NS)), ("BT1", (1.0, 1.5)), ("kp1_ms20", (1.0, 2.0)), ("kp2_ms20", (2.0, 2.0))]:
            k, P = v1.bt_power_spectrum(kp, ms, norm="As_fixed")
            sig0, dlns = v1.sigma_and_slope(p2.M_GRID, k, P, h=p2.H, om0=p2.OM0)
            hmf_z = {
                zv: (lambda dn: (dn, np.log(np.maximum(dn, 1e-300))))(
                    p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, sig0, dlns, hmf="despali16_soapcal")
                )
                for zv in ds_o["unique_z"]
            }
            fit = p2.fit_galaxy_params_v2(
                ds_o, hmf_z, param_bounds=bounds, fit_sigma_uv=True, sigma_uv_bounds=(0.05, 1.20),
                sigma_uv_prior=(0.55, 0.20), fit_gamma_z=fit_gz, gamma_z_bounds=(-3.5, 3.5),
                gamma_z_prior=(0.0, 1.5) if fit_gz else None, dust_mode=dust, asym_errors=asym,
                sigma_cv_frac=scv_o, max_nfev=600
            )
            res[tag] = {
                "chi2_total": fit["chi2_total"],
                "chi2_data": fit["chi2_data"],
                "alpha_star": fit["alpha_star"],
                "sigma_uv": fit["sigma_uv"],
                "gamma_z": fit["gamma_z"],
                "hit": fit["hit_boundary"],
            }
        return res

    # Homogenized Planck-18 checks for 34pt and 42pt
    cosmo_check = {
        "34pt_legacy": _eval_pts(ds34, None, dust="none", fit_gz=False, asym=False),
        "34pt_planck18": _eval_pts(ds34_p18, None, dust="none", fit_gz=False, asym=False),
        "42pt_mixed": _eval_pts(ds42, None, dust="none", fit_gz=False, asym=True),
        "42pt_planck18": _eval_pts(ds42_p18, None, dust="none", fit_gz=False, asym=True),
    }

    # Dust + wide bounds ablation under Block CV + gamma_z
    dust_bcv_gz = {
        "none_park": _eval_pts(dsext, scv_ext, dust="none", fit_gz=True),
        "smc_park": _eval_pts(dsext, scv_ext, dust="smc", fit_gz=True),
        "meurer_park": _eval_pts(dsext, scv_ext, dust="meurer", fit_gz=True),
        "smc_wide": _eval_pts(dsext, scv_ext, dust="smc", fit_gz=True, bounds=p2.V2_WIDE_BOUNDS),
        "meurer_wide": _eval_pts(dsext, scv_ext, dust="meurer", fit_gz=True, bounds=p2.V2_WIDE_BOUNDS),
    }

    # Block CV only on z >= 9 (Donnan+24), stat only on z <= 8 (Bouwens+21)
    scv_highz_only = np.where(dsext["z"] >= 9.0, scv_ext, 0.0)
    bcv_highz_check = _eval_pts(dsext, scv_highz_only, dust="smc", fit_gz=True)

    # 4. SOAP large-scale bias vs Tinker10 + radiation growth & Lya scale checks
    soap_t10 = _compute_soap_bias_vs_t10()
    k_pl, P_pl = v1.get_base_pl_spectrum()
    i_k4 = int(np.argmin(np.abs(k_pl - 4.0)))
    lya_and_s8 = {}
    for tag, (kp, ms) in [("PL", (1.0, p2.NS)), ("34pt_limit_kp1", (1.0, 1.401)), ("BT1", (1.0, 1.5)), ("ext_nocv_limit_kp1", (1.0, 1.860)), ("bcv_limit_kp1", (1.0, 2.325)), ("BT10", (10.0, 1.5)), ("corner_05_40", (0.5, 4.0))]:
        k, P = v1.bt_power_spectrum(kp, ms, norm="As_fixed")
        sig8_e = float(np.sqrt(v1.top_hat_variance(8.0, k, P)[0]))
        s0, dlns = v1.sigma_and_slope(np.array([1e10]), k, P, h=p2.H, om0=p2.OM0)
        lya_and_s8[tag] = {
            "sig8_eff": sig8_e,
            "P_over_PL_k4": float(P[i_k4] / P_pl[i_k4]),
            "neff_plus_3_1e10": float(-6.0 * dlns[0]),
            "sigma0_1e10_over_PL": float(s0[0] / v1.sigma_and_slope(np.array([1e10]), k_pl, P_pl, h=p2.H, om0=p2.OM0)[0][0]),
        }

    # Exact D(z) comparison with vs without radiation Omega_r0 = 9.15e-5
    from scipy.integrate import quad
    def _d_rad(zval: float, om_r: float) -> float:
        def _u(zv: float) -> float:
            a = 1.0 / (1.0 + zv)
            def E(ap: float) -> float:
                return float(np.sqrt(p2.OM0 / ap**3 + om_r / ap**4 + (1.0 - p2.OM0 - om_r)))
            val, _ = quad(lambda ap: 1.0 / (ap * E(ap)) ** 3, 0.0, a, epsrel=1e-10)
            return E(a) * val
        return _u(zval) / _u(0.0)
    dz_rad = {str(z): float(_d_rad(z, 9.15e-5) / v1.growth_factor(z, om0=p2.OM0) - 1.0) for z in (6.0, 10.0, 12.5)}

    out = {
        "grid_blockcv_zevol": grid8,
        "cosmo_homogenization": cosmo_check,
        "dust_and_wide_blockcv_zevol": dust_bcv_gz,
        "blockcv_highz_only_zevol": bcv_highz_check,
        "soap_large_scale_bias_vs_t10": soap_t10,
        "lya_k4_and_sig8_eff": lya_and_s8,
        "dz_radiation_frac_diff": dz_rad,
        "elapsed_s": time.time() - t0,
    }
    (HERE / "referee_checks_20261122.json").write_text(json.dumps(out, indent=2))
    print(f"[Referee Checks Complete] Total {time.time() - t0:.1f}s -> referee_checks_20261122.json", flush=True)


if __name__ == "__main__":
    main()
