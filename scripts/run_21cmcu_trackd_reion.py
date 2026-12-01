"""Run Track D fixed-As blue-tilted reionization & 21cm predictions using 21cmCU.

Evaluates 6 Track D landmarks x 3 escape fractions + 64 importance-weighted draws
from `ext_blockcv_zevol` (both fixed f_esc10 and marginalized f_esc10), computing
x_HI(z), Planck 2018 Thomson tau_e, z_50, global <dT_b>(z), 1D Delta^2_21(k, z),
and SKA1-Low / HERA-350 1000h S/N — strictly zero-disk in /tmp with write=False.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
from scipy.integrate import quad, trapezoid

import py21cmcu as p21
from py21cmfast.drivers._global_initialization import _GlobalInitManagerSingleton
from py21cmfast.wrapper.inputs import (
    CosmoTables,
    Table1D,
    _COSMO_TABLES_CACHE,
    clear_cosmo_tables_cache,
)

# Exact Track D Planck 2018 cosmology (output/lf-kpms-As-z6to10-20261120/model.py)
H = 0.6736
OM0 = 0.3153
OB0 = 0.0493
OL0 = 0.6847
NS = 0.9649
SIGMA8_PL = 0.8111

# Physical constants for exact Thomson scattering optical depth tau_e
C_CM_S = 2.99792458e10
SIGMA_T_CM2 = 6.6524587321e-25
G_CGS = 6.67430e-8
M_P_G = 1.67262192369e-24
MPC_TO_CM = 3.0856775814913673e24
Y_HE = 0.2454  # Planck 2018 BBN helium mass fraction

NODE_REDSHIFTS = [16.0, 14.0, 12.5, 11.0, 10.0, 9.0, 8.5, 8.0, 7.5, 7.0, 6.5, 6.0, 5.7, 5.5]
OUT_REDSHIFTS = [12.5, 11.0, 10.0, 9.0, 8.0, 7.0, 6.5, 6.0, 5.5]
PS_REDSHIFTS = [10.0, 9.0, 8.0, 7.0]


def calibrate_as_for_sigma8() -> tuple[float, float]:
    """Find exact A_s such that Planck-18 PL cosmology has sigma8 == 0.8111."""
    from classy import Class

    a_trial = 2.10e-9
    c = Class()
    c.set(
        {
            "h": H,
            "Omega_b": OB0,
            "Omega_cdm": OM0 - OB0,
            "n_s": NS,
            "A_s": a_trial,
            "output": "mPk",
            "P_k_max_1/Mpc": 10.0,
            "z_max_pk": 1.0,
        }
    )
    c.compute()
    sig8_trial = float(c.sigma(8.0 / H, 0.0))
    c.struct_cleanup()
    c.empty()

    a_s_pl = a_trial * (SIGMA8_PL / sig8_trial) ** 2
    c2 = Class()
    c2.set(
        {
            "h": H,
            "Omega_b": OB0,
            "Omega_cdm": OM0 - OB0,
            "n_s": NS,
            "A_s": a_s_pl,
            "output": "mPk",
            "P_k_max_1/Mpc": 10.0,
            "z_max_pk": 1.0,
        }
    )
    c2.compute()
    sig8_chk = float(c2.sigma(8.0 / H, 0.0))
    c2.struct_cleanup()
    c2.empty()
    assert abs(sig8_chk - SIGMA8_PL) < 1e-4, f"CLASS A_s calibration failed: {sig8_chk}"
    return float(a_s_pl), sig8_chk


def compute_tau_e(z_pts: list[float], xhi_pts: list[float], *, z_max_zero: float = 15.0) -> float:
    """Integrate Thomson optical depth tau_e from z=0 to z_max_zero."""
    h0_cgs = 100.0 * H * 1e5 / MPC_TO_CM
    rho_crit0 = 3.0 * (h0_cgs**2) / (8.0 * math.pi * G_CGS)
    n_h0 = (1.0 - Y_HE) * rho_crit0 * OB0 / M_P_G
    f_he = Y_HE / (4.0 * (1.0 - Y_HE))

    # Build ascending redshift grid from 0 -> z_max_zero
    pairs = sorted(zip(z_pts, xhi_pts))
    z_grid = np.array([0.0, 3.0, 5.49] + [z for z, _ in pairs] + [z_max_zero], dtype=np.float64)
    q_hii_vals = [1.0, 1.0, max(0.0, 1.0 - pairs[0][1])] + [max(0.0, min(1.0, 1.0 - x)) for _, x in pairs] + [0.0]
    q_grid = np.array(q_hii_vals, dtype=np.float64)

    z_fine = np.linspace(0.0, z_max_zero, 1500)
    q_fine = np.interp(z_fine, z_grid, q_grid)
    chi_he = np.where(z_fine < 3.0, 2.0 * f_he, f_he)
    ez = np.sqrt(OM0 * (1.0 + z_fine) ** 3 + OL0)
    pref = C_CM_S * SIGMA_T_CM2 * n_h0 / h0_cgs
    integrand = pref * ((1.0 + z_fine) ** 2 / ez) * q_fine * (1.0 + chi_he)
    return float(trapezoid(integrand, z_fine))


def compute_z50(z_desc: list[float], xhi_desc: list[float]) -> float | None:
    """Linearly interpolate reionization midpoint z_50 where <x_HI> = 0.5."""
    pairs = sorted(zip(z_desc, xhi_desc))  # ascending z (x_HI increasing)
    zs = [p[0] for p in pairs]
    xs = [p[1] for p in pairs]
    for i in range(len(zs) - 1):
        if xs[i] <= 0.5 <= xs[i + 1]:
            if abs(xs[i + 1] - xs[i]) < 1e-12:
                return float(zs[i])
            frac = (0.5 - xs[i]) / (xs[i + 1] - xs[i])
            return float(zs[i] + frac * (zs[i + 1] - zs[i]))
    if xs[0] > 0.5:
        return None
    return None


def make_bt_cosmo_tables(base_ct: Any, a_s_pl: float, kp_hmpc: float, ms: float) -> Any:
    """Return CosmoTables with fixed A_s and blue-tilted transfer_density for k > kp."""
    kx = base_ct.transfer_density.x_values.copy()
    ky = base_ct.transfer_density.y_values.copy()
    kp_mpc = float(kp_hmpc) * H
    if abs(float(ms) - NS) > 1e-9:
        msk = kx > kp_mpc
        ky[msk] *= (kx[msk] / kp_mpc) ** (0.5 * (float(ms) - NS))
    td_new = Table1D(size=len(kx), x_values=kx, y_values=ky)
    return CosmoTables.new(
        transfer_density=td_new,
        transfer_vcb=base_ct.transfer_vcb,
        ps_norm=float(a_s_pl),
        USE_SIGMA_8=False,
        V_CB_AVG=base_ct.V_CB_AVG,
    )


def build_inputs(
    *,
    seed: int,
    a_s_pl: float | None,
    eta_star: float,
    alpha_star: float,
    m_turn: float,
    f_esc10: float,
    alpha_esc: float,
    sigma_8: float | None = None,
) -> Any:
    f_star10 = float(np.clip(float(eta_star) + math.log10(0.50), -2.8, -0.05))
    a_star = float(np.clip(float(alpha_star), -0.4, 1.0))
    m_turn_c = float(np.clip(float(m_turn), 8.0, 10.5))

    cosmo_kw: dict[str, Any] = {
        "hlittle": H,
        "OMm": OM0,
        "OMb": OB0,
        "POWER_INDEX": NS,
    }
    if sigma_8 is not None:
        cosmo_kw["SIGMA_8"] = float(sigma_8)
    else:
        cosmo_kw["A_s"] = float(a_s_pl)

    return p21.InputParameters(
        random_seed=seed,
        node_redshifts=NODE_REDSHIFTS,
    ).evolve_input_structs(
        DIM=256,
        HII_DIM=128,
        BOX_LEN=256.0,
        N_THREADS=8,
        POWER_SPECTRUM="CLASS",
        K_MAX_FOR_CLASS=500.0,
        SOURCE_MODEL="L-INTEGRAL",
        USE_TS_FLUCT=True,
        Z_HEAT_MAX=15.0,
        USE_UPPER_STELLAR_TURNOVER=False,
        PHOTON_CONS_TYPE="no-photoncons",
        F_STAR10_ACG=f_star10,
        ALPHA_STAR_ACG=a_star,
        M_TURN_STELLAR_FEEDBACK=m_turn_c,
        t_STAR=0.50,
        F_ESC10_ACG=float(f_esc10),
        ALPHA_ESC=float(alpha_esc),
        **cosmo_kw,
    )


def run_one(
    *,
    seed: int,
    base_ct: Any,
    base_key: tuple[Any, ...],
    a_s_pl: float,
    kp: float,
    ms: float,
    eta_star: float,
    alpha_star: float,
    m_turn: float,
    f_esc10: float,
    alpha_esc: float,
    compute_forecasts: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    inp = build_inputs(
        seed=seed,
        a_s_pl=a_s_pl,
        eta_star=eta_star,
        alpha_star=alpha_star,
        m_turn=m_turn,
        f_esc10=f_esc10,
        alpha_esc=alpha_esc,
    )
    ct_bt = make_bt_cosmo_tables(base_ct, a_s_pl, kp, ms)
    _COSMO_TABLES_CACHE[base_key] = ct_bt
    assert inp.cosmo_tables is ct_bt, "CosmoTables cache injection failed"

    _GlobalInitManagerSingleton.free()
    _GlobalInitManagerSingleton.inputs = inp

    coevals = p21.run_coeval(
        inputs=inp,
        out_redshifts=OUT_REDSHIFTS,
        write=False,
        regenerate=True,
    )

    xhi_curve = []
    tb_curve = []
    ps_by_z: dict[str, Any] = {}
    forecasts_by_z: dict[str, Any] = {}

    for z_val, cv in zip(OUT_REDSHIFTS, coevals):
        xhi_mean = float(np.mean(cv.neutral_fraction))
        tb_arr = np.asarray(cv.brightness_temp, dtype=np.float32)
        tb_mean = float(np.mean(tb_arr))
        xhi_curve.append(xhi_mean)
        tb_curve.append(tb_mean)

        if any(abs(z_val - pz) < 1e-4 for pz in PS_REDSHIFTS):
            ps = p21.power_spectrum_1d(
                tb_arr,
                box_length=256.0,
                n_bins=10,
                k_min=0.08,
                k_max=0.65,
                remove_mean=True,
            )
            ps_by_z[f"{z_val:.1f}"] = {
                "k_mpc": [float(x) if np.isfinite(x) else None for x in ps["k"]],
                "delta2_mk2": [float(x) if np.isfinite(x) else None for x in ps["delta_sq"]],
            }

        if compute_forecasts and (abs(z_val - 8.0) < 1e-4 or abs(z_val - 10.0) < 1e-4):
            z_k = f"{z_val:.1f}"
            forecasts_by_z[z_k] = {}
            for inst in ("SKA1-Low", "HERA-350"):
                fc = p21.forecast_power_spectrum_error(
                    tb_arr.shape,
                    256.0,
                    z_val,
                    instrument=inst,
                    signal_field=tb_arr,
                    n_bins=10,
                    k_min=0.08,
                    k_max=0.65,
                )
                snr = np.asarray(fc["snr"], dtype=np.float64)
                snr_fin = snr[np.isfinite(snr)]
                tot_snr = float(math.sqrt(np.sum(snr_fin**2))) if snr_fin.size > 0 else 0.0
                forecasts_by_z[z_k][inst] = {
                    "k_mpc": [float(x) if np.isfinite(x) else None for x in fc["k"]],
                    "signal_delta2": [float(x) if np.isfinite(x) else None for x in fc["signal_delta_sq"]],
                    "sigma_delta2": [float(x) if np.isfinite(x) else None for x in fc["sigma_delta_sq"]],
                    "bin_snr": [float(x) if np.isfinite(x) else None for x in fc["snr"]],
                    "total_snr": tot_snr,
                }

    tau_e = compute_tau_e(OUT_REDSHIFTS, xhi_curve)
    z50 = compute_z50(OUT_REDSHIFTS, xhi_curve)
    out = {
        "kp": float(kp),
        "ms": float(ms),
        "f_star10_acg": float(np.clip(float(eta_star) + math.log10(0.50), -2.8, -0.05)),
        "alpha_star_acg": float(np.clip(float(alpha_star), -0.4, 1.0)),
        "m_turn_log10": float(np.clip(float(m_turn), 8.0, 10.5)),
        "f_esc10_acg": float(f_esc10),
        "alpha_esc": float(alpha_esc),
        "redshifts": OUT_REDSHIFTS,
        "x_HI": xhi_curve,
        "tb_mean_mk": tb_curve,
        "tau_e": tau_e,
        "z50": z50,
        "ps_1d": ps_by_z,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if compute_forecasts:
        out["forecasts"] = forecasts_by_z
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    targets = json.loads(args.targets.read_text())
    df_tmp = subprocess.check_output(["df", "-h", "/tmp"], text=True).strip()
    try:
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        gpu_name = "unknown"

    a_s_pl, sig8_chk = calibrate_as_for_sigma8()
    tau_step77 = compute_tau_e([10.0, 8.0, 7.71, 7.69, 6.0], [1.0, 1.0, 1.0, 0.0, 0.0])
    assert 0.050 <= tau_step77 <= 0.060, f"tau_e step sanity failed: {tau_step77}"

    os.environ["P21_CLASS_CACHE"] = "1"
    os.environ["P21_CLASS_DISK_CACHE"] = "0"
    clear_cosmo_tables_cache()

    with tempfile.TemporaryDirectory(prefix="p21_reion_", dir="/tmp") as tmpdir, p21.use_mode(
        "fast", use_cuda=True, lazy_d2h=True, direc=tmpdir
    ):
        # Compute base PL CLASS CosmoTables once
        inp_base = build_inputs(
            seed=20261128,
            a_s_pl=a_s_pl,
            eta_star=-1.038,
            alpha_star=0.404,
            m_turn=9.523,
            f_esc10=-1.0,
            alpha_esc=-0.5,
        )
        base_ct = inp_base.cosmo_tables
        assert base_ct.USE_SIGMA_8 is False
        assert abs(float(base_ct.ps_norm) - a_s_pl) < 1e-18
        assert len(_COSMO_TABLES_CACHE) == 1, f"Unexpected cache keys: {len(_COSMO_TABLES_CACHE)}"
        base_key = next(iter(_COSMO_TABLES_CACHE.keys()))

        # Gate 1: Verify fixed-A_s PL matches SIGMA_8=0.8111 PL within 0.015 in x_HI(z=8)
        inp_sig8 = build_inputs(
            seed=20261128,
            a_s_pl=None,
            sigma_8=SIGMA8_PL,
            eta_star=-1.038,
            alpha_star=0.404,
            m_turn=9.523,
            f_esc10=-1.0,
            alpha_esc=-0.5,
        )
        cv_sig8 = p21.run_coeval(inputs=inp_sig8, out_redshifts=[8.0], write=False, regenerate=True)[0]
        xhi_sig8_z8 = float(np.mean(cv_sig8.neutral_fraction))

        res_pl_chk = run_one(
            seed=20261128, base_ct=base_ct, base_key=base_key, a_s_pl=a_s_pl, kp=1.0, ms=NS,
            eta_star=-1.038, alpha_star=0.404, m_turn=9.523, f_esc10=-1.0, alpha_esc=-0.5,
        )
        z8_idx = OUT_REDSHIFTS.index(8.0)
        xhi_as_z8 = res_pl_chk["x_HI"][z8_idx]
        pl_parity_diff = abs(xhi_as_z8 - xhi_sig8_z8)
        assert pl_parity_diff < 0.015, f"Fixed-As vs SIGMA8 PL mismatch at z=8: {xhi_as_z8} vs {xhi_sig8_z8}"

        # Gate 2: With identical astro params, BT1(kp=1, ms=2.0) must increase tau_e and reduce x_HI(z=8)
        res_bt_chk = run_one(
            seed=20261128, base_ct=base_ct, base_key=base_key, a_s_pl=a_s_pl, kp=1.0, ms=2.0,
            eta_star=-1.038, alpha_star=0.404, m_turn=9.523, f_esc10=-1.0, alpha_esc=-0.5,
        )
        assert res_bt_chk["tau_e"] > res_pl_chk["tau_e"] and res_bt_chk["x_HI"][z8_idx] < xhi_as_z8, (
            f"Fixed-As BT boost failed to accelerate reionization: BT tau={res_bt_chk['tau_e']} vs PL tau={res_pl_chk['tau_e']}"
        )
        print(
            f"[Sanity Gates OK] PL parity diff={pl_parity_diff:.5f}, "
            f"identical-astro PL tau={res_pl_chk['tau_e']:.5f} -> BT(ms=2) tau={res_bt_chk['tau_e']:.5f}",
            flush=True,
        )

        # Part 1: 6 Track D landmarks x 3 f_esc10 values (-1.30, -1.00, -0.70)
        landmark_runs = []
        f_esc_grid = [-1.30, -1.00, -0.70]
        for lm in targets["landmarks"]:
            for fe in f_esc_grid:
                r = run_one(
                    seed=20261128,
                    base_ct=base_ct,
                    base_key=base_key,
                    a_s_pl=a_s_pl,
                    kp=lm["kp"],
                    ms=lm["ms"],
                    eta_star=lm["eta_star"],
                    alpha_star=lm["alpha_star"],
                    m_turn=lm["M_turn"],
                    f_esc10=fe,
                    alpha_esc=-0.50,
                    compute_forecasts=(abs(fe - (-1.00)) < 1e-6),
                )
                r["landmark"] = lm["name"]
                landmark_runs.append(r)
                print(
                    f"[Landmark {lm['name']:8s} fesc={fe:+.2f}] tau_e={r['tau_e']:.5f}, "
                    f"z50={r['z50']}, xHI(z=8)={r['x_HI'][z8_idx]:.4f} ({r['elapsed_s']:.2f}s)",
                    flush=True,
                )

        # Part 2: 64 posterior draws (fixed f_esc10=-1.00 and marginalized f_esc10)
        post_fixed = []
        post_marg = []
        for idx_d, d in enumerate(targets["posterior_draws"]):
            seed_d = 30000 + idx_d
            rf = run_one(
                seed=seed_d,
                base_ct=base_ct,
                base_key=base_key,
                a_s_pl=a_s_pl,
                kp=d["kp"],
                ms=d["ms"],
                eta_star=d["eta_star"],
                alpha_star=d["alpha_star"],
                m_turn=d["M_turn"],
                f_esc10=-1.00,
                alpha_esc=-0.50,
                compute_forecasts=False,
            )
            rf["draw_id"] = d["draw_id"]
            post_fixed.append(rf)

            rm = run_one(
                seed=seed_d,
                base_ct=base_ct,
                base_key=base_key,
                a_s_pl=a_s_pl,
                kp=d["kp"],
                ms=d["ms"],
                eta_star=d["eta_star"],
                alpha_star=d["alpha_star"],
                m_turn=d["M_turn"],
                f_esc10=d["f_esc10_marg"],
                alpha_esc=d["alpha_esc_marg"],
                compute_forecasts=False,
            )
            rm["draw_id"] = d["draw_id"]
            post_marg.append(rm)
            if (idx_d + 1) % 16 == 0:
                print(f"[Posterior draws] completed {idx_d + 1}/64", flush=True)

        p21.cleanup_cuda()

    out = {
        "meta": {
            "host": socket.gethostname(),
            "gpu": gpu_name,
            "df_tmp": df_tmp,
            "py21cmcu_version": str(p21.__version__),
            "a_s_pl_calibrated": a_s_pl,
            "sigma8_check": sig8_chk,
            "tau_step_z7p7_check": tau_step77,
            "pl_parity_xhi_z8_diff": pl_parity_diff,
            "identical_astro_bt_boost_check": {
                "pl_tau_e": res_pl_chk["tau_e"],
                "bt_ms2_tau_e": res_bt_chk["tau_e"],
                "pl_xhi_z8": xhi_as_z8,
                "bt_ms2_xhi_z8": res_bt_chk["x_HI"][z8_idx],
            },
            "total_elapsed_s": round(time.perf_counter() - t_start, 3),
        },
        "landmark_runs": landmark_runs,
        "posterior_fixed_fesc": post_fixed,
        "posterior_marg_fesc": post_marg,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved {args.out} in {out['meta']['total_elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
