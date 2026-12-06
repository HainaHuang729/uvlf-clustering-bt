#!/usr/bin/env python3
"""Issue #5: JWST-style scale-resolved P_m(k, z=0) [Mpc^3] vs k [Mpc^-1] + P/P_PL + P_R(k) + exports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/amadeus/Documents/ChatGPT/论文/uvlf-clustering-bt")
CORR_JSON = ROOT / "results" / "issue345_20261206" / "issue345_corrected_results.json"
MCMC_NPZ = ROOT / "results" / "issue345_20261206" / "issue345_mcmc_chains.npz"
PL_PK = ROOT / "configs" / "cosmocu_planck18_pk.txt"
OUT_RES_DIR = ROOT / "results" / "issue345_20261206"
OUT_FIG_DIR = ROOT / "paper" / "figures"

# Exact Planck 2018 baseline constants used across gravityCU & likelihood
H = 0.6736
NS = 0.9649
AS_PLANCK18 = 2.100e-9
K_ANCHOR_MPC = 0.05

# Data-supported window in physical Mpc^-1 (matches UVLF + Dalmasso JADES halo scales)
K_SUPPORT_LO_MPC = 0.34
K_SUPPORT_HI_MPC = 10.0


def eval_bpl_ratio(k_mpc: np.ndarray, kp_mpc: float, ms: float) -> np.ndarray:
    """Normalized BPL ratio P_m(k)/P_PL(k) under fixed A_s normalization."""
    ratio = np.ones_like(k_mpc, dtype=np.float64)
    if abs(ms - NS) > 1e-12:
        msk = k_mpc > kp_mpc
        ratio[msk] = (k_mpc[msk] / kp_mpc) ** (ms - NS)
    return ratio


def main() -> None:
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    d = json.loads(CORR_JSON.read_text(encoding="utf-8"))
    chains = np.load(MCMC_NPZ)

    # Fail-closed convergence verification
    mcmc_sum = d["mcmc_summary"]
    for mode in ("lf_only", "joint", "joint_dmlim"):
        assert mode in chains, f"Missing MCMC chain '{mode}'!"
        assert len(chains[mode]) >= 2000, f"Too few MCMC samples in '{mode}': {len(chains[mode])}"
        assert mcmc_sum[mode]["rhat_max"] <= 1.05, f"Unconverged {mode} param Rhat={mcmc_sum[mode]['rhat_max']}"
        assert mcmc_sum[mode]["rhat_pmk_max"] <= 1.05, f"Unconverged {mode} P_m(k) Rhat={mcmc_sum[mode]['rhat_pmk_max']}"

    # Load Planck 18 PL linear matter power spectrum in h/Mpc & (Mpc/h)^3, convert strictly to Mpc^-1 & Mpc^3
    raw = np.loadtxt(PL_PK, dtype=np.float64)
    ord_i = np.argsort(raw[:, 0])
    k_h_raw, p_h3_raw = raw[ord_i, 0], raw[ord_i, 1]
    k_mpc_raw = k_h_raw * H
    p_mpc3_raw = p_h3_raw / (H**3)
    assert np.allclose(k_mpc_raw / k_h_raw, H, rtol=1e-12), "k unit conversion failed!"
    assert np.allclose(p_mpc3_raw * (H**3), p_h3_raw, rtol=1e-12), "P(k) unit conversion failed!"

    k_mpc = np.geomspace(0.02, 40.0, 240)
    k_hmpc = k_mpc / H
    p_pl_mpc3 = np.exp(np.interp(np.log(k_mpc), np.log(k_mpc_raw), np.log(p_mpc3_raw)))
    p_pl_ratio = eval_bpl_ratio(k_mpc, 1.0, NS)
    assert np.max(np.abs(p_pl_ratio - 1.0)) < 1e-12, "PL ratio != 1.0!"

    # Dimensionless Planck 18 primordial curvature spectrum P_R(k) = A_s * (k / 0.05 Mpc^-1)^(ns - 1)
    pr_pl = AS_PLANCK18 * (k_mpc / K_ANCHOR_MPC) ** (NS - 1.0)
    supported_mask = (k_mpc >= K_SUPPORT_LO_MPC) & (k_mpc <= K_SUPPORT_HI_MPC)

    # Exact sample-by-sample MCMC evaluation
    q_levels = [2.5, 16.0, 50.0, 84.0, 97.5]
    mcmc_results: dict[str, dict[str, np.ndarray]] = {}
    for mode in ("lf_only", "joint", "joint_dmlim"):
        arr = chains[mode]
        nsamp = len(arr)
        ratio_mat = np.empty((nsamp, len(k_mpc)), dtype=np.float64)
        for i in range(nsamp):
            kp_mpc = (10.0 ** float(arr[i, 0])) * H
            ms = float(arr[i, 1])
            ratio_mat[i] = eval_bpl_ratio(k_mpc, kp_mpc, ms)
        pm_mat = ratio_mat * p_pl_mpc3[None, :]
        pr_mat = ratio_mat * pr_pl[None, :]

        q_pm = np.percentile(pm_mat, q_levels, axis=0)
        q_rat = np.percentile(ratio_mat, q_levels, axis=0)
        q_pr = np.percentile(pr_mat, q_levels, axis=0)

        # Fail-closed monotonicity & finiteness checks at every k
        assert np.all(np.isfinite(q_pm)) and np.all(np.diff(q_pm, axis=0) >= -1e-15), f"Quantile disorder in {mode} P_m"
        assert np.all(np.isfinite(q_rat)) and np.all(np.diff(q_rat, axis=0) >= -1e-15), f"Quantile disorder in {mode} ratio"
        mcmc_results[mode] = {"pm": q_pm, "ratio": q_rat, "pr": q_pr}

    # Separately compute BPL model-family profile-likelihood 95% pointwise extrema
    prof = d["profile_15x15"]
    mc = d["mock_calibration"]
    kp_15_mpc = np.asarray(prof["kp_grid"], dtype=np.float64) * H
    ms_15 = np.asarray(prof["ms_grid"], dtype=np.float64)

    prof_extrema: dict[str, dict[str, np.ndarray]] = {}
    for mode, chi_key in [("lf_only", "chi2_lf"), ("joint", "chi2_joint"), ("joint_dmlim", "chi2_joint_dmlim")]:
        cmat = np.asarray(prof[chi_key], dtype=np.float64)
        dmat = cmat - np.min(cmat)
        crit95 = float(mc[mode]["crit_95"])
        ik_list, im_list = np.where(dmat <= crit95)
        assert len(ik_list) > 0, f"Empty profile 95% set for {mode}!"
        curves = np.array([eval_bpl_ratio(k_mpc, float(kp_15_mpc[ik]), float(ms_15[im])) for ik, im in zip(ik_list, im_list)])
        r_min, r_max = np.min(curves, axis=0), np.max(curves, axis=0)
        prof_extrema[mode] = {
            "ratio_min": r_min,
            "ratio_max": r_max,
            "pm_min": r_min * p_pl_mpc3,
            "pm_max": r_max * p_pl_mpc3,
        }

    # Simulated 512^3 benchmark models converted cleanly to Mpc^-1 & Mpc^3
    bench_cfg = [
        ("BT1", 1.0 * H, 1.5, "#1d4ed8", "-."),
        ("BT10", 10.0 * H, 1.5, "#0f766e", ":"),
        ("BT1_ms2", 1.0 * H, 2.0, "#b91c1c", "--"),
        ("BT3_ms25", 3.0 * H, 2.5, "#7c3aed", (0, (3, 1, 1, 1))),
    ]

    # ------------------------------------------------------------------
    # Build Muñoz et al. (arXiv:2610.37751v1) style common-unit figure
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.family": "serif", "font.size": 10.0, "axes.linewidth": 0.9})
    fig, axes = plt.subplots(
        3, 1, figsize=(10.8, 10.6), dpi=220, sharex=True,
        gridspec_kw={"height_ratios": [1.85, 1.15, 0.72], "hspace": 0.08},
    )
    plt.subplots_adjust(left=0.10, right=0.96, top=0.87, bottom=0.07)

    ax_pm, ax_rat, ax_pr = axes

    # Shade unsupported / Planck-only & IC-extrapolated regions consistently across all 3 panels
    for ax in axes:
        ax.axvspan(0.02, K_SUPPORT_LO_MPC, color="#f1f5f9", alpha=0.85, zorder=0)
        ax.axvspan(K_SUPPORT_HI_MPC, 40.0, color="#e2e8f0", alpha=0.70, zorder=0)
        ax.axvline(K_SUPPORT_LO_MPC, color="#64748b", ls=":", lw=1.0, zorder=2)
        ax.axvline(K_SUPPORT_HI_MPC, color="#64748b", ls=":", lw=1.0, zorder=2)
        ax.grid(True, which="both", alpha=0.22, ls=":")

    # --- Panel 1: Linear Matter Power P_m(k, z=0) [Mpc^3] ---
    lf_pm = mcmc_results["lf_only"]["pm"]
    jt_pm = mcmc_results["joint"]["pm"]
    dm_pm = mcmc_results["joint_dmlim"]["pm"]

    ax_pm.fill_between(k_mpc, lf_pm[0], lf_pm[4], color="#93c5fd", alpha=0.30, label=r"JWST UVLF only (MCMC 95% CI)")
    ax_pm.fill_between(k_mpc, jt_pm[0], jt_pm[4], color="#1e3a8a", alpha=0.26, label=r"UVLF + JADES clustering (MCMC 95% CI)")
    ax_pm.fill_between(k_mpc, jt_pm[1], jt_pm[3], color="#1d4ed8", alpha=0.45, label=r"UVLF + JADES clustering (MCMC 68% CI)")
    ax_pm.loglog(k_mpc, jt_pm[2], color="#1e40af", lw=2.0, label=r"UVLF + JADES median")
    ax_pm.loglog(k_mpc, dm_pm[4], color="#d97706", ls="-.", lw=1.7, label=r"UVLF + JADES + $\Delta M_{\rm lim}$ (MCMC 97.5% upper)")
    ax_pm.loglog(k_mpc, prof_extrema["joint"]["pm_max"], color="#111827", ls=(0, (4, 2)), lw=1.6,
                 label=r"Joint BPL Profile 95% pointwise extremum")
    ax_pm.loglog(k_mpc, p_pl_mpc3, color="#111827", lw=2.2, label=r"Planck 2018 $\Lambda$CDM ($m_s=n_s$, fixed $A_s$)")

    for bname, kp_m, ms, col, ls in bench_cfg:
        rat = eval_bpl_ratio(k_mpc, kp_m, ms)
        ax_pm.loglog(k_mpc, rat * p_pl_mpc3, color=col, ls=ls, lw=1.35, alpha=0.88,
                     label=rf"{bname} ($k_p={kp_m:.2f}\,\mathrm{{Mpc}}^{{-1}}, m_s={ms:.1f}$)")

    ax_pm.text(0.065, 1.5e3, "Planck-anchored\n" + r"$A_s$ baseline", ha="center", fontsize=8.2, color="#334155")
    ax_pm.text(1.8, 3.2e4, "UVLF + JADES data-supported window\n" + r"($0.34 \leq k \leq 10\,\mathrm{Mpc}^{-1}$)",
               ha="center", fontsize=8.4, fontweight="bold", color="#0f172a")
    ax_pm.text(20.0, 2.0e3, "BPL\nextrap.", ha="center", fontsize=7.8, color="#475569")

    ax_pm.set_yscale("log")
    ax_pm.set_ylim(2e-2, 9e4)
    ax_pm.set_ylabel(r"$P_m(k, z=0)\ [\mathrm{Mpc}^3]$")
    ax_pm.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, fontsize=7.5)

    # Top companion h/Mpc axis
    ax_top = ax_pm.twiny()
    ax_top.set_xscale("log")
    ax_top.set_xlim(0.02 / H, 40.0 / H)
    ax_top.set_xlabel(r"Comoving wavenumber $k / h\ [h\,\mathrm{Mpc}^{-1}]$ ($h=0.6736$)", fontsize=9.8, labelpad=7)

    # --- Panel 2: Normalized Ratio P_m(k) / P_{m,PL}(k) ---
    lf_r = mcmc_results["lf_only"]["ratio"]
    jt_r = mcmc_results["joint"]["ratio"]
    dm_r = mcmc_results["joint_dmlim"]["ratio"]

    ax_rat.fill_between(k_mpc, lf_r[0], lf_r[4], color="#93c5fd", alpha=0.32)
    ax_rat.fill_between(k_mpc, jt_r[0], jt_r[4], color="#1e3a8a", alpha=0.26)
    ax_rat.fill_between(k_mpc, jt_r[1], jt_r[3], color="#1d4ed8", alpha=0.45)
    ax_rat.loglog(k_mpc, jt_r[2], color="#1e40af", lw=2.0)
    ax_rat.loglog(k_mpc, dm_r[4], color="#d97706", ls="-.", lw=1.7)
    ax_rat.loglog(k_mpc, prof_extrema["joint"]["ratio_max"], color="#111827", ls=(0, (4, 2)), lw=1.6)
    ax_rat.axhline(1.0, color="#111827", lw=2.0)

    for bname, kp_m, ms, col, ls in bench_cfg:
        rat = eval_bpl_ratio(k_mpc, kp_m, ms)
        ax_rat.loglog(k_mpc, rat, color=col, ls=ls, lw=1.35, alpha=0.88)

    # Annotate exact physical ratio values at k = 2 and 5 Mpc^-1
    idx2 = int(np.argmin(np.abs(k_mpc - 2.0)))
    idx5 = int(np.argmin(np.abs(k_mpc - 5.0)))
    ax_rat.text(
        0.025, 0.93,
        rf"At $k=2\,\mathrm{{Mpc}}^{{-1}}$: Joint 95% upper $= {jt_r[4][idx2]:.1f}\times P_{{\rm PL}}$ (LF: ${lf_r[4][idx2]:.1f}\times$)" + "\n"
        rf"At $k=5\,\mathrm{{Mpc}}^{{-1}}$: Joint 95% upper $= {jt_r[4][idx5]:.1f}\times P_{{\rm PL}}$ (LF: ${lf_r[4][idx5]:.1f}\times$, +$\Delta M_{{\rm lim}}$: ${dm_r[4][idx5]:.1f}\times$)",
        transform=ax_rat.transAxes, va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#94a3b8", alpha=0.94),
    )

    ax_rat.set_yscale("log")
    ax_rat.set_ylim(0.75, 450.0)
    ax_rat.set_ylabel(r"$P_m(k) / P_{m,\mathrm{PL}}(k)$")

    # --- Panel 3: Dimensionless Primordial Curvature Spectrum P_R(k) ---
    jt_pr = mcmc_results["joint"]["pr"]
    lf_pr = mcmc_results["lf_only"]["pr"]
    ax_pr.fill_between(k_mpc, lf_pr[0] * 1e9, lf_pr[4] * 1e9, color="#93c5fd", alpha=0.30)
    ax_pr.fill_between(k_mpc, jt_pr[0] * 1e9, jt_pr[4] * 1e9, color="#1e3a8a", alpha=0.26)
    ax_pr.fill_between(k_mpc, jt_pr[1] * 1e9, jt_pr[3] * 1e9, color="#1d4ed8", alpha=0.45)
    ax_pr.loglog(k_mpc, jt_pr[2] * 1e9, color="#1e40af", lw=1.9)
    ax_pr.loglog(k_mpc, pr_pl * 1e9, color="#111827", lw=1.9)
    ax_pr.set_yscale("log")
    ax_pr.set_ylim(1.2, 700.0)
    ax_pr.set_ylabel(r"$10^9\,\mathcal{P}_{\mathcal{R}}(k)$")
    ax_pr.set_xlabel(r"Comoving wavenumber $k\ [\mathrm{Mpc}^{-1}]$ (Planck18 $h=0.6736$, common units)")

    ax_pr.set_xscale("log")
    ax_pr.set_xlim(0.02, 40.0)

    fig.suptitle(
        r"Scale-Resolved Linear Matter & Primordial Power Constraints (Common $\mathrm{Mpc}^3$ / $\mathrm{Mpc}^{-1}$ Units, Fixed $A_s$)",
        fontsize=12.0, fontweight="bold", y=0.96,
    )
    for ext in ("pdf", "png"):
        fig.savefig(OUT_FIG_DIR / f"fig_power_spectrum_constraints_common.{ext}", dpi=300)
    plt.close(fig)
    print("[SAVED] fig_power_spectrum_constraints_common.{pdf,png}")

    # ------------------------------------------------------------------
    # Export machine-readable CSV, NPZ, and JSON metadata
    # ------------------------------------------------------------------
    csv_path = OUT_RES_DIR / "power_spectrum_constraints_common.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "k_Mpc", "k_hMpc", "P_PL_Mpc3", "supported_by_data",
            "lf_q025_Mpc3", "lf_q160_Mpc3", "lf_q500_Mpc3", "lf_q840_Mpc3", "lf_q975_Mpc3",
            "joint_q025_Mpc3", "joint_q160_Mpc3", "joint_q500_Mpc3", "joint_q840_Mpc3", "joint_q975_Mpc3",
            "joint_dmlim_q025_Mpc3", "joint_dmlim_q160_Mpc3", "joint_dmlim_q500_Mpc3", "joint_dmlim_q840_Mpc3", "joint_dmlim_q975_Mpc3",
            "joint_ratio_q500", "joint_ratio_q975", "prof95_joint_ratio_min", "prof95_joint_ratio_max",
        ])
        for i in range(len(k_mpc)):
            w.writerow([
                f"{k_mpc[i]:.6e}", f"{k_hmpc[i]:.6e}", f"{p_pl_mpc3[i]:.6e}", int(supported_mask[i]),
                *(f"{mcmc_results['lf_only']['pm'][q][i]:.6e}" for q in range(5)),
                *(f"{mcmc_results['joint']['pm'][q][i]:.6e}" for q in range(5)),
                *(f"{mcmc_results['joint_dmlim']['pm'][q][i]:.6e}" for q in range(5)),
                f"{mcmc_results['joint']['ratio'][2][i]:.6e}",
                f"{mcmc_results['joint']['ratio'][4][i]:.6e}",
                f"{prof_extrema['joint']['ratio_min'][i]:.6e}",
                f"{prof_extrema['joint']['ratio_max'][i]:.6e}",
            ])

    npz_path = OUT_RES_DIR / "power_spectrum_constraints_common.npz"
    np.savez_compressed(
        npz_path,
        k_Mpc=k_mpc, k_hMpc=k_hmpc, P_PL_Mpc3=p_pl_mpc3, P_R_PL=pr_pl, supported_by_data=supported_mask,
        lf_pm_quantiles=mcmc_results["lf_only"]["pm"],
        joint_pm_quantiles=mcmc_results["joint"]["pm"],
        joint_dmlim_pm_quantiles=mcmc_results["joint_dmlim"]["pm"],
        lf_ratio_quantiles=mcmc_results["lf_only"]["ratio"],
        joint_ratio_quantiles=mcmc_results["joint"]["ratio"],
        joint_dmlim_ratio_quantiles=mcmc_results["joint_dmlim"]["ratio"],
        prof95_joint_pm_min=prof_extrema["joint"]["pm_min"],
        prof95_joint_pm_max=prof_extrema["joint"]["pm_max"],
        quantile_levels=np.array(q_levels),
    )

    meta_json = {
        "units": {"wavenumber": "Mpc^-1", "matter_power": "Mpc^3", "h": H, "redshift": 0.0},
        "baseline_cosmology": "Planck18 (flat LCDM, ns=0.9649, sigma8=0.811)",
        "normalization": f"Fixed As={AS_PLANCK18:.3e} at k <= kp (P_m = P_PL for k <= kp)",
        "supported_window_Mpc": [K_SUPPORT_LO_MPC, K_SUPPORT_HI_MPC],
        "interval_definitions": {
            "mcmc_bands": "Exact sample-by-sample pointwise percentiles (2.5, 16, 50, 84, 97.5) from converged 4-chain AMH MCMC ensembles (n=6000 each)",
            "profile_extrema": "Model-family pointwise min/max extrema over 15x15 BPL grid passing mock-calibrated 95% crit_95 cuts (not Bayesian posterior CI)",
        },
        "convergence_verification": {
            mode: {"rhat_max": mcmc_sum[mode]["rhat_max"], "rhat_pmk_max": mcmc_sum[mode]["rhat_pmk_max"], "n_retained": int(len(chains[mode]))}
            for mode in ("lf_only", "joint", "joint_dmlim")
        },
        "checks": {
            "pl_ratio_max_dev": float(np.max(np.abs(p_pl_ratio - 1.0))),
            "unit_conversion_verified": True,
            "quantile_monotonicity_verified": True,
        },
        "sample_summary_ratios": {
            "k_2_Mpc": {
                "lf_q975": round(float(lf_r[4][idx2]), 3),
                "joint_q975": round(float(jt_r[4][idx2]), 3),
                "joint_dmlim_q975": round(float(dm_r[4][idx2]), 3),
                "joint_prof95_max": round(float(prof_extrema["joint"]["ratio_max"][idx2]), 3),
            },
            "k_5_Mpc": {
                "lf_q975": round(float(lf_r[4][idx5]), 3),
                "joint_q975": round(float(jt_r[4][idx5]), 3),
                "joint_dmlim_q975": round(float(dm_r[4][idx5]), 3),
                "joint_prof95_max": round(float(prof_extrema["joint"]["ratio_max"][idx5]), 3),
            },
        },
    }
    json_path = OUT_RES_DIR / "power_spectrum_constraints_common.json"
    json_path.write_text(json.dumps(meta_json, indent=2), encoding="utf-8")
    print(f"[EXPORTED] {csv_path.name}, {npz_path.name}, {json_path.name}")
    print("[SUMMARY RATIOS]", json.dumps(meta_json["sample_summary_ratios"]))


if __name__ == "__main__":
    main()
