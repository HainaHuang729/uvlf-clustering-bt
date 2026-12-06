#!/usr/bin/env python3
"""Issue #4B: Scale-Resolved 7-Knot Fisher Information, Schur Marginalization & Envelope Improvement."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/amadeus/Documents/ChatGPT/论文/uvlf-clustering-bt")
CORR_JSON = ROOT / "results" / "issue345_20261206" / "issue345_corrected_results.json"
MCMC_NPZ = ROOT / "results" / "issue345_20261206" / "issue345_mcmc_chains.npz"
PL_PK = ROOT / "configs" / "cosmocu_planck18_pk.txt"
OUT_DIR = ROOT / "paper" / "figures"

NS = 0.9649
H = 0.6736


def _bpl_log10_ratio(k_h: np.ndarray, kp: float, ms: float) -> np.ndarray:
    r = np.zeros_like(k_h, dtype=np.float64)
    if abs(ms - NS) > 1e-9:
        msk = k_h > kp
        r[msk] = (ms - NS) * np.log10(k_h[msk] / kp)
    return r


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = json.loads(CORR_JSON.read_text(encoding="utf-8"))
    f7 = d["fisher_7knot"]
    prof = d["profile_15x15"]
    mc = d["mock_calibration"]
    chains = np.load(MCMC_NPZ)

    k_knots = np.asarray(f7["k_knots_hmpc"], dtype=np.float64)
    k_eval = np.geomspace(0.20, 38.0, 220)

    # Evaluate exact MCMC 95% log10-power envelope width E_mcmc(k) = q97.5 - q2.5
    def mcmc_width(mode_key: str) -> np.ndarray:
        arr = chains[mode_key]
        mat = np.empty((len(arr), len(k_eval)), dtype=np.float64)
        for i in range(len(arr)):
            mat[i] = _bpl_log10_ratio(k_eval, 10.0 ** float(arr[i, 0]), float(arr[i, 1]))
        return np.quantile(mat, 0.975, axis=0) - np.quantile(mat, 0.025, axis=0)

    w_mcmc_lf = mcmc_width("lf_only")
    w_mcmc_jt = mcmc_width("joint")
    w_mcmc_dm = mcmc_width("joint_dmlim")

    # Evaluate exact BPL profile 95% extrema width E_prof(k) under calibrated crit_95
    kp_15 = np.asarray(prof["kp_grid"], dtype=np.float64)
    ms_15 = np.asarray(prof["ms_grid"], dtype=np.float64)
    d_lf = np.asarray(prof["chi2_lf"]) - np.min(prof["chi2_lf"])
    d_jt = np.asarray(prof["chi2_joint"]) - np.min(prof["chi2_joint"])

    def prof_width(dmat: np.ndarray, crit: float) -> np.ndarray:
        idx_k, idx_m = np.where(dmat <= crit)
        curves = np.array([_bpl_log10_ratio(k_eval, float(kp_15[ik]), float(ms_15[im])) for ik, im in zip(idx_k, idx_m)])
        return np.max(curves, axis=0) - np.min(curves, axis=0)

    w_prof_lf = prof_width(d_lf, float(mc["lf_only"]["crit_95"]))
    w_prof_jt = prof_width(d_jt, float(mc["joint"]["crit_95"]))

    # Mask out k <= kp_min where LF width is near-zero by construction (avoid vertical spike at k=0.5)
    ratio_mcmc_jt = np.where(w_mcmc_lf >= 0.08, w_mcmc_lf / np.maximum(w_mcmc_jt, 1e-6), np.nan)
    ratio_mcmc_dm = np.where(w_mcmc_lf >= 0.08, w_mcmc_lf / np.maximum(w_mcmc_dm, 1e-6), np.nan)
    ratio_prof_jt = np.where(w_prof_lf >= 0.08, w_prof_lf / np.maximum(w_prof_jt, 1e-6), np.nan)

    plt.rcParams.update({"font.family": "serif", "font.size": 10.0, "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.2), dpi=220, sharex=True)
    plt.subplots_adjust(wspace=0.25, left=0.065, right=0.98, top=0.73, bottom=0.12)

    # ------------------------------------------------------------------
    # Panel (a): 7-Knot PCHIP Fisher Diagonal: Fixed-Nuisance vs Schur-Marginalized
    # ------------------------------------------------------------------
    ax = axes[0]
    cfg = [
        ("LF_only", "JWST UVLF only", "#2563eb", "o"),
        ("LF_plus_JADES", "UVLF + JADES clustering", "#111827", "s"),
        ("LF_plus_Future5pct", "UVLF + Future 5% clustering", "#dc2626", "^"),
    ]
    for key, lbl, col, mk in cfg:
        fk = f7[key]
        d_fix = np.asarray(fk["diag_fixed_data"], dtype=np.float64)
        d_mrg = np.asarray(fk["diag_marg_data"], dtype=np.float64)
        ax.loglog(k_knots, np.maximum(d_fix, 1e-5), ls="--", marker=mk, ms=4.5, lw=1.4, color=col, alpha=0.50)
        ax.loglog(
            k_knots, np.maximum(d_mrg, 1e-5), ls="-", marker=mk, ms=6.2, lw=2.3, color=col,
            label=rf"{lbl} (Schur marg., $\mathrm{{tr}}={fk['trace_marg_data']:.2f},\ N_{{\rm eff}}={fk['eff_dof_gp']:.2f}$)",
        )
    ax.plot([], [], "k--", lw=1.4, alpha=0.55, label=r"Fixed astrophysical nuisance ($\sim 10^2\times$ inflated)")
    ax.axvspan(0.3, 12.0, color="#fef3c7", alpha=0.28, zorder=0)
    ax.text(1.9, 2.0e-4, "JWST UVLF + clustering\nsensitivity window", ha="center", fontsize=8.0, color="#92400e")
    ax.text(
        0.03, 0.96, "(a) 7-Knot PCHIP Fisher: Fixed Nuisance vs Schur Marginalization",
        transform=ax.transAxes, va="top", fontsize=9.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#d1d5db", alpha=0.92),
    )
    ax.set_xscale("log")
    ax.set_xlim(0.20, 42.0)
    ax.set_ylim(5e-5, 2.5e3)
    ax.set_xlabel(r"Perturbation knot wavenumber $k\ [h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"Fisher information diagonal $F_{ii}(k_i)$ [per $(\Delta\ln P)^2$]")
    ax.grid(True, which="both", alpha=0.23, ls=":")
    ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.4)

    # Top Mpc^-1 axis on (a)
    ax_top_a = ax.twiny()
    ax_top_a.set_xscale("log")
    ax_top_a.set_xlim(0.20 * H, 42.0 * H)
    ax_top_a.set_xlabel(r"Comoving wavenumber $k\ [\mathrm{Mpc}^{-1}]$ ($h=0.6736$)", fontsize=9.2, labelpad=7)

    # ------------------------------------------------------------------
    # Panel (b): Scale-Resolved Incremental Improvement (GP Posterior & BPL Envelope)
    # ------------------------------------------------------------------
    ax = axes[1]
    sig_lf = np.asarray(f7["LF_only"]["sigma_marg_gp"], dtype=np.float64)
    sig_jt = np.asarray(f7["LF_plus_JADES"]["sigma_marg_gp"], dtype=np.float64)
    sig_fu = np.asarray(f7["LF_plus_Future5pct"]["sigma_marg_gp"], dtype=np.float64)

    ax.plot(k_knots, sig_lf / sig_jt, "s-", color="#111827", lw=2.1, ms=5.8,
            label=r"7-knot GP $\sigma_{\rm LF}/\sigma_{\rm LF+JADES}$ (peaks $1.21\times$)")
    ax.plot(k_knots, sig_lf / sig_fu, "^-", color="#dc2626", lw=2.2, ms=6.0,
            label=r"7-knot GP $\sigma_{\rm LF}/\sigma_{\rm LF+Future5\%}$ ($1.21$–$1.22\times$)")
    ax.plot(k_eval, ratio_mcmc_jt, "--", color="#059669", lw=2.0,
            label=r"BPL MCMC 95% width ratio $E_{\rm LF}/E_{\rm Joint}$")
    ax.plot(k_eval, ratio_prof_jt, ":", color="#7c3aed", lw=2.0,
            label=r"BPL Profile 95% extrema ratio $E_{\rm LF}/E_{\rm Joint}$")
    ax.plot(k_eval, ratio_mcmc_dm, "-.", color="#d97706", lw=1.8,
            label=r"BPL MCMC ratio $E_{\rm LF}/E_{\rm Joint+\Delta M_{\rm lim}}$")
    ax.axhline(1.0, color="#4b5563", ls="-", lw=1.0, alpha=0.65)
    ax.axvspan(0.3, 12.0, color="#fef3c7", alpha=0.28, zorder=0)

    ax.text(
        0.03, 0.96, "(b) Scale-Resolved Incremental Gain & BPL Envelope Shrinkage",
        transform=ax.transAxes, va="top", fontsize=9.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#d1d5db", alpha=0.92),
    )
    ax.text(
        0.03, 0.23,
        rf"Jac. validation ($\delta=0.05$ vs $0.10$): rel. diff $= {f7['jac_step_005_vs_010_rel_diff']*100:.1f}\%$" + "\n"
        rf"$\bullet$ 7-knot GP gain peaks near $k=3.5\,h\,\mathrm{{Mpc}}^{{-1}}$ ($1.21\times$)" + "\n"
        rf"$\bullet$ BPL 95% MCMC width shrinks $1.40\times$–$2.24\times$ at $k\geq 2$" + "\n"
        rf"  ($1.28\times$–$1.58\times$ even with free $\Delta M_{{\rm lim}}$)",
        transform=ax.transAxes, va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#9ca3af", alpha=0.94),
    )

    ax.set_xscale("log")
    ax.set_xlim(0.20, 42.0)
    ax.set_ylim(0.95, 2.75)
    ax.set_xlabel(r"Comoving wavenumber $k\ [h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"Relative constraint tightening ratio (Data+LF vs LF-only)")
    ax.grid(True, which="both", alpha=0.23, ls=":")
    ax.legend(loc="upper right", bbox_to_anchor=(0.985, 0.89), frameon=True, framealpha=0.94, fontsize=7.4)

    ax_top_b = ax.twiny()
    ax_top_b.set_xscale("log")
    ax_top_b.set_xlim(0.20 * H, 42.0 * H)
    ax_top_b.set_xlabel(r"Comoving wavenumber $k\ [\mathrm{Mpc}^{-1}]$ ($h=0.6736$)", fontsize=9.2, labelpad=7)

    fig.suptitle(
        r"Scale-Resolved Primordial Information Content (7-Knot PCHIP + Matérn-5/2 GP Prior & BPL Bounds)",
        fontsize=12.4, fontweight="bold", y=0.95,
    )
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig5_scale_resolved_information.{ext}", dpi=300)
    plt.close(fig)
    print("[SAVED] fig5_scale_resolved_information.{pdf,png}")


if __name__ == "__main__":
    main()
