#!/usr/bin/env python3
"""Issue #4A + #3 Fig D/E: Clustering Discriminability Heatmaps, Calibrated Nulls & Forecast."""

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
OUT_DIR = ROOT / "paper" / "figures"

NS = 0.9649
SIM_BENCHMARKS = [
    ("PL", None, NS, "#111827", "s", (0.0, 0.08)),
    ("BT1", 1.0, 1.5, "#1d4ed8", "o", (-0.02, 0.08)),
    ("BT10", 10.0, 1.5, "#0f766e", "o", (0.02, 0.08)),
    ("BT1_ms2", 1.0, 2.0, "#b91c1c", "D", (-0.02, 0.08)),
    ("BT3_ms25", 3.0, 2.5, "#7c3aed", "^", (0.03, 0.07)),
]


def _plot_benchmarks(ax, first: bool = False) -> None:
    ax.axhline(NS, color="#111827", ls="--", lw=1.3, alpha=0.85, label="PL baseline ($m_s=n_s$)" if first else None)
    for name, kp, ms, col, mk, (dx, dy) in SIM_BENCHMARKS:
        if kp is None:
            continue
        lk = math.log10(kp)
        ax.plot(lk, ms, marker=mk, ms=6.8, color=col, markeredgecolor="white", markeredgewidth=0.9, zorder=7)
        ax.text(
            lk + dx, ms + dy, name, fontsize=7.6, fontweight="bold", color=col, zorder=8,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72),
        )
    if first:
        ax.plot([], [], "ko", mfc="white", mew=1.2, ms=6.0, label="Simulated 512³ anchor")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = json.loads(CORR_JSON.read_text(encoding="utf-8"))
    prof = d["profile_15x15"]
    mc = d["mock_calibration"]

    kp_grid = np.asarray(prof["kp_grid"], dtype=np.float64)
    lk_grid = np.log10(kp_grid)
    ms_grid = np.asarray(prof["ms_grid"], dtype=np.float64)
    LK, MS = np.meshgrid(lk_grid, ms_grid, indexing="ij")

    chi2_lf = np.asarray(prof["chi2_lf"], dtype=np.float64)
    chi2_cl = np.asarray(prof["chi2_cl"], dtype=np.float64)
    chi2_jt = np.asarray(prof["chi2_joint"], dtype=np.float64)
    chi2_dm = np.asarray(prof["chi2_joint_dmlim"], dtype=np.float64)
    fut5_raw = np.asarray(prof["fut5_min_pl_vs_bt_chi2"], dtype=np.float64)
    fut5_base = float(np.median(fut5_raw[:, 0]))
    fut5 = np.maximum(0.0, fut5_raw - fut5_base)

    d_lf = chi2_lf - np.min(chi2_lf)
    d_cl = chi2_cl - np.min(chi2_cl)
    d_jt = chi2_jt - np.min(chi2_jt)
    d_dm = chi2_dm - np.min(chi2_dm)

    c95_lf = float(mc["lf_only"]["crit_95"])
    c95_jt = float(mc["joint"]["crit_95"])
    c95_dm = float(mc["joint_dmlim"]["crit_95"])

    plt.rcParams.update({"font.family": "serif", "font.size": 10.0, "axes.linewidth": 0.9})
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.2), dpi=220)
    plt.subplots_adjust(hspace=0.33, wspace=0.25, left=0.07, right=0.97, top=0.91, bottom=0.07)

    # ------------------------------------------------------------------
    # (a) Real-data Clustering-Only Delta chi^2 heatmap
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    im_a = ax.pcolormesh(LK, MS, d_cl, shading="gouraud", cmap="viridis", vmin=0.0, vmax=0.24)
    # Mark interpolated 15x15 grid points faintly to distinguish simulated vs interpolated
    ax.scatter(LK.ravel(), MS.ravel(), s=5, color="white", alpha=0.22, linewidths=0)
    ax.contour(LK, MS, d_lf, levels=[c95_lf], colors=["#93c5fd"], linestyles=["--"], linewidths=1.8)
    ax.contour(LK, MS, d_jt, levels=[c95_jt], colors=["#f8fafc"], linestyles=["-"], linewidths=2.0)
    _plot_benchmarks(ax, first=True)
    ax.plot([], [], "--", color="#93c5fd", lw=1.8, label=rf"LF-only 95% ($\Delta\chi^2={c95_lf:.2f}$)")
    ax.plot([], [], "-", color="#111827", lw=2.0, label=rf"Joint 95% ($\Delta\chi^2={c95_jt:.2f}$)")
    cb_a = fig.colorbar(im_a, ax=ax, pad=0.025, fraction=0.046)
    cb_a.set_label(r"Clustering-only $\Delta\chi^2_{\rm cl}$ (Real JADES)", fontsize=9.2)
    ax.set_xlabel(r"Pivot wavenumber $\log_{10}(k_p / [h\,\mathrm{Mpc}^{-1}])$")
    ax.set_ylabel(r"Blue-tilt spectral index $m_s$")
    ax.set_title(r"(a) Real Data: JADES Clustering-Only Surface ($\Delta\chi^2_{\rm PL-min}=0.23$)")
    ax.set_ylim(0.88, 2.84)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # ------------------------------------------------------------------
    # (b) Real-data Joint & Joint+dMlim Contours + Calibration Box
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    im_b = ax.pcolormesh(LK, MS, np.clip(d_jt, 0.0, 20.0), shading="gouraud", cmap="magma_r", vmin=0.0, vmax=18.0)
    ax.contour(LK, MS, d_lf, levels=[c95_lf], colors=["#2563eb"], linestyles=["--"], linewidths=2.0)
    ax.contour(LK, MS, d_jt, levels=[c95_jt], colors=["#111827"], linestyles=["-"], linewidths=2.3)
    ax.contour(LK, MS, d_dm, levels=[c95_dm], colors=["#d97706"], linestyles=["-."], linewidths=2.1)
    _plot_benchmarks(ax)
    ax.plot([], [], "--", color="#2563eb", lw=2.0, label=rf"LF-only 95% (area={prof['allowed_area_frac_95']['lf_only']:.1%})")
    ax.plot([], [], "-", color="#111827", lw=2.2, label=rf"Joint 95% (area={prof['allowed_area_frac_95']['joint']:.1%})")
    ax.plot([], [], "-.", color="#d97706", lw=2.1, label=rf"Joint+$\Delta M_{{\rm lim}}$ 95% (area={prof['allowed_area_frac_95']['joint_dmlim']:.1%})")
    cb_b = fig.colorbar(im_b, ax=ax, pad=0.025, fraction=0.046)
    cb_b.set_label(r"Joint $\Delta\chi^2_{\rm joint}$ (Real Data)", fontsize=9.2)
    ax.set_xlabel(r"Pivot wavenumber $\log_{10}(k_p / [h\,\mathrm{Mpc}^{-1}])$")
    ax.set_ylabel(r"Blue-tilt spectral index $m_s$")
    ax.set_title(r"(b) Real Data: Calibrated Joint Constraints & $\Delta M_{\rm lim}$ Degeneracy")
    ax.set_ylim(0.88, 2.84)
    ax.text(
        0.03, 0.96,
        rf"PL-null $(r+1)/(N+1)$ [$N=200$]:" + "\n"
        rf"LF: $p={mc['lf_only']['p_calibrated']:.3f}$ ({mc['lf_only']['r_exceed']}/200)" + "\n"
        rf"Joint: $p={mc['joint']['p_calibrated']:.3f}$ ({mc['joint']['r_exceed']}/200)" + "\n"
        rf"Joint+$\Delta M_{{\rm lim}}$: $p={mc['joint_dmlim']['p_calibrated']:.3f}$ ({mc['joint_dmlim']['r_exceed']}/200)",
        transform=ax.transAxes, va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#9ca3af", alpha=0.94),
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    # ------------------------------------------------------------------
    # (c) Forecast: LF-conditioned PL-vs-BT Minimum Separation at 5% Precision
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    im_c = ax.pcolormesh(LK, MS, np.log10(1.0 + fut5), shading="gouraud", cmap="YlOrRd", vmin=0.0, vmax=2.2)
    cs_f = ax.contour(LK, MS, fut5, levels=[4.0, 9.0, 25.0], colors=["#374151", "#111827", "#7f1d1d"], linestyles=[":", "--", "-"], linewidths=1.6)
    ax.clabel(cs_f, fmt={4.0: r"$\Delta\chi^2=4$", 9.0: r"$9$", 25.0: r"$25$"}, fontsize=7.8, inline=True)
    ax.contour(LK, MS, d_jt, levels=[c95_jt], colors=["#2563eb"], linestyles=["-"], linewidths=2.0)
    _plot_benchmarks(ax)
    ax.plot([], [], "-", color="#2563eb", lw=2.0, label="Current Real-Data Joint 95% Allowed")
    cb_c = fig.colorbar(im_c, ax=ax, pad=0.025, fraction=0.046)
    cb_c.set_label(r"$\log_{10}(1 + \Delta\chi^2_{\rm sep})$ (5% floor)", fontsize=9.2)
    ax.set_xlabel(r"Pivot wavenumber $\log_{10}(k_p / [h\,\mathrm{Mpc}^{-1}])$")
    ax.set_ylabel(r"Blue-tilt spectral index $m_s$")
    ax.set_title(r"(c) FORECAST: LF-Conditioned PL vs BT Separability ($5\%$ Bias Precision)")
    ax.set_ylim(0.88, 2.84)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # ------------------------------------------------------------------
    # (d) Calibrated Null Distributions & Matched-Covariance Detection Power
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    bins = np.linspace(0.0, 12.0, 25)
    for k, lbl, col in [
        ("lf_only", "LF-only PL nulls ($N=200$)", "#2563eb"),
        ("joint", "Joint PL nulls ($N=200$)", "#111827"),
        ("joint_dmlim", r"Joint+$\Delta M_{\rm lim}$ nulls", "#d97706"),
    ]:
        arr = np.asarray(mc[k]["dchi2_sorted"], dtype=np.float64)
        ax.hist(arr, bins=bins, density=True, histtype="step", lw=2.0, color=col, label=lbl)
        c95 = mc[k]["crit_95"]
        ax.axvline(c95, color=col, ls=":", lw=1.4, alpha=0.85)
    obs = prof["obs_dchi2"]
    ax.axvline(obs["lf"], color="#2563eb", ls="--", lw=1.8, label=rf"Obs LF $\Delta\chi^2={obs['lf']:.2f}$ ($p=0.005$)")
    ax.axvline(obs["jt"], color="#111827", ls="--", lw=1.8, label=rf"Obs Joint $\Delta\chi^2={obs['jt']:.2f}$ ($p=0.020$)")
    ax.axvline(obs["dm"], color="#d97706", ls="--", lw=1.8, label=rf"Obs +$\Delta M_{{\rm lim}}$ $\Delta\chi^2={obs['dm']:.2f}$ ($p=0.060$)")

    ax.set_xlabel(r"Profile likelihood ratio $\Delta\chi^2 \equiv \chi^2_{\rm PL} - \min\chi^2$")
    ax.set_ylabel(r"Probability density")
    ax.set_title(r"(d) Matched-Parity PL Null Calibration & BT Detection Power")
    ax.set_xlim(0.0, 11.5)
    ax.grid(True, alpha=0.25, ls=":")
    ax.text(
        0.54, 0.36,
        "Matched-Cov BT Power @ 95%:\n"
        rf"$\bullet$ BT1 (1$\times$ JADES): {mc['bt1_power_at_95']:.0%}" + "\n"
        "• BT1_ms2 (1× JADES): " + f"{mc['bt1ms2_1x_power_at_95']:.0%}\n"
        "• BT1_ms2 (3× matched): " + f"{mc['bt1ms2_3x_matched_power_at_95']:.0%}",
        transform=ax.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.30", fc="#ecfdf5", ec="#059669", alpha=0.95),
    )
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.suptitle(
        r"2D Blue-Tilt Discriminability: Current Data Separation vs Forecast & Mock-Calibrated Inference",
        fontsize=12.8, fontweight="bold", y=0.965,
    )
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig4_discriminability_heatmap.{ext}", dpi=300)
    plt.close(fig)
    print("[SAVED] fig4_discriminability_heatmap.{pdf,png}")


if __name__ == "__main__":
    main()
