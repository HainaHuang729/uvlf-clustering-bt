"""Publication-grade P3 (G5) figures:
1. fig_p3_data_audit_and_calibration.{pdf,png}
2. fig_p3_joint_constraints_and_forecast.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def make_fig1_audit_and_cal(d: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.2), dpi=220)
    plt.subplots_adjust(hspace=0.33, wspace=0.25, left=0.07, right=0.97, top=0.91, bottom=0.07)

    colors = {"PL": "#1f2937", "BT1": "#1d4ed8", "BT10": "#7c3aed", "BT1_ms2": "#dc2626", "BT3_ms25": "#059669"}

    # (a) gravityCU Non-Universal Bias Calibration b_h / b_T10 vs nu
    ax = axes[0, 0]
    b_sc = d["gravitycu_calibration"]["lomo_scatter_sample"]["bias"]
    nus = np.asarray(b_sc["nu"])
    mods = np.asarray(b_sc["mods"])
    raw = np.asarray(b_sc["raw"])
    cal = np.asarray(b_sc["cal"])
    for mod, mkr in [("PL", "o"), ("BT1", "s"), ("BT1_ms2", "^"), ("BT3_ms25", "D")]:
        sel = mods == mod
        # Bin by nu for clean plotting
        nb_edges = np.linspace(1.4, 4.4, 7)
        xs, ym_raw, ys_raw, ym_cal = [], [], [], []
        for i in range(len(nb_edges) - 1):
            m_b = sel & (nus >= nb_edges[i]) & (nus < nb_edges[i + 1])
            if np.sum(m_b) >= 3:
                xs.append(float(np.mean(nus[m_b])))
                ym_raw.append(float(np.mean(raw[m_b])))
                ys_raw.append(float(np.std(raw[m_b], ddof=1) / np.sqrt(np.sum(m_b))))
                ym_cal.append(float(np.mean(cal[m_b])))
        ax.errorbar(xs, ym_raw, yerr=ys_raw, fmt=f"{mkr}--", color=colors[mod], alpha=0.55, lw=1.2, ms=4.5, capsize=2.0, label=f"{mod} raw $b_h/b_{{T10}}$")
        ax.plot(xs, ym_cal, f"{mkr}-", color=colors[mod], lw=1.8, ms=5.0, label=f"{mod} cal resid")
    ax.axhline(1.0, color="#111827", ls=":", lw=1.0)
    cal_info = d["gravitycu_calibration"]["bias_cal"]
    ax.text(
        0.03, 0.94,
        f"RMS: {cal_info['raw_rms']*100:.1f}% $\\rightarrow$ {cal_info['cal_rms']*100:.1f}%\n"
        f"HMF RMS: {d['gravitycu_calibration']['hmf_cal']['raw_rms']*100:.1f}% $\\rightarrow$ {d['gravitycu_calibration']['hmf_cal']['cal_rms']*100:.1f}%",
        transform=ax.transAxes, va="top", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d1d5db", alpha=0.9),
    )
    ax.set_xlabel(r"Peak height $\nu = \delta_c / \sigma(M,z)$")
    ax.set_ylabel(r"Halo bias ratio $b_h / b_{\rm T10}$ (raw vs cal)")
    ax.set_title(r"(a) $\mathtt{gravityCU}$ Non-Universal $b_h(\nu,n_{\rm eff})$ Calibration")
    ax.set_ylim(0.84, 1.18)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="lower right", ncol=2, fontsize=7.5, frameon=True, framealpha=0.9)

    # (b) Nonlinear Limber R_NL(theta, z=6.5, 8.5)
    ax = axes[0, 1]
    th = d["r_nl_audit"]["thetas_arcsec"]
    ax.axvspan(30.0, 150.0, color="#dbeafe", alpha=0.45, label=r"Linear Limber window ($30''$–$150''$)")
    for z_s, ls in [("6.5", "-"), ("8.5", "--")]:
        zb = d["r_nl_audit"]["by_z"][z_s]
        for mod in ("PL", "BT1", "BT1_ms2"):
            ax.plot(th, zb[mod]["R_NL"], ls=ls, marker="o", ms=4.2, lw=1.7, color=colors[mod], label=f"{mod} ($z={z_s}$)")
    ax.axhline(1.0, color="#111827", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xticks(th)
    ax.set_xticklabels([f"{int(x)}''" for x in th])
    ax.set_xlabel(r"Angular scale $\theta$ [arcsec]")
    ax.set_ylabel(r"Nonlinear Limber ratio $R_{\rm NL} = w_{\rm NL}/w_{\rm lin}$")
    ax.set_title(r"(b) Nonlinear Matter-Projection Audit ($\mathtt{gravityCU}$ $P_{mm}$)")
    ax.set_ylim(0.30, 1.55)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="lower right", ncol=2, fontsize=7.5, frameon=True, framealpha=0.92)

    # (c) Dalmasso+24 6-bin fixed-UVLF comparison + LP upper ceiling
    ax = axes[1, 0]
    zs_d = [5.5, 6.5, 7.4, 8.5, 9.3, 10.6]
    b_obs = d["dalmasso24_controlled_comparison"]["b_obs_p18"]
    b_err = d["dalmasso24_controlled_comparison"]["b_err_p18"]
    ax.errorbar(zs_d, b_obs, yerr=b_err, fmt="ko", ms=6.0, lw=1.6, capsize=3.0, zorder=10, label="JADES Dalmasso+24 (P18)")

    dm_by_mod = d["dalmasso24_controlled_comparison"]["by_model"]
    for mod in ("PL", "BT1", "BT1_ms2", "BT3_ms25"):
        ax.plot(zs_d, dm_by_mod[mod]["b_pred_nom"], "o-", color=colors[mod], lw=1.7, ms=4.0, label=f"{mod} nom ($M_{{\\rm lim}}$)")
        ax.plot(zs_d, dm_by_mod[mod]["b_max_lp_nom"], "--", color=colors[mod], lw=1.3, alpha=0.75)
    ax.fill_between(zs_d, dm_by_mod["PL"]["b_pred_nom"], dm_by_mod["PL"]["b_pred_m05"], color=colors["PL"], alpha=0.14, label=r"PL completeness ($M_{\rm lim}-0.5$)")
    ax.plot([], [], "k--", lw=1.3, label=r"Central-only LP upper ceiling $b_{\max}$")
    ax.set_xlabel(r"Redshift $z$")
    ax.set_ylabel(r"Galaxy linear bias $b_g(z)$")
    ax.set_title(r"(c) JADES Dalmasso+24 vs Calibrated Models & LP Ceilings")
    ax.set_ylim(1.5, 13.5)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

    # (d) PL-null Mock Delta chi^2 Calibration CDF (Davies' Problem)
    ax = axes[1, 1]
    dchi2_s = np.asarray(d["mock_calibration"]["pl_null_dchi2_sorted"], dtype=np.float64)
    cdf_emp = np.arange(1, len(dchi2_s) + 1) / float(len(dchi2_s))
    ax.step(dchi2_s, cdf_emp, where="post", color="#1d4ed8", lw=2.2, label=f"Empirical PL Mocks ($N={d['mock_calibration']['n_pl_mocks']}$)")
    xs_chi = np.linspace(0.01, max(12.0, float(np.max(dchi2_s)) + 1.0), 300)
    from scipy.stats import chi2
    ax.plot(xs_chi, chi2.cdf(xs_chi, df=1), "k--", lw=1.4, label=r"Naive Wilks $\chi^2_1$")
    ax.plot(xs_chi, chi2.cdf(xs_chi, df=2), "r:", lw=1.6, label=r"Naive Wilks $\chi^2_2$")
    c95 = d["mock_calibration"]["crit_95"]
    obs_dc = d["unified_inference_2d"]["data_dchi2_joint"]
    ax.axvline(c95, color="#1d4ed8", ls="-.", lw=1.4, label=f"Calibrated 95% crit = {c95:.2f}")
    ax.axvline(obs_dc, color="#059669", ls="-", lw=2.0, label=f"Real data $\\Delta\\chi^2={obs_dc:.2f}$ ($p={d['unified_inference_2d']['data_p_calibrated']:.3f}$)")
    ax.axhline(0.95, color="#6b7280", ls=":", lw=0.9)
    ax.set_xlabel(r"Profile $\Delta\chi^2 = \chi^2_{\rm PL} - \min_{k_p,m_s}\chi^2$")
    ax.set_ylabel("Cumulative Probability (CDF)")
    ax.set_title(r"(d) Davies' Problem Mock Calibration ($m_s=n_s$ PL Null)")
    ax.set_xlim(0.0, min(14.0, float(np.max(dchi2_s)) + 1.5))
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.92)

    fig.suptitle(r"Observational Clustering Audit, $\mathtt{gravityCU}$ Calibration & Mock Null Calibration", fontsize=13.0, fontweight="bold", y=0.965)
    fig.savefig(out_dir / "fig_p3_data_audit_and_calibration.pdf")
    fig.savefig(out_dir / "fig_p3_data_audit_and_calibration.png")
    plt.close(fig)


def make_fig2_constraints_and_forecast(d: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=220)
    plt.subplots_adjust(wspace=0.26, left=0.05, right=0.98, top=0.84, bottom=0.13)

    u2d = d["unified_inference_2d"]
    kp = np.asarray(u2d["kp_grid"])
    ms = np.asarray(u2d["ms_grid"])
    KP, MS = np.meshgrid(kp, ms, indexing="ij")
    c95_cal = d["mock_calibration"]["crit_95"]
    c68_cal = d["mock_calibration"]["crit_68"]

    # (a) Unified-Prior 2D Joint Constraints + LP Ceiling
    ax = axes[0]
    g_jt = np.asarray(u2d["grids"]["chi2_joint"])
    dchi_jt = g_jt - np.min(g_jt)
    g_lf = np.asarray(u2d["grids"]["chi2_lf"])
    dchi_lf = g_lf - np.min(g_lf)
    g_cl = np.asarray(u2d["grids"]["chi2_cl"])
    dchi_cl = g_cl - np.min(g_cl)
    g_lp = np.asarray(u2d["grids"]["chi2_lp_ceil_nom"])

    cf = ax.contourf(KP, MS, np.clip(dchi_jt, 0.0, 20.0), levels=np.linspace(0, 18, 19), cmap="Blues_r", alpha=0.80)
    ax.contour(KP, MS, dchi_lf, levels=[c95_cal], colors=["#4b5563"], linestyles=["--"], linewidths=1.5)
    ax.contour(KP, MS, dchi_jt, levels=[c68_cal, c95_cal], colors=["#f8fafc", "#1d4ed8"], linestyles=[":", "-"], linewidths=[1.6, 2.3])
    # LP central-only ceiling chi2 = 4.0 (2sigma hard model-independent upper bound!)
    ax.contour(KP, MS, g_lp, levels=[4.0], colors=["#dc2626"], linestyles=["-"], linewidths=2.0)

    # Legend proxies + simulated points
    ax.plot([], [], color="#4b5563", ls="--", lw=1.5, label=r"LF-only (95% cal)")
    ax.plot([], [], color="#1d4ed8", ls="-", lw=2.3, label=f"LF+Clust Joint ($\\Delta\\chi^2={c95_cal:.2f}$)")
    ax.plot([], [], color="#dc2626", ls="-", lw=2.0, label=r"LP Central Ceiling ($\chi^2_{\rm ceil}=4$)")
    for kpt, mst, mname in [(1.0, 1.5, "BT1"), (1.0, 2.0, "BT1m2"), (3.0, 2.5, "BT3"), (10.0, 1.5, "BT10")]:
        ax.plot(kpt, mst, "*", color="#f59e0b", markeredgecolor="black", ms=9.5, zorder=10)
        ax.text(kpt * 1.07, mst + 0.04, mname, fontsize=8.0, fontweight="bold", color="#111827")

    ax.text(
        7.8, 1.06,
        "Clustering-only:\nall $(k_p, m_s)$ allowed\nat 95% CL",
        fontsize=7.5, color="#065f46", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#a7f3d0", alpha=0.92),
    )
    ax.text(0.54, 2.55, "Excluded\n(95%)", fontsize=8.0, fontweight="bold", color="#991b1b")

    ax.axhline(0.9649, color="#111827", ls=":", lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel(r"Pivot scale $k_p\ [h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"Small-scale spectral index $m_s$")
    ax.set_title(r"(a) Unified-Prior 95% CL & LP Ceiling Bounds")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.92)

    # (b) Systematic Robustness (Completeness dM_lim, f_duty=1, LP-m05)
    ax = axes[1]
    g_dm = np.asarray(u2d["grids"]["chi2_joint_dmlim"])
    dchi_dm = g_dm - np.min(g_dm)
    g_f1 = np.asarray(u2d["grids"]["chi2_joint_fd1"])
    dchi_f1 = g_f1 - np.min(g_f1)
    g_lp05 = np.asarray(u2d["grids"]["chi2_lp_ceil_m05"])

    ax.contour(KP, MS, dchi_jt, levels=[c95_cal], colors=["#1d4ed8"], linestyles=["-"], linewidths=2.2)
    ax.contour(KP, MS, dchi_dm, levels=[c95_cal], colors=["#059669"], linestyles=["--"], linewidths=2.0)
    ax.contour(KP, MS, dchi_f1, levels=[c95_cal], colors=["#7c3aed"], linestyles=["-."], linewidths=1.9)
    ax.contour(KP, MS, g_lp05, levels=[4.0], colors=["#dc2626"], linestyles=[":"], linewidths=2.0)

    ax.plot([], [], color="#1d4ed8", ls="-", lw=2.2, label=r"Nominal LF+Clust ($f_{\rm duty}$ free)")
    ax.plot([], [], color="#059669", ls="--", lw=2.0, label=r"+ Completeness $\Delta M_{\rm lim}$ prior")
    ax.plot([], [], color="#7c3aed", ls="-.", lw=1.9, label=r"Fixed $f_{\rm duty}=1$ (optimistic)")
    ax.plot([], [], color="#dc2626", ls=":", lw=2.0, label=r"LP Ceiling ($M_{\rm lim}-0.5$)")
    ax.axhline(0.9649, color="#111827", ls=":", lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel(r"Pivot scale $k_p\ [h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"Small-scale spectral index $m_s$")
    ax.set_title(r"(b) Completeness & $f_{\rm duty}$ Sensitivity Contours")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

    # (c) Future Survey Forecast (5% & 10% clustering precision at z=6..10 M<-18)
    ax = axes[2]
    fc = d["forecast"]["future_survey_z6to10_M18"]
    KPF, MSF = np.meshgrid(np.asarray(fc["kp_grid"]), np.asarray(fc["ms_grid"]), indexing="ij")
    dc10 = np.asarray(fc["dchi2_10pct"])
    dc5 = np.asarray(fc["dchi2_5pct"])

    ax.contour(KP, MS, dchi_jt, levels=[c95_cal], colors=["#9ca3af"], linestyles=["--"], linewidths=1.8)
    ax.contour(KPF, MSF, dc10, levels=[c95_cal], colors=["#2563eb"], linestyles=["-"], linewidths=2.1)
    ax.contour(KPF, MSF, dc5, levels=[c95_cal], colors=["#dc2626"], linestyles=["-"], linewidths=2.3)

    ax.plot([], [], color="#9ca3af", ls="--", lw=1.8, label="Current JADES + UVLF (95% cal)")
    ax.plot([], [], color="#2563eb", ls="-", lw=2.1, label=r"Future 10% $b_g$ ($z=6$–10, $M<-18$)")
    ax.plot([], [], color="#dc2626", ls="-", lw=2.3, label=r"Future 5% $b_g$ ($z=6$–10, $M<-18$)")
    ax.text(0.58, 2.05, "Excluded\nby future\nsurveys\n(95% CL)", fontsize=7.8, fontweight="bold", color="#991b1b")
    # Context vertical bars for Ly-alpha (k ~ 16) and MW sats (k ~ 40 -> off right edge)
    ax.axvline(16.0, color="#d97706", ls=":", lw=1.5, label=r"Ly$\alpha$ forest $k_{\max}\sim 16$")
    ax.axhline(0.9649, color="#111827", ls=":", lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel(r"Pivot scale $k_p\ [h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"Small-scale spectral index $m_s$")
    ax.set_title(r"(c) Forecast Reach for 5%–10% High-$z$ Bias Surveys")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.suptitle(r"Small-Scale Primordial Power Constraints & Next-Generation Reach ($\mathtt{gravityCU}$-Calibrated)", fontsize=13.0, fontweight="bold", y=0.955)
    fig.savefig(out_dir / "fig_p3_joint_constraints_and_forecast.pdf")
    fig.savefig(out_dir / "fig_p3_joint_constraints_and_forecast.png")
    plt.close(fig)


def main() -> None:
    res_path = Path("/Users/amadeus/Documents/ChatGPT/论文/uvlf-clustering-bt/results/p3_inference_20261204/p3_inference_and_mocks_results.json")
    d = json.loads(res_path.read_text(encoding="utf-8"))
    make_fig1_audit_and_cal(d, res_path.parent)
    make_fig2_constraints_and_forecast(d, res_path.parent)
    print(f"[SAVED] P3 figures in {res_path.parent}")


if __name__ == "__main__":
    main()
