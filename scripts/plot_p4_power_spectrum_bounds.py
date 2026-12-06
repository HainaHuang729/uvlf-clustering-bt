"""Publication-grade Fig. 5: Projected Constraints in Primordial and Linear Matter Power Space."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

H = 0.6736
NS = 0.9649
AS_PL = 2.100e-9
K0_MPC = 0.05  # Planck pivot in Mpc^-1
K0_HMPC = K0_MPC / H


def compute_envelope(k_eval: np.ndarray, kp_grid: np.ndarray, ms_grid: np.ndarray, allowed_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute min/max broken power-law enhancement E(k) over allowed (k_p, m_s) region."""
    ik, im = np.where(allowed_mask)
    if len(ik) == 0:
        return np.ones_like(k_eval), np.ones_like(k_eval)
    kp_sel = kp_grid[ik]
    ms_sel = ms_grid[im]
    # Vectorized (N_k, N_allowed) evaluation
    ratio = np.maximum(1.0, k_eval[:, None] / kp_sel[None, :]) ** (ms_sel[None, :] - NS)
    return np.min(ratio, axis=1), np.max(ratio, axis=1)


def main() -> None:
    root = Path("/Users/amadeus/Documents/ChatGPT/论文/uvlf-clustering-bt")
    p3_path = root / "results/p3_inference_20261204/p3_inference_and_mocks_results.json"
    pk_path = root / "configs/cosmocu_planck18_pk.txt"
    out_dir = p3_path.parent

    d = json.loads(p3_path.read_text(encoding="utf-8"))
    pk_raw = np.loadtxt(pk_path, dtype=np.float64)
    k_pk_in, p_pk_in = pk_raw[:, 0], pk_raw[:, 1]
    ord_p = np.argsort(k_pk_in)
    k_pk_in, p_pk_in = k_pk_in[ord_p], p_pk_in[ord_p]

    u2d = d["unified_inference_2d"]
    kp = np.asarray(u2d["kp_grid"], dtype=np.float64)
    ms = np.asarray(u2d["ms_grid"], dtype=np.float64)
    c95 = float(d["mock_calibration"]["crit_95"])

    g_lf = np.asarray(u2d["grids"]["chi2_lf"], dtype=np.float64)
    g_jt = np.asarray(u2d["grids"]["chi2_joint"], dtype=np.float64)
    g_dm = np.asarray(u2d["grids"]["chi2_joint_dmlim"], dtype=np.float64)
    g_lp = np.asarray(u2d["grids"]["chi2_lp_ceil_nom"], dtype=np.float64)

    fc = d["forecast"]["future_survey_z6to10_M18"]
    kpf = np.asarray(fc["kp_grid"], dtype=np.float64)
    msf = np.asarray(fc["ms_grid"], dtype=np.float64)
    dc10 = np.asarray(fc["dchi2_10pct"], dtype=np.float64)
    dc5 = np.asarray(fc["dchi2_5pct"], dtype=np.float64)

    k_full = np.geomspace(0.02, 45.0, 400)
    pzeta_pl_full = AS_PL * ((k_full / K0_HMPC) ** (NS - 1.0))

    _, emax_lf = compute_envelope(k_full, kp, ms, (g_lf - np.min(g_lf)) <= c95)
    emin_jt, emax_jt = compute_envelope(k_full, kp, ms, (g_jt - np.min(g_jt)) <= c95)
    _, emax_dm = compute_envelope(k_full, kp, ms, (g_dm - np.min(g_dm)) <= c95)
    _, emax_lp = compute_envelope(k_full, kp, ms, g_lp <= 4.0)
    _, emax_f10 = compute_envelope(k_full, kpf, msf, dc10 <= c95)
    _, emax_f5 = compute_envelope(k_full, kpf, msf, dc5 <= c95)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.5,
            "legend.fontsize": 7.6,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "axes.linewidth": 0.9,
        }
    )

    fig = plt.figure(figsize=(14.0, 6.1), dpi=220)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.12, 1.0], hspace=0.10, wspace=0.25, left=0.07, right=0.97, top=0.87, bottom=0.11)

    # Wavenumber masks distinguishing directly probed halo-mass range [0.5, 10] vs extension [10, 20]
    m_prob = (k_full >= 0.45) & (k_full <= 10.0)
    m_ext = (k_full >= 10.0) & (k_full <= 20.5)

    def plot_env_split(ax: plt.Axes, k_arr: np.ndarray, y_arr: np.ndarray, color: str, lw: float, label: str, ls_main: str = "-") -> None:
        ax.plot(k_arr[m_prob], y_arr[m_prob], color=color, lw=lw, ls=ls_main, label=label)
        ax.plot(k_arr[m_ext], y_arr[m_ext], color=color, lw=lw * 0.85, ls="--", alpha=0.85)

    # ------------------------------------------------------------------
    # Panel (a): Primordial Curvature Power Spectrum P_zeta(k)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[:, 0])
    ax_a.axvspan(0.02, 0.20, color="#e5e7eb", alpha=0.55)
    ax_a.text(0.058, 1.45e-9, "Planck\nCMB", ha="center", va="bottom", fontsize=8.0, color="#374151")

    ax_a.plot(k_full, pzeta_pl_full, color="#111827", lw=2.0, label=r"Planck 2018 PL ($n_s=0.9649$)")

    # Reference simulated BT curves
    for mod, kpt, mst, col, ls in [
        ("BT1 (1, 1.5)", 1.0, 1.5, "#60a5fa", ":"),
        ("BT1_ms2 (1, 2.0)", 1.0, 2.0, "#f87171", ":"),
        ("BT3_ms25 (3, 2.5)", 3.0, 2.5, "#34d399", ":"),
    ]:
        e_ref = np.maximum(1.0, k_full / kpt) ** (mst - NS)
        ax_a.plot(k_full[k_full <= 25.0], (pzeta_pl_full * e_ref)[k_full <= 25.0], color=col, lw=1.25, ls=ls, label=f"Sim ref: {mod}")

    # Upper bounds
    plot_env_split(ax_a, k_full, pzeta_pl_full * emax_lf, "#6b7280", 1.5, r"LF-only (95% cal UB)", ls_main="-.")
    plot_env_split(ax_a, k_full, pzeta_pl_full * emax_dm, "#059669", 1.5, r"LF+JADES $+\Delta M_{\rm lim}$ (95% cal UB)", ls_main=":")
    plot_env_split(ax_a, k_full, pzeta_pl_full * emax_jt, "#1d4ed8", 2.3, r"LF+JADES Nominal (95% cal UB)")
    plot_env_split(ax_a, k_full, pzeta_pl_full * emax_lp, "#dc2626", 2.0, r"Central-only LP Ceiling ($\chi^2_{\rm ceil}=4$)")
    plot_env_split(ax_a, k_full, pzeta_pl_full * emax_f10, "#0284c7", 1.7, r"Future 10% $b_g$ ($z=6$–10, 95% UB)", ls_main="-.")
    plot_env_split(ax_a, k_full, pzeta_pl_full * emax_f5, "#991b1b", 2.0, r"Future 5% $b_g$ ($z=6$–10, 95% UB)", ls_main="-")

    # Shade excluded region above the model-independent LP ceiling over probed + extended scales
    m_shade = (k_full >= 0.5) & (k_full <= 20.0)
    ax_a.fill_between(
        k_full[m_shade],
        (pzeta_pl_full * np.minimum(emax_jt, emax_lp))[m_shade],
        6.0e-7,
        color="#fee2e2",
        alpha=0.42,
    )
    ax_a.text(
        1.95, 2.15e-7,
        "Excluded by LP Ceiling / Joint 95%\n(solid: probed $k\\leq 10$; dashed: $k\\leq 20$)",
        fontsize=7.9, fontweight="bold", color="#991b1b", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fee2e2", ec="none", alpha=0.88),
    )

    # Top literature scale indicators (Chabanier+19 / Boera+19 Lya, Nadler+21 MW sats)
    ax_a.annotate("", xy=(16.0, 4.6e-7), xytext=(0.5, 4.6e-7), arrowprops=dict(arrowstyle="<->", color="#b45309", lw=1.3))
    ax_a.text(2.8, 5.05e-7, r"Ly$\alpha$ forest ($k\sim 0.5$–$16$)", fontsize=7.8, color="#92400e", ha="center")
    ax_a.axvline(40.0, color="#7c3aed", ls=":", lw=1.2)
    ax_a.text(35.0, 5.5e-9, r"MW sats ($k\sim 40$)", fontsize=7.6, color="#6d28d9", rotation=90, va="bottom", ha="right")

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(0.025, 45.0)
    ax_a.set_ylim(1.2e-9, 7.0e-7)
    ax_a.set_xlabel(r"Comoving wavenumber $k\ [h\,\mathrm{Mpc}^{-1}]$")
    ax_a.set_ylabel(r"Primordial curvature spectrum $\mathcal{P}_\zeta(k)$")
    ax_a.set_title(r"(a) Constraints Projected onto Primordial Spectrum $\mathcal{P}_\zeta(k)$")
    ax_a.grid(alpha=0.25, ls=":")
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.90), fontsize=7.1, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (b): Linear Matter Power Spectrum P(k, z=0) [top right]
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    k_right = np.geomspace(0.25, 20.0, 250)
    p_pl_right = np.exp(np.interp(np.log(k_right), np.log(k_pk_in), np.log(p_pk_in)))
    mr_p = (k_right >= 0.45) & (k_right <= 10.0)
    mr_e = k_right >= 10.0

    _, r_jt = compute_envelope(k_right, kp, ms, (g_jt - np.min(g_jt)) <= c95)
    _, r_lp = compute_envelope(k_right, kp, ms, g_lp <= 4.0)
    _, r_f5 = compute_envelope(k_right, kpf, msf, dc5 <= c95)
    _, r_lf = compute_envelope(k_right, kp, ms, (g_lf - np.min(g_lf)) <= c95)

    ax_b.plot(k_right, p_pl_right, color="#111827", lw=2.0, label=r"Planck 2018 PL ($z=0$)")
    for arr_r, col, lw, lbl, ls in [
        (r_lf, "#6b7280", 1.4, "LF-only 95% UB", "-."),
        (r_jt, "#1d4ed8", 2.1, "LF+JADES 95% UB", "-"),
        (r_lp, "#dc2626", 1.8, "LP Ceiling UB", "-"),
        (r_f5, "#991b1b", 1.8, "Future 5% 95% UB", "-"),
    ]:
        ax_b.plot(k_right[mr_p], (p_pl_right * arr_r)[mr_p], color=col, lw=lw, ls=ls, label=lbl)
        ax_b.plot(k_right[mr_e], (p_pl_right * arr_r)[mr_e], color=col, lw=lw * 0.85, ls="--", alpha=0.85)
    ax_b.fill_between(k_right[k_right >= 0.5], (p_pl_right * np.minimum(r_jt, r_lp))[k_right >= 0.5], 2.0e4, color="#fee2e2", alpha=0.40)

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(0.25, 20.0)
    ax_b.set_ylim(0.12, 6000.0)
    ax_b.tick_params(labelbottom=False)
    ax_b.set_ylabel(r"$P_{\rm lin}(k, z=0)\ [h^{-3}\mathrm{Mpc}^3]$")
    ax_b.set_title(r"(b) Linear Matter Power Spectrum & Fractional Enhancement")
    ax_b.grid(alpha=0.25, ls=":")
    ax_b.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92, ncol=2)

    # ------------------------------------------------------------------
    # Panel (c): Ratio P(k) / P_PL(k) [bottom right]
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 1], sharex=ax_b)
    _, r_dm = compute_envelope(k_right, kp, ms, (g_dm - np.min(g_dm)) <= c95)
    _, r_f10 = compute_envelope(k_right, kpf, msf, dc10 <= c95)
    rmin_jt, _ = compute_envelope(k_right, kp, ms, (g_jt - np.min(g_jt)) <= c95)

    ax_c.axhline(1.0, color="#111827", lw=1.6)
    for arr_r, col, lw, ls in [
        (r_lf, "#6b7280", 1.4, "-."),
        (r_dm, "#059669", 1.4, ":"),
        (r_jt, "#1d4ed8", 2.1, "-"),
        (r_lp, "#dc2626", 1.8, "-"),
        (r_f10, "#0284c7", 1.6, "-."),
        (r_f5, "#991b1b", 1.9, "-"),
    ]:
        ax_c.plot(k_right[mr_p], arr_r[mr_p], color=col, lw=lw, ls=ls)
        ax_c.plot(k_right[mr_e], arr_r[mr_e], color=col, lw=lw * 0.85, ls="--", alpha=0.85)
    # Also show nominal Joint lower 95% edge gently
    ax_c.fill_between(k_right[mr_p], rmin_jt[mr_p], r_jt[mr_p], color="#93c5fd", alpha=0.22)
    ax_c.fill_between(k_right[k_right >= 0.5], np.minimum(r_jt, r_lp)[k_right >= 0.5], 300.0, color="#fee2e2", alpha=0.40)

    # Annotate exact quantitative benchmarks at k=2 and k=5 h/Mpc cleanly without curve overlap
    k_bms = np.array([2.0, 5.0])
    _, v_jt = compute_envelope(k_bms, kp, ms, (g_jt - np.min(g_jt)) <= c95)
    _, v_f5 = compute_envelope(k_bms, kpf, msf, dc5 <= c95)
    ax_c.scatter(k_bms, v_jt, color="#1d4ed8", s=22, zorder=8)
    ax_c.scatter(k_bms, v_f5, color="#991b1b", s=22, zorder=8)
    ax_c.annotate(f"{v_jt[0]:.2f}$\\times$", xy=(2.0, v_jt[0]), xytext=(1.60, 3.65), fontsize=7.6, color="#1d4ed8", fontweight="bold", ha="right",
                  arrowprops=dict(arrowstyle="-", color="#1d4ed8", lw=0.7, alpha=0.7))
    ax_c.annotate(f"{v_jt[1]:.2f}$\\times$", xy=(5.0, v_jt[1]), xytext=(5.5, 4.9), fontsize=7.6, color="#1d4ed8", fontweight="bold", ha="left",
                  arrowprops=dict(arrowstyle="-", color="#1d4ed8", lw=0.7, alpha=0.7))
    ax_c.text(2.15, 1.07, f"{v_f5[0]:.2f}$\\times$", fontsize=7.4, color="#991b1b", ha="left", fontweight="bold")
    ax_c.text(5.15, 1.72, f"{v_f5[1]:.2f}$\\times$", fontsize=7.4, color="#991b1b", ha="left", fontweight="bold")

    ax_c.axvline(10.0, color="#4b5563", ls=":", lw=1.0)
    ax_b.axvline(10.0, color="#4b5563", ls=":", lw=1.0)
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.85, 160.0)
    ax_c.set_xlabel(r"Comoving wavenumber $k\ [h\,\mathrm{Mpc}^{-1}]$")
    ax_c.set_ylabel(r"$P(k) / P_{\rm PL}(k)$")
    ax_c.grid(alpha=0.25, ls=":")

    fig.suptitle(
        r"Small-Scale Power-Spectrum Upper-Bound Envelopes Projected from $(k_p, m_s)$ Constraints",
        fontsize=12.8,
        fontweight="bold",
        y=0.955,
    )

    out_pdf = out_dir / "fig_p4_power_spectrum_constraints.pdf"
    out_png = out_dir / "fig_p4_power_spectrum_constraints.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png)
    plt.close(fig)

    fig5_dst = root / "paper/figures/fig5_power_spectrum_constraints.pdf"
    shutil.copy2(out_pdf, fig5_dst)
    print(f"[SAVED] {out_pdf}")
    print(f"[SAVED] {out_png}")
    print(f"[COPIED] {fig5_dst}")


if __name__ == "__main__":
    main()
