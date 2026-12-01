"""Render PRD-width 4-panel Track D synthesis figure (figS2_colab512_and_closures_20261128.pdf)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path("/Users/amadeus/Documents/ChatGPT/论文/uvlf-clustering-bt")
RESULTS = ROOT / "results"
FIG_OUT = ROOT / "paper/figures/figS2_colab512_and_closures_20261128.pdf"
PNG_OUT = Path(
    "/Users/amadeus/.gemini/antigravity/brain/3f315641-2394-46af-aa0f-8b8962189f01/scratch/figS2_preview.png"
)

PRD_WIDE_IN = 168.0 / 25.4  # exact PRD two-column width (6.614 in)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.1,
        "axes.titlesize": 7.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 5.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.75,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    }
)


def main() -> None:
    syn = json.loads((RESULTS / "trackd_colab512_summary_20261128.json").read_text())
    ce = json.loads((RESULTS / "trackd_closure_extensions_20261128.json").read_text())
    mcmc_base = json.loads((RESULTS / "mcmc_summary.json").read_text())

    fig = plt.figure(figsize=(PRD_WIDE_IN, 6.25))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        left=0.08,
        right=0.975,
        top=0.952,
        bottom=0.075,
        wspace=0.38,
        hspace=0.35,
    )

    # -------------------------------------------------------------------------
    # Panel (a): gravityCU 512^3 vs 384^3 & 5-Model HMF Convergence
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axhspan(0.85, 1.15, color="#e2e8f0", alpha=0.65, label=r"$\pm 15\%$ band")
    ax_a.axhline(1.0, color="#475569", ls=":", lw=0.85)

    hmf5 = syn["nbody_512_eval"]["hmf_by_model"]
    hmf3 = json.loads((RESULTS / "trackd_12_summary_20261128.json").read_text())["hmf_gravitycu"]["hmf_by_model"]
    z_mk = {"z6": ("o", 3.2), "z8": ("s", 3.4), "z10": ("^", 4.0)}

    # Plot 512^3 PL & BT1 (filled) + 384^3 PL & BT1 (open) + 384^3 PL_z100 & BT1_ms25 (small/filled)
    for mkey, mlbl, col in [("PL", "PL", "#475569"), ("BT1", "BT1 (1, 1.5)", "#2563eb")]:
        for zk in ("z6", "z8", "z10"):
            mk, msz = z_mk[zk]
            rows3 = hmf3[mkey]["by_z"].get(zk, [])
            if rows3:
                ax_a.plot(
                    [r["log10_M_mid"] for r in rows3],
                    [r["sim_over_raw"] for r in rows3],
                    color=col,
                    marker=mk,
                    markersize=msz + 0.5,
                    mfc="none",
                    mew=0.85,
                    ls="none",
                    alpha=0.80,
                )
            rows5 = hmf5[mkey]["by_z"].get(zk, [])
            if rows5:
                ax_a.plot(
                    [r["log10_M_mid"] for r in rows5],
                    [r["sim_over_raw"] for r in rows5],
                    color=col,
                    marker=mk,
                    markersize=msz,
                    ls="none",
                    alpha=0.92,
                )
        ax_a.plot([], [], color=col, marker="o", markersize=3.4, lw=0, label=f"{mlbl} $512^3$")
        ax_a.plot([], [], color=col, marker="o", markersize=3.7, mfc="none", mew=0.85, lw=0, label=f"{mlbl} $384^3$")

    for mkey, mlbl, col, mk_ovr in [
        ("PL_z100", r"PL $z_{\rm i}=100$ $384^3$", "#0f766e", "x"),
        ("BT1_ms25", r"BT1 (1, 2.5) $384^3$", "#dc2626", None),
    ]:
        for zk in ("z6", "z8", "z10"):
            mk, msz = z_mk[zk]
            rows = hmf5[mkey]["by_z"].get(zk, [])
            if rows:
                ax_a.plot(
                    [r["log10_M_mid"] for r in rows],
                    [r["sim_over_raw"] for r in rows],
                    color=col,
                    marker=mk_ovr or mk,
                    markersize=msz - 0.2,
                    ls="none",
                    alpha=0.80,
                )
        ax_a.plot([], [], color=col, marker=mk_ovr or "o", markersize=3.3, lw=0, label=mlbl)

    ax_a.set_xlim(10.05, 11.98)
    ax_a.set_ylim(0.50, 1.44)
    ax_a.set_xlabel(r"$\log_{10}(M_{200\mathrm{m}}/M_\odot)$")
    ax_a.set_ylabel(r"$\phi_{\rm sim} / \phi_{\rm D16}$")
    ax_a.set_title(r"(a) gravityCU 5-Model & Resolution HMF", loc="left", pad=5)
    ax_a.grid(alpha=0.20, lw=0.5)
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="#cbd5e1", ncol=2, fontsize=4.7)
    ax_a.text(
        0.97,
        0.96,
        "$512^3/384^3$: 1.013 (PL), 1.007 (BT1)\n"
        "$z_i=100/50$: 0.977 (3.1% RMS)\n"
        r"BT1_ms25/PL ($M\geq 10^{11.1}$): 4.2% err",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=4.9,
        bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", lw=0.55),
    )

    # -------------------------------------------------------------------------
    # Panel (b): z=10 Nonlinear 1h+2h A_w(theta) vs Linear Limber (PL -> BT1_ms25)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    nl = syn["nonlinear_clustering_512"]
    ax_b.axvspan(1.0, 10.0, color="#fef3c7", alpha=0.55, label=r"JADES $1''$--$10''$ regime")

    b_styles = [
        ("PL_z100", "uv_dalmasso_lim", r"PL $z_i=100$ UV ($9.01\times$)", "#dc2626", "o", "-"),
        ("BT1", "Mge_10.3", r"BT1 $512^3$ $M_{10.3}$ ($1.90\times$)", "#2563eb", "^", "-"),
        ("BT1_ms2", "uv_dalmasso_lim", r"BT1_ms2 UV ($0.84\times$)", "#0f766e", "s", "-"),
        ("BT1_ms25", "uv_dalmasso_lim", r"BT1_ms25 UV ($0.48\times$)", "#7c3aed", "D", "-"),
    ]
    for mkey, skey, lbl, col, mk, ls in b_styles:
        row = nl[mkey]["z10"][skey]
        th = np.array(row["theta_arcsec"], dtype=float)
        aw_s = np.array([np.nan if v is None else float(v) for v in row["aw_spliced"]], dtype=float)
        aw_l = np.array(row["aw_lin_ref"], dtype=float)
        ok = np.isfinite(aw_s) & (aw_s > 0)
        ax_b.loglog(th[ok], aw_s[ok], color=col, marker=mk, markersize=3.4, ls=ls, lw=1.35, label=lbl)
        ax_b.loglog(th, aw_l, color=col, ls="--", lw=0.95, alpha=0.72)

    ax_b.plot([], [], color="#334155", ls="--", lw=0.95, label="Linear Limber ref")
    ax_b.set_xlim(0.88, 175.0)
    ax_b.set_ylim(0.13, 340.0)
    ax_b.set_xlabel(r"Angular separation $\theta$ [arcsec]")
    ax_b.set_ylabel(r"$A_w(\theta) = w(\theta)\,(\theta/1'')^{0.6}$")
    ax_b.set_title(r"(b) $z=10$ Nonlinear $A_w(\theta)$ vs Linear Limber", loc="left", pad=5)
    ax_b.grid(which="both", alpha=0.18, lw=0.45)
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#cbd5e1", ncol=1, fontsize=4.8)

    # -------------------------------------------------------------------------
    # Panel (c): Chabanier+19 LyA vs Track D UVLF + JADES Crossover
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.axvspan(2.432, 34.0, color="#dbeafe", alpha=0.38, label=r"UVLF+JADES unique ($k_p \gtrsim 2.4$)")

    lya_list = ce["chabanier19_lya"]["exclusion_vs_PL"]
    l_kp1 = [float(r["kp"]) for r in lya_list if r["1D_95"] != ">4.0"]
    l_1d = [float(r["1D_95"]) for r in lya_list if r["1D_95"] != ">4.0"]
    l_kp2 = [float(r["kp"]) for r in lya_list if r["2D_95"] != ">4.0"]
    l_2d = [float(r["2D_95"]) for r in lya_list if r["2D_95"] != ">4.0"]
    ax_c.plot(l_kp1, l_1d, color="#dc2626", marker="o", markersize=2.8, lw=1.45, label=r"Chabanier+19 Ly$\alpha$ 1D 95%")
    ax_c.plot(l_kp2, l_2d, color="#f97316", ls="--", lw=1.15, label=r"Chabanier+19 Ly$\alpha$ 2D 95%")

    g8 = syn["track1_closures"]["grid8_profile_curve"]
    g8_kp = [r["kp_hmpc"] for r in g8 if r["vs_min_1D_95"] is not None]
    g8_1d = [r["vs_min_1D_95"] for r in g8 if r["vs_min_1D_95"] is not None]
    ax_c.plot(g8_kp, g8_1d, color="#475569", ls="-.", lw=1.25, label="Track D Grid #8 (1D vs min)")

    m_kps = sorted(float(k) for k in mcmc_base["ext_blockcv_zevol"]["cond_ms95_by_kp"].keys())
    m_vals = [
        float(
            mcmc_base["ext_blockcv_zevol"]["cond_ms95_by_kp"][
                str(k) if str(k) in mcmc_base["ext_blockcv_zevol"]["cond_ms95_by_kp"] else f"{k:.1f}"
            ]["ms_95"]
        )
        for k in m_kps
    ]
    ax_c.plot(m_kps, m_vals, color="#2563eb", marker="s", markersize=3.0, lw=1.35, label="UVLF MCMC (ext_blockcv_zevol)")

    j_dict = ce["mcmc_extensions"]["joint_uvlf_jades_SOAPcal"]["cond_ms95_by_kp"]
    j_kps = sorted(float(k) for k, v in j_dict.items() if v.get("ms_95") is not None)
    j_vals = [
        float(j_dict[str(k) if str(k) in j_dict else f"{k:.1f}"]["ms_95"])
        for k in j_kps
    ]
    ax_c.plot(j_kps, j_vals, color="#0f766e", marker="D", markersize=3.0, lw=1.35, label="Joint UVLF+JADES (SOAP)")

    # Mark crossover with MCMC baseline
    cx = syn["track1_closures"]["chabanier19_lya"]["crossover_vs_mcmc_ext_blockcv_zevol"]
    ax_c.plot(cx["kp_hmpc"], cx["ms_95_at_cross"], marker="*", color="#0f172a", markersize=7.5, zorder=6)
    ax_c.annotate(
        f"Crossover\n$k_p={cx['kp_hmpc']:.2f}\\,h\\,\\mathrm{{Mpc}}^{{-1}}$",
        xy=(cx["kp_hmpc"], cx["ms_95_at_cross"]),
        xytext=(3.8, 2.25),
        fontsize=5.3,
        arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.7),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#94a3b8", lw=0.5),
    )

    ax_c.axhline(0.9649, color="#64748b", ls=":", lw=0.85)
    ax_c.set_xscale("log")
    ax_c.set_xlim(0.45, 34.0)
    ax_c.set_ylim(0.88, 4.10)
    ax_c.set_xlabel(r"Pivot scale $k_p\;[\,h\,\mathrm{Mpc}^{-1}]$")
    ax_c.set_ylabel(r"95% Upper Limit $m_{s,95}(k_p)$")
    ax_c.set_title(r"(c) Ly$\alpha$ Forest vs UVLF + JADES Crossover", loc="left", pad=5)
    ax_c.grid(which="both", alpha=0.18, lw=0.45)
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#cbd5e1", fontsize=4.9)

    # -------------------------------------------------------------------------
    # Panel (d): Systematic Closure Forest Plot at k_p = 1.0 h Mpc^-1
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    mc = syn["track1_closures"]["mcmc_comparison_at_kp1"]
    pr = syn["track1_closures"]["profile_comparison_at_kp1"]
    da = pr["dust_ablation"]

    entries = [
        # (label, value, color, marker)
        ("MCMC Baseline (ext_blockcv)", mc["baseline_ext_blockcv_zevol"]["ms_95"], "#2563eb", "s"),
        ("MCMC HMF marg. (±10.6%)", mc["hmf_marg_const_10p56"]["ms_95"], "#2563eb", "s"),
        ("MCMC HMF marg. (c0, c1)", mc["hmf_marg_c0c1_prior"]["ms_95"], "#2563eb", "s"),
        ("Joint JADES (T10)", mc["joint_uvlf_jades_T10"]["ms_95"], "#0f766e", "D"),
        ("Joint JADES (SOAP×0.93)", mc["joint_uvlf_jades_SOAPcal"]["ms_95"], "#0f766e", "D"),
        ("---", None, None, None),
        ("Prof. Grid #8 (sph. CV)", float(pr["grid8_baseline_sph_1D"]), "#475569", "o"),
        ("Prof. 21cmCU 3D PB CV", float(pr["cv_21cmcu_3d_pb_1D"]), "#7c3aed", "^"),
        ("Prof. Dust: None", float(da["none"]["limits_vs_min"]["1D_95"]), "#ea580c", "o"),
        ("Prof. Dust: SMC", float(da["smc"]["limits_vs_min"]["1D_95"]), "#ea580c", "o"),
        ("Prof. Dust: Meurer", float(da["meurer"]["limits_vs_min"]["1D_95"]), "#ea580c", "o"),
        ("Prof. Dust: Self-cons. β", float(da["smc_obs_selfconsistent"]["limits_vs_min"]["1D_95"]), "#ea580c", "o"),
        ("Prof. +z=14.5 (49pt)", float(pr["z145_sensitivity_49pt"]["limits_vs_min"]["1D_95"]), "#dc2626", "v"),
    ]

    ys = np.arange(len(entries))[::-1]
    y_ticks, y_lbls = [], []
    for y_pos, (lbl, val, col, mk) in zip(ys, entries):
        if val is None:
            ax_d.axhline(y_pos, color="#94a3b8", ls="--", lw=0.7)
            continue
        ax_d.plot([1.0, val], [y_pos, y_pos], color=col, lw=1.1, alpha=0.45)
        ax_d.plot(val, y_pos, color=col, marker=mk, markersize=4.2, zorder=4)
        ax_d.text(val + 0.04, y_pos, f"{val:.3f}", va="center", ha="left", fontsize=5.5, color="#0f172a")
        y_ticks.append(y_pos)
        y_lbls.append(lbl)

    ax_d.axvline(2.325, color="#2563eb", ls=":", lw=0.8, alpha=0.6)
    ax_d.axvline(3.024, color="#475569", ls=":", lw=0.8, alpha=0.6)
    ax_d.set_yticks(y_ticks)
    ax_d.set_yticklabels(y_lbls, fontsize=5.5)
    ax_d.set_xlim(1.60, 3.45)
    ax_d.set_ylim(-0.7, len(entries) - 0.3)
    ax_d.set_xlabel(r"$m_{s,95}(k_p = 1.0\,h\,\mathrm{Mpc}^{-1})$")
    ax_d.set_title("(d) Systematic Closure Sensitivity", loc="left", pad=5)
    ax_d.grid(axis="x", alpha=0.22, lw=0.5)

    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    PNG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT)
    fig.savefig(PNG_OUT, dpi=260)
    plt.close(fig)
    print(f"Saved {FIG_OUT} and {PNG_OUT}")


if __name__ == "__main__":
    main()
