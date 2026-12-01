"""Render PRD-width 4-panel GPU validation summary figure (figS1_gpu_validation_20261128.pdf)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np

ROOT = Path("/Users/amadeus/Documents/ChatGPT/论文/uvlf-clustering-bt")
RESULTS = ROOT / "results"
FIG_OUT = ROOT / "paper/figures/figS1_gpu_validation_20261128.pdf"
PNG_OUT = Path(
    "/Users/amadeus/.gemini/antigravity/brain/3f315641-2394-46af-aa0f-8b8962189f01/scratch/figS1_gpu_validation_20261128.png"
)

PRD_WIDE_IN = 168.0 / 25.4  # exact native PRD two-column width (6.614 in)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.2,
        "axes.titlesize": 7.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.3,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 5.8,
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
    cv_imp = json.loads((RESULTS / "cv_21cmcu_impact_20261128.json").read_text())
    reion_raw = json.loads((RESULTS / "reion_21cmcu_trackd_20261128.json").read_text())
    summary = json.loads((RESULTS / "trackd_12_summary_20261128.json").read_text())

    fig = plt.figure(figsize=(PRD_WIDE_IN, 5.95))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        left=0.08,
        right=0.985,
        top=0.955,
        bottom=0.078,
        wspace=0.25,
        hspace=0.33,
    )

    # -------------------------------------------------------------------------
    # Panel (a): 3D 21cmCU Pencil-Beam CV Ratio vs Redshift
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    rows_cv = cv_imp["comparison_table"]
    area_styles = [
        (14.0, r"Deep $14\,\mathrm{arcmin}^2$ (Bouwens+21)", "#0f766e", "o", "-"),
        (50.5, r"Deep $50.5\,\mathrm{arcmin}^2$ (Donnan+24)", "#0f766e", "s", "--"),
        (210.0, r"Med $210\,\mathrm{arcmin}^2$ (Bouwens+21)", "#2563eb", "^", "-"),
        (369.2, r"Wide $369.2\,\mathrm{arcmin}^2$ (Donnan+24)", "#2563eb", "D", "--"),
        (890.0, r"Wide $890\,\mathrm{arcmin}^2$ (Bouwens+21)", "#7c3aed", "v", "-"),
    ]
    for area, lbl, col, mk, ls in area_styles:
        sub = sorted([r for r in rows_cv if abs(r["area_arcmin2"] - area) < 0.2], key=lambda x: x["z"])
        zs = [r["z"] for r in sub]
        vals = [r["pb_over_sph_total"] for r in sub]
        ax_a.plot(zs, vals, color=col, marker=mk, linestyle=ls, markersize=3.8, lw=1.25, label=lbl)

    ax_a.axhline(1.0, color="#64748b", ls=":", lw=1.0)
    ax_a.text(9.6, 1.015, "Spherical CV = 1.0", fontsize=5.7, color="#475569")
    ax_a.set_xlim(5.6, 12.8)
    ax_a.set_ylim(0.32, 1.09)
    ax_a.set_xlabel("Redshift $z$")
    ax_a.set_ylabel(r"$\sigma_{m,\mathrm{pb}} / \sigma_{m,\mathrm{sph}}$")
    ax_a.set_title("(a) 3D 21cmCU Pencil-Beam CV Suppression", loc="left", pad=5)
    ax_a.grid(alpha=0.22, lw=0.5)
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#cbd5e1", ncol=1, fontsize=5.3)
    ax_a.text(
        0.03,
        0.96,
        "Grid #8 $k_p=1$ $m_{s,95}$:\n$3.339 \\to 3.298$ (2D)\n$3.024 \\to 2.936$ (1D)",
        transform=ax_a.transAxes,
        va="top",
        ha="left",
        fontsize=5.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1", lw=0.6),
    )

    # -------------------------------------------------------------------------
    # Panel (b): 21cmCU Fixed-As Reionization History
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    post = summary["reion_21cmcu"]["posteriors"]
    z_post = np.array([12.5, 11.0, 10.0, 9.0, 8.0, 7.0, 6.5, 6.0, 5.5])

    def _band(pkey: str):
        xm = post[pkey]["x_HI_q16_50_84"]
        q16 = np.array([xm[f"{z:.1f}"][0] for z in z_post])
        q50 = np.array([xm[f"{z:.1f}"][1] for z in z_post])
        q84 = np.array([xm[f"{z:.1f}"][2] for z in z_post])
        return q16, q50, q84

    m16, m50, m84 = _band("posterior_marg_fesc")
    f16, f50, f84 = _band("posterior_fixed_fesc")
    ax_b.fill_between(z_post, m16, m84, color="#38bdf8", alpha=0.28, label="Post. 68% (marg. $f_{\\rm esc}$)")
    ax_b.plot(z_post, m50, color="#0284c7", lw=1.6, label="Post. median (marg. $f_{\\rm esc}$)")
    ax_b.plot(z_post, f50, color="#0f172a", lw=1.15, ls="--", label="Post. median ($\\log_{10}f_{\\rm esc,10}=-1$)")

    lm_f1 = {
        r["landmark"]: r
        for r in reion_raw["landmark_runs"]
        if abs(r["f_esc10_acg"] - (-1.0)) < 1e-6
    }
    lm_styles = [
        ("PL", "PL", "#475569", ":"),
        ("BT1", "BT1 (1, 1.5)", "#ea580c", "-."),
        ("BT1_ms25", "BT1_ms25 (1, 2.5)", "#16a34a", "-"),
        ("gmin_ext", "gmin_ext (2.24, 2.38)", "#dc2626", (0, (3, 1.2))),
    ]
    for key, lbl, col, ls in lm_styles:
        r = lm_f1[key]
        ax_b.plot(r["redshifts"], r["x_HI"], color=col, ls=ls, lw=1.15, label=lbl)

    ax_b.axhline(0.5, color="#94a3b8", ls=":", lw=0.7)
    ax_b.set_xlim(5.45, 12.6)
    ax_b.set_ylim(-0.02, 1.15)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_xlabel("Redshift $z$")
    ax_b.set_ylabel(r"Neutral Fraction $\langle x_{\rm HI} \rangle$")
    ax_b.set_title("(b) 21cmCU Fixed-$A_s$ Reionization History", loc="left", pad=5)
    ax_b.grid(alpha=0.22, lw=0.5)
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#cbd5e1", ncol=1, fontsize=5.3)
    ax_b.text(
        0.025,
        0.97,
        "Marg. $f_{\\rm esc}$: $\\tau_e=0.0368\\,[0.0330,0.0440]$, $z_{50}=6.09\\,[5.76,6.73]$",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=5.0,
        bbox=dict(boxstyle="round,pad=0.20", fc="#f8fafc", ec="#cbd5e1", lw=0.6),
    )

    # -------------------------------------------------------------------------
    # Panel (c): 21cmCU z=8 21cm Power Spectrum & SKA1-Low 1000h
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    ps_styles = [
        ("PL", "#475569", "o", "-"),
        ("BT1", "#ea580c", "s", "-"),
        ("BT1_ms2", "#2563eb", "^", "-"),
        ("BT1_ms25", "#16a34a", "D", "-"),
        ("gmin_ext", "#dc2626", "v", "--"),
    ]
    for key, col, mk, ls in ps_styles:
        r = lm_f1[key]
        ps = r["ps_1d"]["8.0"]
        snr = r["forecasts"]["8.0"]["SKA1-Low"]["total_snr"]
        ax_c.loglog(
            ps["k_mpc"],
            ps["delta2_mk2"],
            color=col,
            marker=mk,
            ls=ls,
            markersize=3.4,
            lw=1.25,
            label=f"{key} (S/N={snr:.1f})",
        )

    fc_pl = lm_f1["PL"]["forecasts"]["8.0"]["SKA1-Low"]
    ax_c.loglog(
        fc_pl["k_mpc"],
        fc_pl["sigma_delta2"],
        color="#0f172a",
        ls=":",
        lw=1.35,
        label=r"SKA1-Low 1000 h $1\sigma$ (PL)",
    )
    ax_c.set_xlim(0.078, 0.66)
    ax_c.set_ylim(0.18, 18.0)
    ax_c.set_xlabel(r"$k\;[\mathrm{Mpc}^{-1}]$")
    ax_c.set_ylabel(r"$\Delta^2_{21}(k, z=8)\;[\mathrm{mK}^2]$")
    ax_c.set_title(r"(c) $z=8$ 21-cm Power & SKA1-Low Sensitivity", loc="left", pad=5)
    ax_c.grid(which="both", alpha=0.18, lw=0.45)
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cbd5e1", ncol=2)

    # -------------------------------------------------------------------------
    # Panel (d): gravityCU 384^3 High-z HMF & Bias Verification (2 subpanels)
    # -------------------------------------------------------------------------
    sub_gs = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.58, height_ratios=[1.12, 1.0])
    ax_d1 = fig.add_subplot(sub_gs[0, 0])
    ax_d2 = fig.add_subplot(sub_gs[1, 0])

    hmf_m = summary["hmf_gravitycu"]["hmf_by_model"]
    ax_d1.axhspan(0.85, 1.15, color="#e2e8f0", alpha=0.65, label=r"$\pm 15\%$ band")
    ax_d1.axhline(1.0, color="#475569", ls=":", lw=0.8)

    d1_models = [
        ("PL", "PL (14.0% RMS)", "#475569"),
        ("BT1", "BT1 (10.5% RMS)", "#2563eb"),
        ("BT1_ms2", "BT1_ms2 (16.8% RMS)", "#dc2626"),
    ]
    z_markers = {"z10": ("^", 4.0), "z8": ("s", 3.4), "z6": ("o", 3.2)}
    for mkey, mlbl, col in d1_models:
        for zk in ("z6", "z8", "z10"):
            rows_z = hmf_m[mkey]["by_z"].get(zk, [])
            if not rows_z:
                continue
            xs = [r["log10_M_mid"] for r in rows_z]
            ys = [r["sim_over_raw"] for r in rows_z]
            mk, ms = z_markers[zk]
            ax_d1.plot(xs, ys, color=col, marker=mk, markersize=ms, ls="none", alpha=0.88)
        ax_d1.plot([], [], color=col, marker="o", markersize=3.3, lw=0, label=mlbl)

    ax_d1.set_xlim(10.52, 11.98)
    ax_d1.set_ylim(0.14, 1.24)
    ax_d1.set_yticks([0.3, 0.6, 0.9, 1.2])
    ax_d1.set_xlabel(r"$\log_{10}(M_{200\mathrm{m}}/M_\odot)$", labelpad=1.5)
    ax_d1.set_ylabel(r"$\phi_{\rm sim} / \phi_{\rm D16}$")
    ax_d1.set_title(r"(d1) gravityCU $384^3$ HMF / D16 ($z=6,8,10$)", loc="left", pad=4)
    ax_d1.grid(alpha=0.20, lw=0.5)
    ax_d1.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="#cbd5e1", ncol=2, fontsize=5.1)

    # Panel (d2): b_BT / b_PL Suppression vs Tinker+10
    bias_ratio = summary["hmf_gravitycu"]["bias_ratio_vs_pl"]
    for mkey, mlbl, col, ls in [
        ("BT1", "BT1/PL", "#2563eb", "-"),
        ("BT1_ms2", "BT1_ms2/PL", "#dc2626", "--"),
    ]:
        rows_b = bias_ratio[mkey]
        for iz, zk in enumerate(("z6", "z8", "z10")):
            sub = sorted([r for r in rows_b if r["z_key"] == zk], key=lambda x: x["log10_M_min"])
            if not sub:
                continue
            xs = [r["log10_M_min"] for r in sub]
            ys_sim = [r["b_sim_ratio"] for r in sub]
            ys_t10 = [r["b_T10_ratio"] for r in sub]
            mk, ms = z_markers[zk]
            ax_d2.plot(
                xs,
                ys_t10,
                color=col,
                ls=ls,
                lw=0.95,
                alpha=0.75,
                label=f"{mlbl} T10" if iz == 0 else None,
            )
            ax_d2.plot(
                xs,
                ys_sim,
                color=col,
                marker=mk,
                markersize=ms,
                ls="none",
                label=f"{mlbl} sim" if iz == 0 else None,
            )

    ax_d2.set_xlim(9.92, 11.10)
    ax_d2.set_ylim(0.26, 0.90)
    ax_d2.set_yticks([0.3, 0.5, 0.7, 0.9])
    ax_d2.set_xlabel(r"Threshold $\log_{10}(M_{\rm min}/M_\odot)$", labelpad=1.5)
    ax_d2.set_ylabel(r"$b_{\rm BT} / b_{\rm PL}$")
    ax_d2.set_title("(d2) Halo Bias Contrast vs Tinker+10", loc="left", pad=4)
    ax_d2.grid(alpha=0.20, lw=0.5)
    ax_d2.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#cbd5e1", ncol=2, fontsize=5.1)
    ax_d2.text(
        0.98,
        0.06,
        "○ z=6  □ z=8  △ z=10",
        transform=ax_d2.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.2,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.18", fc="#f8fafc", ec="#cbd5e1", lw=0.5),
    )

    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    PNG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT)
    fig.savefig(PNG_OUT, dpi=260)
    plt.close(fig)
    print(f"Saved {FIG_OUT} and {PNG_OUT}")


if __name__ == "__main__":
    main()
