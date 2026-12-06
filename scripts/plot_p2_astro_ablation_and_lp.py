"""Publication-grade P2 (G4) summary figure: Astrophysical Ablations & Nonparametric LP Envelopes."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path("/Users/amadeus/Documents/ChatGPT/论文/uvlf-clustering-bt")
    res_path = root / "results" / "p2_ablation_20261204" / "p2_ablation_and_lp_results.json"
    corr_path = root / "results" / "issue345_20261206" / "issue345_corrected_results.json"
    out_dir = root / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    d = json.loads(res_path.read_text(encoding="utf-8"))
    d_corr = json.loads(corr_path.read_text(encoding="utf-8"))
    lp_corr = d_corr["lp_consistency_audit"]["by_cut"]
    assert d_corr["lp_consistency_audit"]["passed_strict_feasibility"], "LP consistency audit failed!"

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 11.0,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.linewidth": 0.9,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.4), dpi=220)
    plt.subplots_adjust(hspace=0.36, wspace=0.25, left=0.07, right=0.97, top=0.92, bottom=0.07)

    colors = {
        "PL": "#1f2937",
        "BT1": "#1d4ed8",
        "BT1_ms2": "#dc2626",
        "BT3_ms25": "#059669",
    }
    labels = {
        "PL": r"Planck 2018 ($\Lambda$CDM)",
        "BT1": r"BT ($k_p=1, m_s=1.5$)",
        "BT1_ms2": r"BT ($k_p=1, m_s=2.0$)",
        "BT3_ms25": r"BT ($k_p=3, m_s=2.5$)",
    }

    # ------------------------------------------------------------------
    # Panel (a): Duty-cycle ablation (stitched) at z=6, 8 (M<-18), z=10 (M<-18.5)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    duty_vals = [1.0, 0.5, 0.2, 0.1]
    z_cfg_a = [("6", "-18.0", "o-", 1.0, r"$z=6$"), ("8", "-18.0", "s--", 0.85, r"$z=8$"), ("10", "-18.5", "^:", 0.85, r"$z=10$")]
    for zk, mk, fmt, alpha, _zlab in z_cfg_a:
        sa = d["by_z"][zk]["parametric"]["stitched"]["stage_a_duty"]
        for mod in ("PL", "BT1", "BT1_ms2", "BT3_ms25"):
            ys = [sa[f"const_f{fd:g}"]["b_lin"][mod][mk]["mean"] for fd in duty_vals]
            sems = [sa[f"const_f{fd:g}"]["b_lin"][mod][mk]["sem"] or 0.0 for fd in duty_vals]
            lbl = labels[mod] if zk == "8" else None
            ax.errorbar(
                duty_vals, ys, yerr=sems, fmt=fmt, color=colors[mod], alpha=alpha,
                lw=1.7, ms=5.0, capsize=2.5, label=lbl,
            )
    ax.set_xscale("log")
    ax.set_xticks(duty_vals)
    ax.set_xticklabels(["1.0", "0.5", "0.2", "0.1"])
    ax.invert_xaxis()
    ax.set_xlabel(r"Duty cycle $f_{\rm duty}$ ($\sigma_{\rm UV}=0$, strictly LF-matched)")
    ax.set_ylabel(r"Galaxy linear bias $b_g$")
    ax.set_title(r"(a) $f_{\rm duty}$ Ablation: Downward Host-Mass Shift vs Cosmology")
    ax.grid(alpha=0.25, linestyle=":")
    # Annotate redshift stacks cleanly
    ax.text(0.88, 10.72, r"$z=10\ (M_{\rm UV}<-18.5)$", fontsize=8.8, color="#374151")
    ax.text(0.88, 7.05, r"$z=8\ (M_{\rm UV}<-18.0)$", fontsize=8.8, color="#374151")
    ax.text(0.88, 4.92, r"$z=6\ (M_{\rm UV}<-18.0)$", fontsize=8.8, color="#374151")
    ax.set_ylim(1.8, 11.45)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=1)

    # ------------------------------------------------------------------
    # Panel (b): Strictly re-matched sigma_UV vs un-rematched diagnostic at z=8 (M<-18) & z=6 (M<-18)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    sig_vals = [0.0, 0.3, 0.6, 0.9, 1.2]
    sb8 = d["by_z"]["8"]["parametric"]["stitched"]["stage_b_scatter"]
    sb6 = d["by_z"]["6"]["parametric"]["stitched"]["stage_b_scatter"]
    for mod in ("PL", "BT1", "BT1_ms2"):
        y8 = [sb8[f"const_s{sv:g}"]["b_lin"][mod]["-18.0"]["mean"] for sv in sig_vals]
        s8 = [sb8[f"const_s{sv:g}"]["b_lin"][mod]["-18.0"]["sem"] or 0.0 for sv in sig_vals]
        ax.errorbar(sig_vals, y8, yerr=s8, fmt="o-", color=colors[mod], lw=1.9, ms=5.0, capsize=2.5,
                    label=f"{labels[mod]} (z=8, LF re-matched)")
        # Un-rematched diagnostic at sigma=0, 0.6, 1.0
        y_unre = [
            sb8["const_s0"]["b_lin"][mod]["-18.0"]["mean"],
            sb8["diag_unrematched_s0.6"]["b_lin"][mod]["-18.0"]["mean"],
            sb8["diag_unrematched_s1.0"]["b_lin"][mod]["-18.0"]["mean"],
        ]
        ax.plot([0.0, 0.6, 1.0], y_unre, linestyle="--", marker="x", ms=6.0, color=colors[mod], alpha=0.65, lw=1.3)

    # Also plot z=6 dotted lines for context
    for mod in ("PL", "BT1_ms2"):
        y6 = [sb6[f"const_s{sv:g}"]["b_lin"][mod]["-18.0"]["mean"] for sv in sig_vals]
        ax.plot(sig_vals, y6, linestyle=":", marker="s", ms=4.0, color=colors[mod], alpha=0.75, lw=1.4)

    ax.plot([], [], "k--", marker="x", lw=1.3, alpha=0.65, label=r"Un-rematched scatter diagnostic ($z=8$)")
    ax.plot([], [], "k:", marker="s", lw=1.4, alpha=0.75, label=r"$z=6$ strictly re-matched (PL, BT $m_s=2.0$)")
    ax.set_xlabel(r"UV luminosity scatter $\sigma_{\rm UV}$ [mag] ($f_{\rm duty}=1.0$)")
    ax.set_ylabel(r"Galaxy linear bias $b_g(M_{\rm UV}<-18.0)$")
    ax.set_title(r"(b) Scatter Ablation: Strict LF Re-matching vs Naive Un-rematched")
    ax.set_ylim(0.8, 7.3)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel (c): 2D (f_duty, sigma_UV) phase-matched ratio b_g^BT / b_g^PL at z=8 M<-18
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    sc8 = d["by_z"]["8"]["parametric"]["stitched"]["stage_c_grid2d"]
    # Side-by-side 2D grid inside one clean axis: left 5 cols = BT1/PL, gap, right 5 cols = BT1_ms2/PL
    mat = np.full((4, 11), np.nan)
    for ir, fd in enumerate(duty_vals):
        for ic, sv in enumerate(sig_vals):
            mat[ir, ic] = sc8[f"f{fd:g}_s{sv:g}"]["ratio_vs_PL"]["BT1"]["-18.0"]["mean"]
            mat[ir, 6 + ic] = sc8[f"f{fd:g}_s{sv:g}"]["ratio_vs_PL"]["BT1_ms2"]["-18.0"]["mean"]

    cmap = plt.get_cmap("coolwarm_r").copy()
    cmap.set_bad(color="white")
    im = ax.imshow(mat, vmin=0.62, vmax=1.00, cmap=cmap, aspect="auto")
    for ir in range(4):
        for ic in range(11):
            val = mat[ir, ic]
            if np.isfinite(val):
                txt_col = "white" if (val < 0.71 or val > 0.96) else "#111827"
                ax.text(ic, ir, f"{val:.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)
    ax.set_yticks(range(4))
    ax.set_yticklabels([f"{fd:g}" for fd in duty_vals])
    ax.set_ylabel(r"Duty cycle $f_{\rm duty}$")
    xticks = list(range(5)) + list(range(6, 11))
    xtlabels = [f"{sv:g}" for sv in sig_vals] * 2
    ax.set_xticks(xticks)
    ax.set_xticklabels(xtlabels)
    ax.set_xlabel(r"$\sigma_{\rm UV}$ [mag]   (Left: $m_s=1.5$  |  Right: $m_s=2.0$, $z=8, M_{\rm UV}<-18$)")
    ax.set_title(r"(c) 2D $(f_{\rm duty},\sigma_{\rm UV})$ Phase-Matched Ratio $b_g^{\rm BT}/b_g^{\rm PL}$", pad=24)
    ax.text(2.0, -0.64, r"$\mathbf{BT1\ (k_p=1, m_s=1.5)}$", ha="center", va="center", fontsize=9.3, color=colors["BT1"])
    ax.text(8.0, -0.64, r"$\mathbf{BT1\_ms2\ (k_p=1, m_s=2.0)}$", ha="center", va="center", fontsize=9.3, color=colors["BT1_ms2"])
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label(r"$b_g^{\rm BT} / b_g^{\rm PL}$", fontsize=9.5)

    # ------------------------------------------------------------------
    # Panel (d): Nonparametric LP Feasibility Envelopes vs Parametric & Det SHAM
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    z_slices = [("6", "-18.0", r"$z=6,\ M<-18$"), ("8", "-18.0", r"$z=8,\ M<-18$"), ("10", "-18.5", r"$z=10,\ M<-18.5$")]
    mod_order = ["PL", "BT1", "BT1_ms2", "BT3_ms25"]
    x_positions = []
    x_labels = []

    for iz, (zk, mk, ztitle) in enumerate(z_slices):
        x0 = iz * 5.2
        sa = d["by_z"][zk]["parametric"]["stitched"]["stage_a_duty"]
        sc = d["by_z"][zk]["parametric"]["stitched"]["stage_c_grid2d"]
        lp9 = d["by_z"][zk]["lp_envelopes"]["stitched_9p18"]["single_threshold"]
        lp10 = d["by_z"][zk]["lp_envelopes"]["stitched_10p0"]["single_threshold"]

        # Exact same-basis 0.05-dex LP lookup
        cut_key = f"z{zk}_M{mk}"
        # PL deterministic horizontal guide across the z block (exact same-basis)
        b_pl_det = lp_corr[cut_key]["PL"]["b_det_same_basis"]
        ax.hlines(b_pl_det, x0 - 0.5, x0 + 3.5, colors=colors["PL"], linestyles="--", lw=1.1, alpha=0.55)

        for imod, mod in enumerate(mod_order):
            xp = x0 + imod
            c = colors[mod]
            rec_lp = lp_corr[cut_key][mod]
            b_det = float(rec_lp["b_det_same_basis"])
            u_lo, u_hi = rec_lp["uncon_nom_q1"]
            m_lo, m_hi = rec_lp["mono_nom_q1"]
            m10_lo, m10_hi = rec_lp["mono_1sig_M10"]
            assert u_lo - 1e-9 <= m_lo - 1e-9 <= b_det <= m_hi + 1e-9 <= u_hi + 1e-9, f"LP mismatch {cut_key} {mod}"

            # Parametric moderate band (f>=0.2, sig<=0.9)
            p_vals = [
                v["b_lin"][mod][mk]["mean"]
                for k, v in sc.items()
                if float(k.split("_")[0][1:]) >= 0.2 - 1e-9 and float(k.split("_")[1][1:]) <= 0.9 + 1e-9
                and v["b_lin"][mod][mk]["mean"] is not None
            ]
            p_lo, p_hi = min(p_vals), max(p_vals)

            # Plot Unconstrained Central LP (9.18 floor, same 0.05-dex basis) as thin pale bar
            ax.vlines(xp, u_lo, u_hi, color=c, alpha=0.25, lw=10.0)
            # Monotonic Central LP (9.18 floor, same 0.05-dex basis) as medium bar
            ax.vlines(xp, m_lo, m_hi, color=c, alpha=0.45, lw=6.5)
            # Monotonic LP with M >= 10^10 feedback floor (+1sig UVLF) as dark bracket
            ax.vlines(xp - 0.14, m10_lo, m10_hi, color=c, alpha=0.95, lw=2.2)
            # Moderate parametric (f>=0.2, sig<=0.9) as solid darker core on right
            ax.vlines(xp + 0.14, p_lo, p_hi, color=c, alpha=0.95, lw=3.0)
            # Deterministic SHAM marker evaluated on exact same LP basis
            ax.plot(xp, b_det, marker="o", ms=5.5, color="white", markeredgecolor=c, markeredgewidth=1.8, zorder=5)

            short_m = {"PL": "PL", "BT1": "BT1", "BT1_ms2": "BT1m2", "BT3_ms25": "BT3"}[mod]
            x_positions.append(xp)
            x_labels.append(short_m)

        y_hdr = {"6": 5.35, "8": 7.75, "10": 11.15}[zk]
        ax.text(x0 + 1.5, y_hdr, ztitle, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#111827")
        if iz < 2:
            ax.axvline(x0 + 4.1, color="#d1d5db", lw=1.0, ls="-")

    # Legend proxies
    ax.vlines([], [], [], color="#4b5563", alpha=0.25, lw=9.0, label=r"Unconstrained Central LP ($q_{\max}=1, M\geq10^{9.18}$)")
    ax.vlines([], [], [], color="#4b5563", alpha=0.48, lw=6.0, label=r"Monotonic Central LP ($q_{\max}=1, M\geq10^{9.18}$)")
    ax.vlines([], [], [], color="#111827", alpha=0.95, lw=2.2, label=r"Monotonic LP ($M\geq10^{10}$ floor, left tick)")
    ax.vlines([], [], [], color="#111827", alpha=0.95, lw=3.0, label=r"Parametric ($f\geq0.2,\sigma_{\rm UV}\leq0.9$, right tick)")
    ax.plot([], [], "ko", ms=5.5, mfc="white", mew=1.8, label=r"Deterministic SHAM ($f=1,\sigma=0$)")
    ax.axhline(-10, color=colors["PL"], ls="--", lw=1.1, label=r"PL deterministic guide")

    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, rotation=28, ha="right", fontsize=8.3)
    ax.set_xlim(-0.8, 14.3)
    ax.set_ylim(0.5, 11.4)
    ax.set_ylabel(r"Galaxy linear bias $b_g$")
    ax.set_title(r"(d) Asymmetric LP Envelopes: Hard Upper Ceiling vs $f_{\rm duty}$ Floor")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.suptitle(
        r"Fixed-UVLF Controlled Experiment (3-Seed $\mathtt{gravityCU}\ 512^3$): Astrophysical Degeneracies & LP Bounds",
        fontsize=13.0,
        fontweight="bold",
        y=0.97,
    )

    out_pdf = out_dir / "fig3_astro_ablation_and_lp.pdf"
    out_png = out_dir / "fig3_astro_ablation_and_lp.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[SAVED] {out_pdf}")
    print(f"[SAVED] {out_png}")


if __name__ == "__main__":
    main()
