"""Plot the Gate 1 Core Whiteboard Figure: Fixed-UVLF SHAM galaxy bias across PL, BT1, BT10."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
G1_DIR = ROOT / "results" / "g1_fixedlf_20261203"
SHAM_JSON = G1_DIR / "g1_fixedlf_sham_results.json"

COLORS = {"PL": "#1f4e78", "BT1": "#c0392b", "BT10": "#117a65"}
LABELS = {"PL": "PL (Planck18)", "BT1": "BT1 ($k_p=1, m_s=1.5$)", "BT10": "BT10 ($k_p=10, m_s=1.5$)"}


def main() -> None:
    sham = json.loads(SHAM_JSON.read_text(encoding="utf-8"))
    z_panels = ["5", "6", "7", "8", "10"]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
        }
    )

    fig = plt.figure(figsize=(15.5, 9.6), dpi=220)
    gs = fig.add_gridspec(3, 5, height_ratios=[1.0, 1.15, 1.15], hspace=0.34, wspace=0.22)

    # Row 1 & Row 2: Shared z columns
    for col, zk in enumerate(z_panels):
        zdata = sham["by_z"][zk]
        ax_lf = fig.add_subplot(gs[0, col])
        ax_b = fig.add_subplot(gs[1, col], sharex=ax_lf)

        # Observed UVLF
        obs_bins = zdata["obs_bins"]
        m_obs = np.array([b["MUV"] for b in obs_bins])
        p_obs = np.array([b["phi"] for b in obs_bins])
        sm = np.array([b["sigma_minus"] for b in obs_bins])
        sp = np.array([b["sigma_plus"] for b in obs_bins])
        ax_lf.errorbar(
            m_obs,
            p_obs,
            yerr=[np.minimum(sm, p_obs * 0.9), sp],
            fmt="ko",
            ms=3.5,
            lw=0.9,
            capsize=2,
            label="Observed UVLF" if col == 0 else None,
            zorder=5,
        )

        # Mock LF verification from L=50 (and L=25 faint end)
        for mod in ("PL", "BT1", "BT10"):
            mk_pts = {}
            for L_str, offset in [("50", 0.0), ("25", 0.05)]:
                for r in zdata["by_box"][L_str]["models"][mod]["mock_lf_check"]:
                    if r["mock_cnt"] >= 20 and r["MUV"] not in mk_pts:
                        mk_pts[r["MUV"]] = r["mock_phi"]
            if mk_pts:
                ms = np.array(sorted(mk_pts.keys()))
                ps = np.array([mk_pts[m] for m in ms])
                ax_lf.plot(
                    ms,
                    ps,
                    linestyle="none",
                    marker="^" if mod == "BT1" else ("s" if mod == "BT10" else "o"),
                    ms=3.0,
                    mfc="none",
                    mec=COLORS[mod],
                    mew=0.9,
                    alpha=0.85,
                    label=f"{mod} mock" if col == 0 else None,
                    zorder=4,
                )

        ax_lf.set_yscale("log")
        ax_lf.set_ylim(3e-7, 8e-2)
        ax_lf.invert_xaxis()
        ax_lf.set_title(f"$z = {zk}$ ({zdata['uvlf_source'].split(' (')[0]})", pad=4)
        ax_lf.grid(True, alpha=0.2, ls=":")
        if col == 0:
            ax_lf.set_ylabel(r"$\phi(M_{\rm UV})\;[\mathrm{Mpc}^{-3}\,\mathrm{mag}^{-1}]$")
            ax_lf.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.2)
        else:
            plt.setp(ax_lf.get_yticklabels(), visible=False)
        plt.setp(ax_lf.get_xticklabels(), visible=False)

        # Row 2: Direct catalog b_g(< M_UV) across boxes (prefer L=128 > L=50 > L=25 where N >= 40, fallback N >= 20)
        for mod in ("PL", "BT1", "BT10"):
            best_by_m = {}
            for L_str in ("25", "50", "128"):
                for r in zdata["by_box"][L_str]["models"][mod]["muv_bias"]:
                    if r["b_lin"] is None:
                        continue
                    muv_lim = r["MUV_lim"]
                    # Prefer larger box whenever well-sampled (N >= 60), else accept L=50/25
                    prio = int(L_str) + (1000 if r["n_req"] >= 60 else 0)
                    if muv_lim not in best_by_m or prio > best_by_m[muv_lim][0]:
                        best_by_m[muv_lim] = (prio, r, L_str)

            # Specifically highlight L=50 primary curve + stitched L=128 bright / L=25 faint
            pts = sorted(best_by_m.items())
            if pts:
                xs = np.array([k for k, _ in pts])
                ys = np.array([v[1]["b_lin"] for _, v in pts])
                bt10 = np.array([v[1]["b_T10_mean"] for _, v in pts])
                ax_b.plot(xs, ys, color=COLORS[mod], lw=1.7, marker="o", ms=3.2, label=LABELS[mod] if col == 0 else None, zorder=4)
                ax_b.plot(xs, bt10, color=COLORS[mod], lw=0.9, ls="--", alpha=0.6, zorder=2)

                # LF +/- 1sigma shaded band from L=50 where available
                l50_pts = [r for r in zdata["by_box"]["50"]["models"][mod]["muv_bias"] if r["b_lin_lf_p16"] and r["b_lin_lf_p84"]]
                if l50_pts and mod in ("PL", "BT1"):
                    x50 = np.array([r["MUV_lim"] for r in l50_pts])
                    lo50 = np.array([r["b_lin_lf_p16"] for r in l50_pts])
                    hi50 = np.array([r["b_lin_lf_p84"] for r in l50_pts])
                    ax_b.fill_between(x50, lo50, hi50, color=COLORS[mod], alpha=0.14, lw=0)

        ax_b.grid(True, alpha=0.2, ls=":")
        ax_b.set_xlabel(r"Threshold $M_{\rm UV,lim}$")
        if col == 0:
            ax_b.set_ylabel(r"Galaxy Bias $b_g(<M_{\rm UV})$")
            ax_b.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.0)
        ax_b.set_ylim(bottom=1.5)

    # Row 3: 3 summary panels spanning the 5 columns cleanly via custom sub-gridspec
    gs_bot = gs[2, :].subgridspec(1, 3, wspace=0.26)

    # Panel 3a: b_g(n_cum) at z=5, 8, 10 (L=50 + L=128)
    ax3a = fig.add_subplot(gs_bot[0, 0])
    ls_z = {"5": "-", "8": "-.", "10": ":"}
    for zk in ("5", "8", "10"):
        zb = sham["by_z"][zk]["by_box"]
        for mod in ("PL", "BT1"):
            pts = {}
            for L_str in ("25", "50", "128"):
                for r in zb[L_str]["models"][mod]["ncum_bias"]:
                    if r["b_lin"] is None:
                        continue
                    prio = int(L_str) + (1000 if r["n_req"] >= 60 else 0)
                    if r["log10_n_cum"] not in pts or prio > pts[r["log10_n_cum"]][0]:
                        pts[r["log10_n_cum"]] = (prio, r["b_lin"])
            if pts:
                xs = np.array(sorted(pts.keys()))
                ys = np.array([pts[k][1] for k in xs])
                lbl = f"{mod} z={zk}" if mod == "PL" or zk == "5" else None
                if zk == "5":
                    lbl = f"{mod} ($z=5,8,10$)"
                elif mod == "PL":
                    lbl = f"PL ($z={zk}$)"
                else:
                    lbl = None
                ax3a.plot(xs, ys, color=COLORS[mod], ls=ls_z[zk], lw=1.6, marker="o" if zk == "5" else None, ms=2.5, label=lbl)
    ax3a.set_xlabel(r"$\log_{10}\,n_{\rm cum}\;[\mathrm{Mpc}^{-3}]$")
    ax3a.set_ylabel(r"Direct Catalog $b_g(n_{\rm cum})$")
    ax3a.set_title(r"(a) Cumulative-Density Bias $b_g(n_{\rm cum})$")
    ax3a.grid(True, alpha=0.2, ls=":")
    ax3a.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.9)

    # Panel 3b: Inferred M_UV(M_h) host-mass shift at z=5, 8, 10
    ax3b = fig.add_subplot(gs_bot[0, 1])
    for zk, lst in [("5", "-"), ("8", "--"), ("10", ":")]:
        zb = sham["by_z"][zk]["by_box"]
        for mod in ("PL", "BT1", "BT10"):
            all_m, all_muv = [], []
            for L_str in ("25", "50", "128"):
                for pt in zb[L_str]["models"][mod]["muv_mh_curve"]:
                    all_m.append(pt["log10_M_msun"])
                    all_muv.append(pt["M_UV"])
            if all_m:
                order = np.argsort(all_m)
                lbl = f"{mod} ($z={zk}$)" if zk == "5" or mod == "PL" else None
                if zk == "5":
                    lbl = mod
                elif mod == "PL":
                    lbl = f"z={zk} (PL/BT)"
                else:
                    lbl = None
                ax3b.plot(np.array(all_m)[order], np.array(all_muv)[order], color=COLORS[mod], ls=lst, lw=1.5, label=lbl)
    ax3b.invert_yaxis()
    ax3b.set_xlabel(r"$\log_{10}\,(M_{200\mathrm{m}}/M_\odot)$")
    ax3b.set_ylabel(r"SHAM $M_{\rm UV}$")
    ax3b.set_title(r"(b) Reconstructed $M_{\rm UV}(M_h)$ Mapping")
    ax3b.grid(True, alpha=0.2, ls=":")
    ax3b.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.9)

    # Panel 3c: Intrinsic vs Host-Reweight vs Net Delta b_g (BT1 - PL) at z=6, 8, 10 (L=50 + L=128)
    ax3c = fig.add_subplot(gs_bot[0, 2])
    for zk, marker in [("6", "o"), ("8", "s"), ("10", "^")]:
        zb = sham["by_z"][zk]["by_box"]
        by_muv = {}
        for L_str in ("50", "128"):
            for r in zb[L_str]["decomposition_vs_PL"]["BT1"]:
                if L_str == "128" or r["MUV_lim"] not in by_muv:
                    by_muv[r["MUV_lim"]] = r
        ms = sorted(by_muv.keys())
        if ms:
            x = np.array(ms)
            d_intr = np.array([by_muv[m]["delta_b_intrinsic_fixedM"] for m in ms])
            d_rew = np.array([by_muv[m]["delta_b_host_reweight"] for m in ms])
            d_tot = np.array([by_muv[m]["delta_b_total"] for m in ms])
            ax3c.plot(x, d_intr, color="#2980b9", ls="--", marker=marker, ms=3.2, lw=1.2,
                      label=r"$\Delta b_{\rm intr}$ (fixed $M$)" if zk == "6" else None)
            ax3c.plot(x, d_rew, color="#d35400", ls="-.", marker=marker, ms=3.2, lw=1.2,
                      label=r"$\Delta b_{\rm rew}$ (host $M_h\uparrow$)" if zk == "6" else None)
            ax3c.plot(x, d_tot, color="#c0392b", ls="-", marker=marker, ms=3.6, lw=1.8,
                      label=rf"Net $\Delta b_{{\rm tot}}$ ($z={zk}$)")
    ax3c.axhline(0.0, color="k", lw=0.8, alpha=0.6)
    ax3c.invert_xaxis()
    ax3c.set_xlabel(r"Threshold $M_{\rm UV,lim}$")
    ax3c.set_ylabel(r"$b_g^{\rm BT1} - b_g^{\rm PL}$")
    ax3c.set_title(r"(c) Cancellation Decomposition ($L=50/128$)")
    ax3c.grid(True, alpha=0.2, ls=":")
    ax3c.legend(loc="lower left", fontsize=6.8, ncol=2, frameon=True, framealpha=0.9)

    fig.suptitle(
        "Gate 1 Fixed-UVLF Controlled Experiment (gravityCU $512^3$, $L=25/50/128\\,h^{-1}\\mathrm{Mpc}$): "
        "Same Observed UVLF $\\rightarrow$ Different $M_{\\rm UV}(M_h)$ $\\rightarrow$ $b_g$ Response",
        fontsize=11.5,
        y=0.98,
    )

    out_pdf = G1_DIR / "fig_g1_whiteboard_fixedlf_bias.pdf"
    out_png = G1_DIR / "fig_g1_whiteboard_fixedlf_bias.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight")
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
