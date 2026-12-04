"""Plot Gate 2 3-seed 5-model Fixed-UVLF galaxy bias, phase-matched ratios, and b_h(nu) universality."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
G2_DIR = ROOT / "results" / "g2_multiseed_20261204"
RES_JSON = G2_DIR / "g2_multiseed_sham_results.json"

MODEL_ORDER = ["PL", "BT1", "BT10", "BT1_ms2", "BT3_ms25"]
COLORS = {
    "PL": "#1f4e78",
    "BT1": "#c0392b",
    "BT10": "#117a65",
    "BT1_ms2": "#8e44ad",
    "BT3_ms25": "#d35400",
}
LABELS = {
    "PL": "PL (Planck18)",
    "BT1": r"BT1 ($k_p=1, m_s=1.5$)",
    "BT10": r"BT10 ($k_p=10, m_s=1.5$)",
    "BT1_ms2": r"BT1\_ms2 ($k_p=1, m_s=2.0$)",
    "BT3_ms25": r"BT3\_ms25 ($k_p=3, m_s=2.5$)",
}


def stitch_muv_curves(by_box: dict, key: str, mod: str, subkey: str = "b_lin"):
    """Select cleanest box curve per M_UV threshold (L=50 primary; L=128 bright if n>=2, L=25 faint)."""
    chosen = {}
    for L_str in ("25", "50", "128"):
        src = by_box[L_str][key].get(mod, {})
        for mth_str, rec in src.items():
            st = rec.get(subkey, {})
            if st.get("mean") is None:
                continue
            mth = float(mth_str)
            # Prefer L=50 everywhere it has 3 seeds, L=128 for bright end <= -20.5, L=25 only when L=50 absent
            prio = {"50": 300, "128": 400 if mth <= -20.5 else 100, "25": 200}[L_str]
            if st.get("n", 0) >= 2:
                prio += 1000
            if mth not in chosen or prio > chosen[mth][0]:
                chosen[mth] = (prio, st["mean"], st.get("sem") or 0.0)
    ms = sorted(chosen.keys())
    return np.array(ms), np.array([chosen[m][1] for m in ms]), np.array([chosen[m][2] for m in ms])


def main() -> None:
    d = json.loads(RES_JSON.read_text(encoding="utf-8"))
    z_panels = ["5", "6", "7", "8", "10"]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.8,
            "axes.labelsize": 9.2,
            "axes.titlesize": 9.8,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
        }
    )

    fig = plt.figure(figsize=(15.8, 9.8), dpi=220)
    gs = fig.add_gridspec(3, 5, height_ratios=[1.1, 1.0, 1.15], hspace=0.36, wspace=0.22)

    # Row 1 & Row 2: b_g(<M_UV) and phase-matched ratio b_g / b_g(PL)
    for col, zk in enumerate(z_panels):
        by_box = d["by_z"][zk]["by_box"]
        ax_b = fig.add_subplot(gs[0, col])
        ax_r = fig.add_subplot(gs[1, col], sharex=ax_b)

        for mod in MODEL_ORDER:
            xs, ys, errs = stitch_muv_curves(by_box, "muv_by_model", mod, "b_lin")
            if xs.size:
                ax_b.errorbar(
                    xs, ys, yerr=errs, color=COLORS[mod], lw=1.5, marker="o", ms=3.0, capsize=2,
                    label=LABELS[mod] if col == 0 else None, alpha=0.92,
                )

            if mod != "PL":
                xr, yr, er = stitch_muv_curves(by_box, "phase_matched_vs_PL", mod, "ratio_vs_PL")
                if xr.size:
                    ax_r.plot(xr, yr, color=COLORS[mod], lw=1.6, marker="o", ms=3.0)
                    ax_r.fill_between(xr, yr - er, yr + er, color=COLORS[mod], alpha=0.18, lw=0)

        ax_b.invert_xaxis()
        ax_b.set_title(f"$z = {zk}$ (3-seed mean $\\pm$ SEM)", pad=4)
        ax_b.grid(True, alpha=0.22, ls=":")
        ax_r.axhline(1.0, color="k", lw=0.9, ls="--", alpha=0.7)
        ax_r.grid(True, alpha=0.22, ls=":")
        ax_r.set_ylim(0.65, 1.18)
        ax_r.set_xlabel(r"Threshold $M_{\rm UV,lim}$")
        plt.setp(ax_b.get_xticklabels(), visible=False)

        if col == 0:
            ax_b.set_ylabel(r"Galaxy Bias $b_g(<M_{\rm UV})$")
            ax_r.set_ylabel(r"Phase-Matched $b_g / b_g^{\rm PL}$")
            ax_b.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)
        else:
            plt.setp(ax_r.get_yticklabels(), visible=False)

    # Row 3: 3 summary panels
    gs_bot = gs[2, :].subgridspec(1, 3, wspace=0.27)

    # 3a: d(b_g) / d(m_s) at k_p = 1.0 (ms = 0.9649, 1.5, 2.0) on L=50
    ax3a = fig.add_subplot(gs_bot[0, 0])
    ms_vals = np.array([0.9649, 1.5, 2.0])
    curves_3a = [
        ("5", "50", "-17.0", r"$z=5,\ M<-17.0$ ($L=50$)", "#1f4e78", "o"),
        ("6", "50", "-17.0", r"$z=6,\ M<-17.0$ ($L=50$)", "#117a65", "s"),
        ("8", "50", "-17.5", r"$z=8,\ M<-17.5$ ($L=50$)", "#d35400", "^"),
        ("10", "50", "-18.0", r"$z=10,\ M<-18.0$ ($L=50$)", "#c0392b", "D"),
        ("5", "128", "-20.5", r"$z=5,\ M<-20.5$ ($L=128$)", "#7f8c8d", "v"),
    ]
    for zk, L_str, mth, lbl, col_c, mk in curves_3a:
        bm = d["by_z"][zk]["by_box"][L_str]["muv_by_model"]
        pts, errs = [], []
        for mod in ("PL", "BT1", "BT1_ms2"):
            st = bm[mod].get(mth, {}).get("b_lin", {})
            pts.append(st.get("mean"))
            errs.append(st.get("sem") or 0.0)
        if all(p is not None for p in pts):
            pts_a = np.array(pts)
            rel = pts_a / pts_a[0]
            rel_e = np.array(errs) / pts_a[0]
            ax3a.errorbar(ms_vals, rel, yerr=rel_e, color=col_c, marker=mk, ms=4.2, lw=1.6, capsize=2.5, label=lbl)
    ax3a.axhline(1.0, color="k", lw=0.8, ls="--", alpha=0.6)
    ax3a.set_xlabel(r"Spectral Index $m_s$ at $k_p = 1\,h\,\mathrm{Mpc}^{-1}$")
    ax3a.set_ylabel(r"Normalized $b_g(m_s) / b_g(\mathrm{PL})$")
    ax3a.set_title(r"(a) Fixed-UVLF Tilt Sensitivity ($k_p=1$)")
    ax3a.set_xlim(0.88, 2.10)
    ax3a.set_ylim(0.70, 1.06)
    ax3a.grid(True, alpha=0.22, ls=":")
    ax3a.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.92)

    # 3b: Cross-spectrum b_h(nu) / b_T10(nu) universality test on L=50
    ax3b = fig.add_subplot(gs_bot[0, 1])
    nu_probes = [
        ("5", "2.0", r"$z=5,\ \nu\geq 2.0$"),
        ("5", "2.5", r"$z=5,\ \nu\geq 2.5$"),
        ("6", "2.5", r"$z=6,\ \nu\geq 2.5$"),
        ("8", "3.0", r"$z=8,\ \nu\geq 3.0$"),
        ("10", "3.5", r"$z=10,\ \nu\geq 3.5$"),
    ]
    x_idx = np.arange(len(nu_probes))
    for i_m, mod in enumerate(MODEL_ORDER):
        ys, es = [], []
        for zk, nuth, _ in nu_probes:
            st = d["by_z"][zk]["by_box"]["50"]["nu_universality"][mod].get(nuth, {}).get("b_over_T10", {})
            ys.append(st.get("mean", np.nan))
            es.append(st.get("sem") or 0.0)
        offset = (i_m - 2) * 0.11
        ax3b.errorbar(x_idx + offset, ys, yerr=es, fmt="o", color=COLORS[mod], ms=4.2, lw=1.2, capsize=2, label=LABELS[mod])
    ax3b.axhline(1.0, color="k", lw=0.9, ls="--", alpha=0.7, label="Tinker+10 (=1.0)")
    ax3b.axhline(0.934, color="#7f8c8d", lw=1.0, ls=":", alpha=0.85, label="Legacy 25-box 0.934")
    ax3b.set_xticks(x_idx)
    ax3b.set_xticklabels([p[2] for p in nu_probes], rotation=18, ha="right", fontsize=7.2)
    ax3b.set_ylabel(r"$b_h(>\nu) / b_{\rm T10}(>\nu)$  ($L=50$)")
    ax3b.set_title(r"(b) Halo-Bias Universality Across Spectra")
    ax3b.set_ylim(0.88, 1.13)
    ax3b.grid(True, alpha=0.22, ls=":")
    ax3b.legend(loc="upper left", fontsize=6.4, ncol=2, frameon=True, framealpha=0.92)

    # 3c: Intrinsic vs Host-Reweighting Decomposition across BT1, BT1_ms2, BT3_ms25 at L=50 faint/high-z
    ax3c = fig.add_subplot(gs_bot[0, 2])
    bars_spec = [
        ("z=5\nM<-17", "5", "50", "-17.0", "BT1"),
        ("z=5\nM<-17\n(ms=2)", "5", "50", "-17.0", "BT1_ms2"),
        ("z=6\nM<-17", "6", "50", "-17.0", "BT1"),
        ("z=6\nM<-17\n(ms=2)", "6", "50", "-17.0", "BT1_ms2"),
        ("z=8\nM<-17.5", "8", "50", "-17.5", "BT1"),
        ("z=10\nM<-18", "10", "50", "-18.0", "BT1"),
        ("z=10\nM<-18\n(BT3)", "10", "50", "-18.0", "BT3_ms25"),
    ]
    xb = np.arange(len(bars_spec))
    v_intr, v_rew, v_tot = [], [], []
    for _, zk, Ls, mth, mod in bars_spec:
        dec = d["by_z"][zk]["by_box"][Ls]["phase_matched_vs_PL"][mod][mth]
        v_intr.append(dec["delta_intr"]["mean"])
        v_rew.append(dec["delta_rew"]["mean"])
        v_tot.append(dec["delta_tot"]["mean"])
    w = 0.27
    ax3c.bar(xb - w, v_intr, width=w, color="#2980b9", label=r"$\Delta b_{\rm intr}$ (fixed $M_h$)")
    ax3c.bar(xb, v_rew, width=w, color="#e67e22", label=r"$\Delta b_{\rm rew}$ (host $M_h\uparrow$)")
    ax3c.bar(xb + w, v_tot, width=w, color="#c0392b", label=r"Net $\Delta b_{\rm tot}$")
    ax3c.axhline(0.0, color="k", lw=0.8)
    ax3c.set_xticks(xb)
    ax3c.set_xticklabels([b[0] for b in bars_spec], fontsize=6.9)
    ax3c.set_ylabel(r"Bias Shift $\Delta b_g$ vs PL")
    ax3c.set_title(r"(c) Intrinsic Drop vs Host-Mass Reweighting")
    ax3c.grid(True, alpha=0.22, ls=":", axis="y")
    ax3c.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Gate 2 Complete 45-Run Phase-Matched Suite (gravityCU $512^3$, 5 Cosmologies $\\times$ 3 Boxes $\\times$ 3 Seeds): "
        "Fixed-UVLF Discrimination & Universality",
        fontsize=11.3,
        y=0.985,
    )

    out_pdf = G2_DIR / "fig_g2_3seed_multimodel_bias.pdf"
    out_png = G2_DIR / "fig_g2_3seed_multimodel_bias.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight")
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
