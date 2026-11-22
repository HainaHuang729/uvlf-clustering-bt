"""Render all 5 PRD manuscript figures at native print width (scale = 1.0, min font >= 6.2 pt)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.ndimage import gaussian_filter

PAPER_ROOT = Path("/Users/amadeus/Documents/ChatGPT/论文")
LOCAL_DIR = PAPER_ROOT / "output/lf-kpms-local-closure-20261121"
V1_DIR = PAPER_ROOT / "output/lf-kpms-As-z6to10-20261120"
BIGBOX_DIR = PAPER_ROOT / "output/bigbox-m200m-campaign-20261121"
MS_DIR = PAPER_ROOT / "output/uvlf_clustering_bt_manuscript"
FIG_OUT_DIR = MS_DIR / "figures"
PNG_OUT_DIR = MS_DIR / "figures_preview"

for p in (str(V1_DIR), str(LOCAL_DIR), str(BIGBOX_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import datasets as ds_mod  # noqa: E402
import model as v1  # noqa: E402
import physics_v2 as p2  # noqa: E402
import analyze_crossbox_closure as acc  # noqa: E402

# Native APS/PRD double-column figure widths:
# 168 mm = 6.614 in -> included with width=168mm at exact scale 1.000
PRD_WIDE_IN = 168.0 / 25.4
# Appendix 2x2 block width: 158 mm = 6.220 in -> included with width=158mm at exact scale 1.000
PRD_BLOCK_IN = 158.0 / 25.4

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.4,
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


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _parse_bound_ms(val: str) -> float:
    s = val.strip()
    if s in ("outside_island", "", "nan", "None"):
        return float("nan")
    if s.startswith(">"):
        return float(s[1:])
    return float(s)


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    PNG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT_DIR / f"{stem}.pdf")
    fig.savefig(PNG_OUT_DIR / f"{stem}.png", dpi=260)
    plt.close(fig)


# ==============================================================================
# Figure 1: Cross-Box HMF Calibration & Island Elimination (native 168 mm)
# ==============================================================================
def make_fig1(hmf_cal: dict[str, Any]) -> None:
    rows_25 = _read_csv(V1_DIR / "validation_nbody_hmf.csv")
    rows_big = [
        r
        for r in _read_csv(p2.CROSSBOX_HMF_EVAL_CSV)
        if 1.9 <= float(r["z"]) <= 12.5 and int(r["N_halos"]) >= 20
    ]
    spec = acc.load_power_spectra()

    nus, r_r07, r_st99, r_d16, r_cal, mods, boxes = [], [], [], [], [], [], []
    entries = [
        (r["model"], float(r["z"]), float(r["mid_logMh_phys"]), float(r["sim_dn_dlog10M"]), 25)
        for r in rows_25
    ] + [
        (r["model"], float(r["z"]), float(r["mid_logMh_phys"]), float(r["sim_dn_phys"]), int(r["box_hMpc"]))
        for r in rows_big
    ]
    for mod, z, mid_phys, sim, box_l in entries:
        m_phys = np.array([10.0 ** mid_phys])
        k, P = spec[mod]
        sig0, dlns = v1.sigma_and_slope(m_phys, k, P, h=p2.H, om0=p2.OM0)
        D = v1.growth_factor(z, om0=p2.OM0)
        nu = float(p2.DELTA_C / (sig0[0] * D))
        r07 = float(p2.hmf_dn_dlnM_v2(m_phys, z, sig0, dlns, hmf="reed07", D_z=D)[0] * np.log(10.0))
        st99 = float(p2.hmf_dn_dlnM_v2(m_phys, z, sig0, dlns, hmf="st99", D_z=D)[0] * np.log(10.0))
        d16 = float(p2.hmf_dn_dlnM_v2(m_phys, z, sig0, dlns, hmf="despali16", D_z=D)[0] * np.log(10.0))
        dcal = float(p2.hmf_dn_dlnM_v2(m_phys, z, sig0, dlns, hmf="despali16_soapcal", D_z=D)[0] * np.log(10.0))
        nus.append(nu)
        r_r07.append(sim / r07)
        r_st99.append(sim / st99)
        r_d16.append(sim / d16)
        r_cal.append(sim / dcal)
        mods.append(mod)
        boxes.append(box_l)

    nus_arr = np.asarray(nus)
    r_r07_arr, r_st99_arr = np.asarray(r_r07), np.asarray(r_st99)
    r_d16_arr, r_cal_arr = np.asarray(r_d16), np.asarray(r_cal)
    mod_arr, box_arr = np.asarray(mods), np.asarray(boxes)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(PRD_WIDE_IN, 2.75))

    ax1.axhspan(0.90, 1.10, color="#e0f2fe", alpha=0.85, zorder=0, label="±10% band")
    ax1.axhline(1.0, color="#0f172a", lw=0.8, zorder=1)
    nu_edges = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.6, 4.2, 5.4])
    nu_mids, m_r07, m_st, m_d16, m_cal = [], [], [], [], []
    for lo_e, hi_e in zip(nu_edges[:-1], nu_edges[1:]):
        msk = (nus_arr >= lo_e) & (nus_arr < hi_e)
        if np.sum(msk) >= 3:
            nu_mids.append(float(np.median(nus_arr[msk])))
            m_r07.append(float(np.median(r_r07_arr[msk])))
            m_st.append(float(np.median(r_st99_arr[msk])))
            m_d16.append(float(np.median(r_d16_arr[msk])))
            m_cal.append(float(np.median(r_cal_arr[msk])))

    ax1.scatter(nus_arr, r_r07_arr, s=7, color="#dc2626", alpha=0.14, edgecolors="none", zorder=2)
    ax1.plot(nu_mids, m_r07, color="#dc2626", ls=":", lw=1.4, marker="v", ms=3.5, label="Reed+07 (med)", zorder=4)
    ax1.plot(nu_mids, m_st, color="#d97706", ls="--", lw=1.3, marker="^", ms=3.3, label="ST99 M200m (med)", zorder=4)
    ax1.plot(
        nu_mids, m_d16, color="#475569", ls="-.", lw=1.3, marker="D", ms=3.2,
        label=f"D16 raw ({hmf_cal['raw_rms_all']*100:.1f}% RMS)", zorder=4,
    )

    mod_colors = {"PL": "#0369a1", "BT1": "#0f766e", "BT10": "#1d4ed8"}
    for mod, col in mod_colors.items():
        mm25 = (mod_arr == mod) & (box_arr == 25)
        ax1.scatter(nus_arr[mm25], r_cal_arr[mm25], s=11, marker="o", color=col, alpha=0.45, edgecolors="none", zorder=5)
        mm_big = (mod_arr == mod) & (box_arr > 25)
        ax1.scatter(
            nus_arr[mm_big], r_cal_arr[mm_big], s=18, marker="^", color=col, alpha=0.90,
            edgecolors="#0f172a", linewidths=0.35, label=f"Cal {mod} ({hmf_cal['per_model'][mod]['cal_d16_rms']*100:.1f}%)", zorder=6,
        )
    ax1.scatter([], [], s=11, marker="o", color="#475569", alpha=0.6, label="25-box bins")
    ax1.plot(nu_mids, m_cal, color="#0c4a6e", ls="-", lw=1.6, label=f"Joint med ({hmf_cal['cal_rms_all']*100:.1f}%)", zorder=7)

    ax1.set_xlabel(r"Peak height $\nu = \delta_c / [\sigma(M_{200\mathrm{m}}, z)]$")
    ax1.set_ylabel(r"$n_{\rm SOAP} / n_{\rm model}$")
    ax1.set_title(f"(a) Cross-Box SOAP HMF ({hmf_cal['n_bins_total']} bins)")
    ax1.set_xlim(0.95, 5.45)
    ax1.set_ylim(0.52, 2.02)
    ax1.grid(alpha=0.30, lw=0.45)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94, facecolor="white", edgecolor="#cbd5e1", fontsize=6.2, handlelength=1.6, columnspacing=0.9)
    ax1.text(
        0.97, 0.04,
        f"25-box: {hmf_cal['val25_cal_rms']*100:.1f}% | Big (128+256): {hmf_cal['bigbox_cal_rms']*100:.1f}%\n"
        f"LOMO: PL {hmf_cal['leave_one_model_out']['PL']['heldout_rms']*100:.1f}% | "
        f"BT1 {hmf_cal['leave_one_model_out']['BT1']['heldout_rms']*100:.1f}% | "
        f"BT10 {hmf_cal['leave_one_model_out']['BT10']['heldout_rms']*100:.1f}%",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.6),
    )

    # Panel (b): Artificial z=10 Reed07 island vs SOAP-cal + sigma_UV open band
    g_v1 = _read_csv(V1_DIR / "grid_baseline_As_reed07_parkbox.csv")
    g_v2 = _read_csv(LOCAL_DIR / "grid_d16soap_34pt_sigprior.csv")
    kp_u = np.array(sorted({float(r["kp"]) for r in g_v2}))
    ms_u = np.array(sorted({float(r["ms"]) for r in g_v2}))
    lkp_u = np.log10(kp_u)
    X, Y = np.meshgrid(lkp_u, ms_u, indexing="ij")

    def _to_mat(rows_g: list[dict[str, str]], col: str) -> np.ndarray:
        mat = np.empty((len(kp_u), len(ms_u)), dtype=float)
        idx_map = {(round(float(r["kp"]), 8), round(float(r["ms"]), 8)): float(r[col]) for r in rows_g}
        for i, kp in enumerate(kp_u):
            for j, ms in enumerate(ms_u):
                mat[i, j] = idx_map[(round(kp, 8), round(ms, 8))]
        return mat

    dv1 = _to_mat(g_v1, "dchi2_vs_min")
    dv2 = _to_mat(g_v2, "dchi2_vs_min")
    chi2_v2 = _to_mat(g_v2, "chi2_total")

    cmap = LinearSegmentedColormap.from_list("dchi2_light", ["#ecfeff", "#bae6fd", "#38bdf8", "#0369a1", "#1e1b4b"])
    pcm = ax2.pcolormesh(X, Y, np.clip(dv2, 0.0, 20.0), shading="auto", cmap=cmap, alpha=0.84, zorder=1)
    cb = fig.colorbar(pcm, ax=ax2, pad=0.02, fraction=0.045)
    cb.set_label(r"$\Delta\chi^2_{\rm vs\,min}$ (34-pt $z=6$–10)", fontsize=7.0)
    cb.ax.tick_params(labelsize=6.4)

    ax2.contour(X, Y, dv2, levels=[2.29575], colors=["#0c4a6e"], linewidths=1.2, linestyles="-", zorder=3)
    ax2.contour(X, Y, dv2, levels=[5.99146], colors=["#0f172a"], linewidths=1.5, linestyles="-", zorder=4)
    ax2.contour(X, Y, dv1, levels=[5.99146], colors=["#dc2626"], linewidths=1.4, linestyles="--", zorder=5)

    ax2.axhline(p2.NS, color="#0f172a", ls=":", lw=0.8, alpha=0.75, zorder=2)
    ax2.scatter([np.log10(1.0)], [1.5], s=42, marker="*", color="#facc15", edgecolors="#0f172a", linewidths=0.6, zorder=7)
    ax2.scatter([np.log10(10.0)], [1.5], s=30, marker="s", color="#22d3ee", edgecolors="#0f172a", linewidths=0.6, zorder=7)
    ax2.scatter([np.log10(1.0)], [2.0], s=34, marker="X", color="#dc2626", edgecolors="white", linewidths=0.5, zorder=7)
    ax2.scatter([np.log10(1.0)], [p2.NS], s=26, marker="o", color="white", edgecolors="#0f172a", linewidths=0.7, zorder=7)

    dv1_pl = float(dv1[np.argmin(np.abs(kp_u - 1.0)), np.argmin(np.abs(ms_u - p2.NS))])
    dv2_pl = float(chi2_v2[np.argmin(np.abs(kp_u - 1.0)), np.argmin(np.abs(ms_u - p2.NS))] - np.min(chi2_v2))
    dv2_bt1 = float(chi2_v2[np.argmin(np.abs(kp_u - 1.0)), np.argmin(np.abs(ms_u - 1.5))] - np.min(chi2_v2))
    dv2_m20 = float(chi2_v2[np.argmin(np.abs(kp_u - 1.0)), np.argmin(np.abs(ms_u - 2.0))] - np.min(chi2_v2))
    dv2_bt10 = float(chi2_v2[np.argmin(np.abs(kp_u - 10.0)), np.argmin(np.abs(ms_u - 1.5))] - np.min(chi2_v2))

    ax2.annotate(
        f"PL ($n_s={p2.NS}$)\nCal: $\\Delta\\chi^2={dv2_pl:+.2f}$ | Reed: $+{dv1_pl:.2f}$",
        xy=(np.log10(1.0), p2.NS), xytext=(np.log10(2.4), 0.60),
        fontsize=6.2, bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#94a3b8", lw=0.6, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=0.75), zorder=8,
    )
    ax2.annotate(
        f"BT1 (1, 1.5)\n$\\Delta\\chi^2={dv2_bt1:+.2f}$ vs min",
        xy=(np.log10(1.0), 1.5), xytext=(np.log10(0.55), 1.72),
        fontsize=6.2, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#94a3b8", lw=0.6, alpha=0.93),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=0.7), zorder=8,
    )
    ax2.annotate(
        f"(1, 2.0) Rejected\n$\\Delta\\chi^2={dv2_m20:+.2f}$",
        xy=(np.log10(1.0), 2.0), xytext=(np.log10(0.55), 2.52),
        fontsize=6.3, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.6, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.8), zorder=8,
    )
    ax2.annotate(
        f"BT10 (10, 1.5): $\\Delta\\chi^2={dv2_bt10:+.2f}$",
        xy=(np.log10(10.0), 1.5), xytext=(np.log10(2.4), 1.15),
        fontsize=6.2, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#94a3b8", lw=0.6, alpha=0.93),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=0.7), zorder=8,
    )

    h2 = [
        Line2D([0], [0], color="#dc2626", lw=1.4, ls="--", label="Reed+07 95% closed island"),
        Line2D([0], [0], color="#0f172a", lw=1.5, ls="-", label=r"SOAP-cal + $\sigma_{\rm UV}$ 95% band"),
        Line2D([0], [0], color="#0c4a6e", lw=1.2, ls="-", label="68% contour"),
    ]
    ax2.legend(handles=h2, loc="upper left", frameon=True, framealpha=0.94, facecolor="white", edgecolor="#cbd5e1", fontsize=6.3)
    kp_ticks = [0.5, 1, 2, 3, 5, 10, 20, 30]
    ax2.set_xticks(np.log10(kp_ticks))
    ax2.set_xticklabels([str(x) for x in kp_ticks])
    ax2.set_xlabel(r"Break scale $k_p\,[h\,\mathrm{Mpc}^{-1}]$")
    ax2.set_ylabel(r"Small-scale tilt $m_s$")
    ax2.set_title(r"(b) Fixing the Artificial $z=10$ Reed+07 Island")
    ax2.set_xlim(lkp_u[0], lkp_u[-1])
    ax2.set_ylim(0.5, 4.0)

    fig.subplots_adjust(left=0.075, right=0.895, top=0.89, bottom=0.15, wspace=0.23)
    _save_fig(fig, "fig1_hmf_calibration_and_island_fix")


# ==============================================================================
# Figure 2: Extended UV LF (z=5.9..12.5) + 8-Config Ablation & Dust (native 168 mm)
# ==============================================================================
def make_fig2(grid_summary: dict[str, Any], ref_checks: dict[str, Any]) -> None:
    dsext = ds_mod.build_uvlf_ext_b21_d24()
    grid_bcv = _read_csv(LOCAL_DIR / "grid_d16soap_ext_b21_d24_blockcv.csv")
    excl_rows = _read_csv(LOCAL_DIR / "exclusion_curves_v2.csv")

    def _get_row(kp_t: float, ms_t: float) -> dict[str, str]:
        return min(grid_bcv, key=lambda r: abs(float(r["kp"]) - kp_t) + 10.0 * abs(float(r["ms"]) - ms_t))

    lm_specs = [
        ("PL", 1.0, p2.NS, "#0f172a", "-", 1.3),
        ("BT1", 1.0, 1.5, "#0284c7", "--", 1.25),
        ("m20", 1.0, 2.0, "#d97706", ":", 1.4),
    ]
    lm_fits = {lbl: (kp_v, ms_v, col, ls, lw, _get_row(kp_v, ms_v)) for lbl, kp_v, ms_v, col, ls, lw in lm_specs}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(PRD_WIDE_IN, 3.05))

    z_order = sorted(dsext["unique_z"])
    offsets = {zv: 1.8 - 1.45 * idx for idx, zv in enumerate(z_order)}
    m_curve = np.linspace(-22.2, -16.4, 90)
    w_curve = np.full_like(m_curve, 0.5)

    model_preds: dict[str, dict[float, np.ndarray]] = {lbl: {} for lbl, *_ in lm_specs}
    for lbl, (kp_v, ms_v, _, _, _, fit_r) in lm_fits.items():
        k, P = v1.get_base_pl_spectrum() if abs(ms_v - p2.NS) < 1e-4 else v1.bt_power_spectrum(kp_v, ms_v, norm="As_fixed")
        sig0, dlns = v1.sigma_and_slope(p2.M_GRID, k, P, h=p2.H, om0=p2.OM0)
        for zv in z_order:
            Dz = v1.growth_factor(zv, om0=p2.OM0)
            dn = p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, sig0, dlns, hmf="despali16_soapcal", D_z=Dz)
            log_dn = np.log(np.maximum(dn, 1e-300))
            model_preds[lbl][zv] = p2.predict_lf_at_z_v2(
                m_curve, w_curve, zv, log_dn, dn,
                float(fit_r["eta_star"]), float(fit_r["alpha_star"]), float(fit_r["M_turn"]),
                sigma_uv=float(fit_r["sigma_uv"]), gamma_z=float(fit_r["gamma_z"]), dust_mode="smc",
            )

    survey_colors = {"bouwens21_t4": "#0369a1", "donnan24_primer": "#b91c1c"}
    survey_markers = {"bouwens21_t4": "o", "donnan24_primer": "D"}
    for zv in z_order:
        off = offsets[zv]
        msk = dsext["z_masks"][zv]
        for idx_pt in np.where(msk)[0]:
            muv, phi = float(dsext["MUV"][idx_pt]), float(dsext["phi"][idx_pt])
            sig_m, sig_p = float(dsext["sigma_minus"][idx_pt]), float(dsext["sigma_plus"][idx_pt])
            surv = str(dsext["source_id"][idx_pt])
            y_val = np.log10(phi) + off
            y_lo = float(np.log10(phi) - np.log10(max(phi - sig_m, 0.05 * phi)))
            y_hi = float(np.log10(phi + sig_p) - np.log10(phi))
            ax1.errorbar(
                muv, y_val, yerr=[[y_lo], [y_hi]], fmt=survey_markers.get(surv, "o"),
                color=survey_colors.get(surv, "#0f172a"), ms=2.6, capsize=1.3, elinewidth=0.7, zorder=6,
            )
        for lbl, (_, _, col, ls, lw, _) in lm_fits.items():
            ax1.plot(m_curve, np.log10(np.maximum(model_preds[lbl][zv], 1e-20)) + off, color=col, ls=ls, lw=lw, zorder=4)
        y_lbl = float(np.log10(max(model_preds["PL"][zv][-1], 1e-20)) + off)
        off_str = f"({off:+.1f})" if abs(off) > 0.01 else "(0.0)"
        ax1.text(-16.15, y_lbl, f"$z={zv:.1f}$ {off_str}", fontsize=6.2, va="center", ha="left", color="#1e293b", fontweight="bold")

    ax1.set_xlim(-22.5, -13.4)
    ax1.set_ylim(-13.2, 3.65)
    ax1.set_xlabel(r"Rest-frame $M_{\rm UV}$ [mag]")
    ax1.set_ylabel(r"$\log_{10}(\phi_{\rm UV}\,[{\rm Mpc}^{-3}\,{\rm mag}^{-1}]) + {\rm offset}$")
    ax1.set_title(r"(a) Extended UV LF ($z=5.9$–12.5, SMC + Block CV)")
    ax1.grid(alpha=0.30, lw=0.45)
    bcv_cfg = grid_summary["configs"]["d16soap_ext_b21_d24_blockcv"]
    h1 = [
        Line2D([0], [0], marker="o", ls="none", color="#0369a1", ms=3.2, label="Bouwens+21 ($z=5.9$–7.9)"),
        Line2D([0], [0], marker="D", ls="none", color="#b91c1c", ms=3.0, label="Donnan+24 ($z=9$–12.5)"),
        Line2D([0], [0], color="#0f172a", ls="-", lw=1.3, label=f"PL ($\\chi^2={bcv_cfg['chi2_PL']:.1f}$)"),
        Line2D([0], [0], color="#0284c7", ls="--", lw=1.25, label=f"BT1 ($\\chi^2={bcv_cfg['chi2_BT1_kp1_ms15']:.1f}$)"),
        Line2D([0], [0], color="#d97706", ls=":", lw=1.4, label=f"(1, 2.0) ($\\chi^2={bcv_cfg['chi2_kp1_ms20']:.1f}$)"),
    ]
    ax1.legend(handles=h1, loc="upper left", ncol=2, frameon=True, framealpha=0.95, facecolor="white", edgecolor="#cbd5e1", fontsize=6.2, columnspacing=0.8, handlelength=1.5)

    # Panel (b): All 8 configs dynamically read from exclusion_curves_v2.csv & referee_checks_20261122.json
    kp_lm = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0])
    lkp_lm = np.log10(kp_lm)
    by_cfg: dict[str, dict[float, dict[str, str]]] = {}
    for r in excl_rows:
        by_cfg.setdefault(r["config"], {})[round(float(r["kp"]), 4)] = r
    by_cfg["d16soap_ext_b21_d24_blockcv_zevol"] = {
        round(float(k), 4): v for k, v in ref_checks["grid_blockcv_zevol"]["excl"].items()
    }

    cfg_styles = [
        ("d16_34pt_noscat", "1. D16 raw (34-pt)", "#64748b", ":", 1.15, "o", "ms_max_vs_PL_2D_95"),
        ("d16soap_34pt_noscat", "2. + SOAP HMF", "#475569", "-.", 1.2, "s", "ms_max_vs_PL_2D_95"),
        ("d16soap_34pt_sigprior", "3. + $\\sigma_{\\rm UV}$ (34-pt)", "#0284c7", "-", 1.5, "o", "ms_max_vs_PL_2D_95"),
        ("d16soap_42pt_z125_sigprior", "4. + D24 $z\\leq12.5$", "#7c3aed", "-", 1.35, "^", "ms_max_vs_PL_2D_95"),
        ("d16soap_ext_b21_d24_sigprior", "5. + B21 & SMC (48)", "#d97706", "-", 1.4, "D", "ms_max_vs_PL_2D_95"),
        ("d16soap_ext_b21_d24_blockcv", "6. + Block CV", "#0f766e", "-", 1.55, "P", "ms_max_vs_PL_2D_95"),
        ("d16soap_ext_zevol_sigprior", "7. + $\\gamma_z$ (no CV)", "#dc2626", "--", 1.2, "v", "ms_max_vs_PL_2D_95"),
        ("d16soap_ext_b21_d24_blockcv_zevol", "8. + Block CV + $\\gamma_z$", "#111827", "-", 1.65, "*", "ms_max_vs_PL_2D_95"),
    ]
    for cname, lbl, col, ls, lw, mk, col_name in cfg_styles:
        ys = np.array([_parse_bound_ms(by_cfg[cname][round(float(k), 4)][col_name]) for k in kp_lm])
        raw_strs = [by_cfg[cname][round(float(k), 4)][col_name] for k in kp_lm]
        plot_x, plot_y, hit_top = [], [], False
        for xv, yv, rs in zip(lkp_lm, ys, raw_strs):
            if np.isnan(yv):
                continue
            plot_x.append(xv)
            plot_y.append(yv)
            if rs.startswith(">"):
                hit_top = True
                break
        ax2.plot(plot_x, plot_y, color=col, ls=ls, lw=lw, marker=mk, ms=3.0 if mk != "*" else 4.2, label=lbl, zorder=4)
        if hit_top and plot_x:
            ax2.scatter([plot_x[-1]], [4.0], marker="^", s=22, color=col, zorder=5)

    for cname, col, tag_lbl in [
        ("d16soap_34pt_sigprior", "#0284c7", "#3 vs min"),
        ("d16soap_ext_b21_d24_blockcv_zevol", "#111827", "#8 vs min"),
    ]:
        val_kp1 = by_cfg[cname][1.0]["ms_max_vs_min_2D_95"]
        ys = np.array([_parse_bound_ms(by_cfg[cname][round(float(k), 4)]["ms_max_vs_min_2D_95"]) for k in kp_lm])
        raw_strs = [by_cfg[cname][round(float(k), 4)]["ms_max_vs_min_2D_95"] for k in kp_lm]
        px, py = [], []
        for xv, yv, rs in zip(lkp_lm, ys, raw_strs):
            if np.isnan(yv):
                continue
            px.append(xv)
            py.append(yv)
            if rs.startswith(">"):
                break
        ax2.plot(px, py, color=col, ls=":", lw=1.2, alpha=0.85, label=f"{tag_lbl} ({val_kp1}@1)", zorder=3)

    ax2.axhline(p2.NS, color="#0f172a", ls=":", lw=0.75, alpha=0.7)
    ax2.axhline(1.5, color="#334155", ls="--", lw=0.7, alpha=0.55)
    ax2.text(np.log10(28.5), p2.NS + 0.04, r"$n_s=0.965$", ha="right", va="bottom", fontsize=6.2, color="#0f172a")
    ax2.text(np.log10(28.5), 1.54, r"$m_s=1.5$ (BT1)", ha="right", va="bottom", fontsize=6.2, color="#334155")

    da = grid_summary["dust_ablation"]
    dbcv = ref_checks["dust_and_wide_blockcv_zevol"]
    m_bcv_dchi2 = dbcv["meurer_park"]["kp1_ms20"]["chi2_total"] - dbcv["meurer_park"]["PL"]["chi2_total"]
    s_bcv_dchi2 = dbcv["smc_park"]["kp1_ms20"]["chi2_total"] - dbcv["smc_park"]["PL"]["chi2_total"]
    dust_txt = (
        "Dust $\\Delta\\chi^2_{\\rm vs\\,PL}$ at $(1,\\,2.0)$:\n"
        f"• No-CV: None ${da['none']['kp1.0_ms2.0']['dchi2_vs_PL']:+.2f}$,\n"
        f"  SMC ${da['smc']['kp1.0_ms2.0']['dchi2_vs_PL']:+.2f}$, Meurer ${da['meurer']['kp1.0_ms2.0']['dchi2_vs_PL']:+.2f}$\n"
        f"• CV+$\\gamma_z$: SMC ${s_bcv_dchi2:+.2f}$, Meurer ${m_bcv_dchi2:+.2f}$"
    )
    ax2.text(
        0.98, 0.21, dust_txt, transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#fcd34d", lw=0.6, alpha=0.96), zorder=7,
    )

    ax2.set_xticks(lkp_lm)
    ax2.set_xticklabels([str(x) for x in [0.5, 1, 2, 3, 5, 10, 20, 30]])
    ax2.set_xlim(lkp_lm[0], lkp_lm[-1])
    ax2.set_ylim(0.82, 5.75)
    ax2.set_xlabel(r"Break scale $k_p\,[h\,\mathrm{Mpc}^{-1}]$")
    ax2.set_ylabel(r"95% limit $m_{s,\max}(k_p)$ ($\Delta\chi^2 = 5.99$)")
    ax2.set_title(r"(b) Step-by-Step Ablation & Dust Sensitivity")
    ax2.grid(alpha=0.30, lw=0.45)
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, facecolor="white", edgecolor="#cbd5e1", fontsize=6.2, columnspacing=0.8, handlelength=1.5)

    fig.subplots_adjust(left=0.08, right=0.985, top=0.90, bottom=0.14, wspace=0.23)
    _save_fig(fig, "fig2_extended_lf_and_ablation")


# ==============================================================================
# Figure 3: Uniformly Thinned MCMC 2D Contours + 7x7 Corner Plot (native 168 mm)
# ==============================================================================
def _hpd_contour_from_samples(x: np.ndarray, y: np.ndarray, xr: tuple[float, float], yr: tuple[float, float], bins: int = 32, smooth: float = 0.95):
    hist, xe, ye = np.histogram2d(x, y, bins=bins, range=[xr, yr])
    hs = gaussian_filter(hist, sigma=smooth)
    vals = np.sort(hs.ravel())[::-1]
    cdf = np.cumsum(vals) / np.sum(vals)
    l68 = float(vals[np.searchsorted(cdf, 0.6827)])
    l95 = float(vals[np.searchsorted(cdf, 0.9545)])
    return 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), hs.T, [l95, l68]


def make_fig3(mcmc_summary: dict[str, Any]) -> None:
    s_34 = np.load(LOCAL_DIR / "mcmc_34pt_v2.npz")["samples"]
    s_ext = np.load(LOCAL_DIR / "mcmc_ext_z6to125.npz")["samples"]
    s_bcv = np.load(LOCAL_DIR / "mcmc_ext_blockcv_zevol.npz")["samples"]

    g_34 = _read_csv(LOCAL_DIR / "grid_d16soap_34pt_sigprior.csv")
    g_bcv8 = _read_csv(LOCAL_DIR / "grid_d16soap_ext_b21_d24_blockcv_zevol.csv")
    kp_u = np.array(sorted({float(r["kp"]) for r in g_34}))
    ms_u = np.array(sorted({float(r["ms"]) for r in g_34}))
    lkp_u = np.log10(kp_u)
    X_g, Y_g = np.meshgrid(lkp_u, ms_u, indexing="ij")

    def _dmat(rows_g: list[dict[str, str]]) -> np.ndarray:
        m = np.empty((len(kp_u), len(ms_u)))
        mp = {(round(float(r["kp"]), 8), round(float(r["ms"]), 8)): float(r["dchi2_vs_min"]) for r in rows_g}
        for i, kp in enumerate(kp_u):
            for j, ms in enumerate(ms_u):
                m[i, j] = mp[(round(kp, 8), round(ms, 8))]
        return m

    fig = plt.figure(figsize=(PRD_WIDE_IN, 6.85))
    gs_outer = GridSpec(2, 1, height_ratios=[0.95, 2.25], hspace=0.22, left=0.075, right=0.98, top=0.96, bottom=0.065)

    ax_top = fig.add_subplot(gs_outer[0])
    xr, yr = (np.log10(0.5), np.log10(30.0)), (0.5, 4.0)
    chain_styles = [
        ("34pt_v2", s_34, "#0284c7"),
        ("ext_z6to125", s_ext, "#d97706"),
        ("ext_blockcv_zevol", s_bcv, "#0f766e"),
    ]
    for _, arr, col in chain_styles:
        xc, yc, zmat, lvls = _hpd_contour_from_samples(arr[:, 0], arr[:, 1], xr, yr, bins=32, smooth=0.95)
        ax_top.contourf(xc, yc, zmat, levels=[lvls[1], float(np.max(zmat)) * 1.1], colors=[col], alpha=0.18, zorder=2)
        ax_top.contour(xc, yc, zmat, levels=lvls, colors=[col], linewidths=[1.1, 1.5], linestyles=["--", "-"], zorder=4)

    ax_top.contour(X_g, Y_g, _dmat(g_34), levels=[5.99146], colors=["#1e3a8a"], linewidths=1.1, linestyles=":", zorder=5)
    ax_top.contour(X_g, Y_g, _dmat(g_bcv8), levels=[5.99146], colors=["#134e4a"], linewidths=1.1, linestyles=":", zorder=5)

    ax_top.axhline(p2.NS, color="#0f172a", ls=":", lw=0.75, alpha=0.7)
    ax_top.scatter([np.log10(1.0), np.log10(1.0), np.log10(10.0), np.log10(1.0)], [p2.NS, 1.5, 1.5, 2.0],
                   s=[28, 44, 34, 32], c=["white", "#facc15", "#22d3ee", "#dc2626"], edgecolors="#0f172a", linewidths=0.6, zorder=7)
    ax_top.annotate("PL (0.965)", xy=(np.log10(1.0), p2.NS), xytext=(np.log10(1.62), 0.62),
                    fontsize=6.4, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#cbd5e1", lw=0.45, alpha=0.92),
                    arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.7), zorder=8)
    ax_top.annotate("BT1", xy=(np.log10(1.0), 1.5), xytext=(np.log10(0.60), 1.40),
                    fontsize=6.4, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#cbd5e1", lw=0.45, alpha=0.92),
                    arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.65), zorder=8)
    ax_top.annotate("(1, 2.0)", xy=(np.log10(1.0), 2.0), xytext=(np.log10(1.32), 2.28),
                    fontsize=6.4, fontweight="bold", color="#991b1b",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#fca5a5", lw=0.5, alpha=0.93),
                    arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.65), zorder=8)
    ax_top.text(np.log10(10.8), 1.49, "BT10", fontsize=6.4, fontweight="bold", va="center",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#cbd5e1", lw=0.45, alpha=0.92), zorder=8)

    kp_ticks = [0.5, 1, 2, 3, 5, 10, 20, 30]
    ax_top.set_xticks(np.log10(kp_ticks))
    ax_top.set_xticklabels([str(x) for x in kp_ticks])
    ax_top.set_xlim(*xr)
    ax_top.set_ylim(0.5, 4.35)
    ax_top.set_xlabel(r"Break scale $k_p\,[h\,\mathrm{Mpc}^{-1}]$")
    ax_top.set_ylabel(r"Small-scale tilt $m_s$")
    ax_top.set_title("(a) Marginalized 2D Bayesian HPD Contours (68% solid, 95% dashed) vs Profile Likelihood (dotted)", pad=5)
    ax_top.grid(alpha=0.30, lw=0.45)

    top_handles = [
        Patch(facecolor="#0284c7", edgecolor="#0284c7", alpha=0.45, label=f"34-pt $z=6$–10 MCMC ($m_{{s,95}}@1: {mcmc_summary['34pt_v2']['cond_ms95_by_kp']['1.0']['ms_95']:.3f}$)"),
        Patch(facecolor="#d97706", edgecolor="#d97706", alpha=0.45, label=f"48-pt $z=5.9$–12.5 no-CV MCMC (${mcmc_summary['ext_z6to125']['cond_ms95_by_kp']['1.0']['ms_95']:.3f}$)"),
        Patch(facecolor="#0f766e", edgecolor="#0f766e", alpha=0.45, label=f"48-pt Block CV + $\\gamma_z$ MCMC (${mcmc_summary['ext_blockcv_zevol']['cond_ms95_by_kp']['1.0']['ms_95']:.3f}$)"),
        Line2D([0], [0], color="#1e3a8a", ls=":", lw=1.2, label=r"Profile 95% (34-pt / Block CV + $\gamma_z$)"),
    ]
    ax_top.legend(handles=top_handles, loc="upper left", frameon=True, framealpha=0.95, facecolor="white", edgecolor="#cbd5e1", fontsize=6.3)

    # 7x7 Lower-Triangular Corner Plot (including gamma_z!)
    pnames = ["log10_kp", "ms", "eta_star", "alpha_star", "M_turn", "sigma_uv", "gamma_z"]
    plabels = [
        r"$\log_{10} k_p$",
        r"$m_s$",
        r"$\eta_*$",
        r"$\alpha_*$",
        r"$\log_{10} M_{\rm turn}$",
        r"$\sigma_{\rm UV}$",
        r"$\gamma_z$",
    ]
    ranges = [
        (np.log10(0.5), np.log10(30.0)),
        (0.5, 4.0),
        (-3.2, -0.3),
        (0.05, 1.0),
        (8.0, 11.0),
        (0.15, 1.15),
        (-2.2, 2.6),
    ]
    ticks_map = [
        [0.0, 0.5, 1.0],
        [1.0, 2.0, 3.0, 4.0],
        [-3.0, -2.0, -1.0],
        [0.2, 0.5, 0.8],
        [8.5, 9.5, 10.5],
        [0.3, 0.6, 0.9],
        [-1.0, 0.0, 1.0, 2.0],
    ]
    ndim = 7
    gs_c = GridSpecFromSubplotSpec(ndim, ndim, subplot_spec=gs_outer[1], wspace=0.12, hspace=0.12)
    for i in range(ndim):
        for j in range(i + 1):
            ax = fig.add_subplot(gs_c[i, j])
            if i == j:
                bins1 = np.linspace(ranges[i][0], ranges[i][1], 28)
                xc1 = 0.5 * (bins1[:-1] + bins1[1:])
                for arr, col, active in [(s_34, "#0284c7", i < 6), (s_bcv, "#0f766e", True)]:
                    if not active:
                        continue
                    h1, _ = np.histogram(arr[:, i], bins=bins1, density=True)
                    h1s = gaussian_filter(h1, sigma=0.8)
                    h1s /= max(float(np.max(h1s)), 1e-12)
                    ax.plot(xc1, h1s, color=col, lw=1.15)
                    ax.fill_between(xc1, 0.0, h1s, color=col, alpha=0.16)
                if i == 6:
                    ax.axvline(0.0, color="#64748b", ls=":", lw=0.8)
                st = mcmc_summary["ext_blockcv_zevol"]["param_stats"][pnames[i]]
                ax.set_title(
                    f"{plabels[i]}\n${st['q50']:.2f}^{{+{st['q84']-st['q50']:.2f}}}_{{-{st['q50']-st['q16']:.2f}}}$",
                    fontsize=6.3, pad=3,
                )
                ax.set_xlim(*ranges[i])
                ax.set_ylim(0, 1.12)
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
            else:
                for arr, col, active in [(s_34, "#0284c7", i < 6), (s_bcv, "#0f766e", True)]:
                    if not active:
                        continue
                    xc, yc, zmat, lvls = _hpd_contour_from_samples(arr[:, j], arr[:, i], ranges[j], ranges[i], bins=26, smooth=0.9)
                    ax.contourf(xc, yc, zmat, levels=[lvls[1], float(np.max(zmat)) * 1.1], colors=[col], alpha=0.15)
                    ax.contour(xc, yc, zmat, levels=lvls, colors=[col], linewidths=[0.75, 1.15], linestyles=["--", "-"])
                if i == 6:
                    ax.axhline(0.0, color="#64748b", ls=":", lw=0.65)
                ax.set_xlim(*ranges[j])
                ax.set_ylim(*ranges[i])
                ax.set_yticks(ticks_map[i])
                ax.grid(alpha=0.22, lw=0.35)

            ax.set_xticks(ticks_map[j])
            if i < ndim - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(plabels[j], fontsize=7.0)
                ax.tick_params(axis="x", labelrotation=28, labelsize=6.2)

            if i != j:
                if j > 0:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel(plabels[i], fontsize=7.0)
                    ax.tick_params(axis="y", labelsize=6.2)

    ax_info = fig.add_subplot(gs_c[0:3, 3:7])
    ax_info.axis("off")
    gz = mcmc_summary["ext_blockcv_zevol"]["param_stats"]["gamma_z"]
    conv_rows = []
    for cname, lbl in [("34pt_v2", "34-pt z=6-10"), ("ext_z6to125", "48-pt no-CV"), ("ext_blockcv_zevol", "48-pt CV+gz")]:
        c = mcmc_summary[cname]
        conv_rows.append(
            f"• {lbl}: {c['n_steps']}×64, Rhat≤{c['max_rhat']:.4f}, ESS≥{c['min_ess']:.0f}, N/τ≥{c['min_nsteps_over_tau']:.1f}"
        )
    info_txt = (
        "(b) Marginalized 7D Corner Plot (16/50/84% quantiles)\n"
        "• Blue: 34-pt z=6–10 MCMC (γz=0 fixed)\n"
        "• Teal: 48-pt Block CV + γz MCMC\n"
        f"• Free evolution: γz = {gz['q50']:+.2f} (+{gz['q84']-gz['q50']:.2f}/−{gz['q50']-gz['q16']:.2f}), N(0,1.5²)\n\n"
        "Convergence Gate (uniform thinning, L1 < 0.05):\n"
        + "\n".join(conv_rows)
        + "\n\n"
        "η* = log10(f*,10/t*) removes linear (f*,10, t*) ridge."
    )
    ax_info.text(
        0.02, 0.96, info_txt, ha="left", va="top", fontsize=6.3, family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.6),
    )

    _save_fig(fig, "fig3_mcmc_posteriors_and_corner")


# ==============================================================================
# Figure 4: Clustering Bridge (Updated Limber/Fixed-As) + 25-box Jackknife (168 mm)
# ==============================================================================
def make_fig4(cl_data: dict[str, Any]) -> None:
    jk_rows = _read_csv(LOCAL_DIR / "bias_25box_jackknife_propagation.csv")

    fig = plt.figure(figsize=(PRD_WIDE_IN, 3.65))
    gs_outer = GridSpec(1, 2, width_ratios=[1.05, 1.0], wspace=0.25, left=0.07, right=0.985, top=0.91, bottom=0.11)

    gs_left = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[0], hspace=0.18)
    ax_b = fig.add_subplot(gs_left[0])
    ax_aw = fig.add_subplot(gs_left[1], sharex=ax_b)

    obs = cl_data["observed_dalmasso24"]
    z_obs = np.array([r["z_mean"] for r in obs])
    b_obs_p18 = np.array([r["b_obs"] * (0.828 / p2.SIGMA8_PL) for r in obs])
    b_err_p18 = np.array([r["b_err"] * (0.828 / p2.SIGMA8_PL) for r in obs])
    aw_obs = np.array([r["Aw"] for r in obs])
    aw_err = np.array([r["Aw_err"] for r in obs])

    for cname, col, lbl in [
        ("ext_z6to125", "#d97706", "48-pt no-CV MCMC (68% band)"),
        ("ext_blockcv_zevol", "#0f766e", "48-pt Block CV + $\\gamma_z$ MCMC"),
    ]:
        rows_c = cl_data["posteriors"][cname]
        zc = np.array([r["z_mean"] for r in rows_c])
        ax_b.fill_between(zc, [r["b_pred_q16"] for r in rows_c], [r["b_pred_q84"] for r in rows_c], color=col, alpha=0.22)
        ax_b.plot(zc, [r["b_pred_q50"] for r in rows_c], color=col, lw=1.4, label=lbl)
        ax_aw.fill_between(zc, [r["Aw_lin_q16"] for r in rows_c], [r["Aw_lin_q84"] for r in rows_c], color=col, alpha=0.22)
        ax_aw.plot(zc, [r["Aw_lin_q50"] for r in rows_c], color=col, lw=1.4)

    lm_plot = [
        ("PL", f"PL ($\\chi^2_b={cl_data['landmarks']['PL']['chi2_b_dalmasso']:.2f}$)", "#0f172a", "-", 1.2),
        ("BT1", f"BT1 (1, 1.5; $\\chi^2_b={cl_data['landmarks']['BT1']['chi2_b_dalmasso']:.2f}$)", "#0284c7", "--", 1.25),
        ("BT1_ms2", f"(1, 2.0; $\\chi^2_b={cl_data['landmarks']['BT1_ms2']['chi2_b_dalmasso']:.2f}$)", "#dc2626", ":", 1.3),
    ]
    for lkey, lbl, col, ls, lw in lm_plot:
        lrows = cl_data["landmarks"][lkey]["rows"]
        zl = np.array([r["z_mean"] for r in lrows])
        ax_b.plot(zl, [r["b_pred_T10_sig8pl"] for r in lrows], color=col, ls=ls, lw=lw, label=lbl)
        ax_aw.plot(zl, [r["Aw_limber_30_150arcsec_mean"] for r in lrows], color=col, ls=ls, lw=lw)

    ax_b.errorbar(z_obs, b_obs_p18, yerr=b_err_p18, fmt="o", color="#111827", ms=3.5, capsize=2.0, lw=0.95, label="Dalmasso+24 JADES (P18)", zorder=8)
    ax_aw.errorbar(z_obs, aw_obs, yerr=aw_err, fmt="o", color="#111827", ms=3.5, capsize=2.0, lw=0.95, label=r"Dalmasso+24 $A_w$ ($1''$ fit)", zorder=8)

    ax_b.set_ylabel(r"Bias $b_{\rm gal}(z)$ [P18 $\sigma_{8,{\rm PL}}$]")
    ax_b.set_title(r"(a) JWST/JADES Clustering Bridge ($z = 5.5$–10.6)")
    ax_b.set_ylim(1.2, 12.8)
    ax_b.grid(alpha=0.30, lw=0.45)
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.94, facecolor="white", edgecolor="#cbd5e1", fontsize=6.2)
    plt.setp(ax_b.get_xticklabels(), visible=False)

    ax_aw.set_xlabel(r"Mean redshift $z_{\rm mean}$")
    ax_aw.set_ylabel(r"Limber $A_w$ ($30''$–$150''$)")
    ax_aw.set_ylim(0.0, 5.45)
    ax_aw.set_xlim(5.2, 10.95)
    ax_aw.grid(alpha=0.30, lw=0.45)
    ax_aw.legend(loc="upper left", frameon=True, framealpha=0.94, facecolor="white", edgecolor="#cbd5e1", fontsize=6.2)

    cb_sum_path = BIGBOX_DIR / "crossbox_closure_summary.json"
    if cb_sum_path.exists():
        cb_sum = json.loads(cb_sum_path.read_text())["bias_closure"]["bt_over_pl_contrast_256_ls_vs_matched"]
        r_bt1, r_bt10 = cb_sum["BT1_over_PL"], cb_sum["BT10_over_PL"]
        cb_line = (
            f"256-box $(b_{{\\rm BT}}/b_{{\\rm PL}})_{{\\rm lin/ma}}$:\n"
            f"BT1={r_bt1['median_ls_over_matched']:.3f} ({r_bt1['median_abs_diff_sigma']:.2f}$\\sigma$),\n"
            f"BT10={r_bt10['median_ls_over_matched']:.3f} ({r_bt10['median_abs_diff_sigma']:.2f}$\\sigma$)"
        )
    else:
        cb_line = "256-box scale ratio checked"

    b_cv_hi = cl_data["posteriors"]["ext_blockcv_zevol"][-1]["b_pred_q50"]
    b_obs_hi = cl_data["posteriors"]["ext_blockcv_zevol"][-1]["b_obs_p18"]
    b_err_hi = cl_data["posteriors"]["ext_blockcv_zevol"][-1]["b_err_p18"]
    ax_aw.text(
        0.03, 0.81,
        f"Limber $N(z)\\propto n_{{\\rm gal}} dV/dz$\n$z=10.6$: $b={b_cv_hi:.2f}$ vs ${b_obs_hi:.1f}\\pm{b_err_hi:.1f}$\n" + cb_line,
        transform=ax_aw.transAxes, ha="left", va="top", fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.6, alpha=0.95),
    )

    gs_right = GridSpecFromSubplotSpec(3, 1, subplot_spec=gs_outer[1], hspace=0.40)
    case_specs = [
        ("multiz", "0044", r"(b1) $z=2.03$: 5/5 bins $<0$ (SNR 1.6–2.2)", "#059669"),
        ("multiz", "0040", r"(b2) $z=3.44$: 9/10 bins $<0$ (max SNR 8.6)", "#059669"),
        ("selected_lf", "z6", r"(b3) $z=6.00$: 0/6 bins $<0$ ($1\sigma$ crosses 0)", "#b45309"),
    ]
    for idx_c, (suite, cid, title_txt, badge_col) in enumerate(case_specs):
        ax_r = fig.add_subplot(gs_right[idx_c])
        sub = [r for r in jk_rows if r["suite"] == suite and r["case"] == cid and r["coverage_pass"] == "True"]
        sub.sort(key=lambda r: float(r["MUV"]))
        muvs = np.array([float(r["MUV"]) for r in sub])
        d_cen = np.array([float(r["central_delta_BT1_minus_BT10"]) for r in sub])
        d_dmin = np.array([float(r["duty_only_delta_min"]) for r in sub])
        d_dmax = np.array([float(r["duty_only_delta_max"]) for r in sub])
        d_qc_hi = np.array([float(r["jk_quad_delta_max_with_corr"]) for r in sub])
        d_sc_hi = np.array([float(r["jk_sum_delta_max_with_corr"]) for r in sub])
        jk_quad_w, jk_sum_w = d_qc_hi - d_dmax, d_sc_hi - d_dmax

        ax_r.axhline(0.0, color="#dc2626", ls="--", lw=1.0, zorder=1)
        ax_r.fill_between(muvs, d_dmin - jk_sum_w, d_sc_hi, color="#bae6fd", alpha=0.55, label=r"Duty + JK sum ($1\sigma$)")
        ax_r.fill_between(muvs, d_dmin - jk_quad_w, d_qc_hi, color="#38bdf8", alpha=0.45, label=r"Duty + JK quad ($1\sigma$)")
        ax_r.fill_between(muvs, d_dmin, d_dmax, color="#0284c7", alpha=0.45, label="Duty env. alone")
        ax_r.plot(muvs, d_cen, color="#0f172a", marker="s", ms=2.8, lw=1.2, label=r"Central $\Delta b_{\rm BT1-BT10}$", zorder=5)

        ax_r.set_title(title_txt, fontsize=6.9, loc="left", color=badge_col, pad=3)
        ax_r.set_ylabel(r"$\Delta b_{\rm BT1-BT10}$", fontsize=7.2)
        ax_r.grid(alpha=0.30, lw=0.45)
        ax_r.invert_xaxis()
        if idx_c == 0:
            ax_r.set_ylim(-0.62, 0.08)
            ax_r.set_xticks([-16.8, -17.2, -17.6, -18.0, -18.4])
            ax_r.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, facecolor="white", edgecolor="#cbd5e1", fontsize=6.2, columnspacing=0.8)
        elif idx_c == 1:
            ax_r.set_ylim(-0.62, 0.14)
        else:
            ax_r.set_ylim(-2.25, 1.15)
            ax_r.set_xlabel(r"Rest-frame $M_{\rm UV}$ [mag]")

    _save_fig(fig, "fig4_clustering_and_25box_jackknife")


# ==============================================================================
# Figure A1: Cross-Box M200m HMF + Bias Closure (native 158 mm)
# ==============================================================================
def make_figA1() -> None:
    spec = acc.load_power_spectra()
    hmf_rows = acc.load_all_hmf_rows()
    bias_rows = acc.load_all_bias_rows()
    _, hmf_eval = acc.analyze_hmf_d16(hmf_rows, spec)
    bias_summary, _ = acc.analyze_bias_closure(bias_rows)
    contrast_rows = bias_summary["bt_over_pl_contrast_256_ls_vs_matched"]["rows"]
    c0, c1 = p2.get_despali16_soap_coef_25box()

    fig, axes = plt.subplots(2, 2, figsize=(PRD_BLOCK_IN, 4.85))
    mod_colors = {"PL": "#1f77b4", "BT1": "#d62728", "BT10": "#2ca02c"}
    box_markers = {25: "o", 128: "s", 256: "^"}

    # Panel (a)
    ax = axes[0, 0]
    m_plot_h = np.logspace(8.4, 13.8, 120)
    m_plot_phys = m_plot_h / acc.H
    for snap, ls_curve, label_z in [(35, "-", "z=6.15"), (40, "--", "z=3.44")]:
        z_snap = next(r["z"] for r in hmf_rows if r["snap"] == snap)
        for mod in ("PL", "BT1", "BT10"):
            d16_vals = []
            for mp in m_plot_phys:
                nu, d16 = acc.eval_d16(spec, mod, z_snap, mp)
                pred = c0 + c1 * (np.clip(nu, 1.3, 3.8) - 2.0)
                d16_vals.append(d16 * np.exp(pred) / (acc.H ** 3))
            lbl = f"{mod} cal ({label_z})" if mod == "PL" or snap == 35 else None
            ax.plot(np.log10(m_plot_h), d16_vals, color=mod_colors[mod], linestyle=ls_curve, lw=1.1, alpha=0.85, label=lbl)
        for box in (25, 128, 256):
            sub = [r for r in hmf_rows if r["snap"] == snap and r["box_hMpc"] == box and r["N_halos"] >= 10]
            for mod in ("PL", "BT1", "BT10"):
                sm = [r for r in sub if r["model"] == mod]
                if not sm:
                    continue
                lbl = f"L={box} {mod}" if snap == 35 and mod == "PL" else None
                ax.scatter([r["mid_logMh_h"] for r in sm], [r["dn_dlog10M_phys"] / (acc.H ** 3) for r in sm],
                           color=mod_colors[mod], marker=box_markers[box], s=14 if box == 25 else 18,
                           edgecolors="k", linewidths=0.35, zorder=4, label=lbl)
    ax.set_yscale("log")
    ax.set_xlim(8.3, 13.5)
    ax.set_ylim(1e-7, 30)
    ax.set_xlabel(r"$\log_{10}(M_{200\mathrm{m}}\ /[h^{-1}M_\odot])$")
    ax.set_ylabel(r"$dn/d\log_{10}M\ [h^3\,\mathrm{Mpc}^{-3}\,\mathrm{dex}^{-1}]$")
    ax.set_title("(a) Stitched HMF vs Frozen 25-box D16+SOAP")
    ax.grid(alpha=0.25, lw=0.45)
    ax.legend(fontsize=6.2, ncol=2, loc="lower left", handlelength=1.4, columnspacing=0.8)

    # Panel (b)
    ax = axes[0, 1]
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhspan(0.9, 1.1, color="gray", alpha=0.15, label=r"$\pm 10\%$")
    ax.axvline(3.8, color="purple", ls=":", lw=1.0, label=r"$\nu_{\rm clip}=3.8$")
    val25_nus, val25_cals = [], []
    with p2.SOAP_HMF_VAL_CSV.open(newline="") as fh:
        for r in csv.DictReader(fh):
            nu, d16 = acc.eval_d16(spec, r["model"], float(r["z"]), 10.0 ** float(r["mid_logMh_phys"]))
            pred = c0 + c1 * (np.clip(nu, 1.3, 3.8) - 2.0)
            val25_nus.append(nu)
            val25_cals.append(float(r["sim_dn_dlog10M"]) / (d16 * np.exp(pred)))
    ax.scatter(val25_nus, val25_cals, color="silver", s=9, alpha=0.75, label="25-box (114)")
    for box in (128, 256):
        for mod in ("PL", "BT1", "BT10"):
            sub = [x for x in hmf_eval if x["box_hMpc"] == box and x["model"] == mod and 1.9 <= x["z"] <= 12.5 and x["N_halos"] >= 20]
            if not sub:
                continue
            ax.scatter([x["nu"] for x in sub], [x["sim_over_cal25_clip"] for x in sub],
                       color=mod_colors[mod], marker=box_markers[box], s=18, edgecolors="k", linewidths=0.35, alpha=0.9, label=f"{mod}_{box}")
    ax.set_xlim(1.0, 5.2)
    ax.set_ylim(0.55, 1.52)
    ax.set_xlabel(r"Peak height $\nu = \delta_c / [\sigma(M) D(z)]$")
    ax.set_ylabel(r"$dn_{\rm sim} / dn_{\rm D16+SOAP,clip3.8}$")
    ax.set_title(r"(b) Frozen 25-box Extrapolation ($N\geq 20$)")
    ax.grid(alpha=0.25, lw=0.45)
    ax.legend(fontsize=6.2, ncol=2, loc="upper left", handlelength=1.2, columnspacing=0.8)

    # Panel (c): Cross-box PL bias (legend placed cleanly above z=6.15 points via raised ylim)
    ax = axes[1, 0]
    snap_styles = {35: ("#e377c2", "z=6.15"), 40: ("#1f77b4", "z=3.44"), 44: ("#17becf", "z=2.03")}
    for snap, (col, zlbl) in snap_styles.items():
        for win, ls, mk_fill, wtag in [("large_scale", "-", True, "ls"), ("matched", "--", False, "ma")]:
            for box in (25, 128, 256):
                if box == 25 and win == "large_scale":
                    continue
                sub = sorted(
                    [r for r in bias_rows if r["model"] == "PL" and r["snap"] == snap and r["box_hMpc"] == box and r["window"] == win],
                    key=lambda x: x["mid_logMh_h"],
                )
                if not sub:
                    continue
                lbl = f"L={box} {wtag} ({zlbl})" if box in (25, 256) else (f"L=128 {wtag}" if snap == 40 else None)
                ax.errorbar([r["mid_logMh_h"] for r in sub], [r["bias"] for r in sub], yerr=[r["bias_err"] for r in sub],
                            color=col, ls=ls, marker=box_markers[box], mfc=col if mk_fill else "white",
                            markersize=2.8, lw=0.95, capsize=1.3, label=lbl)
    ax.set_yscale("log")
    ax.set_ylim(0.75, 78.0)
    ax.set_xlabel(r"$\log_{10}(M_{200\mathrm{m}}\ /[h^{-1}M_\odot])$")
    ax.set_ylabel(r"Halo bias $b(M)$ (PL)")
    ax.set_title("(c) PL Bias: Large (ls) vs Matched (ma)")
    ax.grid(alpha=0.25, lw=0.45)
    ax.legend(fontsize=6.2, ncol=2, loc="upper left", frameon=True, framealpha=0.93, facecolor="white", handlelength=1.4, columnspacing=0.7)

    # Panel (d)
    ax = axes[1, 1]
    ax.axhline(1.0, color="k", lw=0.8)
    ax.plot([0.3, 1.5], [0.3, 1.5], "k--", lw=0.8, alpha=0.6, label="1:1")
    for bt_mod, col, mk in [("BT1", "#d62728", "o"), ("BT10", "#2ca02c", "^")]:
        sub = [c for c in contrast_rows if c["bt_model"] == bt_mod]
        if not sub:
            continue
        ax.errorbar([c["contrast_matched"] for c in sub], [c["contrast_ls"] for c in sub],
                    xerr=[c["contrast_matched_err"] for c in sub], yerr=[c["contrast_ls_err"] for c in sub],
                    fmt=mk, color=col, ecolor=col, alpha=0.85, markersize=3.0, lw=0.8, capsize=1.3,
                    label=f"{bt_mod}/PL (256, z=0–6.9)")
    ax.set_xlim(0.45, 1.25)
    ax.set_ylim(0.45, 1.25)
    ax.set_xlabel(r"Matched contrast $b_{\rm BT}/b_{\rm PL}$ ($k=0.25$–$0.60$)")
    ax.set_ylabel(r"Linear contrast $b_{\rm BT}/b_{\rm PL}$ ($k=0.03$–$0.15$)")
    ax.set_title("(d) Linear vs Matched Bias Contrast")
    ax.grid(alpha=0.25, lw=0.45)
    ax.legend(fontsize=6.4, loc="upper left")

    fig.subplots_adjust(left=0.095, right=0.98, top=0.935, bottom=0.095, wspace=0.28, hspace=0.34)
    _save_fig(fig, "figA1_crossbox_hmf_bias_closure")


def main() -> None:
    hmf_cal = json.loads((LOCAL_DIR / "hmf_calibration_summary.json").read_text())
    grid_summary = json.loads((LOCAL_DIR / "summary_grids.json").read_text())
    mcmc_summary = json.loads((LOCAL_DIR / "mcmc_summary.json").read_text())
    cl_data = json.loads((LOCAL_DIR / "clustering_predictions.json").read_text())
    ref_checks = json.loads((LOCAL_DIR / "referee_checks_20261122.json").read_text())

    make_fig1(hmf_cal)
    make_fig2(grid_summary, ref_checks)
    make_fig3(mcmc_summary)
    make_fig4(cl_data)
    make_figA1()
    print("[draw_prd_figures] Rendered all 5 native-width PRD figures cleanly.")


if __name__ == "__main__":
    main()
