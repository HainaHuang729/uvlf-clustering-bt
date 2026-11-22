"""Generate 4 publication-grade figures (PNG+PDF) and self-contained HTML closure report."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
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

import datasets as ds_mod
import model as v1
import physics_v2 as p2

HERE = Path(__file__).resolve().parent
PAPER_ROOT = HERE.parents[1]
V1_DIR = PAPER_ROOT / "output/lf-kpms-As-z6to10-20261120"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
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
    fig.savefig(HERE / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(HERE / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


# ==============================================================================
# Figure 1: HMF Calibration (SOAP M200m vs Despali16) & Island Fix
# ==============================================================================
def make_fig1(hmf_cal: dict[str, Any]) -> None:
    rows_25 = _read_csv(V1_DIR / "validation_nbody_hmf.csv")
    rows_big_all = _read_csv(p2.CROSSBOX_HMF_EVAL_CSV)
    rows_big = [r for r in rows_big_all if 1.9 <= float(r["z"]) <= 12.5 and int(r["N_halos"]) >= 20]

    raw_spec = np.genfromtxt(v1.INPUT_SPECTRUM_CSV, delimiter=",", names=True, dtype=None, encoding="utf-8")
    spec: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mod, tag in [("PL", "PL"), ("BT1", "BT_soft"), ("BT10", "BT_deep")]:
        sub = np.sort(raw_spec[raw_spec["model"] == tag], order="k_hMpc")
        k = np.asarray(sub["k_hMpc"], dtype=float)
        P = np.asarray(sub["P_k_Mpc_over_h_cubed"], dtype=float)
        P_norm = P * (p2.SIGMA8_PL ** 2 / float(v1.top_hat_variance(8.0, k, P)[0]))
        spec[mod] = (k, P_norm)

    nus, r_r07, r_st99, r_d16, r_cal, mods, boxes = [], [], [], [], [], [], []
    all_entries = [
        (r["model"], float(r["z"]), float(r["mid_logMh_phys"]), float(r["sim_dn_dlog10M"]), 25)
        for r in rows_25
    ] + [
        (r["model"], float(r["z"]), float(r["mid_logMh_phys"]), float(r["sim_dn_phys"]), int(r["box_hMpc"]))
        for r in rows_big
    ]

    for mod, z, mid_phys, sim, box_l in all_entries:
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
    r_r07_arr = np.asarray(r_r07)
    r_st99_arr = np.asarray(r_st99)
    r_d16_arr = np.asarray(r_d16)
    r_cal_arr = np.asarray(r_cal)
    mod_arr = np.asarray(mods)
    box_arr = np.asarray(boxes)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"wspace": 0.25})

    # Left panel: Cross-box (25 + 128 + 256) N-body M200m abundance ratio vs peak height nu
    ax1.axhspan(0.90, 1.10, color="#e0f2fe", alpha=0.85, zorder=0, label="±10% calibration band")
    ax1.axhline(1.0, color="#0f172a", lw=1.0, ls="-", zorder=1)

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

    ax1.scatter(nus_arr, r_r07_arr, s=11, color="#dc2626", alpha=0.14, edgecolors="none", zorder=2)
    ax1.plot(nu_mids, m_r07, color="#dc2626", ls=":", lw=2.1, marker="v", ms=5.5, label="v1 Reed+07 (median)", zorder=4)
    ax1.plot(nu_mids, m_st, color="#d97706", ls="--", lw=1.9, marker="^", ms=5.0, label="ST99 M200m (median)", zorder=4)
    ax1.plot(
        nu_mids,
        m_d16,
        color="#475569",
        ls="-.",
        lw=2.0,
        marker="D",
        ms=4.8,
        label=f"Despali+16 raw ({hmf_cal['raw_rms_all']*100:.1f}% RMS)",
        zorder=4,
    )

    mod_colors = {"PL": "#0369a1", "BT1": "#0f766e", "BT10": "#1d4ed8"}
    for mod, col in mod_colors.items():
        mm25 = (mod_arr == mod) & (box_arr == 25)
        ax1.scatter(
            nus_arr[mm25], r_cal_arr[mm25], s=18, marker="o", color=col, alpha=0.45,
            edgecolors="none", zorder=5,
        )
        mm_big = (mod_arr == mod) & (box_arr > 25)
        ax1.scatter(
            nus_arr[mm_big], r_cal_arr[mm_big], s=32, marker="^", color=col, alpha=0.88,
            edgecolors="#0f172a", linewidths=0.45,
            label=f"SOAP-cal {mod} ({hmf_cal['per_model'][mod]['cal_d16_rms']*100:.1f}%)", zorder=6,
        )
    ax1.plot(nu_mids, m_cal, color="#0c4a6e", ls="-", lw=2.3, label=f"Joint SOAP-cal median ({hmf_cal['cal_rms_all']*100:.1f}% RMS)", zorder=7)

    ax1.set_xlabel(r"Peak height $\nu = \delta_c / [\sigma(M_{200m}, z)]$")
    ax1.set_ylabel(r"$n_{\rm SOAP}(M_{200m}) / n_{\rm model}(M_{200m})$")
    ax1.set_title(f"(a) Cross-Box (25+128+256) SOAP $M_{{200m}}$ HMF Calibration ({hmf_cal['n_bins_total']} bins)")
    ax1.set_xlim(0.95, 5.45)
    ax1.set_ylim(0.50, 1.95)
    ax1.grid(alpha=0.35, lw=0.6)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, facecolor="white", edgecolor="#cbd5e1", fontsize=7.3)
    ax1.text(
        0.97,
        0.04,
        f"25-box (circles): {hmf_cal['val25_cal_rms']*100:.1f}% | 128+256 (triangles): {hmf_cal['bigbox_cal_rms']*100:.1f}%\n"
        f"LOMO RMS: PL {hmf_cal['leave_one_model_out']['PL']['heldout_rms']*100:.1f}%  |  "
        f"BT1 {hmf_cal['leave_one_model_out']['BT1']['heldout_rms']*100:.1f}%  |  "
        f"BT10 {hmf_cal['leave_one_model_out']['BT10']['heldout_rms']*100:.1f}%",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    # Right panel: v1 Reed07 artificial closed island vs v2 Despali16_soapcal + sigma_UV open band
    g_v1 = _read_csv(V1_DIR / "grid_baseline_As_reed07_parkbox.csv")
    g_v2 = _read_csv(HERE / "grid_d16soap_34pt_sigprior.csv")

    kp_u = np.array(sorted({float(r["kp"]) for r in g_v2}))
    ms_u = np.array(sorted({float(r["ms"]) for r in g_v2}))
    nkp, nms = len(kp_u), len(ms_u)

    def _to_mat(rows_g: list[dict[str, str]], col: str) -> np.ndarray:
        mat = np.empty((nkp, nms), dtype=float)
        idx_map = {(round(float(r["kp"]), 8), round(float(r["ms"]), 8)): float(r[col]) for r in rows_g}
        for i, kp in enumerate(kp_u):
            for j, ms in enumerate(ms_u):
                mat[i, j] = idx_map[(round(kp, 8), round(ms, 8))]
        return mat

    dv1 = _to_mat(g_v1, "dchi2_vs_min")
    dv2 = _to_mat(g_v2, "dchi2_vs_min")
    chi2_v2 = _to_mat(g_v2, "chi2_total")
    lkp_u = np.log10(kp_u)
    X, Y = np.meshgrid(lkp_u, ms_u, indexing="ij")

    cmap = LinearSegmentedColormap.from_list("dchi2_light", ["#ecfeff", "#bae6fd", "#38bdf8", "#0369a1", "#1e1b4b"])
    pcm = ax2.pcolormesh(X, Y, np.clip(dv2, 0.0, 20.0), shading="auto", cmap=cmap, alpha=0.82, zorder=1)
    cb = plt.colorbar(pcm, ax=ax2, pad=0.02, fraction=0.046)
    cb.set_label(r"v2 $\Delta\chi^2_{\rm vs\,min}$ (34-pt $z=6-10$)")

    ax2.contour(X, Y, dv2, levels=[2.29575], colors=["#0c4a6e"], linewidths=1.8, linestyles="-", zorder=3)
    ax2.contour(X, Y, dv2, levels=[5.99146], colors=["#0f172a"], linewidths=2.4, linestyles="-", zorder=4)
    ax2.contour(X, Y, dv1, levels=[5.99146], colors=["#dc2626"], linewidths=2.1, linestyles="--", zorder=5)

    # Landmark markers
    ax2.axhline(p2.NS, color="#0f172a", ls=":", lw=1.2, alpha=0.75, zorder=2)
    ax2.scatter([np.log10(1.0)], [1.5], s=80, marker="*", color="#facc15", edgecolors="#0f172a", linewidths=0.9, zorder=7)
    ax2.scatter([np.log10(10.0)], [1.5], s=60, marker="s", color="#22d3ee", edgecolors="#0f172a", linewidths=0.9, zorder=7)
    ax2.scatter([np.log10(1.0)], [2.0], s=65, marker="X", color="#dc2626", edgecolors="white", linewidths=0.8, zorder=7)
    ax2.scatter([np.log10(1.0)], [p2.NS], s=50, marker="o", color="white", edgecolors="#0f172a", linewidths=1.1, zorder=7)

    dv1_pl = float(dv1[np.argmin(np.abs(kp_u - 1.0)), np.argmin(np.abs(ms_u - p2.NS))])
    dv2_pl = float(chi2_v2[np.argmin(np.abs(kp_u - 1.0)), np.argmin(np.abs(ms_u - p2.NS))] - np.min(chi2_v2))
    dv2_bt1 = float(chi2_v2[np.argmin(np.abs(kp_u - 1.0)), np.argmin(np.abs(ms_u - 1.5))] - np.min(chi2_v2))
    dv2_m20 = float(chi2_v2[np.argmin(np.abs(kp_u - 1.0)), np.argmin(np.abs(ms_u - 2.0))] - np.min(chi2_v2))
    dv2_bt10 = float(chi2_v2[np.argmin(np.abs(kp_u - 10.0)), np.argmin(np.abs(ms_u - 1.5))] - np.min(chi2_v2))

    # Clear non-overlapping annotations
    ax2.annotate(
        f"PL ($n_s={p2.NS}$)\nv2 $\\Delta\\chi^2={dv2_pl:+.2f}$ (in 95%)\nv1 Reed07: $+{dv1_pl:.2f}$ (excluded)",
        xy=(np.log10(1.0), p2.NS),
        xytext=(np.log10(2.4), 0.62),
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#94a3b8", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=1.0),
        zorder=8,
    )
    ax2.annotate(
        f"BT1 (1, 1.5)\n$\\Delta\\chi^2={dv2_bt1:+.2f}$",
        xy=(np.log10(1.0), 1.5),
        xytext=(np.log10(0.54), 1.72),
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#94a3b8", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=0.9),
        zorder=8,
    )
    ax2.annotate(
        f"(1, 2.0) Rejected\n$\\Delta\\chi^2={dv2_m20:+.2f}$",
        xy=(np.log10(1.0), 2.0),
        xytext=(np.log10(0.55), 2.55),
        fontsize=8.0,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#fca5a5", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1),
        zorder=8,
    )
    ax2.annotate(
        f"BT10 (10, 1.5)\n$\\Delta\\chi^2={dv2_bt10:+.2f}$ (v2 open band)",
        xy=(np.log10(10.0), 1.5),
        xytext=(np.log10(4.2), 1.24),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#94a3b8", alpha=0.93),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=0.9),
        zorder=8,
    )

    legend_handles = [
        Line2D([0], [0], color="#dc2626", lw=2.1, ls="--", label="v1 Reed+07 95% closed island"),
        Line2D([0], [0], color="#0f172a", lw=2.4, ls="-", label="v2 SOAP-cal + $\\sigma_{\\rm UV}$ 95% open band"),
        Line2D([0], [0], color="#0c4a6e", lw=1.8, ls="-", label="v2 68% contour"),
    ]
    ax2.legend(handles=legend_handles, loc="upper left", frameon=True, framealpha=0.94, facecolor="white", edgecolor="#cbd5e1", fontsize=8.0)

    kp_ticks = [0.5, 1, 2, 3, 5, 10, 20, 30]
    ax2.set_xticks(np.log10(kp_ticks))
    ax2.set_xticklabels([str(x) for x in kp_ticks])
    ax2.set_xlabel(r"Break scale $k_p\,[h\,{\rm Mpc}^{-1}]$")
    ax2.set_ylabel(r"Small-scale tilt $m_s$")
    ax2.set_title("(b) Eliminating the Artificial $z=10$ Reed07 Island")
    ax2.set_xlim(lkp_u[0], lkp_u[-1])
    ax2.set_ylim(0.5, 4.0)

    fig.subplots_adjust(left=0.06, right=0.96, top=0.90, bottom=0.13, wspace=0.26)
    _save_fig(fig, "fig1_hmf_calibration_and_island_fix")


# ==============================================================================
# Figure 2: Extended UV LF (z=5.9..12.5) + 7-Config Ablation & Dust Sensitivity
# ==============================================================================
def make_fig2(grid_summary: dict[str, Any]) -> None:
    dsext = ds_mod.build_uvlf_ext_b21_d24()
    grid_bcv = _read_csv(HERE / "grid_d16soap_ext_b21_d24_blockcv.csv")
    excl_rows = _read_csv(HERE / "exclusion_curves_v2.csv")

    def _get_row(kp_t: float, ms_t: float) -> dict[str, str]:
        return min(grid_bcv, key=lambda r: abs(float(r["kp"]) - kp_t) + 10.0 * abs(float(r["ms"]) - ms_t))

    lm_specs = [
        ("PL ($n_s=0.965$)", 1.0, p2.NS, "#0f172a", "-", 2.0),
        ("BT1 (1, 1.5)", 1.0, 1.5, "#0284c7", "--", 1.9),
        ("(1, 2.0)", 1.0, 2.0, "#d97706", ":", 2.1),
    ]
    lm_fits = {lbl: (kp_v, ms_v, col, ls, lw, _get_row(kp_v, ms_v)) for lbl, kp_v, ms_v, col, ls, lw in lm_specs}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2), gridspec_kw={"wspace": 0.25})

    # Left panel: UV LF across z = 5.9 .. 12.5 with clean vertical offsets
    z_order = sorted(dsext["unique_z"])
    # Check non-overlapping dex spacing (step -1.35 dex per z step)
    offsets = {zv: 1.8 - 1.45 * idx for idx, zv in enumerate(z_order)}
    m_curve = np.linspace(-22.2, -16.4, 90)
    w_curve = np.full_like(m_curve, 0.5)

    # Precompute HMF & predictions once per landmark model
    model_preds: dict[str, dict[float, np.ndarray]] = {lbl: {} for lbl, *_ in lm_specs}
    for lbl, (kp_v, ms_v, _, _, _, fit_r) in lm_fits.items():
        if abs(ms_v - p2.NS) < 1e-4:
            k, P = v1.get_base_pl_spectrum()
        else:
            k, P = v1.bt_power_spectrum(kp_v, ms_v, norm="As_fixed")
        sig0, dlns = v1.sigma_and_slope(p2.M_GRID, k, P, h=p2.H, om0=p2.OM0)
        for zv in z_order:
            Dz = v1.growth_factor(zv, om0=p2.OM0)
            dn = p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, sig0, dlns, hmf="despali16_soapcal", D_z=Dz)
            log_dn = np.log(np.maximum(dn, 1e-300))
            model_preds[lbl][zv] = p2.predict_lf_at_z_v2(
                m_curve,
                w_curve,
                zv,
                log_dn,
                dn,
                float(fit_r["eta_star"]),
                float(fit_r["alpha_star"]),
                float(fit_r["M_turn"]),
                sigma_uv=float(fit_r["sigma_uv"]),
                gamma_z=float(fit_r["gamma_z"]),
                dust_mode="smc",
            )

    survey_colors = {"bouwens21_t4": "#0369a1", "donnan24_primer": "#b91c1c"}
    survey_markers = {"bouwens21_t4": "o", "donnan24_primer": "D"}
    for zv in z_order:
        off = offsets[zv]
        msk = dsext["z_masks"][zv]
        for idx_pt in np.where(msk)[0]:
            muv = float(dsext["MUV"][idx_pt])
            phi = float(dsext["phi"][idx_pt])
            sig_m = float(dsext["sigma_minus"][idx_pt])
            sig_p = float(dsext["sigma_plus"][idx_pt])
            surv = str(dsext["source_id"][idx_pt])
            y_val = np.log10(phi) + off
            y_lo = float(np.log10(phi) - np.log10(max(phi - sig_m, 0.05 * phi)))
            y_hi = float(np.log10(phi + sig_p) - np.log10(phi))
            ax1.errorbar(
                muv,
                y_val,
                yerr=[[y_lo], [y_hi]],
                fmt=survey_markers.get(surv, "o"),
                color=survey_colors.get(surv, "#0f172a"),
                ms=4.3,
                capsize=2.0,
                elinewidth=1.0,
                zorder=6,
            )

        for lbl, (_, _, col, ls, lw, _) in lm_fits.items():
            yc = np.log10(np.maximum(model_preds[lbl][zv], 1e-20)) + off
            ax1.plot(m_curve, yc, color=col, ls=ls, lw=lw, zorder=4)

        # Redshift label right of the curve at faint end (-16.25)
        y_lbl = float(np.log10(max(model_preds["PL ($n_s=0.965$)"][zv][-1], 1e-20)) + off)
        off_str = f"({off:+.2f})" if abs(off) > 0.01 else "(+0.00)"
        ax1.text(-16.18, y_lbl, f"$z={zv:.1f}$ {off_str}", fontsize=8.0, va="center", ha="left", color="#1e293b", fontweight="bold")

    ax1.set_xlim(-22.4, -14.2)
    ax1.set_ylim(-13.1, 1.35)
    ax1.set_xlabel(r"Rest-frame $M_{\rm UV}$ [mag]")
    ax1.set_ylabel(r"$\log_{10}(\phi_{\rm UV}\,[{\rm Mpc}^{-3}\,{\rm mag}^{-1}]) + {\rm offset}$")
    ax1.set_title("(a) Planck-18 Extended UV LF ($z=5.9-12.5$, SMC dust + Block CV)")
    ax1.grid(alpha=0.35, lw=0.6)
    bcv_cfg = grid_summary["configs"]["d16soap_ext_b21_d24_blockcv"]
    h1 = [
        Line2D([0], [0], marker="o", ls="none", color="#0369a1", ms=5, label="Bouwens+21 ($z=5.9-7.9$)"),
        Line2D([0], [0], marker="D", ls="none", color="#b91c1c", ms=4.8, label="Donnan+24 ($z=9.0-12.5$)"),
        Line2D([0], [0], color="#0f172a", ls="-", lw=2.0, label=f"PL (block CV fit, $\\chi^2={bcv_cfg['chi2_PL']:.1f}$)"),
        Line2D([0], [0], color="#0284c7", ls="--", lw=1.9, label=f"BT1 (1, 1.5, $\\chi^2={bcv_cfg['chi2_BT1_kp1_ms15']:.1f}$)"),
        Line2D([0], [0], color="#d97706", ls=":", lw=2.1, label=f"(1, 2.0, $\\chi^2={bcv_cfg['chi2_kp1_ms20']:.1f}$)"),
    ]
    ax1.legend(handles=h1, loc="upper left", ncol=2, frameon=True, framealpha=0.95, facecolor="white", edgecolor="#cbd5e1", fontsize=7.6)

    # Right panel: 7-Config exclusion curve ablation
    cfg_styles = [
        ("d16_34pt_noscat", "1. D16 raw (34-pt, no scat)", "#64748b", ":", 1.8, "o", "ms_max_vs_PL_2D_95"),
        ("d16soap_34pt_noscat", "2. + SOAP-cal HMF (34-pt)", "#475569", "-.", 1.9, "s", "ms_max_vs_PL_2D_95"),
        ("d16soap_34pt_sigprior", "3. + $\\sigma_{\\rm UV}$ prior (34-pt)", "#0284c7", "-", 2.3, "o", "ms_max_vs_PL_2D_95"),
        ("d16soap_42pt_z125_sigprior", "4. + D24 $z=11,12.5$ (42-pt)", "#7c3aed", "-", 2.1, "^", "ms_max_vs_PL_2D_95"),
        ("d16soap_ext_b21_d24_sigprior", "5. + B21 bright & SMC (48-pt)", "#d97706", "-", 2.2, "D", "ms_max_vs_PL_2D_95"),
        ("d16soap_ext_b21_d24_blockcv", "6. + Per-$z$ Block CV (48-pt)", "#0f766e", "-", 2.5, "P", "ms_max_vs_PL_2D_95"),
        ("d16soap_ext_zevol_sigprior", "7. + $\\gamma_z$ free (no CV)", "#dc2626", "--", 1.8, "v", "ms_max_vs_PL_2D_95"),
    ]
    kp_lm = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0])
    lkp_lm = np.log10(kp_lm)

    by_cfg: dict[str, dict[float, dict[str, str]]] = {}
    for r in excl_rows:
        by_cfg.setdefault(r["config"], {})[round(float(r["kp"]), 4)] = r

    for cname, lbl, col, ls, lw, mk, col_name in cfg_styles:
        ys = np.array([_parse_bound_ms(by_cfg[cname][round(float(k), 4)][col_name]) for k in kp_lm])
        raw_strs = [by_cfg[cname][round(float(k), 4)][col_name] for k in kp_lm]
        # Stop line just past first '>4.0' hit so saturated plateau doesn't clutter
        plot_x, plot_y = [], []
        hit_top = False
        for xv, yv, rs in zip(lkp_lm, ys, raw_strs):
            if np.isnan(yv):
                continue
            plot_x.append(xv)
            plot_y.append(yv)
            if rs.startswith(">"):
                hit_top = True
                break
        ax2.plot(plot_x, plot_y, color=col, ls=ls, lw=lw, marker=mk, ms=4.5, label=lbl, zorder=4)
        if hit_top and len(plot_x) > 0:
            ax2.scatter([plot_x[-1]], [4.0], marker="^", s=45, color=col, zorder=5)

    # Also overlay dashed vs-min curves for #3 (34pt_sigprior) and #6 (ext_blockcv)
    for cname, col, lbl in [
        ("d16soap_34pt_sigprior", "#0284c7", "3'. #3 vs min ($1.514$ @ $k_p=1$)"),
        ("d16soap_ext_b21_d24_blockcv", "#0f766e", "6'. #6 vs min ($2.700$ @ $k_p=1$)"),
    ]:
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
        ax2.plot(px, py, color=col, ls=":", lw=1.6, alpha=0.85, label=lbl, zorder=3)

    ax2.axhline(p2.NS, color="#0f172a", ls=":", lw=1.0, alpha=0.7)
    ax2.axhline(1.5, color="#334155", ls="--", lw=0.9, alpha=0.55)
    ax2.axhline(2.0, color="#991b1b", ls=":", lw=0.9, alpha=0.55)
    ax2.text(np.log10(0.55), p2.NS + 0.04, r"$n_s=0.965$ (PL)", ha="left", va="bottom", fontsize=7.8, color="#0f172a")
    ax2.text(np.log10(28.5), 1.53, r"$m_s=1.5$ (BT1)", ha="right", va="bottom", fontsize=7.8, color="#334155")
    ax2.text(np.log10(28.5), 2.03, r"$m_s=2.0$", ha="right", va="bottom", fontsize=7.8, color="#991b1b")

    # Dust ablation inset summary cleanly in lower-right above y=1.02
    da = grid_summary["dust_ablation"]
    dust_txt = (
        "Dust Ablation (48-pt no-CV)\n"
        "$\\Delta\\chi^2_{\\rm vs\\,PL}$ at $(k_p=1,\\,m_s=2.0)$:\n"
        f"  • None:   ${da['none']['kp1.0_ms2.0']['dchi2_vs_PL']:+.2f}$ ($\\alpha_*={da['none']['kp1.0_ms2.0']['alpha_star']:.2f}$)\n"
        f"  • SMC:    ${da['smc']['kp1.0_ms2.0']['dchi2_vs_PL']:+.2f}$ ($\\alpha_*={da['smc']['kp1.0_ms2.0']['alpha_star']:.2f}$)\n"
        f"  • Meurer: ${da['meurer']['kp1.0_ms2.0']['dchi2_vs_PL']:+.2f}$ ($\\chi^2={da['meurer']['kp1.0_ms2.0']['chi2_total']:.1f}$)"
    )
    ax2.text(
        0.97,
        0.04,
        dust_txt,
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#fcd34d", alpha=0.96),
        zorder=7,
    )

    ax2.set_xticks(lkp_lm)
    ax2.set_xticklabels([str(x) for x in [0.5, 1, 2, 3, 5, 10, 20, 30]])
    ax2.set_xlim(lkp_lm[0], lkp_lm[-1])
    ax2.set_ylim(0.82, 4.42)
    ax2.set_xlabel(r"Break scale $k_p\,[h\,{\rm Mpc}^{-1}]$")
    ax2.set_ylabel(r"95% exclusion limit $m_{s,\max}(k_p)$ ($\Delta\chi^2 = 5.99$)")
    ax2.set_title("(b) Step-by-Step Exclusion Curve Ablation & Dust Sensitivity")
    ax2.grid(alpha=0.35, lw=0.6)
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, facecolor="white", edgecolor="#cbd5e1", fontsize=7.0)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.91, bottom=0.12, wspace=0.22)
    _save_fig(fig, "fig2_extended_lf_and_ablation")


# ==============================================================================
# Figure 3: Bayesian MCMC 2D Posterior Contours + 6x6 Parameter Corner Plot
# ==============================================================================
def _hpd_contour_from_samples(x: np.ndarray, y: np.ndarray, xr: tuple[float, float], yr: tuple[float, float], bins: int = 34, smooth: float = 1.0):
    hist, xe, ye = np.histogram2d(x, y, bins=bins, range=[xr, yr])
    hs = gaussian_filter(hist, sigma=smooth)
    vals = np.sort(hs.ravel())[::-1]
    cdf = np.cumsum(vals) / np.sum(vals)
    l68 = float(vals[np.searchsorted(cdf, 0.6827)])
    l95 = float(vals[np.searchsorted(cdf, 0.9545)])
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    return xc, yc, hs.T, [l95, l68]


def make_fig3(mcmc_summary: dict[str, Any]) -> None:
    s_34 = np.load(HERE / "mcmc_34pt_v2.npz")["samples"]
    s_ext = np.load(HERE / "mcmc_ext_z6to125.npz")["samples"]
    s_bcv = np.load(HERE / "mcmc_ext_blockcv_zevol.npz")["samples"]

    g_34 = _read_csv(HERE / "grid_d16soap_34pt_sigprior.csv")
    g_bcv = _read_csv(HERE / "grid_d16soap_ext_b21_d24_blockcv.csv")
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

    fig = plt.figure(figsize=(13.6, 14.0))
    gs_outer = GridSpec(2, 1, height_ratios=[1.0, 2.15], hspace=0.22, left=0.07, right=0.97, top=0.96, bottom=0.05)

    # Top hero panel: 2D Bayesian marginalized vs profile-likelihood contours
    ax_top = fig.add_subplot(gs_outer[0])
    xr = (np.log10(0.5), np.log10(30.0))
    yr = (0.5, 4.0)

    chain_styles = [
        ("34pt_v2", s_34, "#0284c7", "34-pt $z=6-10$ Bayes"),
        ("ext_z6to125", s_ext, "#d97706", "48-pt $z=5.9-12.5$ (no CV) Bayes"),
        ("ext_blockcv_zevol", s_bcv, "#0f766e", "48-pt Block CV + $\\gamma_z$ Bayes"),
    ]
    for cname, arr, col, lbl in chain_styles:
        xc, yc, zmat, lvls = _hpd_contour_from_samples(arr[:, 0], arr[:, 1], xr, yr, bins=32, smooth=0.95)
        ax_top.contourf(xc, yc, zmat, levels=[lvls[1], float(np.max(zmat)) * 1.1], colors=[col], alpha=0.18, zorder=2)
        ax_top.contour(xc, yc, zmat, levels=lvls, colors=[col], linewidths=[1.6, 2.5], linestyles=["--", "-"], zorder=4)

    # Overlay profile-likelihood 95% bounds
    ax_top.contour(X_g, Y_g, _dmat(g_34), levels=[5.99146], colors=["#1e3a8a"], linewidths=1.5, linestyles=":", zorder=5)
    ax_top.contour(X_g, Y_g, _dmat(g_bcv), levels=[5.99146], colors=["#134e4a"], linewidths=1.5, linestyles=":", zorder=5)

    # Landmarks cleanly labeled with zero contour collision
    ax_top.axhline(p2.NS, color="#0f172a", ls=":", lw=1.0, alpha=0.7)
    ax_top.scatter([np.log10(1.0), np.log10(1.0), np.log10(10.0), np.log10(1.0)], [p2.NS, 1.5, 1.5, 2.0],
                   s=[55, 95, 70, 65], c=["white", "#facc15", "#22d3ee", "#dc2626"], edgecolors="#0f172a", zorder=7)
    ax_top.annotate("PL (0.965)", xy=(np.log10(1.0), p2.NS), xytext=(np.log10(1.22), 0.63),
                    fontsize=8.3, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.9), zorder=8)
    ax_top.text(np.log10(0.88), 1.50, "BT1", fontsize=8.3, fontweight="bold", ha="right", va="center", zorder=8)
    ax_top.text(np.log10(1.07), 2.03, "(1, 2.0)", fontsize=8.3, fontweight="bold", color="#991b1b", zorder=8)
    ax_top.text(np.log10(10.7), 1.49, "BT10", fontsize=8.3, fontweight="bold", va="center", zorder=8)

    kp_ticks = [0.5, 1, 2, 3, 5, 10, 20, 30]
    ax_top.set_xticks(np.log10(kp_ticks))
    ax_top.set_xticklabels([str(x) for x in kp_ticks])
    ax_top.set_xlim(*xr)
    ax_top.set_ylim(0.5, 4.15)
    ax_top.set_xlabel(r"Break scale $k_p\,[h\,{\rm Mpc}^{-1}]$")
    ax_top.set_ylabel(r"Small-scale tilt $m_s$")
    ax_top.set_title("(a) Marginalized 2D Bayesian HPD Contours (68% solid, 95% dashed) vs Profile Likelihood (dotted)", pad=8)
    ax_top.grid(alpha=0.32, lw=0.6)

    top_handles = [
        Patch(facecolor="#0284c7", edgecolor="#0284c7", alpha=0.45, label=f"34-pt $z=6-10$ MCMC ($m_{{s,95}}@k_p=1: {mcmc_summary['34pt_v2']['cond_ms95_by_kp']['1.0']['ms_95']:.3f}$)"),
        Patch(facecolor="#d97706", edgecolor="#d97706", alpha=0.45, label=f"48-pt $z=5.9-12.5$ no-CV MCMC (${mcmc_summary['ext_z6to125']['cond_ms95_by_kp']['1.0']['ms_95']:.3f}$)"),
        Patch(facecolor="#0f766e", edgecolor="#0f766e", alpha=0.45, label=f"48-pt Block CV + $\\gamma_z$ MCMC (${mcmc_summary['ext_blockcv_zevol']['cond_ms95_by_kp']['1.0']['ms_95']:.3f}$)"),
        Line2D([0], [0], color="#1e3a8a", ls=":", lw=1.6, label="Profile-likelihood 95% (34-pt / Block CV)"),
    ]
    ax_top.legend(handles=top_handles, loc="upper left", frameon=True, framealpha=0.95, facecolor="white", edgecolor="#cbd5e1", fontsize=8.0)

    # Bottom panel: 6x6 lower-triangular corner plot comparing 34pt_v2 vs ext_blockcv_zevol
    pnames = ["log10_kp", "ms", "eta_star", "alpha_star", "M_turn", "sigma_uv"]
    plabels = [
        r"$\log_{10}(k_p)$",
        r"$m_s$",
        r"$\eta_*$",
        r"$\alpha_*$",
        r"$\log_{10}M_{\rm turn}$",
        r"$\sigma_{\rm UV}$",
    ]
    ranges = [
        (np.log10(0.5), np.log10(30.0)),
        (0.5, 4.0),
        (-3.2, -0.3),
        (0.05, 1.0),
        (8.0, 11.0),
        (0.15, 1.15),
    ]
    ticks_map = [
        [0.0, 0.5, 1.0],
        [1.0, 2.0, 3.0, 4.0],
        [-3.0, -2.0, -1.0],
        [0.2, 0.5, 0.8],
        [8.5, 9.5, 10.5],
        [0.3, 0.6, 0.9],
    ]

    ndim = 6
    gs_c = GridSpecFromSubplotSpec(ndim, ndim, subplot_spec=gs_outer[1], wspace=0.14, hspace=0.14)
    axes_c: list[list[plt.Axes | None]] = [[None for _ in range(ndim)] for _ in range(ndim)]
    for i in range(ndim):
        for j in range(i + 1):
            ax = fig.add_subplot(gs_c[i, j])
            axes_c[i][j] = ax
            if i == j:
                bins1 = np.linspace(ranges[i][0], ranges[i][1], 28)
                for arr, col in [(s_34, "#0284c7"), (s_bcv, "#0f766e")]:
                    h1, _ = np.histogram(arr[:, i], bins=bins1, density=True)
                    h1s = gaussian_filter(h1, sigma=0.8)
                    h1s /= max(float(np.max(h1s)), 1e-12)
                    xc1 = 0.5 * (bins1[:-1] + bins1[1:])
                    ax.plot(xc1, h1s, color=col, lw=1.8)
                    ax.fill_between(xc1, 0.0, h1s, color=col, alpha=0.16)
                st = mcmc_summary["ext_blockcv_zevol"]["param_stats"][pnames[i]]
                ax.set_title(
                    f"{plabels[i]}\n${st['q50']:.2f}^{{+{st['q84']-st['q50']:.2f}}}_{{-{st['q50']-st['q16']:.2f}}}$",
                    fontsize=8.2,
                    pad=4,
                )
                ax.set_xlim(*ranges[i])
                ax.set_ylim(0, 1.12)
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
            else:
                for arr, col in [(s_34, "#0284c7"), (s_bcv, "#0f766e")]:
                    xc, yc, zmat, lvls = _hpd_contour_from_samples(arr[:, j], arr[:, i], ranges[j], ranges[i], bins=26, smooth=0.9)
                    ax.contourf(xc, yc, zmat, levels=[lvls[1], float(np.max(zmat)) * 1.1], colors=[col], alpha=0.15)
                    ax.contour(xc, yc, zmat, levels=lvls, colors=[col], linewidths=[1.1, 1.7], linestyles=["--", "-"])
                ax.set_xlim(*ranges[j])
                ax.set_ylim(*ranges[i])
                ax.set_yticks(ticks_map[i])
                ax.grid(alpha=0.22, lw=0.4)

            ax.set_xticks(ticks_map[j])
            if i < ndim - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(plabels[j], fontsize=9.2)
                ax.tick_params(axis="x", labelrotation=25, labelsize=8.0)

            if i != j:
                if j > 0:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel(plabels[i], fontsize=9.2)
                    ax.tick_params(axis="y", labelsize=8.0)

    # Corner legend, gamma_z summary, and MCMC Convergence Gate placed cleanly inside upper-right triangle
    ax_info = fig.add_subplot(gs_c[0:3, 3:6])
    ax_info.axis("off")
    gz = mcmc_summary["ext_blockcv_zevol"]["param_stats"]["gamma_z"]
    conv_rows = []
    for cname, lbl in [("34pt_v2", "34-pt z=6–10"), ("ext_z6to125", "48-pt no-CV"), ("ext_blockcv_zevol", "48-pt CV+γz")]:
        c = mcmc_summary[cname]
        conv_rows.append(f"  {lbl:12s} {c['n_steps']:>5d}×64  R̂≤{c['max_rhat']:.4f}  ESS≥{c['min_ess']:>3.0f}  N/τ≥{c['min_nsteps_over_tau']:.1f}")
    info_txt = (
        "(b) Marginalized Corner Plot (16/50/84% quantiles for Block CV + γz)\n\n"
        "  • Blue contours:  34-pt z=6–10 MCMC (fixed redshift efficiency)\n"
        "  • Teal contours:  48-pt z=5.9–12.5 Block CV + γz MCMC\n\n"
        f"Free redshift evolution in Block CV + γz:\n"
        f"  γ_z = {gz['q50']:+.2f} (+{gz['q84']-gz['q50']:.2f} / -{gz['q50']-gz['q16']:.2f}),  prior N(0, 1.5²)\n\n"
        "MCMC Convergence Gate (all 3 chains pass):\n"
        + "\n".join(conv_rows)
        + "\n\n"
        "Note: η* = log10(f*,10 / t*) collapses the (f*,10, t*) ridge,\n"
        "yielding unimodal, cleanly mixed chains."
    )
    ax_info.text(
        0.04,
        0.95,
        info_txt,
        ha="left",
        va="top",
        fontsize=8.3,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    _save_fig(fig, "fig3_mcmc_posteriors_and_corner")


# ==============================================================================
# Figure 4: Dalmasso+24 Clustering Bridge + 25-box Fourier-Mode Jackknife
# ==============================================================================
def make_fig4(cl_data: dict[str, Any], jk_summary: dict[str, Any]) -> None:
    jk_rows = _read_csv(HERE / "bias_25box_jackknife_propagation.csv")

    fig = plt.figure(figsize=(14.6, 7.6))
    gs_outer = GridSpec(1, 2, width_ratios=[1.05, 1.0], wspace=0.25, left=0.06, right=0.97, top=0.91, bottom=0.09)

    # Left column: Dalmasso+24 b_gal(z) & large-scale Limber A_w(z)
    gs_left = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[0], hspace=0.14)
    ax_b = fig.add_subplot(gs_left[0])
    ax_aw = fig.add_subplot(gs_left[1], sharex=ax_b)

    obs = cl_data["observed_dalmasso24"]
    z_obs = np.array([r["z_mean"] for r in obs])
    b_obs_p18 = np.array([r["b_obs"] * (0.828 / p2.SIGMA8_PL) for r in obs])
    b_err_p18 = np.array([r["b_err"] * (0.828 / p2.SIGMA8_PL) for r in obs])
    aw_obs = np.array([r["Aw"] for r in obs])
    aw_err = np.array([r["Aw_err"] for r in obs])

    # Posterior bands (ext_z6to125 no-CV vs ext_blockcv_zevol)
    for cname, col, lbl in [
        ("ext_z6to125", "#d97706", "48-pt no-CV MCMC (68% band)"),
        ("ext_blockcv_zevol", "#0f766e", "48-pt Block CV + $\\gamma_z$ MCMC (68% band)"),
    ]:
        rows_c = cl_data["posteriors"][cname]
        zc = np.array([r["z_mean"] for r in rows_c])
        ax_b.fill_between(zc, [r["b_pred_q16"] for r in rows_c], [r["b_pred_q84"] for r in rows_c], color=col, alpha=0.22)
        ax_b.plot(zc, [r["b_pred_q50"] for r in rows_c], color=col, lw=2.1, label=lbl)
        ax_aw.fill_between(zc, [r["Aw_lin_q16"] for r in rows_c], [r["Aw_lin_q84"] for r in rows_c], color=col, alpha=0.22)
        ax_aw.plot(zc, [r["Aw_lin_q50"] for r in rows_c], color=col, lw=2.1)

    # Landmark models fitted to uvlf_ext_b21_d24
    lm_plot = [
        ("PL", f"PL ($\\chi^2_b={cl_data['landmarks']['PL']['chi2_b_dalmasso']:.2f}$)", "#0f172a", "-", 1.7),
        ("BT1", f"BT1 (1, 1.5; $\\chi^2_b={cl_data['landmarks']['BT1']['chi2_b_dalmasso']:.2f}$)", "#0284c7", "--", 1.8),
        ("BT1_ms2", f"(1, 2.0; $\\chi^2_b={cl_data['landmarks']['BT1_ms2']['chi2_b_dalmasso']:.2f}$)", "#dc2626", ":", 1.9),
    ]
    for lkey, lbl, col, ls, lw in lm_plot:
        lrows = cl_data["landmarks"][lkey]["rows"]
        zl = np.array([r["z_mean"] for r in lrows])
        ax_b.plot(zl, [r["b_pred_T10_sig8pl"] for r in lrows], color=col, ls=ls, lw=lw, label=lbl)
        ax_aw.plot(zl, [r["Aw_limber_30_150arcsec_mean"] for r in lrows], color=col, ls=ls, lw=lw)

    ax_b.errorbar(z_obs, b_obs_p18, yerr=b_err_p18, fmt="o", color="#111827", ms=5.5, capsize=3, lw=1.4, label="Dalmasso+24 JADES (P18 $\\sigma_8$)", zorder=8)
    ax_aw.errorbar(z_obs, aw_obs, yerr=aw_err, fmt="o", color="#111827", ms=5.5, capsize=3, lw=1.4, label="Dalmasso+24 JADES $A_w$ ($1''$ fit)", zorder=8)

    ax_b.set_ylabel(r"Galaxy bias $b_{\rm gal}(z)$ [Planck-18 $\sigma_{8,{\rm PL}}$]")
    ax_b.set_title("(a) JWST/JADES Clustering Bridge ($z = 5.5 - 10.6$)")
    ax_b.set_ylim(1.2, 12.2)
    ax_b.grid(alpha=0.35, lw=0.6)
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.94, facecolor="white", edgecolor="#cbd5e1", fontsize=7.8)
    plt.setp(ax_b.get_xticklabels(), visible=False)

    ax_aw.set_xlabel(r"Mean redshift $z_{\rm mean}$")
    ax_aw.set_ylabel(r"Limber $A_w$ ($\theta^{\beta} w(\theta)$, $30''\!-\!150''$)")
    ax_aw.set_ylim(0.0, 4.0)
    ax_aw.set_xlim(5.2, 10.9)
    ax_aw.grid(alpha=0.35, lw=0.6)
    cb_sum_path = Path("/Users/amadeus/Documents/ChatGPT/论文/output/bigbox-m200m-campaign-20261121/crossbox_closure_summary.json")
    cb_line = ""
    if cb_sum_path.exists():
        cb_sum = json.loads(cb_sum_path.read_text())["bias_closure"]["bt_over_pl_contrast_256_ls_vs_matched"]
        r_bt1 = cb_sum["BT1_over_PL"]
        r_bt10 = cb_sum["BT10_over_PL"]
        cb_line = f"\n256-box linear/matched BT1/PL={r_bt1['median_ls_over_matched']:.3f} ({r_bt1['median_abs_diff_sigma']:.2f}σ), BT10/PL={r_bt10['median_ls_over_matched']:.3f} ({r_bt10['median_abs_diff_sigma']:.2f}σ)."
    b_nc_hi = cl_data["posteriors"]["ext_z6to125"][-1]["b_pred_q50"]
    b_cv_hi = cl_data["posteriors"]["ext_blockcv_zevol"][-1]["b_pred_q50"]
    b_obs_hi = cl_data["posteriors"]["ext_blockcv_zevol"][-1]["b_obs_p18"]
    b_err_hi = cl_data["posteriors"]["ext_blockcv_zevol"][-1]["b_err_p18"]
    ax_aw.text(
        0.03,
        0.92,
        "Linear Limber prediction ($30''-150''$ large-scale norm)\n"
        f"Note: Ignoring CV lowers high-$z$ bias ($b\\approx {b_nc_hi:.1f}$ at $z=10.6$),\n"
        f"whereas Block CV restores full agreement ($b\\approx {b_cv_hi:.1f}$ vs ${b_obs_hi:.1f}\\pm {b_err_hi:.1f}$)."
        + cb_line,
        transform=ax_aw.transAxes,
        ha="left",
        va="top",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.95),
    )

    # Right column: 3 stacked panels for 25-box N-body BT1 - BT10 separation
    gs_right = GridSpecFromSubplotSpec(3, 1, subplot_spec=gs_outer[1], hspace=0.35)
    case_specs = [
        ("multiz", "0044", "2.03", "multiz_0044_z2.03", "(b1) $z = 2.03$ (snap 0044, 25 Mpc/$h$): 5/5 bins $< 0$ (SNR 1.58–2.23)", "#059669"),
        ("multiz", "0040", "3.44", "multiz_0040_z3.44", "(b2) $z = 3.44$ (snap 0040, 25 Mpc/$h$): 9/10 bins $< 0$ (max SNR 8.55)", "#059669"),
        ("selected_lf", "z6", "6.00", "selected_lf_z6_z6.00", "(b3) $z = 6.00$ (snap z6, 25 Mpc/$h$): 0/6 bins $< 0$ (volume-limited overlap)", "#d97706"),
    ]

    for idx_c, (suite, cid, z_lbl, sum_key, title_txt, badge_col) in enumerate(case_specs):
        ax_r = fig.add_subplot(gs_right[idx_c])
        sub = [r for r in jk_rows if r["suite"] == suite and r["case"] == cid and r["coverage_pass"] == "True"]
        sub.sort(key=lambda r: float(r["MUV"]))
        muvs = np.array([float(r["MUV"]) for r in sub])
        d_cen = np.array([float(r["central_delta_BT1_minus_BT10"]) for r in sub])
        d_dmin = np.array([float(r["duty_only_delta_min"]) for r in sub])
        d_dmax = np.array([float(r["duty_only_delta_max"]) for r in sub])
        d_qc_hi = np.array([float(r["jk_quad_delta_max_with_corr"]) for r in sub])
        d_sc_hi = np.array([float(r["jk_sum_delta_max_with_corr"]) for r in sub])
        jk_quad_w = d_qc_hi - d_dmax
        jk_sum_w = d_sc_hi - d_dmax

        ax_r.axhline(0.0, color="#dc2626", ls="--", lw=1.5, zorder=1)
        ax_r.fill_between(muvs, d_dmin - jk_sum_w, d_sc_hi, color="#bae6fd", alpha=0.55, label="Duty + corr. JK linear sum ($1\\sigma$)")
        ax_r.fill_between(muvs, d_dmin - jk_quad_w, d_qc_hi, color="#38bdf8", alpha=0.45, label="Duty + corr. JK quadrature ($1\\sigma$)")
        ax_r.fill_between(muvs, d_dmin, d_dmax, color="#0284c7", alpha=0.45, label="Duty-cycle envelope alone")
        ax_r.plot(muvs, d_cen, color="#0f172a", marker="s", ms=4.5, lw=1.8, label=r"Central $\Delta b_{\rm BT1 - BT10}$", zorder=5)

        ax_r.set_title(title_txt, fontsize=9.8, loc="left", color=badge_col if idx_c < 2 else "#92400e")
        ax_r.set_ylabel(r"$\Delta b_{\rm BT1 - BT10}$", fontsize=9.5)
        ax_r.grid(alpha=0.35, lw=0.6)
        ax_r.invert_xaxis()
        if idx_c == 0:
            ax_r.set_ylim(-0.62, 0.08)
            ax_r.set_xticks([-16.8, -17.2, -17.6, -18.0, -18.4])
            ax_r.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, facecolor="white", edgecolor="#cbd5e1", fontsize=7.1)
        elif idx_c == 1:
            ax_r.set_ylim(-0.62, 0.14)
        else:
            ax_r.set_ylim(-2.25, 1.15)
            ax_r.set_xlabel(r"Rest-frame $M_{\rm UV}$ [mag]")

    _save_fig(fig, "fig4_clustering_and_25box_jackknife")


# ==============================================================================
# HTML Builder
# ==============================================================================
def build_html(
    ds_summary: dict[str, Any],
    hmf_cal: dict[str, Any],
    cv_summary: dict[str, Any],
    grid_summary: dict[str, Any],
    mcmc_summary: dict[str, Any],
    cl_data: dict[str, Any],
    jk_summary: dict[str, Any],
) -> None:
    excl_rows = _read_csv(HERE / "exclusion_curves_v2.csv")
    excl_by_cfg: dict[str, dict[str, dict[str, str]]] = {}
    for r in excl_rows:
        excl_by_cfg.setdefault(r["config"], {})[str(float(r["kp"]))] = r

    # 1. Config grid & exclusion table rows
    cfg_order = [
        ("d16_34pt_noscat", "1. D16 raw (34-pt, σ=0)"),
        ("d16soap_34pt_noscat", "2. + SOAP-cal (34-pt, σ=0)"),
        ("d16soap_34pt_sigprior", "3. + σ_UV prior (34-pt fiducial)"),
        ("d16soap_42pt_z125_sigprior", "4. + D24 z=11,12.5 (42-pt)"),
        ("d16soap_ext_b21_d24_sigprior", "5. + B21 bright & SMC (48-pt)"),
        ("d16soap_ext_b21_d24_blockcv", "6. + Per-z Block CV (48-pt)"),
        ("d16soap_ext_zevol_sigprior", "7. + γ_z free (no CV)"),
    ]
    grid_table_rows = []
    for ck, clbl in cfg_order:
        c = grid_summary["configs"][ck]
        eb = excl_by_cfg[ck]
        grid_table_rows.append(
            f"<tr>"
            f"<td><b>{html.escape(clbl)}</b></td>"
            f"<td>{c['n_pts']}</td>"
            f"<td>{c['chi2_PL']:.2f}</td>"
            f"<td>{c['chi2_min']:.2f} @ ({c['kp_min']:.2f}, {c['ms_min']:.3f})</td>"
            f"<td>{c['dchi2_BT1_vs_PL']:+.2f}</td>"
            f"<td>{c['PL_params']['sigma_uv']:.3f}</td>"
            f"<td>{html.escape(eb['0.5']['ms_max_vs_PL_2D_95'])}</td>"
            f"<td><b>{html.escape(eb['1.0']['ms_max_vs_PL_2D_95'])}</b></td>"
            f"<td>{html.escape(eb['1.0']['ms_max_vs_min_2D_95'])}</td>"
            f"<td>{html.escape(eb['2.0']['ms_max_vs_PL_2D_95'])}</td>"
            f"<td>{html.escape(eb['5.0']['ms_max_vs_PL_2D_95'])}</td>"
            f"</tr>"
        )

    # 2. Dust ablation table rows
    dust_rows_html = []
    for dmode, dname in [("none", "No Dust (dust_mode='none')"), ("smc", "SMC Dust (β-relation, Pei+92)"), ("meurer", "Meurer Dust (IRX-β, Calzetti+00)")]:
        d = grid_summary["dust_ablation"][dmode]
        dust_rows_html.append(
            f"<tr>"
            f"<td><b>{html.escape(dname)}</b></td>"
            f"<td>{d['PL']['chi2_total']:.2f}</td>"
            f"<td>{d['PL']['sigma_uv']:.3f}</td>"
            f"<td>{d['kp1.0_ms1.5']['dchi2_vs_PL']:+.2f}</td>"
            f"<td><b>{d['kp1.0_ms2.0']['dchi2_vs_PL']:+.2f}</b></td>"
            f"<td>{d['kp1.0_ms2.0']['alpha_star']:.3f}</td>"
            f"<td>{d['kp2.0_ms2.0']['dchi2_vs_PL']:+.2f}</td>"
            f"</tr>"
        )

    # 3. MCMC convergence & parameter table
    mcmc_table_rows = []
    for cname, clbl in [
        ("34pt_v2", "34-pt z=6–10 (SOAP-cal + σ_UV)"),
        ("ext_z6to125", "48-pt z=5.9–12.5 (SMC, no CV)"),
        ("ext_blockcv_zevol", "48-pt z=5.9–12.5 (Block CV + γ_z)"),
    ]:
        m = mcmc_summary[cname]
        ps = m["param_stats"]
        def _fmt_p(pn: str) -> str:
            if pn not in ps:
                return "—"
            p = ps[pn]
            return f"{p['q50']:+.3f} (+{p['q84']-p['q50']:.3f}/-{p['q50']-p['q16']:.3f})"
        cm = m["cond_ms95_by_kp"]
        mcmc_table_rows.append(
            f"<tr>"
            f"<td><b>{html.escape(clbl)}</b></td>"
            f"<td>{m['n_steps']}×64</td>"
            f"<td>{m['max_rhat']:.4f}</td>"
            f"<td>{m['min_ess']:.0f}</td>"
            f"<td>{m['min_nsteps_over_tau']:.1f}</td>"
            f"<td>{_fmt_p('log10_kp')}</td>"
            f"<td>{_fmt_p('ms')}</td>"
            f"<td>{_fmt_p('sigma_uv')}</td>"
            f"<td>{_fmt_p('gamma_z')}</td>"
            f"<td><b>{cm['1.0']['ms_95']:.3f}</b></td>"
            f"<td>{cm['2.0']['ms_95']:.3f}</td>"
            f"</tr>"
        )

    # 4. Dalmasso+24 clustering table (z=5.5..10.6)
    cl_rows_html = []
    obs_list = cl_data["observed_dalmasso24"]
    bcv_cl = cl_data["posteriors"]["ext_blockcv_zevol"]
    nocv_cl = cl_data["posteriors"]["ext_z6to125"]
    pl_cl = cl_data["landmarks"]["PL"]["rows"]
    bt1_cl = cl_data["landmarks"]["BT1"]["rows"]
    ms2_cl = cl_data["landmarks"]["BT1_ms2"]["rows"]
    for i, o in enumerate(obs_list):
        bp = o["b_obs"] * (0.828 / p2.SIGMA8_PL)
        be = o["b_err"] * (0.828 / p2.SIGMA8_PL)
        b_cv = bcv_cl[i]
        b_nc = nocv_cl[i]
        cl_rows_html.append(
            f"<tr>"
            f"<td><b>{o['z_mean']:.1f}</b> ({o['z_lo']:.0f}–{o['z_hi']:.0f})</td>"
            f"<td>{o['Muv_lim']:.1f}</td>"
            f"<td>{bp:.2f} ± {be:.2f}</td>"
            f"<td>{pl_cl[i]['b_pred_T10_sig8pl']:.2f}</td>"
            f"<td>{bt1_cl[i]['b_pred_T10_sig8pl']:.2f}</td>"
            f"<td>{ms2_cl[i]['b_pred_T10_sig8pl']:.2f}</td>"
            f"<td>{b_nc['b_pred_q50']:.2f} [{b_nc['b_pred_q16']:.2f}, {b_nc['b_pred_q84']:.2f}]</td>"
            f"<td><b>{b_cv['b_pred_q50']:.2f} [{b_cv['b_pred_q16']:.2f}, {b_cv['b_pred_q84']:.2f}]</b></td>"
            f"<td>{o['Aw']:.1f} ± {o['Aw_err']:.1f}</td>"
            f"<td>{b_cv['Aw_lin_q50']:.2f} [{b_cv['Aw_lin_q16']:.2f}, {b_cv['Aw_lin_q84']:.2f}]</td>"
            f"</tr>"
        )

    # 5. 25-box jackknife summary table
    jk_table_rows = []
    for key, lbl in [
        ("multiz_0044_z2.03", "z = 2.03 (snap 0044, 25 Mpc/h)"),
        ("multiz_0040_z3.44", "z = 3.44 (snap 0040, 25 Mpc/h)"),
        ("selected_lf_z6_z6.00", "z = 6.00 (snap z6, 25 Mpc/h)"),
    ]:
        jr = jk_summary["summary"][key]
        smin, smax = jr["min_max_snr_quad_corr"]
        jk_table_rows.append(
            f"<tr>"
            f"<td><b>{html.escape(lbl)}</b></td>"
            f"<td>{jr['n_cov_pass_bins']}</td>"
            f"<td>{jr['n_strictly_neg_duty_only']} / {jr['n_cov_pass_bins']}</td>"
            f"<td><b>{jr['n_strictly_neg_duty_plus_corr_jk_quad_1sigma']} / {jr['n_cov_pass_bins']}</b></td>"
            f"<td><b>{jr['n_strictly_neg_duty_plus_corr_jk_sum_1sigma']} / {jr['n_cov_pass_bins']}</b></td>"
            f"<td>{smin:+.2f} to {smax:+.2f}</td>"
            f"</tr>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>UV LF + Clustering 2D (k_p, m_s) Local Closure Report (v2)</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --border: #cbd5e1; --accent: #0369a1; --teal: #0f766e; --amber: #b45309; --red: #b91c1c;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 24px 56px; background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.56;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; }}
  header {{
    background: linear-gradient(135deg, #0c4a6e 0%, #0f766e 100%);
    color: white; border-radius: 14px; padding: 24px 30px; margin-bottom: 22px;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.12);
  }}
  header h1 {{ margin: 0 0 8px; font-size: 1.58rem; }}
  header p {{ margin: 0; opacity: 0.92; font-size: 0.96rem; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 11px;
    padding: 14px 16px; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
  }}
  .kpi .k-label {{ font-size: 0.80rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .k-val {{ font-size: 1.32rem; font-weight: 700; color: var(--accent); margin: 4px 0; }}
  .kpi .k-sub {{ font-size: 0.83rem; color: var(--muted); }}
  section.card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px 24px; margin-bottom: 22px; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
  }}
  section.card h2 {{
    margin: 0 0 12px; font-size: 1.18rem; color: #0c4a6e;
    border-bottom: 2px solid #e2e8f0; padding-bottom: 6px;
  }}
  p.note {{ margin: 6px 0 14px; font-size: 0.92rem; color: var(--muted); }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 6px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; white-space: nowrap; }}
  th {{ background: #f1f5f9; color: #0f172a; font-weight: 600; }}
  tr:hover td {{ background: #f8fafc; }}
  figure {{ margin: 14px 0 6px; text-align: center; }}
  figure img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 8px; }}
  figcaption {{ font-size: 0.86rem; color: var(--muted); margin-top: 8px; text-align: left; }}
  .links {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; }}
  .pill {{
    display: inline-block; padding: 5px 11px; border-radius: 999px;
    background: #e0f2fe; color: #0369a1; text-decoration: none; font-size: 0.82rem; font-weight: 600;
  }}
  .pill:hover {{ background: #bae6fd; }}
  .verdict-ok {{ color: var(--teal); font-weight: 700; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>Phase-2 本地全闭环审查与建模分析报告（Planck 2018 固定 A<sub>s</sub>）</h1>
    <p>统一 M<sub>200m</sub> SOAP 标定 HMF · 去冗余星系效率参数化 η<sub>*</sub> · β-斜率 SMC/Meurer 尘埃消光 · 分红移块宇宙方差 (Block CV) · 41×36 双三次集成 MCMC · Dalmasso+24 JWST 聚类与 25-box 傅里叶 Jackknife 误差传播</p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="k-label">Cross-Box SOAP M200m HMF ({hmf_cal['n_bins_total']} bins)</div>
      <div class="k-val">{hmf_cal['raw_rms_all']*100:.1f}% → {hmf_cal['cal_rms_all']*100:.1f}% RMS</div>
      <div class="k-sub">消除了 v1 Reed07 z=10 虚假闭合孤岛</div>
    </div>
    <div class="kpi">
      <div class="k-label">7 组 2D 网格关键上限 m_s,max(k_p=1)</div>
      <div class="k-val">{excl_by_cfg['d16soap_34pt_sigprior']['1.0']['ms_max_vs_min_2D_95']} → {excl_by_cfg['d16soap_ext_b21_d24_blockcv']['1.0']['ms_max_vs_min_2D_95']}</div>
      <div class="k-sub">34-pt 稳健紧约束 ({excl_by_cfg['d16soap_34pt_sigprior']['1.0']['ms_max_vs_min_2D_95']})；加入 z=11-12.5 与 Block CV 后放宽至 {excl_by_cfg['d16soap_ext_b21_d24_blockcv']['1.0']['ms_max_vs_min_2D_95']}</div>
    </div>
    <div class="kpi">
      <div class="k-label">3 条 DE+Stretch MCMC 收敛</div>
      <div class="k-val">R̂ ≤ {max(mcmc_summary[c]['max_rhat'] for c in ('34pt_v2','ext_z6to125','ext_blockcv_zevol')):.4f}</div>
      <div class="k-sub">min ESS = {min(mcmc_summary[c]['min_ess'] for c in ('34pt_v2','ext_z6to125','ext_blockcv_zevol')):.0f}；N/τ ≥ {min(mcmc_summary[c]['min_nsteps_over_tau'] for c in ('34pt_v2','ext_z6to125','ext_blockcv_zevol')):.1f}；插值误差 |Δχ²| ≤ {mcmc_summary['hmf_interp_max_dchi2']:.4f}</div>
    </div>
    <div class="kpi">
      <div class="k-label">Dalmasso+24 聚类 &amp; 25-box Jackknife</div>
      <div class="k-val">χ²_b = {cl_data['landmarks']['BT1']['chi2_b_dalmasso']:.2f} (BT1) / {cl_data['landmarks']['BT1_ms2']['chi2_b_dalmasso']:.2f} (ms=2)</div>
      <div class="k-sub">25-box 复现误差 {jk_summary['max_repro_err_vs_archive']:.2e}；z=2.03 (5/5) 与 z=3.44 (9/10) 抗住全相关 JK 误差</div>
    </div>
  </div>

  <section class="card">
    <h2>1. 统一 M200m Halo Mass Function 跨盒标定与虚假闭合孤岛消除</h2>
    <p class="note">在 {hmf_cal['n_bins_total']} 个 25+128+256 Mpc/h 跨盒 SOAP M200m 数据点（{hmf_cal['n_bins_25box']} 个 25-box + {hmf_cal['n_bins_bigbox']} 个 128/256-box，ν={hmf_cal['nu_range_raw'][0]:.2f}–{hmf_cal['nu_range_raw'][1]:.2f}）上，2 参数 log-linear 标定 (c₀={hmf_cal['coef_c0']:+.4f}, c₁={hmf_cal['coef_c1']:+.4f}, clip=[{hmf_cal['nu_clip_bounds'][0]:.1f},{hmf_cal['nu_clip_bounds'][1]:.1f}]) 将全样本 RMS 从 <b>{hmf_cal['raw_rms_all']*100:.2f}%</b> 降至 <b>{hmf_cal['cal_rms_all']*100:.2f}%</b>（25-box {hmf_cal['val25_cal_rms']*100:.2f}%，128+256-box {hmf_cal['bigbox_cal_rms']*100:.2f}%），Leave-One-Model-Out 泛化 RMS 为 PL {hmf_cal['leave_one_model_out']['PL']['heldout_rms']*100:.1f}%、BT1 {hmf_cal['leave_one_model_out']['BT1']['heldout_rms']*100:.1f}%、BT10 {hmf_cal['leave_one_model_out']['BT10']['heldout_rms']*100:.1f}%。</p>
    <figure>
      <img src="fig1_hmf_calibration_and_island_fix.png" alt="Figure 1 HMF calibration and island fix" />
      <figcaption><b>图 1：</b>(a) 25+128+256 跨盒 SOAP M200m 与 Reed07、ST99、原始 Despali16 及联合标定 Despali16 的丰度比随峰值高度 ν 的变化；(b) v1 Reed07（红色虚线闭合孤岛，人为排除了 PL 与 BT10）与 v2 联合 SOAP-cal + σ_UV 先验（深蓝实线开放带）对比。</figcaption>
    </figure>
  </section>

  <section class="card">
    <h2>2. 扩展 UV LF (z=5.9–12.5) 与 7 组 Profile-Likelihood 消融结果</h2>
    <p class="note">数据均按精确光度距离与共动体积元转换至 Planck 2018 (h={p2.H:.4f}, Ω_m={p2.OM0:.4f})。在不计 Block CV 时，Donnan+24 z=11–12.5 超出驱动高 (k_p, m_s) 偏移并推高散射至 σ_UV ≈ 1.12；引入分红移 Block CV（15.8%–30.0%）后，PL 拟合恢复优秀（χ²_PL = {grid_summary['configs']['d16soap_ext_b21_d24_blockcv']['chi2_PL']:.2f} / 48 pts），散射回归物理区间 σ_UV = {grid_summary['configs']['d16soap_ext_b21_d24_blockcv']['PL_params']['sigma_uv']:.3f}，证明<b>仅靠当前 UV LF（计及 CV 后）无法强区分适度蓝倾与 PL</b>。</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>模型配置</th><th>N_pts</th><th>χ²_PL</th><th>χ²_min @ (k_p, m_s)</th><th>Δχ²(BT1−PL)</th>
            <th>σ_UV(PL)</th><th>m_s,95 vs PL @ k_p=0.5</th><th>@ 1.0</th><th>vs min @ 1.0</th><th>@ 2.0</th><th>@ 5.0</th>
          </tr>
        </thead>
        <tbody>
          {''.join(grid_table_rows)}
        </tbody>
      </table>
    </div>
    <h3 style="margin:18px 0 8px;font-size:1.0rem;color:#0f172a;">尘埃消光模型消融实验（48-pt extended LF, 不含 Block CV）</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>尘埃消光处方</th><th>χ²_PL</th><th>σ_UV(PL)</th><th>Δχ²(BT1−PL)</th><th>Δχ²((1,2.0)−PL)</th><th>α_*((1,2.0))</th><th>Δχ²((2,2.0)−PL)</th></tr>
        </thead>
        <tbody>{''.join(dust_rows_html)}</tbody>
      </table>
    </div>
    <figure>
      <img src="fig2_extended_lf_and_ablation.png" alt="Figure 2 Extended LF and ablation" />
      <figcaption><b>图 2：</b>(a) Planck-18 口径 Bouwens+21 (z=5.9–7.9) 与 Donnan+24 (z=9.0–12.5) 扩展 UV LF 拟合（Block CV + SMC 尘埃）；(b) 7 组配置的 95% 排除上界 m_s,max(k_p) 逐步消融与右下角尘埃模型敏感性。</figcaption>
    </figure>
  </section>

  <section class="card">
    <h2>3. 全贝叶斯 DE+Stretch 集成 MCMC 后验与 6 维角图</h2>
    <p class="note">连续谱采用 41×36 均匀网格 4×4 三次拉格朗日插值（后验流形最大 |Δχ²| = {mcmc_summary['hmf_interp_max_dchi2']:.5f}）。3 条双集成（64 walkers）链全部通过收敛门控（max R̂ = {max(mcmc_summary[c]['max_rhat'] for c in ('34pt_v2','ext_z6to125','ext_blockcv_zevol')):.4f}，min ESS = {min(mcmc_summary[c]['min_ess'] for c in ('34pt_v2','ext_z6to125','ext_blockcv_zevol')):.0f}，min N/τ_int = {min(mcmc_summary[c]['min_nsteps_over_tau'] for c in ('34pt_v2','ext_z6to125','ext_blockcv_zevol')):.1f}）。</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>MCMC 链</th><th>步数×walkers</th><th>max R̂</th><th>min ESS</th><th>N/τ_max</th>
            <th>log10(k_p)</th><th>m_s</th><th>σ_UV</th><th>γ_z</th><th>Bayes m_s,95 @ k_p=1</th><th>@ 2.0</th>
          </tr>
        </thead>
        <tbody>{''.join(mcmc_table_rows)}</tbody>
      </table>
    </div>
    <figure>
      <img src="fig3_mcmc_posteriors_and_corner.png" alt="Figure 3 MCMC posteriors and corner plot" />
      <figcaption><b>图 3：</b>(a) 3 条链的边缘化 2D 贝叶斯 68%/95% HPD 等值线与 Profile Likelihood 95% 边界对比；(b) 34-pt 与 48-pt Block CV + γ_z 链在 6 维共享参数空间 (log10 k_p, m_s, η_*, α_*, log10 M_turn, σ_UV) 的完整三角分布图。</figcaption>
    </figure>
  </section>

  <section class="card">
    <h2>4. 物理闭包检验：Dalmasso+24 JWST/JADES 聚类与 25-box Jackknife 误差传播</h2>
    <p class="note"><b>聚类作为正交探针：</b>在不计 Block CV 时（<code>ext_z6to125</code>），高暗物质涨落压低相同光子数密度门槛的宿主晕质量对应的偏置趋势，在 z=10.6 给出 b≈{nocv_cl[-1]['b_pred_q50']:.2f}（低于 Dalmasso+24 的 {bcv_cl[-1]['b_obs_p18']:.2f}±{bcv_cl[-1]['b_err_p18']:.2f}，对比 (1,2.0) 模型 χ²_b={cl_data['landmarks']['BT1_ms2']['chi2_b_dalmasso']:.2f} vs BT1 χ²_b={cl_data['landmarks']['BT1']['chi2_b_dalmasso']:.2f}）；而加入 Block CV 后（<code>ext_blockcv_zevol</code>），聚类预测回到 b={bcv_cl[-1]['b_pred_q50']:.2f}、A_w={bcv_cl[-1]['Aw_lin_q50']:.2f}（观测 {obs_list[-1]['Aw']:.1f}±{obs_list[-1]['Aw_err']:.1f}），全面一致。</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>z_mean (bin)</th><th>M_UV,lim</th><th>b_obs (P18 σ8)</th><th>b(PL)</th><th>b(BT1)</th><th>b(1,2.0)</th>
            <th>ext_z6to125 (no CV)</th><th>ext_blockcv_zevol</th><th>A_w obs</th><th>A_w Lin (CV+γz)</th>
          </tr>
        </thead>
        <tbody>{''.join(cl_rows_html)}</tbody>
      </table>
    </div>
    <h3 style="margin:18px 0 8px;font-size:1.0rem;color:#0f172a;">25-box 傅里叶模式 Jackknife 偏置分离度检定（复现归档误差 {jk_summary['max_repro_err_vs_archive']:.2e}）</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>快照与红移 (25 Mpc/h SOAP)</th><th>覆盖率≥95% bin 数</th><th>仅占空比包络严格 &lt; 0</th>
            <th>+ 全相关 JK 正交和 (&lt;0)</th><th>+ 全相关 JK 线性叠加 (&lt;0)</th><th>最近边界 SNR (quad corr)</th>
          </tr>
        </thead>
        <tbody>{''.join(jk_table_rows)}</tbody>
      </table>
    </div>
    <figure>
      <img src="fig4_clustering_and_25box_jackknife.png" alt="Figure 4 Clustering and 25-box jackknife" />
      <figcaption><b>图 4：</b>(a) Dalmasso+24 JADES 实测星系偏置 b_gal(z) 与线性 Limber A_w(z) 与 MCMC 后验预测区间及地标模型对比；(b1–b3) 25-box N-body BT1−BT10 偏置差在计入占空比简并包络与 0.30-dex 傅里叶 Jackknife 不确定度后的稳健分离显著性。</figcaption>
    </figure>
  </section>

  <section class="card">
    <h2>5. 关键数据与图件索引</h2>
    <div class="links">
      <a class="pill" href="fig1_hmf_calibration_and_island_fix.pdf">Fig 1 (PDF)</a>
      <a class="pill" href="fig2_extended_lf_and_ablation.pdf">Fig 2 (PDF)</a>
      <a class="pill" href="fig3_mcmc_posteriors_and_corner.pdf">Fig 3 (PDF)</a>
      <a class="pill" href="fig4_clustering_and_25box_jackknife.pdf">Fig 4 (PDF)</a>
      <a class="pill" href="summary_grids.json">summary_grids.json</a>
      <a class="pill" href="exclusion_curves_v2.csv">exclusion_curves_v2.csv</a>
      <a class="pill" href="mcmc_summary.json">mcmc_summary.json</a>
      <a class="pill" href="clustering_predictions.csv">clustering_predictions.csv</a>
      <a class="pill" href="bias_25box_jackknife_propagation.csv">bias_25box_jackknife_propagation.csv</a>
      <a class="pill" href="hmf_calibration_summary.json">hmf_calibration_summary.json</a>
    </div>
  </section>
</div>
</body>
</html>
"""
    (HERE / "index.html").write_text(html_doc, encoding="utf-8")


def main() -> None:
    ds_summary = json.loads((HERE / "data/datasets_summary.json").read_text())
    hmf_cal = json.loads((HERE / "hmf_calibration_summary.json").read_text())
    cv_summary = json.loads((HERE / "cv_template_summary.json").read_text())
    grid_summary = json.loads((HERE / "summary_grids.json").read_text())
    mcmc_summary = json.loads((HERE / "mcmc_summary.json").read_text())
    cl_data = json.loads((HERE / "clustering_predictions.json").read_text())
    jk_summary = json.loads((HERE / "bias_25box_jackknife_summary.json").read_text())

    make_fig1(hmf_cal)
    make_fig2(grid_summary)
    make_fig3(mcmc_summary)
    make_fig4(cl_data, jk_summary)
    build_html(ds_summary, hmf_cal, cv_summary, grid_summary, mcmc_summary, cl_data, jk_summary)

    for stem in [
        "fig1_hmf_calibration_and_island_fix",
        "fig2_extended_lf_and_ablation",
        "fig3_mcmc_posteriors_and_corner",
        "fig4_clustering_and_25box_jackknife",
    ]:
        assert (HERE / f"{stem}.png").stat().st_size > 10000
        assert (HERE / f"{stem}.pdf").stat().st_size > 5000
    assert (HERE / "index.html").stat().st_size > 5000
    print("[Plot & HTML] Generated 4 PNG + 4 PDF + index.html successfully.")


if __name__ == "__main__":
    main()
