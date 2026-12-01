"""Render PRD-width 4-panel Track D Data Expansions figure (figS3_data_expansions_20261201.pdf)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path("/Users/amadeus/Documents/ChatGPT/论文/uvlf-clustering-bt")
PAPER_ROOT = ROOT.parent
RESULTS = ROOT / "results"
EXT_DIR = RESULTS / "ext_datasets_20261201"
V1_DIR = PAPER_ROOT / "output/lf-kpms-As-z6to10-20261120"
FIG_OUT = ROOT / "paper/figures/figS3_data_expansions_20261201.pdf"
PNG_OUT = Path(
    "/Users/amadeus/.gemini/antigravity/brain/3f315641-2394-46af-aa0f-8b8962189f01/scratch/figS3_preview.png"
)

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(V1_DIR) not in sys.path:
    sys.path.insert(0, str(V1_DIR))

import model as v1  # noqa: E402

if not v1.INPUT_SPECTRUM_CSV.exists():
    v1.INPUT_SPECTRUM_CSV = (
        PAPER_ROOT / "overleaf-nonlinear/public_data/figure_data/input_power_spectra/input_power_spectra.csv"
    )
    v1.load_pl_spectrum.__defaults__ = (v1.INPUT_SPECTRUM_CSV, v1.SIGMA8_PL)
    v1._BASE_PL_CACHE = v1.load_pl_spectrum(path=v1.INPUT_SPECTRUM_CSV)

import datasets as ds_mod  # noqa: E402
import physics_v2 as p2  # noqa: E402

PRD_WIDE_IN = 168.0 / 25.4  # 6.614 in

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.0,
        "axes.titlesize": 7.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.1,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "legend.fontsize": 5.3,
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


def _extract_cond_curve(cond_dict: dict) -> tuple[np.ndarray, np.ndarray]:
    kps = sorted([float(k) for k in cond_dict.keys()])
    vals = [cond_dict[str(kp)]["ms_95"] for kp in kps]
    return np.asarray(kps, dtype=float), np.asarray(vals, dtype=float)


def main() -> None:
    exp = json.loads((RESULTS / "trackd_data_expansions_20261201.json").read_text())
    ce = json.loads((RESULTS / "trackd_closure_extensions_20261128.json").read_text())
    hmf_lc = json.loads((RESULTS / "hmf_marg_longchain_20261201.json").read_text())
    reion = json.loads((RESULTS / "reion_21cmcu_trackd_20261128.json").read_text())

    fig = plt.figure(figsize=(PRD_WIDE_IN, 6.45))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        left=0.075,
        right=0.975,
        top=0.955,
        bottom=0.072,
        wspace=0.33,
        hspace=0.34,
    )

    # -------------------------------------------------------------------------
    # Panel (a): Multi-probe (k_p, m_s) 95% exclusion landscape
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axhline(p2.NS, color="#475569", ls=":", lw=0.8, label=r"$\Lambda$CDM ($m_s = n_s$)")

    # CMB mu-distortions
    mu_grid = exp["item5_multiprobe"]["mu_exclusion_grid"]
    kp_mu = np.array([r["kp"] for r in mu_grid], dtype=float)
    firas = np.array([r["ms_FIRAS_9e5"] for r in mu_grid], dtype=float)
    bian = np.array([r["ms_Bianchini22_4p7e5"] for r in mu_grid], dtype=float)
    pixie = np.array([r["ms_PIXIE_total_4e8"] for r in mu_grid], dtype=float)
    ax_a.fill_between(kp_mu, firas, 4.0, color="#fef2f2", alpha=0.75)
    ax_a.plot(kp_mu, firas, color="#dc2626", lw=1.2, ls="-", label=r"COBE/FIRAS ($|\mu|<9\times10^{-5}$)")
    ax_a.plot(kp_mu, bian, color="#ea580c", lw=1.0, ls="--", label=r"Bianchini+22 ($|\mu|<4.7\times10^{-5}$)")
    ax_a.plot(kp_mu, pixie, color="#be123c", lw=1.0, ls="-.", label=r"PIXIE forecast ($2\times10^{-8}$)")

    # Chabanier+19 Ly-alpha
    chab = ce["chabanier19_lya"]["exclusion_vs_PL"]
    kp_c, ms_c = [], []
    for r in chab:
        if r["1D_95"] != ">4.0":
            kp_c.append(r["kp"])
            ms_c.append(float(r["1D_95"]))
    ax_a.plot(kp_c, ms_c, color="#7c3aed", lw=1.3, marker="o", ms=2.2, label="Chabanier+19 eBOSS Ly$\\alpha$")

    # UV LF + Clustering curves
    k_b, m_b = _extract_cond_curve(exp["item2_bouwens22b_hff"]["mcmc_ext_only"]["cond_ms95_by_kp"])
    k_hff, m_hff = _extract_cond_curve(exp["item2_bouwens22b_hff"]["mcmc_ext_plus_hff_sep_cv"]["cond_ms95_by_kp"])
    k_ce, m_ce = _extract_cond_curve(exp["item3_finkelstein24_ceers"]["mcmc_b21_ceers_det_ul"]["cond_ms95_by_kp"])
    k_jh, m_jh = _extract_cond_curve(exp["item1_harikane22_jades"]["mcmc_variants"]["uvlf_jades_h22_z59anchor_SOAP"]["cond_ms95_by_kp"])

    ax_a.plot(k_b, m_b, color="#64748b", lw=1.15, ls="--", label="UV LF (ext_blockcv_zevol)")
    ax_a.plot(k_ce, m_ce, color="#0d9488", lw=1.1, ls=":", marker="^", ms=2.5, label="B21 + CEERS (det+UL)")
    ax_a.plot(k_hff, m_hff, color="#2563eb", lw=1.4, marker="s", ms=2.4, label="UV LF + Bouwens+22b HFF")
    ax_a.plot(k_jh, m_jh, color="#1d4ed8", lw=1.45, ls="-", label="UV LF + JADES + H22 (SOAP)")

    # Boera+19 k_hmpc span bar near bottom-left (clear of legend)
    boera_lo = exp["item5_multiprobe"]["boera19_k_hmpc_ranges"]["5.0"]["k_min_hmpc"]
    boera_hi = exp["item5_multiprobe"]["boera19_k_hmpc_ranges"]["5.0"]["k_max_hmpc"]
    ax_a.plot([boera_lo, min(boera_hi, 29.0)], [0.63, 0.63], color="#9333ea", lw=2.2, solid_capstyle="butt")
    ax_a.text(0.54, 0.69, "Boera+19 HIRES Ly$\\alpha$", fontsize=5.0, color="#7e22ce")

    ax_a.set_xscale("log")
    ax_a.set_xlim(0.5, 30.0)
    ax_a.set_ylim(0.55, 4.02)
    ax_a.set_xlabel(r"Pivot wavenumber $k_p\;[h\,\mathrm{Mpc}^{-1}]$")
    ax_a.set_ylabel(r"95% upper bound on $m_s$")
    ax_a.set_title(r"(a) Multi-probe $(k_p, m_s)$ 95% bounds")
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.93, ncol=1, fontsize=4.9, borderpad=0.25)

    # -------------------------------------------------------------------------
    # Panel (b): Nonlinear R_NL(m_s, z) transfer + EIGER VI z=6.25 inset
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axhline(1.0, color="#64748b", ls=":", lw=0.8)

    ladder = exp["item7_nonlinear_aw_feedback"]["ladder_by_model"]
    kp1_mods = sorted([r for r in ladder if abs(r["kp"] - 1.0) < 0.05], key=lambda x: x["ms"])
    ms_l = [r["ms"] for r in kp1_mods]

    for zk, zlbl, col in [("z10", "$z=10$", "#dc2626"), ("z8", "$z=8$", "#2563eb"), ("z6", "$z=6$", "#0f766e")]:
        r560 = [r["by_z"][zk]["R_NL_5_60as"] for r in kp1_mods]
        r110 = [r["by_z"][zk]["R_NL_1_10as"] for r in kp1_mods]
        ax_b.plot(ms_l, r560, color=col, lw=1.35, marker="o", ms=3.5, label=f"{zlbl} ($5''$–$60''$)")
        ax_b.plot(ms_l, r110, color=col, lw=0.95, ls="--", marker="^", ms=3.0, alpha=0.85, label=f"{zlbl} ($1''$–$10''$)")

    # Overlay BT3_ms25 (kp=3.0, ms=2.5) at z=10, 8 cleanly below inset
    bt3 = next(r for r in ladder if r["model"] == "BT3_ms25")
    ax_b.scatter([2.55], [bt3["by_z"]["z10"]["R_NL_5_60as"]], color="#dc2626", marker="*", s=65, zorder=6, label=r"BT3 ($k_p=3$) $5''$–$60''$")
    ax_b.scatter([2.55], [bt3["by_z"]["z8"]["R_NL_5_60as"]], color="#2563eb", marker="*", s=65, zorder=6)

    ax_b.set_yscale("log")
    ax_b.set_xlim(0.85, 2.70)
    ax_b.set_ylim(0.11, 22.0)
    ax_b.set_xlabel(r"Small-scale spectral index $m_s$ ($k_p=1.0$ ladder; $\star$ $k_p=3$)")
    ax_b.set_ylabel(r"Nonlinear $A_w^{\mathrm{NL}}/A_w^{\mathrm{lin}}$ ($R_{\mathrm{NL}}$)")
    ax_b.set_title(r"(b) $384^3$ nonlinear $R_{\mathrm{NL}}$ & EIGER $z=6.25$")
    ax_b.legend(loc="lower left", frameon=True, framealpha=0.93, ncol=2, fontsize=4.8, borderpad=0.25)

    # Inset in upper-right empty space (well above y=2.405 star)
    ax_in = ax_b.inset_axes([0.48, 0.62, 0.50, 0.36])
    eig = exp["item4_eiger_eilers24"]
    b_eig, b_err = eig["b_EIGER_r0"], eig["b_EIGER_err"]
    ax_in.axhspan(b_eig - b_err, b_eig + b_err, color="#dbeafe", alpha=0.9)
    ax_in.axhline(b_eig, color="#1d4ed8", lw=1.0)
    labels_in = ["EIGER", "PL\nT10", "PL\nSOAP", "BT1\n1.5", "BT1\n2.5"]
    vals_in = [
        b_eig,
        eig["b_T10_Mge10p56"]["med"],
        eig["b_T10_Mge10p56"]["SOAP"],
        next(x["b_thresh_10p56_SOAP"] for x in eig["bt_model_comparison_z625"] if x["model"] == "BT1"),
        next(x["b_thresh_10p56_SOAP"] for x in eig["bt_model_comparison_z625"] if x["model"] == "BT1_ms25"),
    ]
    cols_in = ["#1d4ed8", "#475569", "#64748b", "#0d9488", "#dc2626"]
    ax_in.bar(range(len(vals_in)), vals_in, color=cols_in, width=0.62, alpha=0.88)
    ax_in.set_xticks(range(len(vals_in)))
    ax_in.set_xticklabels(labels_in, fontsize=4.7)
    ax_in.set_ylim(0, 6.4)
    ax_in.set_ylabel(r"$b(z=6.25)$", fontsize=5.3)
    ax_in.tick_params(axis="y", labelsize=5.0)
    ax_in.set_title("EIGER $r_0=4.1\\pm0.3$", fontsize=5.4, pad=2)

    # -------------------------------------------------------------------------
    # Panel (c): HFF Extreme Faint-End (z=5.9, 7.9) + CEERS (z=9, 11, 14) UV LF
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    dsext = ds_mod.build_uvlf_ext_b21_d24()
    b22_bins = exp["item2_bouwens22b_hff"]["hff_bins"]
    f24 = json.loads((EXT_DIR / "finkelstein24_ceers_uvlf.json").read_text())

    # Plot PL best-fit model curves at z=5.9 and z=11.0 (from ext_plus_hff_sep_cv median)
    ps_hff = exp["item2_bouwens22b_hff"]["mcmc_ext_plus_hff_sep_cv"]["param_stats"]
    k_pl, p_pl = v1.get_base_pl_spectrum()
    s0_pl, dl_pl = v1.sigma_and_slope(p2.M_GRID, k_pl, p_pl, h=p2.H, om0=p2.OM0)
    muv_fine = np.linspace(-22.8, -13.0, 120)
    w_dummy = np.full_like(muv_fine, 0.5)
    for zv, col, lbl_c in [(5.9, "#2563eb", "$z=5.9$ (B21+HFF fit)"), (11.0, "#ea580c", "$z=11$ (CEERS)")]:
        Dz = v1.growth_factor(zv, om0=p2.OM0)
        dn_z = p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, s0_pl, dl_pl, hmf="despali16_soapcal", D_z=Dz)
        phi_mod = p2.predict_lf_at_z_v2(
            muv_fine, w_dummy, zv, np.log(np.maximum(dn_z, 1e-300)), dn_z,
            ps_hff["eta_star"]["q50"], ps_hff["alpha_star"]["q50"], ps_hff["M_turn"]["q50"],
            sigma_uv=ps_hff["sigma_uv"]["q50"], gamma_z=ps_hff["gamma_z"]["q50"], dust_mode="smc",
        )
        ax_c.plot(muv_fine, phi_mod, color=col, lw=1.25, label=lbl_c)

    # Data points: B21 z=5.9, HFF z=5.9 & 7.9, CEERS z=9 & 11 & 14
    m59 = dsext["z_masks"][5.9]
    ax_c.errorbar(
        dsext["MUV"][m59], dsext["phi"][m59],
        yerr=[dsext["sigma_minus"][m59], dsext["sigma_plus"][m59]],
        fmt="o", ms=3.0, color="#1e40af", mfc="white", elinewidth=0.8, capsize=1.5, label="Bouwens+21 ($z=5.9$)",
    )
    h59 = [r for r in b22_bins if abs(r["z"] - 5.9) < 0.05]
    ax_c.errorbar(
        [r["MUV"] for r in h59], [r["phi"] for r in h59],
        yerr=[[r["sigma_minus"] for r in h59], [r["sigma_plus"] for r in h59]],
        fmt="s", ms=3.2, color="#2563eb", elinewidth=0.8, capsize=1.5, label="Bouwens+22b HFF ($z=5.9$)",
    )
    c9 = [r for r in f24["records"] if abs(r["z"] - 9.0) < 0.05 and not r["is_upper_limit"]]
    c11 = [r for r in f24["records"] if abs(r["z"] - 11.0) < 0.05 and not r["is_upper_limit"]]
    c14 = [r for r in f24["records"] if abs(r["z"] - 14.0) < 0.05 and not r["is_upper_limit"]]
    ax_c.errorbar(
        [r["MUV"] for r in c11], [r["phi"] for r in c11],
        yerr=[[r["sigma_minus"] for r in c11], [r["sigma_plus"] for r in c11]],
        fmt="D", ms=3.0, color="#ea580c", elinewidth=0.8, capsize=1.5, label="Finkelstein+24 CEERS ($z=11$)",
    )
    ax_c.errorbar(
        [r["MUV"] for r in c9], [r["phi"] for r in c9],
        yerr=[[r["sigma_minus"] for r in c9], [r["sigma_plus"] for r in c9]],
        fmt="^", ms=3.0, color="#0d9488", mfc="white", elinewidth=0.8, capsize=1.5, label="CEERS ($z=9$)",
    )
    if c14:
        ax_c.errorbar(
            [r["MUV"] for r in c14], [r["phi"] for r in c14],
            yerr=[[r["sigma_minus"] for r in c14], [r["sigma_plus"] for r in c14]],
            fmt="v", ms=3.0, color="#9333ea", elinewidth=0.8, capsize=1.5, label="CEERS ($z=14$)",
        )
    cul = [r for r in f24["records"] if r["is_upper_limit"]]
    ax_c.scatter([r["MUV"] for r in cul], [r["upper_1sigma"] for r in cul], marker=r"$\downarrow$", s=45, color="#b91c1c", label="CEERS $1\\sigma$ UL ($N=0$)")

    mturn_base = exp["item2_bouwens22b_hff"]["mcmc_ext_only"]["param_stats"]["M_turn"]["q50"]
    mturn_hff = ps_hff["M_turn"]["q50"]
    ax_c.text(
        -22.4, 3e-1,
        f"+HFF: $M_{{\\mathrm{{turn}}}}={mturn_base:.2f}\\to{mturn_hff:.2f}$\n"
        f"$m_{{s,95}}(k_p=3): 3.05\\to 2.41$",
        fontsize=5.4,
        bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#93c5fd", lw=0.6),
    )

    ax_c.set_yscale("log")
    ax_c.set_xlim(-22.9, -12.9)
    ax_c.set_ylim(4e-7, 1.8)
    ax_c.set_xlabel(r"$M_{\mathrm{UV}}$ [AB mag] (Planck 2018)")
    ax_c.set_ylabel(r"$\phi(M_{\mathrm{UV}})\;[\mathrm{Mpc}^{-3}\,\mathrm{mag}^{-1}]$")
    ax_c.set_title("(c) HFF extreme faint end & CEERS UV LF")
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=1, fontsize=5.0)

    # -------------------------------------------------------------------------
    # Panel (d): 21cmCU Reweighting & Long-Chain HMF Convergence
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])

    # Planck 2018 tau_e 1-sigma band & McGreer+15 x_HI(5.9) bound
    ax_d.axvspan(0.0544 - 0.0081, 0.0544 + 0.0070, color="#dbeafe", alpha=0.75, label=r"Planck $\tau_e=0.0544^{+0.0070}_{-0.0081}$")
    ax_d.axvline(0.0544, color="#2563eb", lw=0.9, ls="--")
    ax_d.axhspan(0.0, 0.06 + 0.05, color="#dcfce7", alpha=0.7, label=r"McGreer+15 $x_{\mathrm{HI}}(5.9)<0.06\pm0.05$")

    for branch, col, mk, lbl_b in [
        ("posterior_fixed_fesc", "#dc2626", "o", "21cmCU fixed-$f_{\\mathrm{esc}}$"),
        ("posterior_marg_fesc", "#0d9488", "^", "21cmCU marg-$f_{\\mathrm{esc}}$"),
    ]:
        draws = reion[branch]
        taus = np.array([s["tau_e"] for s in draws], dtype=float)
        x59s = np.empty(len(draws), dtype=float)
        logw = np.empty(len(draws), dtype=float)
        for i, s in enumerate(draws):
            i60, i55 = s["redshifts"].index(6.0), s["redshifts"].index(5.5)
            x59 = s["x_HI"][i60] + (5.9 - 6.0) / (5.5 - 6.0) * (s["x_HI"][i55] - s["x_HI"][i60])
            x59s[i] = x59
            sig_t = 0.0070 if taus[i] >= 0.0544 else 0.0081
            logw[i] = -0.5 * ((taus[i] - 0.0544) / sig_t) ** 2 - 0.5 * (max(0.0, x59 - 0.06) / 0.05) ** 2
        w = np.exp(logw - np.max(logw))
        w /= np.sum(w)
        sz = 12.0 + 260.0 * w
        ax_d.scatter(taus, x59s, s=sz, color=col, alpha=0.72, edgecolors="white", linewidths=0.4, marker=mk, label=lbl_b)

    # Mark raw -> reweighted medians
    rw_fx = exp["item6_21cmcu_reweighting"]["fixed_fesc"]
    rw_mg = exp["item6_21cmcu_reweighting"]["marg_fesc"]
    ax_d.annotate(
        "",
        xy=(rw_fx["tau_e_rw_q16_50_84"][1], rw_fx["xHI_5p9_rw_q16_50_84"][1]),
        xytext=(rw_fx["tau_e_raw_q16_50_84"][1], rw_fx["xHI_5p9_raw_q16_50_84"][1]),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.2),
    )
    ax_d.annotate(
        "",
        xy=(rw_mg["tau_e_rw_q16_50_84"][1], rw_mg["xHI_5p9_rw_q16_50_84"][1]),
        xytext=(rw_mg["tau_e_raw_q16_50_84"][1], rw_mg["xHI_5p9_raw_q16_50_84"][1]),
        arrowprops=dict(arrowstyle="->", color="#115e59", lw=1.2),
    )

    # Convergence callout box for Item 9 Long-Chain HMF marginalization
    c_con = hmf_lc["chains"]["hmf_marg_const_10p56"]
    c_c01 = hmf_lc["chains"]["hmf_marg_c0c1_prior"]
    lc_txt = (
        f"Reweight: $\\mathrm{{ESS}}_{{\\mathrm{{rw}}}}={rw_fx['ess_rw']:.1f}$ (fix), ${rw_mg['ess_rw']:.1f}$ (marg)\n"
        f"Item 9 Long-Chain HMF MCMC:\n"
        f"  const $\\pm10.6\\%$: {c_con['n_steps']//1000}k, $\\hat{{R}}={c_con['max_rhat']:.4f}$, $N/\\tau={c_con['min_nsteps_over_tau']:.1f}$\n"
        f"  $(c_0,c_1)$ prior: {c_c01['n_steps']//1000}k, $\\hat{{R}}={c_c01['max_rhat']:.4f}$, $N/\\tau={c_c01['min_nsteps_over_tau']:.1f}$"
    )
    ax_d.text(
        0.39, 0.72, lc_txt,
        transform=ax_d.transAxes,
        fontsize=4.9,
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#94a3b8", lw=0.6, alpha=0.95),
    )

    ax_d.set_xlim(0.022, 0.075)
    ax_d.set_ylim(-0.04, 1.03)
    ax_d.set_xlabel(r"Thomson optical depth $\tau_e$")
    ax_d.set_ylabel(r"Neutral fraction $x_{\mathrm{HI}}(z=5.9)$")
    ax_d.set_title("(d) 21cmCU reweighting & HMF long chains")
    ax_d.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=5.0)

    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    PNG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT)
    fig.savefig(PNG_OUT, dpi=220)
    print(f"[DONE] Saved {FIG_OUT} and {PNG_OUT}", flush=True)


if __name__ == "__main__":
    main()
