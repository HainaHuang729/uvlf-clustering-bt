# Small-Scale Primordial Power Constraints from Controlled Fixed-UVLF Galaxy Clustering

**Track D (Fixed-$A_s$ *Planck* 2018 UVLF + Galaxy Bias Connection, APS / Physical Review D)**  
Author: Haina Huang (Department of Physics, The Chinese University of Hong Kong)

This repository contains the standalone manuscript, reproducible $512^3$ GPU simulation & analysis pipelines, converged MCMC ensembles, scale-resolved Fisher/power-spectrum exports, and publication-grade figures studying $p\bigl(b_g(M_{\rm UV},z)\mid {\rm LF}_{\rm obs}, k_p, m_s\bigr)$ under a fixed-*Planck* 2018 primordial scalar amplitude $A_s$.

## Key Verified Results

- **Controlled Fixed-UVLF $512^3$ GPU Suite (`45` runs, `405` snapshots):** Five spectra (`PL`, `BT1`, `BT10`, `BT1_ms2`, `BT3_ms25`) $\times$ three boxes ($L=25,50,128\,h^{-1}\mathrm{Mpc}$) $\times$ three phase-matched seeds ($z_{\rm init}=99$). At $z=5, M_{\rm UV}<-20.5$, exact $86.4\%$ cancellation ($|\Delta b_{\rm rew}/\Delta b_{\rm intr}| = 0.649/0.751$) leaves `BT1` near `PL` ($0.983\pm 0.006$), while moderate/faint cuts ($M_{\rm UV}\lesssim -18.5$ to $-17.0$) suppress $b_g$ by $13\%$--$17\%$ (`BT1`) and $20\%$--$30\%$ (`BT1_ms2`).
- **Corrected $n_{\rm eff}$ Calibration & LOMO Validation:** Using exact $n_{\rm eff}(M) = -3 - 6\,\mathrm{d}\ln\sigma/\mathrm{d}\ln M$ (verified analytically to $|\Delta n_{\rm eff}|\le 4.9\times 10^{-4}$), calibration reduces HMF RMS from $12.18\%\to 10.30\%$ and halo-bias RMS from $7.40\%\to 6.88\%$, predicting held-out fixed-UVLF $b_g$ at $3.45\%$ LOMO RMS.
- **Unified `0.05`-dex Same-Basis LP Feasibility:** Charnes--Cooper LP envelopes evaluated on the exact same `0.05`-dex table as deterministic SHAM satisfy $b_{\rm lp,uncon}^{\min} \le b_{\rm lp,mono}^{\min} \le b_{\rm det} \le b_{\rm lp,mono}^{\max} \le b_{\rm lp,uncon}^{\max}$ identically with `0.00` maximum violation across all cuts and models.
- **Matched-Parity Mock Calibration ($N=200$ PL nulls):** Evaluating real data and mocks on identical $15\times 15$ grids gives exact $(r+1)/(N+1)$ $p$-values: `LF-only` $\Delta\chi^2=8.31$ ($p=0.005$, CI $[0.000,0.018]$, $42.2\%$ area), `Clustering-only` $\Delta\chi^2=0.23$, `LF+Clust` $\Delta\chi^2=6.59$ ($p=0.020$, CI $[0.003,0.043]$, $41.3\%$ area), and `LF+Clust+dMlim` $\Delta\chi^2=5.22$ ($p=0.060$, CI $[0.028,0.096]$, $72.4\%$ area). Matched-covariance `BT1_ms2` detection power rises monotonically from $46\%$ ($1\times$ JADES) to $62\%$ ($3\times$).
- **Converged 4-Chain AMH MCMC & Common-Unit $P_m(k)$ Bounds (`Mpc^3` vs `Mpc^-1`, $h=0.6736$):** All three chains achieve $\widehat{R}_{\max}\le 1.042$ ($\widehat{R}_{P_m(k)}\le 1.033$). Joint `LF+JADES` tightens $95\%$ credible upper limits to $3.20\times P_{\rm PL}$ at $k=2\,\mathrm{Mpc}^{-1}$ ($10.71\times$ `LF-only`) and $9.52\times P_{\rm PL}$ at $k=5\,\mathrm{Mpc}^{-1}$ ($45.86\times$ `LF-only`), or $4.88\times$ and $17.74\times$ with free $\Delta M_{\rm lim}$.

## Figures & Reproducible Artifacts

| Figure | Description | Script |
| :--- | :--- | :--- |
| [Fig. 1](paper/figures/fig1_whiteboard_fixedlf_5model.pdf) | 5-model 3-seed fixed-UVLF whiteboard ($\Phi(M_{\rm UV})$ & $b_g(<M_{\rm UV})$ at $z=6,8,10$) | [`plot_issue3_whiteboard_and_bridge.py`](scripts/plot_issue3_whiteboard_and_bridge.py) |
| [Fig. 2](paper/figures/fig2_physical_bridge_rewiring.pdf) | Physical bridge ($M_{\rm UV}(M_h)$, $b_g(n_{\rm cum})$, $b_h(M_h)$ vs $b_h(\nu)$, $86.4\%$ cancellation) | [`plot_issue3_whiteboard_and_bridge.py`](scripts/plot_issue3_whiteboard_and_bridge.py) |
| [Fig. 3](paper/figures/fig3_astro_ablation_and_lp.pdf) | Strictly UVLF-rematched ablations & exact `0.05`-dex LP bounds | [`plot_p2_astro_ablation_and_lp.py`](scripts/plot_p2_astro_ablation_and_lp.py) |
| [Fig. 4](paper/figures/fig4_discriminability_heatmap.pdf) | 2D clustering-only, joint, & 5% forecast discriminability + PL nulls | [`plot_issue4_discriminability_heatmap.py`](scripts/plot_issue4_discriminability_heatmap.py) |
| [Fig. 5](paper/figures/fig5_scale_resolved_information.pdf) | 7-knot PCHIP Schur-marginalized Fisher & BPL envelope gain | [`plot_issue4_scale_resolved_info.py`](scripts/plot_issue4_scale_resolved_info.py) |
| [Common $P_m(k)$](paper/figures/fig_power_spectrum_constraints_common.pdf) | Scale-resolved $P_m(k,z=0)$ $[\mathrm{Mpc}^3]$, $P_m/P_{\rm PL}$, $\mathcal{P}_{\mathcal{R}}(k)$ vs $k\,[\mathrm{Mpc}^{-1}]$ | [`plot_issue5_power_spectrum_common.py`](scripts/plot_issue5_power_spectrum_common.py) |

### Key Datasets & Pipeline Scripts

- [`scripts/run_issue345_corrected_suite.py`](scripts/run_issue345_corrected_suite.py) & [`scripts/run_issue345_long_mcmc.py`](scripts/run_issue345_long_mcmc.py): Unified calibration, LOMO, `0.05`-dex LP audit, $15\times 15$ matched-parity mock calibration, 4-chain AMH MCMC, and 7-knot Schur Fisher pipeline.
- `results/issue345_20261206/`: Complete outputs (`issue345_corrected_results.json`, `issue345_mcmc_chains.npz`, and machine-readable common-unit exports `power_spectrum_constraints_common.{csv,npz,json}`).
- Prior archived simulation suites: `results/g0_convergence_20261203/`, `results/g1_fixedlf_20261203/`, `results/g2_multiseed_20261204/`, `results/p2_ablation_20261204/`, and `results/p3_inference_20261204/`.

## Synced Venues & Build

- **GitHub**: [`HainaHuang729/uvlf-clustering-bt`](https://github.com/HainaHuang729/uvlf-clustering-bt)
- **Overleaf**: [`UVLF & Clustering BT (PRD)`](https://www.overleaf.com/project/6b025e925875e9e6644edfb1)

```bash
cd paper
pdflatex -interaction=nonstopmode uvlf_clustering_bt.tex
bibtex uvlf_clustering_bt
pdflatex -interaction=nonstopmode uvlf_clustering_bt.tex
pdflatex -interaction=nonstopmode uvlf_clustering_bt.tex
```
