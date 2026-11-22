# Cross-Box Calibrated High-Redshift Galaxy Luminosity Functions and Clustering Constraints on Small-Scale Matter Power

**Track D (Fixed-$A_s$ *Planck* 2018 UV LF + Clustering Constraints, APS / Physical Review D)**  
Author: Haina Huang (Department of Physics, The Chinese University of Hong Kong)

This repository contains the standalone Track D manuscript, all 5 publication PDF figures, analysis/MCMC/plotting scripts, and closed cross-box calibration and inference receipts under the fixed primordial scalar amplitude $A_s$ (*Planck* 2018) convention. Fixed-$\sigma_8$ joint reionization constraints (**Track A**) are maintained in [`HainaHuang729/early-galaxies-reionization-bt`](https://github.com/HainaHuang729/early-galaxies-reionization-bt), and the 21-cm emulator methods (**Track B**) in [`HainaHuang729/BTemu`](https://github.com/HainaHuang729/BTemu).

## Repository Layout

- `paper/`: Compiled 10-page REVTeX4-2 (`aps,prd`) draft (`uvlf_clustering_bt.tex`, `uvlf_clustering_bt.bib`, `uvlf_clustering_bt.bbl`, `uvlf_clustering_bt.pdf`) and `paper/figures/` (`fig1_hmf_calibration_and_island_fix.pdf`–`fig4_clustering_and_25box_jackknife.pdf`, `figA1_crossbox_hmf_bias_closure.pdf`).
- `scripts/`: Core pipeline (`datasets.py`, `physics_v2.py`, `run_grids_and_mcmc.py`, `refine_ext_mcmc.py`, `plot_and_build_html.py`).
- `results/`: Joint `25+128+256 h^-1 Mpc` 224-bin HMF calibration (`hmf_calibration_summary.json`, `crossbox_closure_summary.json`, `recal_impact_summary.json`), 7-config profile-likelihood summaries (`summary_grids.json`, `exclusion_curves_v2.csv`), 3 converged MCMC chain summaries (`mcmc_summary.json`), Dalmasso et al. (2024) clustering predictions (`clustering_predictions.{json,csv}`), survey block cosmic-variance template (`cv_template_summary.json`), and 25-box bias jackknife checks (`bias_25box_jackknife_summary.json`).

## Key Quantitative Highlights

- **Joint 224-bin `D16 -> SOAP M200m` HMF calibration** ($\nu_{\rm clip}=[1.3, 5.5]$ across $25, 128, 256\,h^{-1}\mathrm{Mpc}$): global RMS $45.69\% \to 10.56\%$ ($8.93\%$ on 25-box, $12.02\%$ on 128/256-box; $11.11\%$--$11.86\%$ LOMO held-out RMS across PL, BT1, BT10).
- **Converged MCMC bounds** ($\widehat{R} \le 1.0080$, $\mathrm{ESS} \ge 716$, $N_{\rm steps}/\tau \ge 11.2$): conditional 95% upper limits at $k_p=1.0\,h\,\mathrm{Mpc}^{-1}$ are $m_{s,95} = 1.401$ (`34pt_v2`), $1.860$ (`ext_z6to125`), and $2.325$ (`ext_blockcv_zevol`, varying by only $0.002$ vs. legacy 25-box calibration).
- **JADES Clustering & Cross-Box Bias Invariance**: `ext_blockcv_zevol` predicts $b = 9.55^{+0.85}_{-1.96}$ and $A_w = 2.71^{+0.49}_{-1.01}$ at $z=10.6$ (observed $9.80\pm 1.74$ and $2.50\pm 1.10$); $256\,h^{-1}\mathrm{Mpc}$ linear-scale bias contrast matches within $0.26\sigma$ (`BT1/PL = 1.003`) and $0.16\sigma$ (`BT10/PL = 1.000`).

## Build Instructions

```bash
cd paper
pdflatex -interaction=nonstopmode uvlf_clustering_bt.tex
bibtex uvlf_clustering_bt
pdflatex -interaction=nonstopmode uvlf_clustering_bt.tex
pdflatex -interaction=nonstopmode uvlf_clustering_bt.tex
```
