# Small-Scale Matter Power Constraints from Cross-Box Calibrated High-Redshift UV Luminosity Functions and Galaxy Clustering

**Track D (Fixed-$A_s$ *Planck* 2018 UV LF + Clustering Constraints, APS / Physical Review D)**  
Author: Haina Huang (Department of Physics, The Chinese University of Hong Kong)

This repository contains the standalone Track D manuscript, all 5 publication PDF figures, analysis/MCMC/plotting scripts, and closed cross-box calibration and inference receipts under the fixed primordial scalar amplitude $A_s$ (*Planck* 2018) convention. Fixed-$\sigma_8$ joint reionization constraints (**Track A**) are maintained in [`HainaHuang729/early-galaxies-reionization-bt`](https://github.com/HainaHuang729/early-galaxies-reionization-bt), and the 21-cm emulator methods (**Track B**) in [`HainaHuang729/21cm-reionization-emulator`](https://github.com/HainaHuang729/21cm-reionization-emulator).

## Repository Layout

- `paper/`: Compiled 11-page REVTeX4-2 (`aps,prd`) manuscript (`uvlf_clustering_bt.tex`, `uvlf_clustering_bt.bib`, `uvlf_clustering_bt.bbl`, `uvlf_clustering_bt.pdf`) and native-width `paper/figures/` (`fig1_hmf_calibration_and_island_fix.pdf`–`fig4_clustering_and_25box_jackknife.pdf` at `168 mm`, `figA1_crossbox_hmf_bias_closure.pdf` at `158 mm`, plus GPU/closure/expansion supplements `figS1_gpu_validation_20261128.pdf`, `figS2_colab512_and_closures_20261128.pdf`, and `figS3_data_expansions_20261201.pdf`).
- `scripts/`: Core pipeline (`datasets.py`, `physics_v2.py`, `run_grids_and_mcmc.py`, `refine_ext_mcmc.py`, `run_referee_checks.py`, `plot_and_build_html.py`, `draw_prd_figures.py`), CUHK GPU validation suite (`run_21cmcu_pencilbeam_cv.py`, `check_21cmcu_cv_impact.py`, `run_21cmcu_trackd_reion.py`, `run_gravitycu_trackd_hmf.py`, `analyze_trackd_12_results.py`, `draw_gpu_supplement_figure.py`), Colab `512³` + closure extensions (`run_gravitycu_colab_512.py`, `run_trackd_closure_extensions.py`, `analyze_colab512_and_closures.py`, `draw_colab512_and_closures_figure.py`), and 9-item data & closure expansions (`fetch_external_datasets.py`, `run_trackd_data_expansions.py`, `run_gravitycu_colab_ext384.py`, `run_hmf_marg_longchain.py`, `draw_data_expansions_figure.py`).
- `results/`: Joint `25+128+256 h^-1 Mpc` 224-bin HMF calibration (`hmf_calibration_summary.json`, `crossbox_closure_summary.json`, `recal_impact_summary.json`), 8-config profile-likelihood summaries (`summary_grids.json`, `exclusion_curves_v2.csv`, `grid_d16soap_ext_b21_d24_blockcv_zevol.csv`), 3 converged uniform-thinned MCMC chain summaries (`mcmc_summary.json`), Dalmasso et al. (2024) clustering predictions (`clustering_predictions.{json,csv}`), referee sensitivity & robustness suite (`referee_checks_20261122.json`), survey block cosmic-variance template (`cv_template_summary.json`), 25-box bias jackknife checks (`bias_25box_jackknife_summary.json`), 2026-11-28 GPU validation receipts (`cv_21cmcu_pencilbeam_20261128.json`, `cv_21cmcu_impact_20261128.json`, `trackd_21cmcu_targets_20261128.json`, `reion_21cmcu_trackd_20261128.json`, `hmf_gravitycu_trackd_20261128.json`, `trackd_12_summary_20261128.json`), Colab `512³` + closure extensions (`hmf_gravitycu_512_trackd_20261128.json`, `chabanier19_dr14_pm3d_19kbins.txt`, `trackd_closure_extensions_20261128.json`, `trackd_colab512_summary_20261128.json`), and 2026-12-01 data expansions (`ext_datasets_20261201/*.json`, `targets_ext384_20261201.json`, `trackd_data_expansions_20261201.json`, `hmf_gravitycu_ext_384_20261201.json`, `hmf_marg_longchain_20261201.json`).
- `review/`: Blind 3-referee mock peer-review & forensic audit archive (`mock_peer_review_20261122.md`), consolidated GPU validation synthesis (`gpu_supplement_20261128.md`), and 9-item data expansion synthesis (`data_expansions_20261201.md`).

## Key Quantitative Highlights

- **Joint 224-bin `D16 -> SOAP M200m` HMF calibration** ($\nu_{\rm clip}=[1.3, 5.5]$ across $25, 128, 256\,h^{-1}\mathrm{Mpc}$): global RMS $45.69\% \to 10.56\%$ ($8.93\%$ on 25-box, $12.02\%$ on 128/256-box; $11.11\%$--$11.86\%$ LOMO held-out RMS across PL, BT1, BT10).
- **Converged Uniform-Thinned MCMC bounds** ($\widehat{R} \le 1.0080$, $\mathrm{ESS} \ge 716$, $N_{\rm steps}/\tau \ge 11.2$, 2D histogram $L^1 \le 0.038$): conditional 95% upper limits at $k_p=1.0\,h\,\mathrm{Mpc}^{-1}$ are $m_{s,95} = 1.401$ (`34pt_v2`), $1.860$ (`ext_z6to125`), and $2.325$ (`ext_blockcv_zevol`, $\gamma_z = +0.33^{+0.69}_{-0.76}$; matching 8th grid profile $95\%$ $3.339$ vs. min / $3.631$ vs. PL).
- **JADES Clustering & Cross-Box Bias Invariance**: Fixed-$A_s$ Limber bridge ($N(z)\propto n_{\rm gal}\,\mathrm{d}V/\mathrm{d}z$) matches Dalmasso et al. (2024): `ext_blockcv_zevol` predicts $b = 9.51^{+0.84}_{-2.17}$ and $A_w = 2.75^{+0.51}_{-1.14}$ at $z=10.6$ (observed $9.80\pm 1.74$ and $2.50\pm 1.10$; six-bin $\chi^2_b = 8.63$), while `BT1` achieves $\chi^2_b = 2.57$ (vs. $7.09$ for `PL`); $256\,h^{-1}\mathrm{Mpc}$ linear-scale bias contrast matches within $0.26\sigma$ (`BT1/PL = 1.003`) and $0.16\sigma$ (`BT10/PL = 1.000`).

## Synced Venues

- **GitHub Repository**: [`HainaHuang729/uvlf-clustering-bt`](https://github.com/HainaHuang729/uvlf-clustering-bt) (`paper/`, `scripts/`, `results/`, `review/`)
- **Overleaf Project**: [`UVLF & Clustering BT (PRD)`](https://www.overleaf.com/project/6b025e925875e9e6644edfb1)

## Build Instructions

```bash
cd paper
pdflatex -interaction=nonstopmode uvlf_clustering_bt.tex
bibtex uvlf_clustering_bt
pdflatex -interaction=nonstopmode uvlf_clustering_bt.tex
pdflatex -interaction=nonstopmode uvlf_clustering_bt.tex
```
