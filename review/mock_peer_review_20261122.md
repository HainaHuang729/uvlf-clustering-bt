# Mock PRD Peer Review & Forensic Consistency Audit (Track D)

- **Target Manuscript**: [uvlf_clustering_bt.tex](file:///Users/amadeus/Documents/ChatGPT/论文/output/uvlf_clustering_bt_manuscript/uvlf_clustering_bt.tex) (`10`-page `revtex4-2` draft, `2026-11-22`)
- **Review Protocol**: 3 mutually blind `research` subagent referees (`Reviewer 1`: Cosmology & Halo Statistics; `Reviewer 2`: High-z Galaxy Astrophysics & Datasets; `Reviewer 3`: Statistical Inference, Numerics & Presentation) followed by a separate forensic consistency audit against source code and output artifacts in [lf-kpms-local-closure-20261121](file:///Users/amadeus/Documents/ChatGPT/论文/output/lf-kpms-local-closure-20261121) and [bigbox-m200m-campaign-20261121](file:///Users/amadeus/Documents/ChatGPT/论文/output/bigbox-m200m-campaign-20261121).

---

## 1. Frozen Reviewer 1 Report (Cosmology & Halo Statistics)

### Overall assessment
The manuscript addresses a timely and worthwhile problem in high-redshift cosmology: how conventions for the matter power spectrum normalization (fixed large-scale CMB scalar amplitude `A_s` vs fixed `sigma_8`), analytic halo mass function (HMF) errors, and galaxy-halo modeling systematics jointly control high-redshift (`z ~ 5.9 to 12.5`) UV luminosity function (UV LF) and JWST/JADES clustering constraints on small-scale broken power-law enhancements `P_BT(k; k_p, m_s)`.

While the overall direction and systematic UV LF ablation framework are valuable and the elimination of the spurious `z = 10` power-law (PL) exclusion island is convincing, the manuscript currently suffers from major technical gaps and overstatements in its HMF calibration, bias-closure interpretation, and clustering bridge that prevent its central claims from being established as written. In particular: (i) the `224`-bin joint HMF fit relies on an ad-hoc weight cap (`min(sqrt(N), sqrt(500))`) to mask poor agreement under true Poisson weights, leaves `~10%` to `12%` systematic inter-box/curvature residuals unpropagated into the likelihood, and extrapolates far beyond the tested spectral slopes (`m_s <= 1.5`, where `BT10` is nearly identical to `PL` on halo scales) up to `m_s = 4.0` and down to `m_s = 0.5`; (ii) the `256 h^-1 Mpc` bias-contrast test is misstated in the Abstract, Section 5, and Fig. 4 caption as showing that small-box bias suppression disappears on linear scales, when in fact `b_BT1 / b_PL` remains `< 1` (`0.84` to `1.04`) on linear scales and only the double ratio `(b_BT / b_PL)_lin / (b_BT / b_PL)_matched` equals `~1`; and (iii) the JADES clustering bridge uses uncalibrated Tinker et al. (2010) bias (which overpredicts the manuscript's own high-redshift `SOAP` `M_200m` large-scale bias by `7%` to `22%`) alongside a scale-mismatched linear Limber `A_w` comparison.

### Major strengths
1. Clear isolation of the fixed-`A_s` vs fixed-`sigma_8` normalization issue and artificial `z = 10` PL island.
2. Multi-box `N`-body campaign exposing failure of `25 h^-1 Mpc` HMF extrapolation (`~48%` median underprediction for `nu > 3.8`).
3. Structured ablation and well-converged MCMC diagnostics (`max Rhat <= 1.0080`, `min ESS >= 716`, `N_steps / max tau >= 11.2`).
4. Identifiable `eta_star` galaxy-halo parameterization removing the flat degeneracy prior to `f_star = 1` saturation.

### Major Concerns (Frozen)
- **R1-M1 (Blocking: Yes)**: Joint HMF fit weight cap `min(sqrt(N), sqrt(500))` masks `18.24%` big-box RMS under Poisson `sqrt(N)` weights; inter-box offset (`25`-box `0.9544` vs `256`-box `1.0686`) and U-shaped curvature (`nu < 1.3`, `nu >= 3.8`) remain; zero HMF uncertainty is propagated into the UV LF likelihood.
- **R1-M2 (Blocking: Yes)**: LOMO test is weak because `BT10` (`k_p=10`) is `<0.2%` from `PL` in `sigma_0(M_h >= 10^10 M_sun)`, `BT1` alone shows `+9.45%` held-out median bias, and calibration is extrapolated across wide `n_eff` (`m_s = 0.5..4.0`) far beyond simulated `m_s <= 1.5`.
- **R1-M3 (Blocking: Yes)**: Abstract/Sec. V/Fig. 4 misstate the `256 h^-1 Mpc` bias-contrast double ratio `(b_BT/b_PL)_lin / (b_BT/b_PL)_matched = 1.003` as `b_BT1/b_PL ~ 1` or claiming suppression vanishes on linear scales; Fig. 4(b1)-(b3) plots LF-matched `b_BT1 - b_BT10` rather than `b_BT - b_PL`, and `z=6.00` central values are negative across all 6 bins.
- **R1-M4 (Blocking: Yes)**: Uncalibrated Tinker et al. (2010) overpredicts `SOAP` large-scale `PL` bias; linear Limber `A_w(30''-150'')` lacks 1-halo clustering and uses top-hat `N(z)`; `b_pred,eff = b_T10 (sigma_8^eff / 0.8111)` mixes small-scale variance into linear-scale bias under fixed `A_s`.
- **R1-M5 (Blocking: No)**: Simulation ICs normalized at fixed `sigma_8` (`_load_soap_spec_table`), high-`k` extrapolation unbounded, `m_{s,95}(k_p >= 5)` near uniform prior ceiling `4.0`, and neglect of radiation in `D(z)` (`-0.57%` at `z=10`, `-0.71%` at `z=12.5`), plus missing comparison to Chabanier+2019 Ly-alpha bounds.
- **R1-M6 (Blocking: No)**: Block CV applies rank-1 correlation across all redshift slices including `Bouwens+21` `z=5.9-7.9` (`chi^2/dof ~ 0.685`), lacks matched `blockcv + zevol` row in Table II.
- **Minor**: `R1-m1` (`sigma_cv` `[0.161, 0.300]` on `ext`), `R1-m2` (`z=2.03, 3.44` big-box vs 25-box inclusion), `R1-m3` (`alpha_* = 1.00` boundary), `R1-m4` (Table I/III footnotes), `R1-m5` (em-dashes & Fig. 4 `A_w` notation).

---

## 2. Frozen Reviewer 2 Report (High-Redshift Galaxy Astrophysics & Observational Datasets)

### Overall assessment
While the central diagnosis of how uncalibrated analytic HMFs and zero UV scatter produce a spurious `z=10` PL exclusion island is valuable, an audit reveals several substantive technical and physical inconsistencies: the physical explanation for `BT1` bias reduction contradicts the model's own host halo mass outputs; the cosmic-variance template double-counts uncertainties already in published LF errors while omitting cosmology standardization in two of three compilations (`uvlf_34` and `uvlf_42_z125`); and dust conclusions rely on an inconsistent `beta(M_UV^int, z)` evaluation tested only without cosmic variance or `gamma_z`.

### Major Concerns (Frozen)
- **R2-M1 (Blocking: Yes)**: `uvlf_34` is unconverted `(h=0.70, Om=0.30)`, and `uvlf_42_z125` mixes unconverted `z=6-10` points with Planck-2018-converted `z=11, 12.5` points (~5% volume / ~0.045 mag discontinuity across `z=10->11`); rank-1 Block CV double-counts cosmic variance already present in published errors, uses `phi_obs` instead of `phi_pred`, switches asymmetric errors without `ln det C_z`, and omits rationale for `M_UV >= -21.35` bright cut, HFF removal, and `z=14.5` omission.
- **R2-M2 (Blocking: Yes)**: Sec. V states `BT1` pushes galaxies to lower-mass halos (`Delta log10 M_h ~ 0.1-0.2`), whereas `clustering_predictions.json` shows host halo mass *increases* by `+0.47` to `+0.56` dex (`PL`: `10.00-10.11` -> `BT1`: `10.55-10.58`); Abstract mislabels clustering as a "galaxy bias prior" while `ext_blockcv_zevol` (`chi^2_b = 9.43`) actually fits worse than `PL` (`7.09`) and `BT1` (`2.57`); Limber integral uses flat 7-point `N(z)` and extrapolates `1.3+` mag fainter than LF data.
- **R2-M3 (Blocking: Yes)**: Dust `beta(M_UV^int, z)` evaluates empirical `beta` at intrinsic `M_UV^int` instead of attenuated `M_UV^obs`, `beta_0(z)` is extrapolated to `z=12.5` without JWST references, and dust ablation (`None`/`SMC`/`Meurer`) is run only without `Block CV` or `gamma_z`.
- **R2-M4 (Blocking: No)**: In `d16soap_ext_b21_d24_sigprior`, `Delta chi^2_BT1 = -6.10` is 93% driven by `chi^2_prior` (`-5.65`) rather than `chi^2_data` (`-0.45`); `t_{star,ref}` invariance breaks at `f_* = 1` saturation (`12.0%` of `34pt_v2` draws at `10^12 M_sun, z=6`); single power-law `f_* <= 1` lacks high-mass quenching.
- **Minor**: `R2-m1` (Dalmasso raw `9.6` vs rescaled `9.80`), `R2-m2` (lognormal shift), `R2-m3` (`blockcv+zevol` row in Table II), `R2-m4` (`vs PL > 4.0` explanation), `R2-m5` (JWST `beta` refs), `R2-m6` (`z=11, 12.5` residual panel), `R2-m7` (`theta^beta w(theta)` -> `theta^0.6 w(theta)` in Fig. 4).

---

## 3. Frozen Reviewer 3 Report (Statistical Inference, Numerics & Presentation)

### Overall assessment
A careful audit reveals serious defects: (1) a walker-indexing stride bug in MCMC chain thinning (`np.linspace` over flattened `(2 * n_steps * 32, ndim)`) severely distorts the `.npz` samples used for Figure 3 and all Section IV/Figure 4 clustering predictions; (2) direct factual contradictions in Section IV / Figure 4; (3) inconsistent mixing of 1D/2D profile-likelihood thresholds, `vs min`/`vs PL`, and Bayesian conditional limits; (4) omitted `-0.5 ln det C_z` and Block CV assumptions; and (5) stale hardcoded numbers (`1.514`, `2.700`) in Figure 2(b)'s legend.

### Major Concerns (Frozen)
- **R3-M1 (Blocking: Yes)**: Thinning stride `32.004`, `96.012`, `64.008` is near a multiple of `n_walkers = 32`, locking `.npz` draws onto a few walkers (`2D L1 = 0.6788`, `0.4670`, `0.6489`; `34pt_v2` `m_{s,95}@k_p=1` drops `1.401 -> 1.186` inside `.npz`), corrupting Fig. 3 and all `clustering_predictions` posterior samples; also manuscript credits `emcee` while code runs custom Stretch / DE+Stretch samplers.
- **R3-M2 (Blocking: Yes)**: Frequentist 1D (`3.841` / `2.706`) vs 2D (`5.991`) thresholds, Wilks breakdown at `m_s = n_s`, `"outside_island"` `vs min` anomalies when PL lies >95% from min, and juxtaposing two-sided Bayesian bounds (`13.3%` red-tilt mass in `ext_blockcv_zevol`) with 2D profile contours.
- **R3-M3 (Blocking: Yes)**: Posterior fills prior volume (`k_p > 5` contains `67.6%` of `34pt_v2` and `47.4%` of `ext_blockcv_zevol` samples) and hits `M_turn = 8.0` / `alpha_* = 1.0` walls (`484/930` nodes in `34pt_sigprior`, `248/930` in `ext_sigprior`), while `V2_WIDE_BOUNDS` in `physics_v2.py` was not tested; conditional window `+-0.12` dex averages across steep slopes.
- **R3-M4 (Blocking: Yes)**: `log10 M_h` increases (`10.00-10.11 -> 10.55-10.58`) rather than decreases for `BT1`; Fig. 4(b1)-(b3) plots `b_BT1 - b_BT10`, not `b_BT - b_PL`, with all 6 `z=6.00` central values negative (`-0.245..-0.477`) and undocumented duty-cycle/jackknife methodology.
- **R3-M5 (Blocking: Yes)**: Asymmetric variance switching omits `-0.5 ln det C_z`; rank-1 Block CV assumes 100% correlation between `50.5` and `369.2` arcmin^2 tiers, scales by `phi_obs`, and likely double-counts CV on Bouwens+21 / Donnan+24 bins.
- **R3-M6 (Blocking: No)**: `_rank_normalized_rhat` splits only 2 ensembles (`N_steps / max tau = 11.2-13.7 < 50`); `gamma_z` omitted from Fig. 3(b) corner; `41x36` bicubic test limited to `m_s in [0.6, 3.2]`; unpropagated `10.56%` HMF scatter.
- **R3-M7 (Blocking: No)**: Figure 2(b) legend hardcodes stale 25-box `1.514` and `2.700`; `A_w` `30''-150''` vs `1''` power-law mismatch; missing Data/Code availability and SWIFT simulation table (`N_part`, mass resolution, softening).
- **Minor**: `R3-m1` (`+8.36 vs min` vs `+6.99 vs PL` in Fig. 1b), `R3-m2` (Fig. 2 legend overlap), `R3-m3` (Fig. 3a/4a/A1 label collisions), `R3-m4` (`sigma_cv` `[0.161, 0.300]`), `R3-m5` (origin of SOAP vs D16 excess), `R3-m6` (BibTeX consistency).

---

## 4. Independent Forensic Consistency Audit (Direct Verification, 2026-11-22)

1. **CONFIRMED (`R3-M1` Thinning Bug)**: `34pt_v2` `np.linspace` stride = `32.0039` -> `full_ms95@1 = 1.401` vs `.npz = 1.186` (`2D L1 = 0.6788`); `ext_z6to125` stride = `96.0119` (`2D L1 = 0.4670`); `ext_blockcv_zevol` stride = `64.0079` -> `2.325` vs `.npz = 2.226` (`2D L1 = 0.6489`).
2. **CONFIRMED (`R2-M1` Cosmology Mismatch)**: `uvlf_34_legacy.csv` and `uvlf_42_z125.csv` at `z=9` have `MUV = -17.5500, phi = 1.776e-3` (unconverted `h=0.70, Om=0.30`), whereas `uvlf_42_z125.csv` at `z=11` has `MUV = -18.2943, phi = 6.071e-4` (Planck 2018 converted), creating a mixed-cosmology step across `z=10->11`.
3. **CONFIRMED (`R2-M2` / `R3-M4` Clustering & Fig. 4 Contradictions)**: In `clustering_predictions.json`, `logMh_pred` increases from `10.00-10.11` (`PL`) to `10.55-10.58` (`BT1`) and `10.88-10.92` (`BT1_ms2`). Posterior `ext_blockcv_zevol` median `chi2_b = 9.43` across 6 Dalmasso bins (`z=5.5` `b_pred = 3.18` vs `2.14 +/- 0.61`), worse than `PL` (`7.09`) and `BT1` (`2.57`).
4. **CONFIRMED (`R3-M7` Stale Fig. 2(b) Legend)**: `plot_and_build_html.py` still contains hardcoded strings `'vs min ($1.514$ @ $k_p=1$)'` and `'vs min ($2.700$ @ $k_p=1$)'` instead of `1.432` and `2.688`.
5. **CONFIRMED (`R2-M4` Prior Split)**: In `grid_d16soap_ext_b21_d24_sigprior.csv`, `PL` -> `BT1` gives `chi2_data: 66.52 -> 66.07` (`-0.45`) and `chi2_prior: 6.22 -> 0.57` (`-5.65`), with `248/930` boundary hits.
6. **CONFIRMED (`R1-M1` HMF Cap Divergence)**: Uncapped `sqrt(N)` Poisson regression in `crossbox_closure_summary.json` yields `c0 = 0.0594, c1 = 0.1606` (`18.24%` big-box RMS, `13.82%` overall) vs `min(sqrt(N), sqrt(500))` in `physics_v2.py` (`c0 = 0.0531, c1 = 0.2062`, `12.02%` big-box RMS, `10.56%` overall).

---

## 5. Cross-Review Synthesis (Consensus Key Map)

- **Consensus Blocking Issues (independently raised by >= 2 referees & forensically confirmed)**:
  1. `MCMC thinning & convergence`: `.npz` walker-stride corruption + low `N/tau` + prior/box-wall effects (`R3-M1`, `R3-M3`, `R1-M5`, `R2-M4`).
  2. `Observational datasets & Block CV`: Mixed cosmologies in `34pt`/`42pt`, Block CV double-counting + rank-1 wide/deep coupling + missing `-0.5 ln det C_z` (`R2-M1`, `R1-M6`, `R3-M5`).
  3. `JADES clustering bridge & Fig. 4`: Inverted `BT1` host-mass explanation (`logMh` increases), misleading Abstract "prior" claim & `chi2_b = 9.43` in `ext_blockcv_zevol`, wrong `b_BT - b_PL` vs `b_BT1 - b_BT10` and `z=6` description, `256`-box double-ratio wording, uncalibrated `T10` bias vs `SOAP`, and top-hat/linear `A_w` mismatch (`R1-M3`, `R1-M4`, `R2-M2`, `R3-M4`).
  4. `HMF calibration limits & uncertainty propagation`: `sqrt(500)` cap vs `sqrt(N)`, residual structure across boxes/`nu`, `m_s > 1.5` extrapolation gap, and unpropagated HMF scatter (`R1-M1`, `R1-M2`, `R3-M6`).
  5. `Dust model & ablation completeness`: `beta(M_UV^int)` vs `M_UV^obs`, `Block CV + gamma_z` missing from dust ablation and Table II (`R2-M3`, `R1-M6`, `R2-m3`).
  6. `Statistical thresholds & figure quality`: 1D vs 2D `Delta chi^2`, `vs min` vs `vs PL`, stale Fig. 2(b) legend, `theta^beta` label, and native-width figure readability (`R3-M2`, `R3-M7`, `R2-m6`, `R2-m7`).
