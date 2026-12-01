# Track D Data & Physical Closure Expansions (Items 1–9, 2026-12-01)

Standalone fixed-$A_s$ (*Planck* 2018) data, cross-survey, N-body, and statistical convergence expansions complementing the Track D manuscript (`paper/uvlf_clustering_bt.tex`), leaving the submitted manuscript text, original main figures (`fig1`–`fig4`, `figA1`, `figS1`, `figS2`), and archived results completely intact.

**Master Receipts & Figure**:
- Combined Figure: `paper/figures/figS3_data_expansions_20261201.pdf` (`scripts/draw_data_expansions_figure.py`)
- External Dataset Catalog: `results/ext_datasets_20261201/*.json` (`scripts/fetch_external_datasets.py`)
- Local Pipeline Receipt (Items 1–7): `results/trackd_data_expansions_20261201.json` (`scripts/run_trackd_data_expansions.py`)
- Homogeneous `384³` Extension (Item 8): `results/hmf_gravitycu_ext_384_20261201.json` (`scripts/run_gravitycu_colab_ext384.py`)
- Long-Chain HMF Marginalization (Item 9): `results/hmf_marg_longchain_20261201.json` (`scripts/run_hmf_marg_longchain.py`)

---

## Summary Table (Items 1–9)

| Item | Experiment / Dataset | Key Quantitative Outcome | Receipt / Script |
| :--- | :--- | :--- | :--- |
| **1. `Harikane+22` + `JADES` Joint MCMC** | Wide-field $z=4.9, 5.9$ clustering + `Dalmasso+24` | `SOAP` anchor & bracket variants agree to $<0.04$: $m_{s,95}(1,2,3)=(1.85\text{–}1.87,\;2.34\text{–}2.38,\;2.91\text{–}2.94)$ | `trackd_data_expansions_20261201.json` |
| **2. `Bouwens+22b` HFF Faint End** | 21 non-overlapping lensed bins ($M_{\rm UV}\ge-13.30$) | $M_{\rm turn}=9.32\to8.61$; $m_{s,95}(k_p=3)=3.047\to2.407$ (sep. 6-cluster CV & stat-only consistent) | `trackd_data_expansions_20261201.json` |
| **3. `Finkelstein+24` CEERS Check** | `B21` (20) + `CEERS` (14 det + 4 UL, $z=9,11,14$) | $\chi^2_{\rm PL}=20.68/34$ ($21.05$ w/ ULs); $m_{s,95}(1,2,3)=(2.308,2.555,3.091)$ matches PRIMER | `trackd_data_expansions_20261201.json` |
| **4. `EIGER VI` $z=6.25$ Clustering** | [OIII] 3D $r_0=4.1\pm0.3\,h^{-1}\mathrm{cMpc}$ | Planck-18 $b_{\rm EIGER}=5.10\pm0.34$ matches `PL` ($5.31$ T10 / $4.96$ SOAP); rejects `BT1_ms25` ($1.80$ / $1.68$) | `trackd_data_expansions_20261201.json` |
| **5. Multi-Probe Landscape** | Chluba+12 $\mu$ + `Chabanier+19` + `Boera+19` + `Nadler+21` | $\mu_{\rm PL}=1.805\times10^{-8}$; `FIRAS` $m_{s,95}(1,3,10)=(2.095,2.245,2.481)$; `PIXIE` $(1.084,1.106,1.147)$ | `trackd_data_expansions_20261201.json` |
| **6. `21cmCU` Obs. Reweighting** | Planck $\tau_e$ + McGreer+15 $x_{\rm HI}(5.9)$ on 64+64 draws | $\mathrm{ESS}_{\rm rw}=1.90/64$ (`fixed`), $1.79/64$ (`marg`); shifts $m_{s,95}:3.49\to0.68$ (`fixed`) / $2.01$ (`marg`) | `trackd_data_expansions_20261201.json` |
| **7. Nonlinear $R_{\rm NL}$ -> JADES** | Homogeneous $384^3$ `uv_dalmasso_lim` ladder | $z=10$ $R_{\rm NL}(5''\text{–}60'')=4.721\to1.980\to1.102\to0.995$; `BT1_ms25` $1''\text{–}10''$ drops to $0.33\text{–}0.53$ | `trackd_data_expansions_20261201.json` |
| **8. Colab `T4` `384³` Extensions** | `BT1_uv384 (1, 1.5)` & `BT3_ms25 (3, 2.5)` | `BT1_uv384` `uv_n=767/5388/20546`; `BT3_ms25` `bad=0`, $R_{\rm NL}(5''\text{–}60'')=2.405/1.522/1.228$ | `hmf_gravitycu_ext_384_20261201.json` |
| **9. Long-Chain HMF MCMC** | `80,000`-step chains for `const` & `(c0,c1)` nuisance | `const`: $\widehat{R}=1.0003, N/\tau=58.3, \mathrm{ESS}=3728$; `(c0,c1)`: $\widehat{R}=1.0008, N/\tau=30.5, \mathrm{ESS}=1953$ | `hmf_marg_longchain_20261201.json` |

---

## 1. Item 1 — `Harikane+22` Bright-End + `Dalmasso+24` Joint MCMC

- **Data Conversion**: `9` wide-field threshold measurements from `Harikane+22` ($z=4.9, 5.9$) rescaled from $\sigma_8=0.8159$ to Planck 2018 $\sigma_8=0.8111$ (e.g., $z=5.9, M_{\rm UV}<-21.2 \to b_{\rm P18}=7.725\pm0.547$ including $7\%$ systematic floor; $z=4.9, M_{\rm UV}<-20.4 \to b_{\rm P18}=5.020\pm0.357$).
- Because `nested_threshold_covariance_available=False`, we evaluated independent-anchor and $10\%$-systematic-bracket runs (`12,000` steps, $\widehat{R}\le1.0060$, $\mathrm{ESS}=881\text{–}2339$):
  - `uvlf_jades_h22_z59anchor_T10`: $m_{s,95}(k_p=1,2,3,10) = (1.975,\; 2.591,\; 3.435,\; 3.726)$, $M_{\rm turn}=9.57$.
  - `uvlf_jades_h22_z59anchor_SOAP`: $(1.867,\; 2.345,\; 2.913,\; 3.904)$, $M_{\rm turn}=9.42$.
  - `uvlf_jades_h22_z49z59anchors_SOAP`: $(1.867,\; 2.382,\; 2.906,\; 3.899)$, $M_{\rm turn}=9.44$.
  - `uvlf_jades_h22_allz59_10pct_SOAP`: $(1.852,\; 2.344,\; 2.943,\; 3.910)$, $M_{\rm turn}=9.53$.

## 2. Items 2 & 3 — `Bouwens+22b` HFF Faint End & `Finkelstein+24` CEERS Cross-Check

- **`Bouwens+22b` HFF** (`21` non-overlapping bins at $z=5.9, 6.8, 7.9$ down to $M_{\rm UV}=-13.30$, `29.4 arcmin²` across 6 lensing clusters):
  - Appended to `ext_blockcv_zevol` (`48 -> 67` bins) with an **independent 6-cluster rank-1 CV block** (`chi2_PL: 29.35 -> 43.05`, $\Delta\chi^2=13.70$ over 21 bins).
  - Baseline `ext_only_check`: $M_{\rm turn}=9.317\;(8.431\text{–}10.126)$, $m_{s,95}(1,2,3,10)=(2.246, 2.695, 3.047, 3.800)$.
  - `ext_plus_hff_sep_cv`: $M_{\rm turn}=8.614\;(8.190\text{–}9.128)$, $m_{s,95}(1,2,3,10)=(1.977, 2.212, 2.407, 3.796)$ ($\widehat{R}=1.0021, \mathrm{ESS}=1420$).
  - `ext_plus_hff_stat` (zero HFF CV sensitivity check): $M_{\rm turn}=8.575$, $m_{s,95}(1,2,3,10)=(2.059, 2.194, 2.409, 3.814)$ ($\widehat{R}=1.0014, \mathrm{ESS}=1633$).
- **`Finkelstein+24` CEERS** (`14` detections + `4` $N=0$ $1\sigma$ upper limits at $z=9, 11, 14$, Planck 2018, `88.1 arcmin²`, paired with `Bouwens+21` 20 bins):
  - $\chi^2_{\rm PL} = 20.68 / 34$ (`21.05` with 4 one-sided upper limits).
  - `b21_ceers_det`: $M_{\rm turn}=9.202$, $m_{s,95}(1,2,3,10)=(2.385, 2.528, 3.089, 3.827)$.
  - `b21_ceers_det_ul`: $M_{\rm turn}=9.234$, $m_{s,95}(1,2,3,10)=(2.308, 2.555, 3.091, 3.817)$ — reproducing `B21 + Donnan+24 PRIMER` independently.

## 3. Item 4 — `EIGER VI` ($z=6.25$) 3D Spectroscopic Clustering Cross-Check

- Observed `r_0^{GG} = 4.1 ± 0.3 h^-1 cMpc` ($\gamma=1.8$) against Planck 2018 $\xi_{\rm mm}(4.1, z=6.25) = 0.03842$ implies $b_{\rm EIGER} = 5.10 \pm 0.34$.
- For `Flamingo` threshold $\log_{10}(M_{\rm halo,min}/M_\odot) = 10.56^{+0.05}_{-0.03}$: `PL` gives $b = 5.31$ (`T10`) / $4.96$ (`SOAP`, within $0.4\sigma$ of EIGER), whereas blue-tilted $k_p=1.0\,h\,\mathrm{Mpc}^{-1}$ models suppress threshold bias to $3.76/3.51$ (`BT1`), $2.60/2.43$ (`BT1_ms2`), and $1.80/1.68$ (`BT1_ms25`, $\sim 10\sigma$ tension; UV-selected $M_{\rm UV}<-19$ gives $5.99/5.60$ for `PL` vs $4.56/4.26$ for `BT1_ms25`).

## 4. Item 5 — Multi-Probe Complementarity ($k_p = 0.5\text{–}30\,h\,\mathrm{Mpc}^{-1}$)

- Exact Chluba, Erickcek & Ben-Dayan (2012) integral yields $\mu_{\rm PL} = 1.805 \times 10^{-8}$ ($A_s = 2.100 \times 10^{-9}$).
- `Chabanier+19` Ly$\alpha$ dominates at $k_p \le 2\,h\,\mathrm{Mpc}^{-1}$ ($m_{s,95} = 1.138, 1.312, 2.265$ at $k_p=0.5, 1, 2$), while CMB $\mu$-distortions close the large-$k_p$ blue-tilt corridor:
  - `COBE/FIRAS` ($|\mu|<9\times10^{-5}$): $m_{s,95}(1,3,10,30) = (2.095,\; 2.245,\; 2.481,\; 2.775)$.
  - `Bianchini+22` ($|\mu|<4.7\times10^{-5}$): $(2.019,\; 2.161,\; 2.384,\; 2.664)$.
  - `PIXIE` ($2\times10^{-8}$ excess): $(1.084,\; 1.106,\; 1.147,\; 1.208)$.
- High-resolution `Boera+19` Ly$\alpha$ ($\log_{10}(k_v/\mathrm{s}\,\mathrm{km}^{-1}) \in [-2.2, -0.7]$) spans $k = 0.81\text{–}25.7\,h\,\mathrm{Mpc}^{-1}$ ($z=4.2$) to $0.87\text{–}27.6\,h\,\mathrm{Mpc}^{-1}$ ($z=5.0$); `Nadler+21` Milky Way satellites ($m_{\rm WDM}>6.5\,\mathrm{keV}$, $M_{\rm hm}=3.80\times10^7\,M_\odot$) constrain the WDM cutoff scale rather than the blue-tilt HMF enhancement regime.

## 5. Item 6 — `21cmCU` Observational Reweighting

- Joint Planck 2018 ($\tau_e = 0.0544^{+0.0070}_{-0.0081}$) + McGreer+15 ($x_{\rm HI}(5.9) < 0.06 \pm 0.05$) likelihood on the `64 + 64` `21cmCU` posterior draws exposes severe late-reionization sparsity:
  - `fixed_fesc`: $\mathrm{ESS}_{\rm rw} = 1.90/64$ (`2` draws $>1\%$ weight); medians shift $\tau_e: 0.0362 \to 0.0584$, $x_{\rm HI}(5.9): 0.658 \to 0.095$, $m_{s,95}: 3.49 \to 0.68$.
  - `marg_fesc`: $\mathrm{ESS}_{\rm rw} = 1.79/64$ (`6` draws $>1\%$ weight); $\tau_e: 0.0368 \to 0.0494$, $x_{\rm HI}(5.9): 0.627 \to 0.181$, $m_{s,95}: 3.49 \to 2.01$.

## 6. Items 7 & 8 — Colab `T4` Homogeneous `384³` N-Body & $R_{\rm NL}$ Feedback

- Allocated Colab `Tesla T4` (`15360 MiB`, `sm_75`, CUDA 13.0) with CUB-to-Thrust iterator compatibility patch; session `trackd_l4_ext` terminated immediately upon download.
- **`BT1_uv384` ($k_p=1.0, m_s=1.5$, recovered from its 3 evolved `z=10,8,6` snapshots)**: `FoF = 5,888 / 20,013 / 49,814`, `uv_n = 766.8 / 5,388.0 / 20,545.5`, `b_sim = 6.937 / 4.829 / 3.109`, $R_{\rm NL}(5''\text{–}60'') = 1.980 / 1.395 / 1.138$, $R_{\rm NL}(1''\text{–}10'') = 2.348 / 1.438 / 1.055$.
- **`BT3_ms25` ($k_p=3.0, m_s=2.5$)**: `evo = 3,587.2 s`, `bad_count = 0`, `FoF = 4,650 / 18,636 / 53,328`, `uv_n = 599.2 / 3,877.8 / 15,056.0`, `b_sim = 7.297 / 5.249 / 3.509`, $R_{\rm NL}(5''\text{–}60'') = 2.405 / 1.522 / 1.228$, $R_{\rm NL}(1''\text{–}10'') = 2.564 / 1.361 / 0.940$.
- **Homogeneous 4-tilt $k_p=1.0$ $R_{\rm NL}$ feedback**: Along $m_s = (0.9649, 1.5, 2.0, 2.5)$, $R_{\rm NL}(5''\text{–}60'', z=10) = (4.721, 1.980, 1.102, 0.995)$ (and $R_{\rm NL}(1''\text{–}10'', z=10) = (9.469, 2.348, 0.804, 0.530)$). Evaluating JADES `b_eff = sqrt(R_NL_5_60) * b_T10` gives $\chi^2_{\rm NL}(5''\text{–}60'') = (191.56,\; 9.76,\; 4.53,\; 19.87)$ (and $\chi^2_{\rm NL}(1''\text{–}10'') = (489.00, 12.98, 15.69, 54.05)$), vs linear `SOAP` $\chi^2 = (6.82, 2.87, 8.55, 19.23)$ (`30''–150''` $R_{\rm NL}$ stays within $0.87\text{–}1.17$, confirming clean large-scale linear bias above $30''$).

## 7. Item 9 — Long-Chain HMF Calibration Nuisance Marginalization (`80,000` steps)

- `hmf_marg_const_10p56`: `80,000` steps, $\widehat{R}=1.0003$, $N_{\rm steps}/\tau = 58.3 \ge 50$ (`converged_target=True`), $\mathrm{min\;ESS}=3,728$, $m_{s,95}(1,3)=(2.363,\; 3.281)$, $b(z=10.6)=9.37^{+0.90}_{-2.04}$ ($\chi^2_b=7.49$), $\delta_{\rm HMF}=-0.003\pm0.105$.
- `hmf_marg_c0c1_prior`: `80,000` steps, $\widehat{R}=1.0008$, $N_{\rm steps}/\tau = 30.5 < 50$ (max $\tau=2,621.8$ along the degenerate $(M_{\rm turn}, \eta_*, \delta c_0, \delta c_1)$ ridge; doubled from `15.4` at 20k steps), $\mathrm{min\;ESS}=1,953$, $m_{s,95}(1,3)=(2.340,\; 3.262)$ (vs `2.346, 3.340` at 20k steps), $b(z=10.6)=9.38^{+0.97}_{-1.96}$ ($\chi^2_b=8.35$).
