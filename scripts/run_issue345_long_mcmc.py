#!/usr/bin/env python3
"""Converged 4-chain Frozen-Covariance Adaptive RWMH (80k steps/chain) for Issue #5."""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from run_issue345_corrected_suite import (
    DALMASSO24_TABLE1,
    NS,
    SIGMA8_PL,
    Grid2DCosmoTable,
    SpectrumEvaluator,
    build_uvlf_dataset,
    compute_block_cv_frac,
    eval_forward_fast,
    fit_profile_fast,
    load_pl_spectrum,
    precompute_z_cache,
    whiten_split_normal_cv,
)

_SH: dict[str, Any] = {}
K_PROBE_HMPC = np.array([0.5, 1.0, 2.0, 5.0, 10.0], dtype=np.float64)


def _init_worker(sh: dict[str, Any]) -> None:
    global _SH
    _SH = sh


def _split_rhat_chains(chains_2d: np.ndarray) -> np.ndarray:
    """Vehtari/Gelman split-Rhat across (n_chains, n_draws, ndim) independent chains."""
    n_c, n_d, ndim = chains_2d.shape
    m = n_d // 2
    halves = np.concatenate([chains_2d[:, :m, :], chains_2d[:, m : 2 * m, :]], axis=0)
    means = np.mean(halves, axis=1)
    vars_c = np.var(halves, axis=1, ddof=1)
    W = np.mean(vars_c, axis=0)
    B = m * np.var(means, axis=0, ddof=1)
    # Handle exactly constant coordinates (e.g. if all chains identical) gracefully
    rhat = np.ones(ndim, dtype=np.float64)
    nz = W > 1e-30
    var_hat = ((m - 1.0) / m) * W[nz] + B[nz] / m
    rhat[nz] = np.sqrt(var_hat / W[nz])
    return rhat


def _autocorr_time_1d(x: np.ndarray) -> float:
    """Integrated autocorrelation time with Geyer positive-pair truncation."""
    n = len(x)
    xc = x - np.mean(x)
    var = float(np.var(xc))
    if var <= 1e-30:
        return 1.0
    max_lag = min(n // 4, 2000)
    f = np.fft.rfft(xc, n=2 * n)
    acf = np.fft.irfft(f * np.conjugate(f))[:max_lag]
    acf /= max(acf[0], 1e-30)
    tau = 1.0
    for lag in range(1, max_lag - 1, 2):
        pair = float(acf[lag] + acf[lag + 1])
        if pair <= 0.0:
            break
        tau += 2.0 * pair
    return max(1.0, tau)


def _run_one_amh_chain(task: tuple) -> dict[str, Any]:
    mode, chain_id, seed, n_steps, burn = task
    sh = _SH
    cosmo_2d = sh["cosmo_2d"]
    ds = sh["ds"]
    scv = sh["scv"]
    dal_obs = sh["dal_obs"]
    zc = sh["zc"]
    b_target = sh["b_target"]
    b_sig_tot = sh["b_sig_tot"]
    init_seeds = sh["init_seeds"][mode]

    fit_dm = mode == "joint_dmlim"
    use_cl = mode in ("joint", "joint_dmlim")
    lo = np.array([-0.30, NS, -3.5, -0.2, 8.5, 0.15, -3.0, -1.0] + ([-1.5] if fit_dm else []), dtype=np.float64)
    hi = np.array([1.30, 2.80, 0.5, 1.2, 10.8, 1.20, 3.0, 0.0] + ([0.3] if fit_dm else []), dtype=np.float64)
    ndim = len(lo)

    def log_prob(x: np.ndarray) -> float:
        if np.any(x <= lo) or np.any(x >= hi):
            return -np.inf
        lk, ms = float(x[0]), float(x[1])
        uv_h, dal_t = cosmo_2d.eval_tables(lk, ms)
        th = x[2:8]
        dm_s = float(x[8]) if fit_dm else 0.0
        phi_p, b_p = eval_forward_fast(ds, dal_obs, zc, uv_h, dal_t, th, fix_fduty_one=False, muv_lim_shift=dm_s)
        rw = whiten_split_normal_cv(ds, phi_p, ds["phi"], scv)
        chi2 = float(np.dot(rw, rw))
        if use_cl:
            chi2 += float(np.sum(((b_p - b_target) / b_sig_tot) ** 2))
        chi2 += ((float(x[5]) - 0.55) / 0.25) ** 2 + (float(x[6]) / 1.5) ** 2
        if fit_dm:
            chi2 += ((dm_s + 0.5) / 0.4) ** 2
        return -0.5 * chi2

    rng = np.random.default_rng(seed)
    # Overdispersed initialization across distinct allowed regions of the 16 conditional MLEs
    anchor_indices = [0, 5, 10, 14]
    base = init_seeds[anchor_indices[chain_id % len(anchor_indices)]].copy()
    init_jit = np.array([0.05, 0.05, 0.05, 0.03, 0.06, 0.03, 0.10, 0.04] + ([0.05] if fit_dm else []), dtype=np.float64)
    cur = np.clip(base + rng.normal(0.0, init_jit), lo + 1e-3, hi - 1e-3)
    cur_lp = log_prob(cur)

    diag0 = np.array([0.25, 0.20, 0.35, 0.15, 0.25, 0.15, 0.35, 0.15] + ([0.20] if fit_dm else []), dtype=np.float64)
    c_mat = np.diag(diag0**2)
    scale_mult = 1.0
    opt = (2.38**2) / float(ndim)
    L_full = scale_mult * np.linalg.cholesky(opt * c_mat)
    L_sub = scale_mult * np.linalg.cholesky((2.38**2 / float(ndim - 1)) * c_mat[1:, 1:])

    chain = np.empty((n_steps, ndim), dtype=np.float64)
    acc_win = 0
    acc_prod = 0
    adapt_end = min(burn - 2000, int(0.9 * burn))

    for step in range(n_steps):
        if rng.random() < 0.85:
            prop = cur + L_full @ rng.normal(size=ndim)
        else:
            # Strictly symmetric jump in kp across entire prior width + local astro sub-step
            prop = cur.copy()
            prop[0] = rng.uniform(lo[0], hi[0])
            prop[1:] = cur[1:] + 0.5 * (L_sub @ rng.normal(size=ndim - 1))

        lp_prop = log_prob(prop)
        if np.isfinite(lp_prop) and math.log(rng.random()) < (lp_prop - cur_lp):
            cur = prop
            cur_lp = lp_prop
            acc_win += 1
            if step >= burn:
                acc_prod += 1
        chain[step] = cur

        # Adaptive covariance tuning strictly confined to step < adapt_end (< burn)
        if step < adapt_end and step >= 1500 and (step + 1) % 500 == 0:
            win_rate = acc_win / 500.0
            acc_win = 0
            scale_mult = float(np.clip(scale_mult * math.exp(0.6 * (win_rate - 0.25)), 0.15, 3.5))
            hist = chain[max(500, step - 10000) : step + 1]
            emp_cov = np.cov(hist, rowvar=False) + 1e-6 * np.eye(ndim)
            L_full = scale_mult * np.linalg.cholesky(opt * emp_cov)
            L_sub = scale_mult * np.linalg.cholesky((2.38**2 / float(ndim - 1)) * (emp_cov[1:, 1:] + 1e-6 * np.eye(ndim - 1)))
        elif step >= adapt_end and (step + 1) % 500 == 0:
            acc_win = 0

    post = chain[burn:]  # frozen proposal detailed-balance production draws
    return {
        "mode": mode,
        "chain_id": chain_id,
        "acc_prod": acc_prod / float(n_steps - burn),
        "post": post,
    }


def _eval_log10_pmk_trace(spec_eval: SpectrumEvaluator, lk_arr: np.ndarray, ms_arr: np.ndarray) -> np.ndarray:
    """Evaluate log10 P_m(k, z=0) at K_PROBE_HMPC for every sample in (n_draws,)."""
    out = np.empty((len(lk_arr), len(K_PROBE_HMPC)), dtype=np.float64)
    p_base_log10 = np.interp(np.log(K_PROBE_HMPC), spec_eval.ln_k, np.log10(spec_eval.p_pl_h3))
    for i in range(len(lk_arr)):
        kp = 10.0 ** float(lk_arr[i])
        ms = float(ms_arr[i])
        vals = p_base_log10.copy()
        if abs(ms - NS) > 1e-9:
            msk = K_PROBE_HMPC > kp
            if np.any(msk):
                vals[msk] += (ms - NS) * np.log10(K_PROBE_HMPC[msk] / kp)
        out[i] = vals
    return out


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-json", type=Path, required=True)
    ap.add_argument("--uvlf-json", type=Path, required=True)
    ap.add_argument("--pl-pk", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-chains", type=int, default=4)
    ap.add_argument("--n-steps", type=int, default=80000)
    ap.add_argument("--burn", type=int, default=20000)
    ap.add_argument("--n-keep", type=int, default=6000)
    args = ap.parse_args()

    d = json.loads(args.results_json.read_text(encoding="utf-8"))
    hmf_c = d["gravitycu_calibration"]["hmf_cal"]["coef"]
    bias_c = d["gravitycu_calibration"]["bias_cal"]["coef"]

    k_h_pl, p_h3_pl = load_pl_spectrum(args.pl_pk)
    spec_eval = SpectrumEvaluator(k_h_pl, p_h3_pl)
    ds = build_uvlf_dataset(args.uvlf_json)
    scv = compute_block_cv_frac(ds, spec_eval)
    zc = precompute_z_cache(ds, DALMASSO24_TABLE1)
    cosmo_2d = Grid2DCosmoTable(spec_eval, ds["unique_z"], [r["z_mean"] for r in DALMASSO24_TABLE1], hmf_c, bias_c)

    b_obs_p18 = np.array([r["b_obs"] * (0.828 / SIGMA8_PL) for r in DALMASSO24_TABLE1], dtype=np.float64)
    b_err_p18 = np.array([r["b_err"] * (0.828 / SIGMA8_PL) for r in DALMASSO24_TABLE1], dtype=np.float64)
    b_sig_tot = np.sqrt(b_err_p18**2 + (0.05 * b_obs_p18) ** 2)

    seed_pts = [(lk, ms) for lk in (-0.2, 0.1, 0.5, 0.9) for ms in (1.05, 1.45, 1.85, 2.25)]
    init_seeds: dict[str, list[np.ndarray]] = {"lf_only": [], "joint": [], "joint_dmlim": []}
    for lk, ms in seed_pts:
        uv_h, dal_t = cosmo_2d.eval_tables(lk, ms)
        r_lf = fit_profile_fast(ds, scv, DALMASSO24_TABLE1, zc, uv_h, dal_t, b_obs_p18, b_sig_tot, use_lf=True, use_clust=False, fix_fduty_one=False, max_nfev=65)
        r_jt = fit_profile_fast(ds, scv, DALMASSO24_TABLE1, zc, uv_h, dal_t, b_obs_p18, b_sig_tot, use_lf=True, use_clust=True, fix_fduty_one=False, max_nfev=65)
        r_dm = fit_profile_fast(ds, scv, DALMASSO24_TABLE1, zc, uv_h, dal_t, b_obs_p18, b_sig_tot, use_lf=True, use_clust=True, fix_fduty_one=False, fit_dmlim=True, max_nfev=65)
        init_seeds["lf_only"].append(np.r_[lk, ms, np.asarray(r_lf["theta"])])
        init_seeds["joint"].append(np.r_[lk, ms, np.asarray(r_jt["theta"])])
        init_seeds["joint_dmlim"].append(np.r_[lk, ms, np.asarray(r_dm["theta"])])
    print(f"[AMH-MCMC] Initialized {len(seed_pts)} overdispersed MLE anchors ({time.time()-t0:.1f}s).", flush=True)

    sh = {
        "cosmo_2d": cosmo_2d, "ds": ds, "scv": scv, "dal_obs": DALMASSO24_TABLE1,
        "zc": zc, "b_target": b_obs_p18, "b_sig_tot": b_sig_tot, "init_seeds": init_seeds,
    }

    tasks = []
    for mi, mode in enumerate(("lf_only", "joint", "joint_dmlim")):
        for ci in range(args.n_chains):
            tasks.append((mode, ci, 2026 * (mi + 1) + 97 * ci, args.n_steps, args.burn))

    with ProcessPoolExecutor(max_workers=min(len(tasks), 12), initializer=_init_worker, initargs=(sh,)) as ex:
        res = list(ex.map(_run_one_amh_chain, tasks))

    rng = np.random.default_rng(20261206)
    chains_out: dict[str, np.ndarray] = {}
    mcmc_summary: dict[str, Any] = {}

    for mode in ("lf_only", "joint", "joint_dmlim"):
        m_res = [r for r in res if r["mode"] == mode]
        chains_3d = np.stack([r["post"] for r in m_res], axis=0)  # (n_chains, n_post, ndim)
        rhat = _split_rhat_chains(chains_3d)
        pmk_3d = np.stack([_eval_log10_pmk_trace(spec_eval, r["post"][:, 0], r["post"][:, 1]) for r in m_res], axis=0)
        rhat_pmk = _split_rhat_chains(pmk_3d)
        taus = [float(np.mean([_autocorr_time_1d(r["post"][:, j]) for r in m_res])) for j in range(chains_3d.shape[2])]
        ess = [float(chains_3d.shape[0] * chains_3d.shape[1] / t) for t in taus]

        flat_all = np.vstack([r["post"] for r in m_res])
        stride = max(1, flat_all.shape[0] // args.n_keep)
        kept = flat_all[::stride][: args.n_keep].copy()
        chains_out[mode] = kept
        acc_mean = float(np.mean([r["acc_prod"] for r in m_res]))
        mcmc_summary[mode] = {
            "mode": mode,
            "sampler": "frozen_covariance_adaptive_rwmh",
            "n_independent_chains": args.n_chains,
            "n_steps_per_chain": args.n_steps,
            "burn_per_chain": args.burn,
            "total_prod_draws": int(flat_all.shape[0]),
            "n_retained": int(kept.shape[0]),
            "acc_frac": round(acc_mean, 4),
            "rhat_max": round(float(np.max(rhat)), 4),
            "rhat_by_param": [round(float(x), 4) for x in rhat],
            "rhat_pmk_max": round(float(np.max(rhat_pmk)), 4),
            "rhat_pmk_at_k05_1_2_5_10": [round(float(x), 4) for x in rhat_pmk],
            "tau_int_by_param": [round(float(x), 1) for x in taus],
            "ess_by_param": [int(round(x)) for x in ess],
            "q16": [round(float(x), 4) for x in np.quantile(kept, 0.16, axis=0)],
            "q50": [round(float(x), 4) for x in np.median(kept, axis=0)],
            "q84": [round(float(x), 4) for x in np.quantile(kept, 0.84, axis=0)],
        }
        print(
            f"[AMH-MCMC] {mode}: acc={acc_mean:.3f} | rhat_param_max={np.max(rhat):.4f} "
            f"| rhat_pmk_max={np.max(rhat_pmk):.4f} | min_ESS={min(ess):.0f}",
            flush=True,
        )
        assert float(np.max(rhat)) <= 1.05, f"{mode} param Rhat={np.max(rhat):.4f} > 1.05!"
        assert float(np.max(rhat_pmk)) <= 1.05, f"{mode} P_m(k) Rhat={np.max(rhat_pmk):.4f} > 1.05!"

    np.savez_compressed(
        args.out_dir / "issue345_mcmc_chains.npz",
        lf_only=chains_out["lf_only"],
        joint=chains_out["joint"],
        joint_dmlim=chains_out["joint_dmlim"],
        param_names=np.array(["log10_kp", "ms", "eta_star", "alpha_star", "log10_Mturn", "sigma_uv", "gamma_z", "log10_fduty", "dm_lim"]),
    )
    d["mcmc_summary"] = mcmc_summary
    args.results_json.write_text(json.dumps(d, indent=2), encoding="utf-8")
    print(f"[AMH-MCMC] CONVERGED & SAVED ALL 3 ENSEMBLES in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
