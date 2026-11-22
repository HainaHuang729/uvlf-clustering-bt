"""Refine ext_z6to125 & ext_blockcv_zevol MCMC via parallel DE+Stretch ensembles and update clustering."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import numpy as np

import datasets as ds_mod
import model as v1
import physics_v2 as p2
import run_grids_and_mcmc as rgm

HERE = Path(__file__).resolve().parent

_SHARED: dict[str, Any] = {}


def _run_one_ensemble(args: tuple[str, int, int, np.ndarray | None, np.ndarray | None]) -> dict[str, Any]:
    """Run (or continue) a single 32-walker ensemble with symmetric Stretch + DE + Mode-Hop moves."""
    chain_name, ens_idx, n_prod, init_pos, init_logp = args
    spec = _SHARED["specs"][chain_name]
    ds = spec["ds"]
    sig_prior = spec["sig_prior"]
    gam_prior = spec["gam_prior"]
    dust_mode = spec["dust_mode"]
    asym_errors = spec["asym_errors"]
    sigma_cv_frac = spec["sigma_cv_frac"]
    seed_center = spec["seed_center"]
    z_idx_list = spec["z_idx_list"]
    hmf_tbl = _SHARED["hmf_tbl"]

    n_w = 32
    half_w = n_w // 2
    a_stretch = 1.8
    ndim = 7 if gam_prior is not None else 6
    lo = np.array([np.log10(0.5), 0.5, -3.5, -0.4, 8.0, 0.05] + ([-3.5] if gam_prior is not None else []), dtype=float)
    hi = np.array([np.log10(30.0), 4.0, 0.5, 1.0, 11.0, 1.20] + ([3.5] if gam_prior is not None else []), dtype=float)
    gamma_de = 2.38 / np.sqrt(2.0 * ndim)

    is_extension = init_pos is not None and init_logp is not None
    seed_salt = 10000 if is_extension else 0
    rng = np.random.default_rng(spec["seed_int"] + 997 * ens_idx + seed_salt)

    if is_extension:
        pos = init_pos.copy()
        logp = init_logp.copy()
    else:
        pos = np.empty((n_w, ndim), dtype=float)
        for k in range(n_w):
            if k < 16:
                cand = seed_center + rng.normal(
                    scale=[0.45, 0.35, 0.25, 0.15, 0.40, 0.15] + ([0.4] if gam_prior else [])
                )
            else:
                cand = np.r_[
                    rng.uniform(lo[0] + 0.02, hi[0] - 0.02),
                    rng.uniform(0.65, 3.80),
                    seed_center[2] + rng.normal(scale=0.35),
                    rng.uniform(0.05, 0.85),
                    rng.uniform(8.2, 10.6),
                    np.clip(rng.normal(sig_prior[0], sig_prior[1]), 0.15, 1.05),
                    ([rng.normal(0.0, 0.8)] if gam_prior else []),
                ]
            pos[k] = np.clip(cand, lo + 1e-3, hi - 1e-3)
        logp = rgm._vectorized_log_prob(
            pos,
            hmf_tbl=hmf_tbl,
            ds=ds,
            z_idx_list=z_idx_list,
            lo=lo,
            hi=hi,
            sig_prior=sig_prior,
            gam_prior=gam_prior,
            dust_mode=dust_mode,
            asym_errors=asym_errors,
            sigma_cv_frac=sigma_cv_frac,
        )

    def step_loop(n_steps: int, record: bool) -> tuple[np.ndarray | None, float]:
        nonlocal pos, logp
        trace = np.empty((n_steps, n_w, ndim), dtype=float) if record else None
        acc_count = 0
        tot_props = 0
        for st in range(n_steps):
            for s_half in (0, 1):
                idx_a = slice(0, half_w) if s_half == 0 else slice(half_w, n_w)
                idx_c = slice(half_w, n_w) if s_half == 0 else slice(0, half_w)
                xa = pos[idx_a]
                xc_pool = pos[idx_c]

                # Select move type uniformly independent of current state -> preserves detailed balance
                u_mv = rng.random()
                if u_mv < 0.50:
                    partners = rng.integers(0, half_w, size=half_w)
                    xc = xc_pool[partners]
                    zz = ((a_stretch - 1.0) * rng.random(half_w) + 1.0) ** 2 / a_stretch
                    prop = xc + zz[:, None] * (xa - xc)
                    jac = (ndim - 1) * np.log(zz)
                else:
                    g = gamma_de if u_mv < 0.90 else 1.0
                    r1 = rng.integers(0, half_w, size=half_w)
                    r2 = (r1 + rng.integers(1, half_w, size=half_w)) % half_w
                    prop = xa + g * (xc_pool[r1] - xc_pool[r2]) + rng.normal(0.0, 1e-5, size=xa.shape)
                    jac = np.zeros(half_w, dtype=float)

                lp_prop = rgm._vectorized_log_prob(
                    prop,
                    hmf_tbl=hmf_tbl,
                    ds=ds,
                    z_idx_list=z_idx_list,
                    lo=lo,
                    hi=hi,
                    sig_prior=sig_prior,
                    gam_prior=gam_prior,
                    dust_mode=dust_mode,
                    asym_errors=asym_errors,
                    sigma_cv_frac=sigma_cv_frac,
                )
                accept = np.log(rng.random(half_w)) < (jac + lp_prop - logp[idx_a])
                pos[idx_a] = np.where(accept[:, None], prop, xa)
                logp[idx_a] = np.where(accept, lp_prop, logp[idx_a])
                acc_count += int(np.sum(accept))
                tot_props += half_w
            if record and trace is not None:
                trace[st] = pos
        return trace, acc_count / max(tot_props, 1)

    t0 = time.time()
    burn_acc = 0.0
    if not is_extension:
        _, burn_acc = step_loop(2000, record=False)
    prod_trace, acc_frac = step_loop(n_prod, record=True)
    assert prod_trace is not None
    return {
        "chain_name": chain_name,
        "ens_idx": ens_idx,
        "trace": prod_trace,
        "final_pos": pos,
        "final_logp": logp,
        "burnin_acc": float(burn_acc),
        "acc_frac": float(acc_frac),
        "elapsed_s": time.time() - t0,
    }


def _summarize_chain(
    chain_name: str,
    ds_name: str,
    traces_2: np.ndarray,
    burn_acc: float,
    acc_frac: float,
    has_gamma: bool,
) -> dict[str, Any]:
    """Compute convergence stats, quantiles, conditional 95% limits, and save thinned NPZ."""
    ndim = 7 if has_gamma else 6
    param_names = ["log10_kp", "ms", "eta_star", "alpha_star", "M_turn", "sigma_uv"] + (["gamma_z"] if has_gamma else [])
    lo0, hi0 = np.log10(0.5), np.log10(30.0)
    lo1, hi1 = 0.5, 4.0

    n_steps = int(traces_2.shape[1])
    rhats = [rgm._rank_normalized_rhat(traces_2[:, :, :, d]) for d in range(ndim)]
    pooled_steps = np.concatenate([traces_2[0], traces_2[1]], axis=1)  # (n_steps, 64, ndim)
    taus, ess_list = [], []
    for d in range(ndim):
        t_d, e_d = rgm._sokal_tau_and_ess(pooled_steps[:, :, d])
        taus.append(t_d)
        ess_list.append(e_d)

    flat = traces_2.reshape(-1, ndim)
    thin_rng = np.random.default_rng(20261122)
    thin_idx = np.sort(thin_rng.choice(len(flat), size=min(140000, len(flat)), replace=False))
    samples_thin = flat[thin_idx]
    np.savez_compressed(HERE / f"mcmc_{chain_name}.npz", samples=samples_thin, param_names=np.array(param_names))

    param_stats = {}
    for d, pn in enumerate(param_names):
        q16, q50, q84 = np.percentile(flat[:, d], [16, 50, 84])
        param_stats[pn] = {
            "q16": float(q16),
            "q50": float(q50),
            "q84": float(q84),
            "rhat": float(rhats[d]),
            "tau_int": float(taus[d]),
            "ess": float(ess_list[d]),
        }

    kp_samples = 10.0 ** flat[:, 0]
    ms_samples = flat[:, 1]
    cond_ms95 = {}
    for kp_lm in rgm.LANDMARK_KPS:
        dlog_kp = np.abs(np.log10(kp_samples / kp_lm))
        in_win = dlog_kp <= 0.12
        in_blue = in_win & (ms_samples >= p2.NS)
        in_narrow = dlog_kp <= 0.05
        rec_c: dict[str, Any] = {"n": int(np.sum(in_win)), "n_blue": int(np.sum(in_blue)), "n_narrow": int(np.sum(in_narrow))}
        if np.sum(in_win) >= 100:
            q68, q95 = np.percentile(ms_samples[in_win], [68.0, 95.0])
            rec_c["ms_68"] = float(q68)
            rec_c["ms_95"] = float(q95)
        else:
            rec_c["ms_68"] = None
            rec_c["ms_95"] = None
        if np.sum(in_blue) >= 100:
            qb68, qb95 = np.percentile(ms_samples[in_blue], [68.0, 95.0])
            rec_c["ms_68_blue"] = float(qb68)
            rec_c["ms_95_blue"] = float(qb95)
        else:
            rec_c["ms_68_blue"] = None
            rec_c["ms_95_blue"] = None
        if np.sum(in_narrow) >= 100:
            rec_c["ms_95_narrow"] = float(np.percentile(ms_samples[in_narrow], 95.0))
        else:
            rec_c["ms_95_narrow"] = None
        cond_ms95[str(kp_lm)] = rec_c

    lkp_bins = np.linspace(lo0, hi0, 25)
    ms_bins = np.linspace(lo1, hi1, 25)
    hist2d, _, _ = np.histogram2d(flat[:, 0], ms_samples, bins=(lkp_bins, ms_bins))
    h_thin, _, _ = np.histogram2d(samples_thin[:, 0], samples_thin[:, 1], bins=(lkp_bins, ms_bins))
    thin_l1 = float(np.sum(np.abs(hist2d / hist2d.sum() - h_thin / h_thin.sum())))
    assert thin_l1 < 0.05, f"Thinned histogram L1 drift too large for {chain_name}: {thin_l1:.4f}"
    h_sort = np.sort(hist2d.ravel())[::-1]
    cdf = np.cumsum(h_sort) / np.sum(h_sort)
    lvl68 = float(h_sort[np.searchsorted(cdf, 0.6827)])
    lvl95 = float(h_sort[np.searchsorted(cdf, 0.9545)])

    return {
        "name": chain_name,
        "dataset": ds_name,
        "n_steps": n_steps,
        "n_walkers_total": 64,
        "n_samples_total": int(len(flat)),
        "burnin_acc": float(burn_acc),
        "acceptance_fraction": float(acc_frac),
        "max_rhat": float(max(rhats)),
        "min_ess": float(min(ess_list)),
        "max_tau": float(max(taus)),
        "min_nsteps_over_tau": float(n_steps / max(taus)),
        "param_stats": param_stats,
        "cond_ms95_by_kp": cond_ms95,
        "hist2d": {"lkp_edges": lkp_bins.tolist(), "ms_edges": ms_bins.tolist(), "counts": hist2d.tolist(), "lvl68": lvl68, "lvl95": lvl95, "thin_l1": thin_l1},
        "samples_thin": samples_thin,
    }


def main() -> None:
    t0_all = time.time()
    dsext = ds_mod.build_uvlf_ext_b21_d24()
    cv_ext = p2.compute_survey_cv_template(dsext)["sigma_cv_frac"]
    z_list = dsext["unique_z"]
    growth_map = {zv: v1.growth_factor(zv, om0=p2.OM0) for zv in z_list}

    # Build uniform 41x36 despali16_soapcal log-HMF table across uvlf_ext redshifts
    kp_dense = np.geomspace(0.5, 30.0, 41)
    ms_dense = np.linspace(0.5, 4.0, 36)
    lkp_dense = np.log10(kp_dense)
    log_tbl = np.empty((len(kp_dense), len(ms_dense), len(z_list), len(p2.M_GRID)), dtype=float)
    tasks = [(i, j, float(kp), float(ms)) for i, kp in enumerate(kp_dense) for j, ms in enumerate(ms_dense)]
    with ProcessPoolExecutor(
        max_workers=8, mp_context=mp.get_context("fork"), initializer=rgm._init_hmf_worker, initargs=(z_list, growth_map)
    ) as pool:
        for i, j, payload in pool.map(rgm._hmf_worker, tasks, chunksize=24):
            for iz, zv in enumerate(z_list):
                log_tbl[i, j, iz, :] = payload["hmfs"]["despali16_soapcal"][zv][1]

    hmf_tbl = {"kp": kp_dense, "log10_kp": lkp_dense, "ms": ms_dense, "z_list": z_list, "log_tbl": log_tbl}
    z_idx_ext = list(range(len(z_list)))

    # Assert exact node reproduction and vec-vs-scalar parity
    i_t, j_t = 12, 14
    lo_t = np.array([np.log10(0.5), 0.5, -3.5, -0.4, 8.0, 0.05, -3.5])
    hi_t = np.array([np.log10(30.0), 4.0, 0.5, 1.0, 11.0, 1.20, 3.5])
    th_test = np.array([[lkp_dense[i_t], ms_dense[j_t], -1.4, 0.50, 9.3, 0.65, 0.1]])
    lp_vec = float(
        rgm._vectorized_log_prob(
            th_test, hmf_tbl=hmf_tbl, ds=dsext, z_idx_list=z_idx_ext, lo=lo_t, hi=hi_t,
            sig_prior=(0.55, 0.20), gam_prior=(0.0, 1.5), dust_mode="smc", asym_errors=True, sigma_cv_frac=cv_ext
        )[0]
    )
    hmf_sc = {zv: (np.exp(log_tbl[i_t, j_t, iz]), log_tbl[i_t, j_t, iz]) for iz, zv in enumerate(z_list)}
    pred_s = p2.predict_dataset_lf(dsext, hmf_sc, -1.4, 0.50, 9.3, sigma_uv=0.65, gamma_z=0.1, dust_mode="smc")
    chi2_s, _, _ = p2.compute_chi2_and_whiten_residuals(dsext, pred_s, asym_errors=True, sigma_cv_frac=cv_ext)
    chi2_s += ((0.65 - 0.55) / 0.20) ** 2 + ((0.1 - 0.0) / 1.5) ** 2
    assert abs(-2.0 * lp_vec - chi2_s) < 1e-10
    print(f"[Refine MCMC Setup] Table built in {time.time() - t0_all:.1f}s, |vec-scalar|={abs(-2.0*lp_vec - chi2_s):.2e}", flush=True)

    _SHARED["hmf_tbl"] = hmf_tbl
    _SHARED["specs"] = {
        "ext_z6to125": {
            "ds": dsext,
            "sig_prior": (0.55, 0.20),
            "gam_prior": None,
            "dust_mode": "smc",
            "asym_errors": True,
            "sigma_cv_frac": None,
            "seed_center": np.array([np.log10(5.0), 3.60, -1.17, 0.46, 10.45, 0.93]),
            "seed_int": 202601,
            "z_idx_list": z_idx_ext,
        },
        "ext_blockcv_zevol": {
            "ds": dsext,
            "sig_prior": (0.55, 0.20),
            "gam_prior": (0.0, 1.5),
            "dust_mode": "smc",
            "asym_errors": True,
            "sigma_cv_frac": cv_ext,
            "seed_center": np.array([np.log10(2.0), 1.60, -1.25, 0.42, 9.60, 0.70, 0.10]),
            "seed_int": 202602,
            "z_idx_list": z_idx_ext,
        },
    }

    # Phase 1: Run all 4 independent ensembles in parallel for 8,000 production steps after 2,000 burn-in
    jobs = [
        ("ext_z6to125", 0, 8000, None, None),
        ("ext_z6to125", 1, 8000, None, None),
        ("ext_blockcv_zevol", 0, 8000, None, None),
        ("ext_blockcv_zevol", 1, 8000, None, None),
    ]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("fork")) as pool:
        results = list(pool.map(_run_one_ensemble, jobs))

    by_chain: dict[str, list[dict[str, Any]]] = {"ext_z6to125": [], "ext_blockcv_zevol": []}
    for r in results:
        by_chain[r["chain_name"]].append(r)

    ext_jobs = []
    summaries = {}
    for cname in ("ext_z6to125", "ext_blockcv_zevol"):
        e0, e1 = sorted(by_chain[cname], key=lambda d: d["ens_idx"])
        tr2 = np.stack([e0["trace"], e1["trace"]], axis=0)
        b_acc = 0.5 * (e0["burnin_acc"] + e1["burnin_acc"])
        a_frac = 0.5 * (e0["acc_frac"] + e1["acc_frac"])
        s = _summarize_chain(cname, "uvlf_ext_b21_d24", tr2, b_acc, a_frac, has_gamma=(cname == "ext_blockcv_zevol"))
        summaries[cname] = (s, e0, e1, tr2)
        print(
            f"[8000-step Check] {cname:18s} acc={a_frac:.3f} max_Rhat={s['max_rhat']:.4f} "
            f"min_ESS={s['min_ess']:.0f} n_steps/max_tau={s['min_nsteps_over_tau']:.1f} "
            f"({max(e0['elapsed_s'], e1['elapsed_s']):.1f}s)",
            flush=True,
        )
        if s["max_rhat"] >= 1.02 or s["min_ess"] < 500.0 or s["min_nsteps_over_tau"] < 10.0:
            print(f"  -> Queuing +4000 step extension for {cname}...", flush=True)
            ext_jobs.append((cname, 0, 4000, e0["final_pos"], e0["final_logp"]))
            ext_jobs.append((cname, 1, 4000, e1["final_pos"], e1["final_logp"]))

    if ext_jobs:
        with ProcessPoolExecutor(max_workers=len(ext_jobs), mp_context=mp.get_context("fork")) as pool:
            ext_results = list(pool.map(_run_one_ensemble, ext_jobs))
        ext_map: dict[str, list[dict[str, Any]]] = {}
        for r in ext_results:
            ext_map.setdefault(r["chain_name"], []).append(r)
        for cname, er_list in ext_map.items():
            s_old, e0, e1, tr2_old = summaries[cname]
            n0, n1 = sorted(er_list, key=lambda d: d["ens_idx"])
            tr2_new = np.concatenate([tr2_old, np.stack([n0["trace"], n1["trace"]], axis=0)], axis=1)
            a_frac = (8000.0 * s_old["acceptance_fraction"] + 4000.0 * 0.5 * (n0["acc_frac"] + n1["acc_frac"])) / 12000.0
            s_new = _summarize_chain(cname, "uvlf_ext_b21_d24", tr2_new, s_old["burnin_acc"], a_frac, has_gamma=(cname == "ext_blockcv_zevol"))
            summaries[cname] = (s_new, e0, e1, tr2_new)
            print(
                f"[12000-step Check] {cname:17s} acc={a_frac:.3f} max_Rhat={s_new['max_rhat']:.4f} "
                f"min_ESS={s_new['min_ess']:.0f} n_steps/max_tau={s_new['min_nsteps_over_tau']:.1f}",
                flush=True,
            )

    # Merge into existing mcmc_summary.json keeping 34pt_v2 & hmf_interp_max_dchi2
    mcmc_summary = json.loads((HERE / "mcmc_summary.json").read_text())
    s34 = mcmc_summary["34pt_v2"]
    max_tau_34 = max(v["tau_int"] for v in s34["param_stats"].values())
    s34["max_tau"] = float(max_tau_34)
    s34["min_nsteps_over_tau"] = float(s34["n_steps"] / max_tau_34)

    for cname in ("ext_z6to125", "ext_blockcv_zevol"):
        s_final = summaries[cname][0]
        mcmc_summary[cname] = {k: v for k, v in s_final.items() if k != "samples_thin"}

    # Strict acceptance assertions across all 3 chains
    for cname in ("34pt_v2", "ext_z6to125", "ext_blockcv_zevol"):
        sc = mcmc_summary[cname]
        assert sc["max_rhat"] < 1.02, f"{cname} max_rhat={sc['max_rhat']} >= 1.02"
        assert sc["min_ess"] >= 400.0, f"{cname} min_ess={sc['min_ess']} < 400"
        assert sc["min_nsteps_over_tau"] >= 10.0, f"{cname} n_steps/max_tau={sc['min_nsteps_over_tau']} < 10"

    (HERE / "mcmc_summary.json").write_text(json.dumps(mcmc_summary, indent=2))
    print("[MCMC Gate] ALL 3 CHAINS PASSED max_Rhat < 1.02, min_ESS >= 400, n_steps/max_tau >= 10!", flush=True)

    # Recompute clustering_predictions using updated MCMC posterior samples
    mcmc_for_cl = {
        "34pt_v2": {"samples_thin": np.load(HERE / "mcmc_34pt_v2.npz")["samples"]},
        "ext_z6to125": {"samples_thin": summaries["ext_z6to125"][0]["samples_thin"]},
        "ext_blockcv_zevol": {"samples_thin": summaries["ext_blockcv_zevol"][0]["samples_thin"]},
    }
    dust_map = {"34pt_v2": "none", "ext_z6to125": "smc", "ext_blockcv_zevol": "smc"}
    cl_summary = rgm.compute_clustering_predictions(mcmc_for_cl, dust_map)
    for cname, rows in cl_summary["posteriors"].items():
        for r in rows:
            assert np.isfinite(r["b_pred_q50"]) and r["b_pred_q50"] > 0.0
            assert np.isfinite(r["Aw_lin_q50"]) and r["Aw_lin_q50"] > 0.0
    print(f"[Refine Complete] Total wall time = {time.time() - t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
