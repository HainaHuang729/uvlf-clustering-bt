"""Long-chain HMF calibration nuisance marginalization (Item 9, fast vectorized edition).

Removes the 18,000-step cap of run_trackd_closure_extensions.py and runs
4 concurrent workers (2 ensembles x 2 HMF nuisance modes) in incremental
10,000-step chunks up to 80,000 steps until BOTH achieve:
  - max_rhat <= 1.010
  - min_nsteps_over_tau >= 50.0
Writes results/hmf_marg_longchain_20261201.json.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAPER_ROOT = ROOT.parent
RESULTS = ROOT / "results"
V1_DIR = PAPER_ROOT / "output/lf-kpms-As-z6to10-20261120"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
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
import run_grids_and_mcmc as rgm  # noqa: E402
import run_trackd_data_expansions as rde  # noqa: E402

_DLN = np.diff(p2.LN_M_GRID)
_DLNM_W = np.empty(len(p2.LN_M_GRID), dtype=float)
_DLNM_W[0] = 0.5 * _DLN[0]
_DLNM_W[-1] = 0.5 * _DLN[-1]
_DLNM_W[1:-1] = 0.5 * (_DLN[:-1] + _DLN[1:])
_M_OVER_1E10 = p2.M_GRID / 1e10
_OB_OM_K = (p2.OB0 / p2.OM0) / p2.KAPPA_UV

_FAST_CTX: dict[str, Any] = {}


def build_fast_hmf_context() -> dict[str, Any]:
    tbl = rde.build_or_load_allz_table()
    recs, cv_ext, blks_ext = rde._dsext_to_records_and_cv()
    spec = rde._pack_uvlf_spec(recs, cv_ext, blks_ext, tbl=tbl)
    growth_uv = np.array([tbl["growth_all"][zv] for zv in spec["z_eval_list"]], dtype=float)
    return {
        "tbl": tbl,
        "spec": spec,
        "growth_uv": growth_uv,
    }


def _fast_log_prob_hmf(theta_batch: np.ndarray, mode: str) -> np.ndarray:
    """Exact fast equivalent of rtce._vectorized_log_prob_ext for hmf_const and hmf_c0c1."""
    ctx = _FAST_CTX
    tbl = ctx["tbl"]
    spec = ctx["spec"]
    lo_base = [np.log10(0.5), 0.5, -3.5, -0.4, 8.0, 0.05, -3.5]
    hi_base = [np.log10(30.0), 4.0, 0.5, 1.0, 11.0, 1.20, 3.5]
    if mode == "hmf_const":
        lo = np.array(lo_base + [-0.45], dtype=float)
        hi = np.array(hi_base + [0.65], dtype=float)
    elif mode == "hmf_c0c1":
        lo = np.array(lo_base + [-0.30, -0.25], dtype=float)
        hi = np.array(hi_base + [0.30, 0.25], dtype=float)
    else:
        raise ValueError(mode)

    B = theta_batch.shape[0]
    in_b = np.all((theta_batch > lo[None, :]) & (theta_batch < hi[None, :]), axis=1)
    logp = np.full(B, -np.inf, dtype=float)
    if not np.any(in_b):
        return logp

    tb = theta_batch[in_b]
    M_in = tb.shape[0]
    lkp, ms, eta, astar, mturn, sig_uv, gam_z = (
        tb[:, 0], tb[:, 1], tb[:, 2], tb[:, 3], tb[:, 4], tb[:, 5], tb[:, 6]
    )
    lkp_arr, ms_arr = tbl["log10_kp"], tbl["ms"]
    dn_uv = np.exp(rgm._cubic_interp_log_hmf(spec["log_tbl_uv"], lkp_arr, ms_arr, lkp, ms))

    if mode == "hmf_const":
        delta_h = tb[:, 7]
        dn_uv = dn_uv * (1.0 + delta_h)[:, None, None]
        hmf_prior_chi2 = (delta_h / 0.1056) ** 2
    else:
        dc0, dc1 = tb[:, 7], tb[:, 8]
        sig0 = np.exp(rgm._cubic_interp_log_hmf(tbl["log_sig0_tbl"], lkp_arr, ms_arr, lkp, ms))
        nu_uv = np.clip(p2.DELTA_C / (sig0 * ctx["growth_uv"][None, :, None]), 1.3, 5.5)
        dn_uv = dn_uv * np.exp(dc0[:, None, None] + dc1[:, None, None] * (nu_uv - 2.0))
        hmf_prior_chi2 = (dc0 / 0.06) ** 2 + (dc1 / 0.04) ** 2

    duty_w = np.exp(-(10.0 ** np.clip(mturn[:, None] - p2.LOG10_M_GRID[None, :], -300.0, 300.0))) * _DLNM_W[None, :]
    m_pow = _M_OVER_1E10[None, :] ** astar[:, None]
    f10_base = (10.0 ** eta) * p2.T_STAR_CAP_REF
    inv_sig = 1.0 / sig_uv

    phi_pred = np.empty((M_in, spec["n_pts"]), dtype=float)
    for iz, zm in enumerate(spec["z_meta"]):
        det = zm["det"]
        f10_eff = f10_base * (zm["z1p_7"] ** gam_z)
        f_star = np.minimum(1.0, f10_eff[:, None] * m_pow)
        sfr = f_star * p2.M_GRID[None, :] * (_OB_OM_K * zm["H_yr"] / p2.T_STAR_CAP_REF)
        muv_int = p2.MUV_ZEROPOINT - 2.5 * np.log10(np.maximum(sfr, 1e-300))
        muv_mean = muv_int + np.maximum(0.0, 1.1 * ((zm["beta0"] - 0.14 * (muv_int + 19.5)) + 2.23))
        w_z = dn_uv[:, iz, :] * duty_w

        M_obs_z = det["MUV"]
        W_obs_z = det["width"]
        lo_e = (M_obs_z[None, :, None] - 0.5 * W_obs_z[None, :, None] - muv_mean[:, None, :]) * inv_sig[:, None, None]
        hi_e = lo_e + (W_obs_z[None, :] * inv_sig[:, None])[:, :, None]
        sgn = np.where(lo_e > 0.0, -1.0, 1.0)
        prob = np.abs(ndtr(sgn * hi_e) - ndtr(sgn * lo_e))
        phi_pred[:, det["idx"]] = np.einsum("mjk,mk->mj", prob, w_z) / W_obs_z[None, :]

    r_raw = phi_pred - spec["phi"][None, :]
    sig_stat = np.maximum(np.where(r_raw >= 0.0, spec["sigma_plus"][None, :], spec["sigma_minus"][None, :]), 1e-30)
    chi2 = hmf_prior_chi2.copy()
    for blk in spec["blocks"]:
        idx = blk["idx"]
        s = sig_stat[:, idx]
        rz = r_raw[:, idx]
        zs_m = rz / s
        vz_m = blk["u"] / s
        v2 = np.sum(vz_m ** 2, axis=1)
        dot_vr = np.sum(vz_m * zs_m, axis=1)
        chi2 += np.sum(zs_m ** 2, axis=1) - (dot_vr ** 2) / (1.0 + v2)

    chi2 += ((sig_uv - 0.55) / 0.20) ** 2
    chi2 += (gam_z / 1.50) ** 2
    logp[in_b] = -0.5 * chi2
    return logp


def _hmf_worker(args: tuple[str, str, int, int, np.ndarray | None, np.ndarray | None]) -> tuple[str, int, dict[str, Any]]:
    name, mode, ens_idx, n_steps, init_pos, init_logp = args
    n_w, half_w = 32, 16
    ndim = 8 if mode == "hmf_const" else 9
    base_seed = np.array([np.log10(2.2), 1.6, -1.04, 0.40, 9.52, 0.55, 0.30], dtype=float)
    rng = np.random.default_rng(77001 + 131 * ens_idx + (10000 if init_pos is not None else 0) + (abs(hash(name)) % 997))

    if init_pos is not None and init_logp is not None:
        pos = init_pos.copy()
        logp = init_logp.copy()
    else:
        pos = np.empty((n_w, ndim), dtype=float)
        for k in range(n_w):
            c7 = (
                base_seed + rng.normal(scale=[0.40, 0.35, 0.22, 0.14, 0.35, 0.12, 0.35])
                if k < 16
                else np.array([
                    rng.uniform(np.log10(0.55), np.log10(25.0)),
                    rng.uniform(0.65, 3.70),
                    base_seed[2] + rng.normal(scale=0.30),
                    rng.uniform(0.05, 0.85),
                    rng.uniform(8.2, 10.6),
                    np.clip(rng.normal(0.55, 0.18), 0.15, 1.05),
                    rng.normal(0.0, 0.7),
                ])
            )
            if mode == "hmf_const":
                pos[k] = np.r_[c7, np.clip(rng.normal(0.0, 0.08), -0.35, 0.45)]
            else:
                pos[k] = np.r_[c7, np.clip(rng.normal(0.0, 0.04), -0.20, 0.20), np.clip(rng.normal(0.0, 0.03), -0.15, 0.15)]
        pos[:, 0] = np.clip(pos[:, 0], np.log10(0.51), np.log10(29.5))
        pos[:, 1] = np.clip(pos[:, 1], 0.52, 3.98)
        pos[:, 2] = np.clip(pos[:, 2], -3.45, 0.45)
        pos[:, 3] = np.clip(pos[:, 3], -0.38, 0.98)
        pos[:, 4] = np.clip(pos[:, 4], 8.05, 10.95)
        pos[:, 5] = np.clip(pos[:, 5], 0.06, 1.18)
        pos[:, 6] = np.clip(pos[:, 6], -3.4, 3.4)
        logp = _fast_log_prob_hmf(pos, mode)

    a_stretch = 1.8
    gamma_de = 2.38 / np.sqrt(2.0 * ndim)

    def step_loop(m_steps: int, record: bool) -> np.ndarray | None:
        nonlocal pos, logp
        tr = np.empty((m_steps, n_w, ndim), dtype=float) if record else None
        for st in range(m_steps):
            for sh in (0, 1):
                ia = slice(0, half_w) if sh == 0 else slice(half_w, n_w)
                ic = slice(half_w, n_w) if sh == 0 else slice(0, half_w)
                xa, xcp = pos[ia], pos[ic]
                u = rng.random()
                if u < 0.50:
                    xc = xcp[rng.integers(0, half_w, size=half_w)]
                    zz = ((a_stretch - 1.0) * rng.random(half_w) + 1.0) ** 2 / a_stretch
                    prop = xc + zz[:, None] * (xa - xc)
                    jac = (ndim - 1) * np.log(zz)
                else:
                    g = gamma_de if u < 0.90 else 1.0
                    r1 = rng.integers(0, half_w, size=half_w)
                    r2 = (r1 + rng.integers(1, half_w, size=half_w)) % half_w
                    prop = xa + g * (xcp[r1] - xcp[r2]) + rng.normal(0.0, 1e-5, size=xa.shape)
                    jac = np.zeros(half_w)
                lp = _fast_log_prob_hmf(prop, mode)
                acc = np.log(rng.random(half_w)) < (jac + lp - logp[ia])
                pos[ia] = np.where(acc[:, None], prop, xa)
                logp[ia] = np.where(acc, lp, logp[ia])
            if record and tr is not None:
                tr[st] = pos
        return tr

    if init_pos is None:
        step_loop(2500, record=False)
    trace = step_loop(n_steps, record=True)
    return name, ens_idx, {"trace": trace, "final_pos": pos, "final_logp": logp}


def _stats(tr2: np.ndarray) -> tuple[float, float, float, float]:
    ndim = tr2.shape[3]
    rhats = [rgm._rank_normalized_rhat(tr2[:, :, :, d]) for d in range(ndim)]
    pooled = np.concatenate([tr2[0], tr2[1]], axis=1)
    taus, esss = [], []
    for d in range(ndim):
        td, ed = rgm._sokal_tau_and_ess(pooled[:, :, d])
        taus.append(td)
        esss.append(ed)
    return float(max(rhats)), float(min(esss)), float(max(taus)), float(tr2.shape[1] / max(taus))


def main() -> None:
    t0 = time.time()
    _FAST_CTX.update(build_fast_hmf_context())

    variants = [("hmf_marg_const_10p56", "hmf_const"), ("hmf_marg_c0c1_prior", "hmf_c0c1")]
    mode_map = dict(variants)
    ctx = mp.get_context("fork")
    traces: dict[str, np.ndarray] = {}
    state: dict[str, list[dict[str, Any]]] = {n: [{}, {}] for n, _ in variants}

    init_tasks = [(n, m, e, 20000, None, None) for n, m in variants for e in (0, 1)]
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as pool:
        for n, e, res_o in pool.map(_hmf_worker, init_tasks):
            state[n][e] = res_o
    for n, _ in variants:
        traces[n] = np.stack([state[n][0]["trace"], state[n][1]["trace"]], axis=0)

    stats_map = {n: _stats(traces[n]) for n, _ in variants}
    for n, st in stats_map.items():
        print(f"[{n}] after {traces[n].shape[1]} steps: Rhat={st[0]:.4f}, N/tau={st[3]:.1f}, max_tau={st[2]:.1f}, min_ESS={st[1]:.0f}", flush=True)

    max_steps = 80000
    while True:
        need = [n for n, _ in variants if (stats_map[n][0] > 1.010 or stats_map[n][3] < 50.0) and traces[n].shape[1] < max_steps]
        if not need:
            break
        tasks = []
        for n in need:
            ext = min(10000, max_steps - traces[n].shape[1])
            for e in (0, 1):
                tasks.append((n, mode_map[n], e, ext, state[n][e]["final_pos"], state[n][e]["final_logp"]))
        with ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as pool:
            for n, e, res_o in pool.map(_hmf_worker, tasks):
                state[n][e] = res_o
        for n in need:
            traces[n] = np.concatenate([traces[n], np.stack([state[n][0]["trace"], state[n][1]["trace"]], axis=0)], axis=1)
            stats_map[n] = _stats(traces[n])
            st = stats_map[n]
            print(f"[{n}] after {traces[n].shape[1]} steps: Rhat={st[0]:.4f}, N/tau={st[3]:.1f}, max_tau={st[2]:.1f}, min_ESS={st[1]:.0f}", flush=True)

    out_p = RESULTS / "hmf_marg_longchain_20261201.json"
    out_doc: dict[str, Any] = {"meta": {"target_rhat": 1.010, "target_ntau": 50.0, "max_steps": max_steps}, "chains": {}}
    rng_t = np.random.default_rng(1234)

    for n, mode in variants:
        tr2 = traces[n]
        max_rhat, min_ess, max_tau, min_ntau = stats_map[n]
        flat = tr2.reshape(-1, tr2.shape[3])
        names = ["log10_kp", "ms", "eta_star", "alpha_star", "M_turn", "sigma_uv", "gamma_z"]
        names.append("delta_hmf" if mode == "hmf_const" else "delta_c0")
        if mode == "hmf_c0c1":
            names.append("delta_c1")

        pstats = {}
        for d, pn in enumerate(names):
            q16, q50, q84 = np.percentile(flat[:, d], [16.0, 50.0, 84.0])
            pstats[pn] = {"q16": float(q16), "q50": float(q50), "q84": float(q84)}
        kp_s, ms_s = 10.0 ** flat[:, 0], flat[:, 1]
        cond = {}
        for kp_lm in rgm.LANDMARK_KPS:
            m = np.abs(np.log10(kp_s / kp_lm)) <= 0.12
            cond[str(kp_lm)] = {
                "n": int(np.sum(m)),
                "ms_68": float(np.percentile(ms_s[m], 68.0)) if np.sum(m) >= 100 else None,
                "ms_95": float(np.percentile(ms_s[m], 95.0)) if np.sum(m) >= 100 else None,
            }

        idx_sub = rng_t.choice(len(flat), size=min(1000, len(flat)), replace=False)
        b106, b_rows = [], []
        for k_idx in idx_sub:
            th = flat[k_idx]
            k_bt, P_bt = v1.bt_power_spectrum(float(10.0 ** th[0]), float(th[1]), norm="As_fixed")
            sig0_bt, dlns_bt = v1.sigma_and_slope(p2.M_GRID, k_bt, P_bt, h=p2.H, om0=p2.OM0)
            rows_bt = p2.predict_threshold_clustering_dalmasso24(
                k_bt, P_bt, sig0_bt, dlns_bt,
                eta_star=float(th[2]), alpha_star=float(th[3]), M_turn_log10=float(th[4]),
                sigma_uv=float(th[5]), gamma_z=float(th[6]), dust_mode="smc", hmf="despali16_soapcal",
            )
            b_list = [r["b_pred_T10_sig8pl"] for r in rows_bt]
            b106.append(b_list[-1])
            b_rows.append(b_list)
        b_q50_bins = np.median(np.asarray(b_rows, dtype=float), axis=0)
        chi2_b = float(
            sum(
                ((b_q50_bins[i] - r["b_obs"] * (0.828 / p2.SIGMA8_PL)) / (r["b_err"] * (0.828 / p2.SIGMA8_PL))) ** 2
                for i, r in enumerate(ds_mod.DALMASSO24_TABLE1)
            )
        )

        out_doc["chains"][n] = {
            "name": n,
            "mode": mode,
            "n_steps": int(tr2.shape[1]),
            "max_rhat": max_rhat,
            "min_ess": min_ess,
            "max_tau": max_tau,
            "min_nsteps_over_tau": min_ntau,
            "converged_target": bool(max_rhat <= 1.010 and min_ntau >= 50.0),
            "param_stats": pstats,
            "cond_ms95_by_kp": cond,
            "ms_global_q16_50_84_95": [float(x) for x in np.percentile(ms_s, [16.0, 50.0, 84.0, 95.0])],
            "b_z10p6_q16_50_84": [float(x) for x in np.percentile(b106, [16.0, 50.0, 84.0])],
            "chi2_b_dalmasso_med": chi2_b,
        }

    out_doc["meta"]["total_elapsed_s"] = round(time.time() - t0, 2)
    out_p.write_text(json.dumps(out_doc, indent=2))
    print(f"[DONE] Saved {out_p} in {out_doc['meta']['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
