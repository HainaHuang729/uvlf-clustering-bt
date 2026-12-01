"""Cross-compare Track D 21cmCU reionization predictions and gravityCU high-z
M200m HMF / halo bias outputs against Track D analytical prescriptions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results"
V1_DIR = ROOT.parent / "output/lf-kpms-As-z6to10-20261120"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(V1_DIR) not in sys.path:
    sys.path.insert(0, str(V1_DIR))

import model as v1  # noqa: E402

if not v1.INPUT_SPECTRUM_CSV.exists():
    v1.INPUT_SPECTRUM_CSV = (
        ROOT.parent / "overleaf-nonlinear/public_data/figure_data/input_power_spectra/input_power_spectra.csv"
    )
    v1.load_pl_spectrum.__defaults__ = (v1.INPUT_SPECTRUM_CSV, v1.SIGMA8_PL)
    v1._BASE_PL_CACHE = v1.load_pl_spectrum(path=v1.INPUT_SPECTRUM_CSV)

import physics_v2 as p2  # noqa: E402


def summarize_reion(reion_path: Path) -> dict[str, Any]:
    d = json.loads(reion_path.read_text())
    landmarks = {}
    for r in d["landmark_runs"]:
        name = r["landmark"]
        fesc = f"{r['f_esc10_acg']:+.2f}"
        z_list = r["redshifts"]
        x_map = {f"{zv:.1f}": xv for zv, xv in zip(z_list, r["x_HI"])}
        entry: dict[str, Any] = {
            "tau_e": float(r["tau_e"]),
            "z50": r["z50"],
            "x_HI_z6": x_map.get("6.0"),
            "x_HI_z7": x_map.get("7.0"),
            "x_HI_z8": x_map.get("8.0"),
            "x_HI_z10": x_map.get("10.0"),
            "tb_min_mk": float(min(r["tb_mean_mk"])),
        }
        if "forecasts" in r:
            entry["snr_z8_ska"] = r["forecasts"].get("8.0", {}).get("SKA1-Low", {}).get("total_snr")
            entry["snr_z8_hera"] = r["forecasts"].get("8.0", {}).get("HERA-350", {}).get("total_snr")
            entry["snr_z10_ska"] = r["forecasts"].get("10.0", {}).get("SKA1-Low", {}).get("total_snr")
            entry["snr_z10_hera"] = r["forecasts"].get("10.0", {}).get("HERA-350", {}).get("total_snr")
            entry["ps_z8"] = r["ps_1d"].get("8.0")
        landmarks.setdefault(name, {})[fesc] = entry

    def q16_50_84(vals: list[float]) -> list[float] | None:
        arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
        if arr.size == 0:
            return None
        return [float(x) for x in np.percentile(arr, [16.0, 50.0, 84.0])]

    post_summary = {}
    for key in ("posterior_fixed_fesc", "posterior_marg_fesc"):
        runs = d[key]
        z_list = runs[0]["redshifts"]
        z_idx = {f"{zv:.1f}": i for i, zv in enumerate(z_list)}
        post_summary[key] = {
            "n_draws": len(runs),
            "tau_e_q16_50_84": q16_50_84([r["tau_e"] for r in runs]),
            "z50_q16_50_84": q16_50_84([r["z50"] for r in runs]),
            "x_HI_q16_50_84": {
                zk: q16_50_84([r["x_HI"][zi] for r in runs]) for zk, zi in z_idx.items()
            },
        }
    return {
        "meta": d["meta"],
        "landmarks": landmarks,
        "posteriors": post_summary,
    }


def summarize_hmf(hmf_path: Path) -> dict[str, Any]:
    d = json.loads(hmf_path.read_text())
    rchecks = json.loads((RESULTS_DIR / "referee_checks_20261122.json").read_text())
    soap_over_t10 = float(rchecks["soap_large_scale_bias_vs_t10"]["median_sim_over_t10"])

    # Compare M200m HMF against despali16 (raw) and despali16_soapcal
    hmf_eval: dict[str, Any] = {}
    all_raw_err = []
    all_cal_err = []
    bias_eval: dict[str, Any] = {}
    pmm_growth: dict[str, Any] = {}

    for m_name, m_data in d["models"].items():
        kp = m_data["kp"]
        ms = m_data["ms"]
        if kp is None:
            k_s, p_s = v1.get_base_pl_spectrum()
        else:
            k_s, p_s = v1.bt_power_spectrum(float(kp), float(ms), norm="As_fixed")
        sig0, dlns = v1.sigma_and_slope(p2.M_GRID, k_s, p_s, h=p2.H, om0=p2.OM0)
        m_part = float(m_data["ic"]["m_particle_msun"])
        k_mpc_th = k_s * p2.H
        p_mpc3_th = p_s / (p2.H**3)

        m_raw_err = []
        m_cal_err = []
        per_z_hmf = {}
        per_z_bias = {}
        per_z_pmm = {}

        for zk, snap in m_data["snapshots"].items():
            zv = float(snap["z"])
            dz = v1.growth_factor(zv, om0=p2.OM0)

            km = np.asarray([x for x in snap["pmm"]["k_mpc"] if x is not None], dtype=float)
            pm = np.asarray(
                [y for x, y in zip(snap["pmm"]["k_mpc"], snap["pmm"]["p_mpc3"]) if x is not None],
                dtype=float,
            )
            sel_lin = (km > 0.12) & (km < 0.45) & np.isfinite(pm)
            if np.any(sel_lin):
                pth = np.exp(np.interp(np.log(km[sel_lin]), np.log(k_mpc_th), np.log(p_mpc3_th))) * (dz**2)
                ratios_lin = (pm[sel_lin] / pth).tolist()
                per_z_pmm[zk] = {
                    "k_mpc": km[sel_lin].tolist(),
                    "ratios": [float(r) for r in ratios_lin],
                    "median_ratio": float(np.median(ratios_lin)),
                }

            dn_raw_grid = p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, sig0, dlns, hmf="despali16", D_z=dz)
            dn_cal_grid = p2.hmf_dn_dlnM_v2(p2.M_GRID, zv, sig0, dlns, hmf="despali16_soapcal", D_z=dz)

            rows_z = []
            for b in snap["hmf_bins"]:
                m_mean = float(b["M_mean_msun"])
                if m_mean < 50.0 * m_part or b["count"] < 10:
                    continue
                lm = math.log10(m_mean)
                pred_raw = float(np.exp(np.interp(lm, p2.LOG10_M_GRID, np.log(np.maximum(dn_raw_grid, 1e-300)))))
                pred_cal = float(np.exp(np.interp(lm, p2.LOG10_M_GRID, np.log(np.maximum(dn_cal_grid, 1e-300)))))
                sim_dn = float(b["dn_dlnM_mpc3"])
                r_raw = sim_dn / pred_raw
                r_cal = sim_dn / pred_cal
                m_raw_err.append(r_raw - 1.0)
                m_cal_err.append(r_cal - 1.0)
                all_raw_err.append(r_raw - 1.0)
                all_cal_err.append(r_cal - 1.0)
                rows_z.append(
                    {
                        "log10_M_mid": b["log10_M_mid"],
                        "count": b["count"],
                        "sim_dn_dlnM": sim_dn,
                        "d16_raw": pred_raw,
                        "d16_soapcal": pred_cal,
                        "sim_over_raw": r_raw,
                        "sim_over_soapcal": r_cal,
                    }
                )
            per_z_hmf[zk] = rows_z

            # Halo bias vs Tinker+10 & SOAP-rescaled T10
            b_rows = []
            for bt in snap["bias_thresholds"]:
                lm_mean = math.log10(float(bt["M_mean_msun"]))
                sig_h = float(np.interp(lm_mean, p2.LOG10_M_GRID, sig0))
                nu_h = p2.DELTA_C / (sig_h * dz)
                b_t10 = float(v1.halo_bias_tinker10_200m(nu_h))
                b_rows.append(
                    {
                        **bt,
                        "b_T10": b_t10,
                        "b_SOAP_pred": b_t10 * soap_over_t10,
                        "sim_over_T10": float(bt["b_sim"] / b_t10),
                        "sim_over_SOAPpred": float(bt["b_sim"] / (b_t10 * soap_over_t10)),
                    }
                )
            per_z_bias[zk] = b_rows

        hmf_eval[m_name] = {
            "n_bins_eval": len(m_raw_err),
            "raw_d16_rms": float(np.sqrt(np.mean(np.square(m_raw_err)))) if m_raw_err else None,
            "soapcal_rms": float(np.sqrt(np.mean(np.square(m_cal_err)))) if m_cal_err else None,
            "soapcal_median_ratio": float(np.median(1.0 + np.asarray(m_cal_err))) if m_cal_err else None,
            "by_z": per_z_hmf,
        }
        bias_eval[m_name] = per_z_bias
        pmm_growth[m_name] = per_z_pmm

    hmf_boost_vs_pl: dict[str, Any] = {}
    bias_ratio_vs_pl: dict[str, Any] = {}
    for m_name in ("BT1", "BT1_ms2"):
        if m_name not in hmf_eval or "PL" not in hmf_eval:
            continue
        boost_rows = []
        resolved_errs_raw = []
        for zk in ("z10", "z8", "z6"):
            pl_map = {r["log10_M_mid"]: r for r in hmf_eval["PL"]["by_z"].get(zk, [])}
            for r in hmf_eval[m_name]["by_z"].get(zk, []):
                lm = r["log10_M_mid"]
                if lm not in pl_map:
                    continue
                rp = pl_map[lm]
                sim_boost = r["sim_dn_dlnM"] / rp["sim_dn_dlnM"]
                raw_boost = r["d16_raw"] / rp["d16_raw"]
                cal_boost = r["d16_soapcal"] / rp["d16_soapcal"]
                err_raw = sim_boost / raw_boost - 1.0
                err_cal = sim_boost / cal_boost - 1.0
                if lm >= 11.1:
                    resolved_errs_raw.append(err_raw)
                boost_rows.append(
                    {
                        "z_key": zk,
                        "log10_M_mid": lm,
                        "sim_boost": float(sim_boost),
                        "d16_raw_boost": float(raw_boost),
                        "soapcal_boost": float(cal_boost),
                        "rel_err_vs_d16_raw": float(err_raw),
                        "rel_err_vs_soapcal": float(err_cal),
                    }
                )
        hmf_boost_vs_pl[m_name] = {
            "rows": boost_rows,
            "resolved_mge11p1_median_abs_err_raw": (
                float(np.median(np.abs(resolved_errs_raw))) if resolved_errs_raw else None
            ),
            "resolved_mge11p1_max_abs_err_raw": (
                float(np.max(np.abs(resolved_errs_raw))) if resolved_errs_raw else None
            ),
        }

        b_rows_pl = []
        for zk in ("z10", "z8", "z6"):
            pl_bmap = {r["log10_M_min"]: r for r in bias_eval["PL"].get(zk, [])}
            for r in bias_eval[m_name].get(zk, []):
                lm = r["log10_M_min"]
                if lm not in pl_bmap:
                    continue
                rp = pl_bmap[lm]
                rb_sim = r["b_sim"] / rp["b_sim"]
                rb_t10 = r["b_T10"] / rp["b_T10"]
                b_rows_pl.append(
                    {
                        "z_key": zk,
                        "log10_M_min": lm,
                        "b_sim_ratio": float(rb_sim),
                        "b_T10_ratio": float(rb_t10),
                        "rel_diff_vs_T10": float(rb_sim / rb_t10 - 1.0),
                    }
                )
        bias_ratio_vs_pl[m_name] = b_rows_pl

    return {
        "meta": d["meta"],
        "ic_pk_median_ratios": {k: v["ic"]["ic_pk_median_ratio"] for k, v in d["models"].items()},
        "pmm_linear_growth": pmm_growth,
        "global_n_bins_eval": len(all_raw_err),
        "global_raw_d16_rms": float(np.sqrt(np.mean(np.square(all_raw_err)))) if all_raw_err else None,
        "global_soapcal_rms": float(np.sqrt(np.mean(np.square(all_cal_err)))) if all_cal_err else None,
        "hmf_by_model": hmf_eval,
        "hmf_boost_vs_pl": hmf_boost_vs_pl,
        "bias_by_model": bias_eval,
        "bias_ratio_vs_pl": bias_ratio_vs_pl,
    }


def main() -> None:
    reion_p = RESULTS_DIR / "reion_21cmcu_trackd_20261128.json"
    hmf_p = RESULTS_DIR / "hmf_gravitycu_trackd_20261128.json"
    out: dict[str, Any] = {}
    if reion_p.exists():
        out["reion_21cmcu"] = summarize_reion(reion_p)
    if hmf_p.exists():
        out["hmf_gravitycu"] = summarize_hmf(hmf_p)
    out_p = RESULTS_DIR / "trackd_12_summary_20261128.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
