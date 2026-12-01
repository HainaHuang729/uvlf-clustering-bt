"""Synthesize Track D Colab A100 512^3 N-body (HMF convergence + nonlinear xi/w(theta)),
RTX 4090 384^3 reference N-body, and Track 1 local statistical/dataset closures
(4A Chabanier+19 Ly-alpha, 3A Joint UVLF+JADES, 3B HMF marginalization, 3C Dust, 4B z=14.5).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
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


def _eval_nbody_box(d: dict[str, Any], soap_over_t10: float) -> dict[str, Any]:
    """Evaluate HMF vs D16/SOAPcal, P_mm growth, halo bias vs T10, and BT1/PL ratios."""
    hmf_eval: dict[str, Any] = {}
    bias_eval: dict[str, Any] = {}
    pmm_growth: dict[str, Any] = {}
    all_raw_err: list[float] = []
    all_cal_err: list[float] = []

    for m_name, m_data in d["models"].items():
        kp = m_data["kp"]
        ms = m_data["ms"]
        k_s, p_s = v1.get_base_pl_spectrum() if kp is None else v1.bt_power_spectrum(float(kp), float(ms), norm="As_fixed")
        sig0, dlns = v1.sigma_and_slope(p2.M_GRID, k_s, p_s, h=p2.H, om0=p2.OM0)
        m_part = float(m_data["ic"]["m_particle_msun"])
        k_mpc_th = k_s * p2.H
        p_mpc3_th = p_s / (p2.H**3)

        m_raw_err: list[float] = []
        m_cal_err: list[float] = []
        per_z_hmf: dict[str, Any] = {}
        per_z_bias: dict[str, Any] = {}
        per_z_pmm: dict[str, Any] = {}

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
                        "log10_M_mid": float(b["log10_M_mid"]),
                        "M_mean_msun": m_mean,
                        "count": int(b["count"]),
                        "sim_dn_dlnM": sim_dn,
                        "d16_raw": pred_raw,
                        "d16_soapcal": pred_cal,
                        "sim_over_raw": r_raw,
                        "sim_over_soapcal": r_cal,
                    }
                )
            per_z_hmf[zk] = rows_z

            b_rows = []
            for bt in snap["bias_thresholds"]:
                lm_mean = math.log10(float(bt["M_mean_msun"]))
                sig_h = float(np.interp(lm_mean, p2.LOG10_M_GRID, sig0))
                nu_h = p2.DELTA_C / (sig_h * dz)
                b_t10 = float(v1.halo_bias_tinker10_200m(nu_h))
                k_bk = [x for x in bt.get("k_mpc_bk", []) if x is not None]
                b_bk = [y for x, y in zip(bt.get("k_mpc_bk", []), bt.get("b_of_k", [])) if x is not None]
                b_rows.append(
                    {
                        "log10_M_min": float(bt["log10_M_min"]),
                        "n_halos": int(bt["n_halos"]),
                        "M_mean_msun": float(bt["M_mean_msun"]),
                        "b_sim": float(bt["b_sim"]),
                        "b_k_std": float(bt.get("b_k_std", 0.0)),
                        "b_T10": b_t10,
                        "b_SOAP_pred": b_t10 * soap_over_t10,
                        "sim_over_T10": float(bt["b_sim"] / b_t10),
                        "sim_over_SOAPpred": float(bt["b_sim"] / (b_t10 * soap_over_t10)),
                        "k_mpc_bk": k_bk,
                        "b_of_k": b_bk,
                    }
                )
            per_z_bias[zk] = b_rows

        hmf_eval[m_name] = {
            "m_particle_msun": m_part,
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
    for m_name in [k for k in d["models"].keys() if k != "PL"]:
        if "PL" not in hmf_eval:
            continue
        boost_rows = []
        all_double_ratios = []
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
                dbl_raw = sim_boost / raw_boost
                all_double_ratios.append(dbl_raw)
                err_raw = dbl_raw - 1.0
                if lm >= 10.6:
                    resolved_errs_raw.append(err_raw)
                boost_rows.append(
                    {
                        "z_key": zk,
                        "log10_M_mid": lm,
                        "sim_boost": float(sim_boost),
                        "d16_raw_boost": float(raw_boost),
                        "soapcal_boost": float(cal_boost),
                        "double_ratio_vs_d16_raw": float(dbl_raw),
                        "rel_err_vs_d16_raw": float(err_raw),
                        "rel_err_vs_soapcal": float(sim_boost / cal_boost - 1.0),
                    }
                )
        hmf_boost_vs_pl[m_name] = {
            "n_pairs": len(boost_rows),
            "median_double_ratio_raw": float(np.median(all_double_ratios)) if all_double_ratios else None,
            "rms_rel_err_raw": float(np.sqrt(np.mean(np.square([r["rel_err_vs_d16_raw"] for r in boost_rows]))))
            if boost_rows
            else None,
            "resolved_mge10p6_median_abs_err_raw": float(np.median(np.abs(resolved_errs_raw)))
            if resolved_errs_raw
            else None,
            "rows": boost_rows,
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
        "evo_wall_s": {k: v["evolution_subprocess_s"] for k, v in d["models"].items()},
        "pmm_linear_growth": pmm_growth,
        "global_n_bins_eval": len(all_raw_err),
        "global_raw_d16_rms": float(np.sqrt(np.mean(np.square(all_raw_err)))) if all_raw_err else None,
        "global_soapcal_rms": float(np.sqrt(np.mean(np.square(all_cal_err)))) if all_cal_err else None,
        "hmf_by_model": hmf_eval,
        "hmf_boost_vs_pl": hmf_boost_vs_pl,
        "bias_by_model": bias_eval,
        "bias_ratio_vs_pl": bias_ratio_vs_pl,
    }


def _compare_512_vs_384(eval512: dict[str, Any], eval384: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m_name in ("PL", "BT1"):
        hmf_rows = []
        bias_rows = []
        for zk in ("z10", "z8", "z6"):
            m5 = {r["log10_M_mid"]: r for r in eval512["hmf_by_model"][m_name]["by_z"].get(zk, [])}
            m3 = {r["log10_M_mid"]: r for r in eval384["hmf_by_model"][m_name]["by_z"].get(zk, [])}
            for lm in sorted(set(m5) & set(m3)):
                r5, r3 = m5[lm], m3[lm]
                rat = r5["sim_dn_dlnM"] / r3["sim_dn_dlnM"]
                hmf_rows.append(
                    {
                        "z_key": zk,
                        "log10_M_mid": lm,
                        "count_512": r5["count"],
                        "count_384": r3["count"],
                        "n512_over_n384": float(rat),
                        "rel_diff": float(rat - 1.0),
                    }
                )
            b5 = {r["log10_M_min"]: r for r in eval512["bias_by_model"][m_name].get(zk, [])}
            b3 = {r["log10_M_min"]: r for r in eval384["bias_by_model"][m_name].get(zk, [])}
            for lmin in sorted(set(b5) & set(b3)):
                rb = b5[lmin]["b_sim"] / b3[lmin]["b_sim"]
                bias_rows.append(
                    {
                        "z_key": zk,
                        "log10_M_min": lmin,
                        "b_512": b5[lmin]["b_sim"],
                        "b_384": b3[lmin]["b_sim"],
                        "b512_over_b384": float(rb),
                    }
                )
        hrats = [r["n512_over_n384"] for r in hmf_rows]
        herrs = [r["rel_diff"] for r in hmf_rows]
        brats = [r["b512_over_b384"] for r in bias_rows]
        out[m_name] = {
            "n_hmf_overlap_bins": len(hmf_rows),
            "hmf_median_ratio_512_over_384": float(np.median(hrats)) if hrats else None,
            "hmf_rms_rel_diff_512_vs_384": float(np.sqrt(np.mean(np.square(herrs)))) if herrs else None,
            "bias_median_ratio_512_over_384": float(np.median(brats)) if brats else None,
            "hmf_rows": hmf_rows,
            "bias_rows": bias_rows,
        }
    return out


def _extract_nonlinear_512(d512: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m_name, m_data in d512["models"].items():
        m_out: dict[str, Any] = {"n_side_executed": int(m_data["n_side_executed"])}
        for zk in ("z10", "z8", "z6"):
            snap = m_data["snapshots"][zk]
            bmap = {f"Mge_{bt['log10_M_min']:.1f}": bt["b_sim"] for bt in snap["bias_thresholds"]}
            z_out: dict[str, Any] = {}
            for skey, sdat in snap["nonlinear_clustering"].items():
                thetas = np.asarray(sdat["theta_arcsec"], dtype=float)
                spl_key = "aw_spliced_mean" if "aw_spliced_mean" in sdat else "aw_spliced"
                lin_key = "aw_lin_ref_mean" if "aw_lin_ref_mean" in sdat else "aw_lin_ref"
                xi_key = "xi_3d_mean" if "xi_3d_mean" in sdat else "xi_3d"
                aw_spl = np.asarray([np.nan if v is None else float(v) for v in sdat[spl_key]], dtype=float)
                aw_lin = np.asarray(sdat[lin_key], dtype=float)
                m_large = (thetas >= 30.0) & np.isfinite(aw_spl)
                r_large = (
                    float(np.mean(aw_spl[m_large]) / np.mean(aw_lin[m_large])) if np.any(m_large) else None
                )
                z_out[skey] = {
                    "n_pts": int(sdat["n_pts"]) if "n_pts" in sdat else float(sdat["n_gal_mean"]),
                    "b_sim": float(sdat["b_sim_mean"]) if "b_sim_mean" in sdat else float(bmap.get(skey, np.nan)),
                    "muv_lim": sdat.get("muv_lim"),
                    "theta_arcsec": sdat["theta_arcsec"],
                    "r_mid_mpc": sdat["r_mid_mpc"],
                    "xi_3d": sdat[xi_key],
                    "aw_box": sdat.get("aw_box"),
                    "aw_spliced": sdat[spl_key],
                    "aw_lin_ref": sdat[lin_key],
                    "ratio_nl_1_10as_over_lin": sdat["ratio_nl_1_10as_over_lin"],
                    "ratio_nl_30_150as_over_lin": r_large,
                    "ratio_1as_over_lin": (
                        float(aw_spl[0] / aw_lin[0]) if np.isfinite(aw_spl[0]) else None
                    ),
                }
            m_out[zk] = z_out
        out[m_name] = m_out
    return out


def _compare_pl_z100_vs_z50(eval512: dict[str, Any], eval384: dict[str, Any]) -> dict[str, Any]:
    """Compare PL_z100 (384^3, z_init=100) vs matched-resolution PL (384^3, z_init=50)."""
    hmf_rows, bias_rows, pmm_rows = [], [], []
    for zk in ("z10", "z8", "z6"):
        m100 = {r["log10_M_mid"]: r for r in eval512["hmf_by_model"]["PL_z100"]["by_z"].get(zk, [])}
        m50 = {r["log10_M_mid"]: r for r in eval384["hmf_by_model"]["PL"]["by_z"].get(zk, [])}
        for lm in sorted(set(m100) & set(m50)):
            rat = m100[lm]["sim_dn_dlnM"] / m50[lm]["sim_dn_dlnM"]
            hmf_rows.append({"z_key": zk, "log10_M_mid": lm, "n100_over_n50": float(rat), "rel_diff": float(rat - 1.0)})
        b100 = {r["log10_M_min"]: r for r in eval512["bias_by_model"]["PL_z100"].get(zk, [])}
        b50 = {r["log10_M_min"]: r for r in eval384["bias_by_model"]["PL"].get(zk, [])}
        for lmin in sorted(set(b100) & set(b50)):
            pm_r = b100[lmin]["b_sim"] / b50[lmin]["b_sim"]
            bias_rows.append({"z_key": zk, "log10_M_min": lmin, "b100_over_b50": float(pm_r)})
        p100 = eval512["pmm_linear_growth"]["PL_z100"].get(zk, {}).get("median_ratio")
        p50 = eval384["pmm_linear_growth"]["PL"].get(zk, {}).get("median_ratio")
        if p100 is not None and p50 is not None:
            pmm_rows.append({"z_key": zk, "pmm_z100": float(p100), "pmm_z50": float(p50), "ratio_z100_over_z50": float(p100 / p50)})
    hrats = [r["n100_over_n50"] for r in hmf_rows]
    herrs = [r["rel_diff"] for r in hmf_rows]
    brats = [r["b100_over_b50"] for r in bias_rows]
    return {
        "n_hmf_overlap_bins": len(hmf_rows),
        "hmf_median_ratio_z100_over_z50": float(np.median(hrats)) if hrats else None,
        "hmf_rms_rel_diff": float(np.sqrt(np.mean(np.square(herrs)))) if herrs else None,
        "bias_median_ratio_z100_over_z50": float(np.median(brats)) if brats else None,
        "pmm_comparison": pmm_rows,
        "hmf_rows": hmf_rows,
        "bias_rows": bias_rows,
    }


def _compare_matched384_bt_vs_pl(eval512: dict[str, Any], eval384: dict[str, Any]) -> dict[str, Any]:
    """Compare 384^3 BT1_ms2 and BT1_ms25 (L4) against matched 384^3 PL (RTX 4090)."""
    out: dict[str, Any] = {}
    for m_name in ("BT1_ms2", "BT1_ms25"):
        boost_rows, dbl_list, res_errs, bias_rows = [], [], [], []
        for zk in ("z10", "z8", "z6"):
            pl_map = {r["log10_M_mid"]: r for r in eval384["hmf_by_model"]["PL"]["by_z"].get(zk, [])}
            for r in eval512["hmf_by_model"][m_name]["by_z"].get(zk, []):
                lm = r["log10_M_mid"]
                if lm not in pl_map:
                    continue
                rp = pl_map[lm]
                sim_boost = r["sim_dn_dlnM"] / rp["sim_dn_dlnM"]
                raw_boost = r["d16_raw"] / rp["d16_raw"]
                dbl = sim_boost / raw_boost
                dbl_list.append(dbl)
                if lm >= 11.1:
                    res_errs.append(dbl - 1.0)
                boost_rows.append(
                    {
                        "z_key": zk,
                        "log10_M_mid": lm,
                        "sim_boost": float(sim_boost),
                        "d16_raw_boost": float(raw_boost),
                        "double_ratio_vs_d16_raw": float(dbl),
                        "rel_err_vs_d16_raw": float(dbl - 1.0),
                    }
                )
            pl_bmap = {r["log10_M_min"]: r for r in eval384["bias_by_model"]["PL"].get(zk, [])}
            for r in eval512["bias_by_model"][m_name].get(zk, []):
                lm = r["log10_M_min"]
                if lm not in pl_bmap:
                    continue
                rp = pl_bmap[lm]
                rb_sim = r["b_sim"] / rp["b_sim"]
                rb_t10 = r["b_T10"] / rp["b_T10"]
                bias_rows.append(
                    {
                        "z_key": zk,
                        "log10_M_min": lm,
                        "b_sim_ratio": float(rb_sim),
                        "b_T10_ratio": float(rb_t10),
                        "rel_diff_vs_T10": float(rb_sim / rb_t10 - 1.0),
                    }
                )
        out[m_name] = {
            "n_pairs": len(boost_rows),
            "median_double_ratio_raw": float(np.median(dbl_list)) if dbl_list else None,
            "rms_rel_err_raw": float(np.sqrt(np.mean(np.square([r["rel_err_vs_d16_raw"] for r in boost_rows]))))
            if boost_rows
            else None,
            "resolved_mge11p1_median_abs_err_raw": float(np.median(np.abs(res_errs))) if res_errs else None,
            "resolved_mge11p1_max_abs_err_raw": float(np.max(np.abs(res_errs))) if res_errs else None,
            "bias_rel_diff_range_vs_T10": [
                float(min(r["rel_diff_vs_T10"] for r in bias_rows)),
                float(max(r["rel_diff_vs_T10"] for r in bias_rows)),
            ]
            if bias_rows
            else None,
            "boost_rows": boost_rows,
            "bias_rows": bias_rows,
        }
    return out


def _extract_grid8_profile() -> list[dict[str, Any]]:
    """Extract 1D_95 & 2D_95 ms exclusion vs min and vs PL from Grid #8 CSV."""
    grid8_path = RESULTS / "grid_d16soap_ext_b21_d24_blockcv_zevol.csv"
    rows_by_kp: dict[float, list[dict[str, float]]] = {}
    with grid8_path.open() as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            kp = round(float(row["kp"]), 6)
            rows_by_kp.setdefault(kp, []).append(
                {
                    "ms": float(row["ms"]),
                    "dchi2_vs_PL": float(row["dchi2_vs_PL"]),
                    "dchi2_vs_min": float(row["dchi2_vs_min"]),
                }
            )

    def _upper_ms(col: list[dict[str, float]], key: str, thresh: float) -> float | None:
        sc = sorted(col, key=lambda x: x["ms"])
        # start from minimum chi2 index within column
        j0 = int(np.argmin([r[key] for r in sc]))
        if sc[j0][key] > thresh:
            return None
        for j in range(j0, len(sc) - 1):
            y0, y1 = sc[j][key], sc[j + 1][key]
            if y0 <= thresh < y1:
                frac = (thresh - y0) / max(y1 - y0, 1e-12)
                return float(sc[j]["ms"] + frac * (sc[j + 1]["ms"] - sc[j]["ms"]))
        return None  # >4.0

    curve = []
    for kp in sorted(rows_by_kp):
        col = rows_by_kp[kp]
        curve.append(
            {
                "kp_hmpc": float(kp),
                "vs_min_2D_95": _upper_ms(col, "dchi2_vs_min", 5.99146),
                "vs_min_1D_95": _upper_ms(col, "dchi2_vs_min", 3.84146),
                "vs_PL_2D_95": _upper_ms(col, "dchi2_vs_PL", 5.99146),
                "vs_PL_1D_95": _upper_ms(col, "dchi2_vs_PL", 3.84146),
            }
        )
    return curve


def main() -> None:
    d512 = json.loads((RESULTS / "hmf_gravitycu_512_trackd_20261128.json").read_text())
    d384 = json.loads((RESULTS / "hmf_gravitycu_trackd_20261128.json").read_text())
    ce = json.loads((RESULTS / "trackd_closure_extensions_20261128.json").read_text())
    mcmc_base = json.loads((RESULTS / "mcmc_summary.json").read_text())
    cv_imp = json.loads((RESULTS / "cv_21cmcu_impact_20261128.json").read_text())
    rchecks = json.loads((RESULTS / "referee_checks_20261122.json").read_text())
    soap_over_t10 = float(rchecks["soap_large_scale_bias_vs_t10"]["median_sim_over_t10"])

    eval512 = _eval_nbody_box(d512, soap_over_t10)
    eval384 = _eval_nbody_box(d384, soap_over_t10)
    res_cmp = _compare_512_vs_384(eval512, eval384)
    z100_cmp = _compare_pl_z100_vs_z50(eval512, eval384)
    matched384_bt = _compare_matched384_bt_vs_pl(eval512, eval384)
    nl512 = _extract_nonlinear_512(d512)
    grid8_curve = _extract_grid8_profile()

    # Compute exact Chabanier+19 LyA vs Grid #8 UVLF crossover kp [h/Mpc]
    lya_rows = [
        (float(r["kp"]), float(r["1D_95"]), float(r["2D_95"]))
        for r in ce["chabanier19_lya"]["exclusion_vs_PL"]
        if r["1D_95"] != ">4.0" and r["2D_95"] != ">4.0"
    ]
    lya_kp = np.array([r[0] for r in lya_rows])
    lya_1d = np.array([r[1] for r in lya_rows])
    lya_2d = np.array([r[2] for r in lya_rows])

    g8_1d_rows = [(r["kp_hmpc"], r["vs_min_1D_95"]) for r in grid8_curve if r["vs_min_1D_95"] is not None]
    g8_kp = np.array([r[0] for r in g8_1d_rows])
    g8_1d = np.array([r[1] for r in g8_1d_rows])

    def _find_crossover(kx: np.ndarray, ly: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> dict[str, float] | None:
        k_grid = np.geomspace(max(kx.min(), ux.min()), min(kx.max(), ux.max()), 500)
        ly_i = np.interp(np.log10(k_grid), np.log10(kx), ly)
        uy_i = np.interp(np.log10(k_grid), np.log10(ux), uy)
        diff = ly_i - uy_i
        for i in range(len(k_grid) - 1):
            if diff[i] <= 0 < diff[i + 1]:
                frac = -diff[i] / (diff[i + 1] - diff[i])
                kp_x = float(10.0 ** (np.log10(k_grid[i]) + frac * (np.log10(k_grid[i + 1]) - np.log10(k_grid[i]))))
                ms_x = float(uy_i[i] + frac * (uy_i[i + 1] - uy_i[i]))
                return {"kp_hmpc": kp_x, "kp_mpc": kp_x * p2.H, "ms_95_at_cross": ms_x}
        return None

    cross_1d_grid8 = _find_crossover(lya_kp, lya_1d, g8_kp, g8_1d)

    mcmc_base_kps = sorted(float(k) for k in mcmc_base["ext_blockcv_zevol"]["cond_ms95_by_kp"].keys())
    mcmc_base_ms95 = [float(mcmc_base["ext_blockcv_zevol"]["cond_ms95_by_kp"][str(k) if str(k) in mcmc_base["ext_blockcv_zevol"]["cond_ms95_by_kp"] else f"{k:.1f}"]["ms_95"]) for k in mcmc_base_kps]
    cross_mcmc_base = _find_crossover(lya_kp, lya_1d, np.array(mcmc_base_kps), np.array(mcmc_base_ms95))

    summary = {
        "nbody_512_eval": eval512,
        "nbody_384_eval_summary": {
            "global_n_bins_eval": eval384["global_n_bins_eval"],
            "global_raw_d16_rms": eval384["global_raw_d16_rms"],
            "hmf_by_model": {
                k: {
                    "n_bins_eval": v["n_bins_eval"],
                    "raw_d16_rms": v["raw_d16_rms"],
                    "soapcal_median_ratio": v["soapcal_median_ratio"],
                }
                for k, v in eval384["hmf_by_model"].items()
            },
            "hmf_boost_vs_pl": {
                k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                for k, v in eval384["hmf_boost_vs_pl"].items()
            },
        },
        "resolution_512_vs_384": res_cmp,
        "pl_z100_vs_z50_384": z100_cmp,
        "matched384_bt_vs_pl": matched384_bt,
        "nonlinear_clustering_512": nl512,
        "track1_closures": {
            "chabanier19_lya": {
                "unit_mode": ce["chabanier19_lya"]["unit_mode"],
                "kp_grid_unit": "h/Mpc",
                "chi2_PL": ce["chabanier19_lya"]["chi2_PL"],
                "n_kbins": ce["chabanier19_lya"]["n_kbins"],
                "k_min_hmpc": ce["chabanier19_lya"]["k_min_hmpc"],
                "k_max_hmpc": ce["chabanier19_lya"]["k_max_hmpc"],
                "exclusion_vs_PL": ce["chabanier19_lya"]["exclusion_vs_PL"],
                "crossover_vs_grid8_1D": cross_1d_grid8,
                "crossover_vs_mcmc_ext_blockcv_zevol": cross_mcmc_base,
            },
            "grid8_profile_curve": grid8_curve,
            "mcmc_comparison_at_kp1": {
                "baseline_ext_blockcv_zevol": {
                    "n_steps": mcmc_base["ext_blockcv_zevol"]["n_steps"],
                    "max_rhat": mcmc_base["ext_blockcv_zevol"]["max_rhat"],
                    "min_ess": mcmc_base["ext_blockcv_zevol"]["min_ess"],
                    "ms_68": mcmc_base["ext_blockcv_zevol"]["cond_ms95_by_kp"]["1.0"]["ms_68"],
                    "ms_95": mcmc_base["ext_blockcv_zevol"]["cond_ms95_by_kp"]["1.0"]["ms_95"],
                },
                **{
                    k: {
                        "n_steps": v["n_steps"],
                        "max_rhat": v["max_rhat"],
                        "min_ess": v["min_ess"],
                        "max_tau": v["max_tau"],
                        "min_nsteps_over_tau": v["min_nsteps_over_tau"],
                        "ms_68": v["cond_ms95_by_kp"]["1.0"]["ms_68"],
                        "ms_95": v["cond_ms95_by_kp"]["1.0"]["ms_95"],
                        "b_z10p6_q16_50_84": v["b_z10p6_q16_50_84"],
                        "chi2_b_dalmasso_med": v["chi2_b_dalmasso_med"],
                        "extra_params": {
                            pk: v["param_stats"][pk]
                            for pk in v["param_stats"]
                            if pk in ("delta_hmf", "delta_c0", "delta_c1")
                        },
                    }
                    for k, v in ce["mcmc_extensions"].items()
                },
            },
            "profile_comparison_at_kp1": {
                "grid8_baseline_sph_1D": cv_imp["variants"]["baseline_rank1_sph"]["limits_vs_gmin_node"][
                    "ms_max_vs_ref_1D_95"
                ],
                "cv_21cmcu_3d_pb_1D": cv_imp["variants"]["21cmcu_pb_nested_unclipped"]["limits_vs_gmin_node"][
                    "ms_max_vs_ref_1D_95"
                ],
                "dust_ablation": ce["profile_sensitivity"]["dust_ablation_blockcv_zevol"],
                "z145_sensitivity_49pt": ce["profile_sensitivity"]["z145_sensitivity_49pt"],
            },
        },
        "provenance_and_gaps": {
            "completed_models_by_resolution": {
                k: int(v["n_side_executed"]) for k, v in d512["models"].items()
            },
            "completed_384_rtx4090_models": list(d384["models"].keys()),
            "uv_dalmasso_lim_models": ["PL_z100", "BT1_ms2", "BT1_ms25"],
            "execution_note": (
                "All 5 suite models completed with bad_count=0: PL (512^3) & BT1 (512^3) on Colab A100 40GB; "
                "PL_z100 (384^3), BT1_ms25 (384^3), and BT1_ms2 (384^3) with /KAPPA_UV-fixed uv_dalmasso_lim on Colab L4 23GB "
                "(23GB L4 VRAM fits 384^3 cleanly; 512^3 FoF OOMs on 23GB L4 as verified on PL_z100). "
                "Pre-patch PL/BT1 (512^3) skipped uv_dalmasso_lim due to the missing /KAPPA_UV factor."
            ),
        },
    }

    out_path = RESULTS / "trackd_colab512_summary_20261128.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved {out_path}")
    for m_name in ("PL", "BT1", "PL_z100", "BT1_ms2", "BT1_ms25"):
        hm = eval512["hmf_by_model"][m_name]
        ns = d512["models"][m_name]["n_side_executed"]
        print(
            f"[Colab {ns}^3 HMF {m_name:8s}] bins={hm['n_bins_eval']:2d} raw_D16_RMS={hm['raw_d16_rms']*100:.2f}% "
            f"soapcal_med={hm['soapcal_median_ratio']:.3f}"
        )
    bt1_b = eval512["hmf_boost_vs_pl"]["BT1"]
    print(
        f"[512^3 BT1/PL boost] n_pairs={bt1_b['n_pairs']} med_double_ratio={bt1_b['median_double_ratio_raw']:.4f} "
        f"rms_err={bt1_b['rms_rel_err_raw']*100:.2f}%"
    )
    for m_name in ("BT1_ms2", "BT1_ms25"):
        mb = matched384_bt[m_name]
        print(
            f"[384^3 {m_name:8s}/PL boost] n_pairs={mb['n_pairs']} med_dbl={mb['median_double_ratio_raw']:.4f} "
            f"rms_err={mb['rms_rel_err_raw']*100:.2f}% M>=11.1_med={mb['resolved_mge11p1_median_abs_err_raw']*100:.2f}% "
            f"bias_diff_vs_T10={mb['bias_rel_diff_range_vs_T10']}"
        )
    print(
        f"[PL z_init=100 vs 50 @384^3] overlap={z100_cmp['n_hmf_overlap_bins']} med_HMF={z100_cmp['hmf_median_ratio_z100_over_z50']:.4f} "
        f"rms={z100_cmp['hmf_rms_rel_diff']*100:.2f}% med_bias={z100_cmp['bias_median_ratio_z100_over_z50']:.4f} "
        f"pmm={[round(r['ratio_z100_over_z50'], 4) for r in z100_cmp['pmm_comparison']]}"
    )
    for m_name in ("PL", "BT1"):
        rc = res_cmp[m_name]
        print(
            f"[512 vs 384 {m_name}] overlap_bins={rc['n_hmf_overlap_bins']} med_HMF_ratio={rc['hmf_median_ratio_512_over_384']:.4f} "
            f"rms_diff={rc['hmf_rms_rel_diff_512_vs_384']*100:.2f}% med_bias_ratio={rc['bias_median_ratio_512_over_384']:.4f}"
        )
    for m_name in ("PL", "BT1", "PL_z100", "BT1_ms2", "BT1_ms25"):
        for zk in ("z10", "z8", "z6"):
            for sk in ("Mge_10.0", "Mge_10.3", "uv_dalmasso_lim"):
                if sk in nl512[m_name][zk]:
                    r = nl512[m_name][zk][sk]
                    print(
                        f"[NL {nl512[m_name]['n_side_executed']}^3 {m_name:8s} {zk:3s} {sk:15s}] N={r['n_pts']:7.1f} b={r['b_sim']:.2f} "
                        f"NL/lin(1-10\")={r['ratio_nl_1_10as_over_lin']:.3f}x NL/lin(30-150\")={r['ratio_nl_30_150as_over_lin']:.3f}x"
                    )
    print(f"[LyA vs Grid8 1D crossover] {cross_1d_grid8}")
    print(f"[LyA vs MCMC baseline crossover] {cross_mcmc_base}")
    for k, v in summary["track1_closures"]["mcmc_comparison_at_kp1"].items():
        print(f"[MCMC @kp=1 {k:28s}] ms95={v['ms_95']:.3f} Rhat={v['max_rhat']:.4f} ess={v['min_ess']:.1f} n/tau={v.get('min_nsteps_over_tau')}")


if __name__ == "__main__":
    main()
