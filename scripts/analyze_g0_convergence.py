"""Analyze G0 gravityCU convergence suite (resolution 256->384->512, z_init 50/99/127,
fixed-M vs fixed-nu bias preview, and zero-cost SWIFT/SOAP HMF overlay).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER_ROOT = ROOT.parent
G0_DIR = ROOT / "results" / "g0_convergence_20261203"
SWIFT_25_CSV = PAPER_ROOT / "output" / "lf-kpms-As-z6to10-20261120" / "validation_nbody_hmf.csv"
SWIFT_BIG_CSV = PAPER_ROOT / "output" / "bigbox-m200m-campaign-20261121" / "crossbox_hmf_eval.csv"

RUN_IDS = [
    "PL_L25_N256_z50",
    "PL_L25_N384_z50",
    "PL_L25_N384_z99",
    "PL_L25_N512_z50",
    "BT1_L25_N256_z50",
    "BT1_L25_N384_z50",
    "BT1_L25_N512_z50",
    "BT3ms25_L25_N384_z50",
    "BT3ms25_L25_N384_z99",
    "BT3ms25_L25_N384_z127",
]


def load_runs() -> dict[str, dict[str, Any]]:
    runs = {}
    for rid in RUN_IDS:
        p = G0_DIR / rid / "summary.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing G0 summary: {p}")
        runs[rid] = json.loads(p.read_text(encoding="utf-8"))
    return runs


def hmf_map(snap: dict[str, Any]) -> dict[float, dict[str, Any]]:
    return {round(float(b["log10_M_mid"]), 3): b for b in snap.get("hmf_bins", [])}


def bias_mass_map(snap: dict[str, Any]) -> dict[float, dict[str, Any]]:
    return {round(float(b["log10_M_min"]), 3): b for b in snap.get("bias_by_mass", [])}


def bias_nu_map(snap: dict[str, Any]) -> dict[float, dict[str, Any]]:
    return {round(float(b["nu_min"]), 3): b for b in snap.get("bias_by_nu", [])}


def pmm_ratio_max(snap_a: dict[str, Any], snap_b: dict[str, Any], k_max_hmpc: float = 10.0) -> dict[str, float]:
    ka = np.array([x if x is not None else np.nan for x in snap_a["pmm"]["k_hmpc"]], dtype=float)
    pa = np.array([x if x is not None else np.nan for x in snap_a["pmm"]["p_h3"]], dtype=float)
    pb = np.array([x if x is not None else np.nan for x in snap_b["pmm"]["p_h3"]], dtype=float)
    m = np.isfinite(ka) & np.isfinite(pa) & np.isfinite(pb) & (pa > 0) & (pb > 0) & (ka <= k_max_hmpc)
    if not np.any(m):
        return {"max_abs_rel": float("nan"), "median_rel": float("nan")}
    rel = pa[m] / pb[m] - 1.0
    return {
        "max_abs_rel": float(np.max(np.abs(rel))),
        "median_rel": float(np.median(rel)),
    }


def analyze_resolution(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for model, r256, r384, r512 in [
        ("PL", "PL_L25_N256_z50", "PL_L25_N384_z50", "PL_L25_N512_z50"),
        ("BT1", "BT1_L25_N256_z50", "BT1_L25_N384_z50", "BT1_L25_N512_z50"),
    ]:
        z_keys = list(runs[r512]["snapshots"].keys())
        per_z: dict[str, Any] = {}
        npart_384_within_10pct = []
        npart_256_within_10pct = []
        for zk in z_keys:
            s256 = runs[r256]["snapshots"][zk]
            s384 = runs[r384]["snapshots"][zk]
            s512 = runs[r512]["snapshots"][zk]
            h256, h384, h512 = hmf_map(s256), hmf_map(s384), hmf_map(s512)
            rows = []
            for m_mid in sorted(h512):
                b512 = h512[m_mid]
                r_256 = h256[m_mid]["dn_dlnM_h3"] / b512["dn_dlnM_h3"] if m_mid in h256 else None
                r_384 = h384[m_mid]["dn_dlnM_h3"] / b512["dn_dlnM_h3"] if m_mid in h384 else None
                np256 = h256[m_mid]["min_n_part_m200m"] if m_mid in h256 else None
                np384 = h384[m_mid]["min_n_part_m200m"] if m_mid in h384 else None
                if r_384 is not None and np384 is not None and abs(r_384 - 1.0) <= 0.10:
                    npart_384_within_10pct.append(np384)
                if r_256 is not None and np256 is not None and abs(r_256 - 1.0) <= 0.10:
                    npart_256_within_10pct.append(np256)
                rows.append(
                    {
                        "log10_M_mid": m_mid,
                        "N_512": b512["count"],
                        "min_np_512": round(b512["min_n_part_m200m"], 1),
                        "min_np_384": round(np384, 1) if np384 is not None else None,
                        "hmf_256_over_512": round(r_256, 4) if r_256 is not None else None,
                        "hmf_384_over_512": round(r_384, 4) if r_384 is not None else None,
                    }
                )
            bm384, bm512 = bias_mass_map(s384), bias_mass_map(s512)
            bias_rows = []
            for mth in sorted(bm512):
                if mth in bm384:
                    b3 = bm384[mth]["b_lin"]
                    b5 = bm512[mth]["b_lin"]
                    if np.isfinite(b3) and np.isfinite(b5) and b5 != 0:
                        bias_rows.append(
                            {
                                "log10_M_min": mth,
                                "min_np_384": round(bm384[mth]["min_n_part_m200m"], 1),
                                "min_np_512": round(bm512[mth]["min_n_part_m200m"], 1),
                                "b_384": round(b3, 4),
                                "b_512": round(b5, 4),
                                "b_384_over_512": round(b3 / b5, 4),
                            }
                        )
            per_z[zk] = {
                "hmf_ratio": rows,
                "bias_ratio": bias_rows,
                "pmm_384_vs_512": pmm_ratio_max(s384, s512),
            }
        out[model] = {
            "per_z": per_z,
            "min_np_384_within_10pct_hmf": round(min(npart_384_within_10pct), 1) if npart_384_within_10pct else None,
            "min_np_256_within_10pct_hmf": round(min(npart_256_within_10pct), 1) if npart_256_within_10pct else None,
        }
    return out


def analyze_zinit(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pairs = [
        ("PL_z50_vs_z99", "PL_L25_N384_z50", "PL_L25_N384_z99"),
        ("BT3ms25_z50_vs_z99", "BT3ms25_L25_N384_z50", "BT3ms25_L25_N384_z99"),
        ("BT3ms25_z50_vs_z127", "BT3ms25_L25_N384_z50", "BT3ms25_L25_N384_z127"),
        ("BT3ms25_z99_vs_z127", "BT3ms25_L25_N384_z99", "BT3ms25_L25_N384_z127"),
    ]
    for label, r_test, r_ref in pairs:
        per_z: dict[str, Any] = {}
        max_hmf_dev = 0.0
        max_bias_dev = 0.0
        max_pmm_dev = 0.0
        for zk in runs[r_ref]["snapshots"]:
            st = runs[r_test]["snapshots"][zk]
            sr = runs[r_ref]["snapshots"][zk]
            ht, hr = hmf_map(st), hmf_map(sr)
            hmf_devs = []
            for m_mid in sorted(set(ht) & set(hr)):
                if hr[m_mid]["count"] >= 20 and ht[m_mid]["count"] >= 20:
                    dev = abs(ht[m_mid]["dn_dlnM_h3"] / hr[m_mid]["dn_dlnM_h3"] - 1.0)
                    hmf_devs.append((m_mid, round(ht[m_mid]["dn_dlnM_h3"] / hr[m_mid]["dn_dlnM_h3"], 4)))
                    max_hmf_dev = max(max_hmf_dev, dev)

            bt, br = bias_mass_map(st), bias_mass_map(sr)
            b_devs = []
            for mth in sorted(set(bt) & set(br)):
                if bt[mth]["n_halos"] >= 50 and br[mth]["n_halos"] >= 50 and br[mth]["b_lin"] != 0:
                    dev = abs(bt[mth]["b_lin"] / br[mth]["b_lin"] - 1.0)
                    b_devs.append((mth, round(bt[mth]["b_lin"] / br[mth]["b_lin"], 4)))
                    max_bias_dev = max(max_bias_dev, dev)

            pmm_c = pmm_ratio_max(st, sr, k_max_hmpc=10.0)
            if np.isfinite(pmm_c["max_abs_rel"]):
                max_pmm_dev = max(max_pmm_dev, pmm_c["max_abs_rel"])
            per_z[zk] = {
                "hmf_ratios_n20": hmf_devs,
                "bias_ratios_n50": b_devs,
                "pmm_diff": pmm_c,
            }
        out[label] = {
            "max_hmf_rel_diff_n20": round(max_hmf_dev, 5),
            "max_bias_rel_diff_n50": round(max_bias_dev, 5),
            "max_pmm_rel_diff_k10": round(max_pmm_dev, 5),
            "exceeds_5pct": bool(max(max_hmf_dev, max_bias_dev, max_pmm_dev) > 0.05),
            "per_z": per_z,
        }
    return out


def analyze_swift_reference(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare gravityCU 512^3 L=25 HMF to nearest-z archived SWIFT/SOAP 25-box HMF."""
    if not SWIFT_25_CSV.exists():
        return {"available": False}
    swift_rows = []
    with SWIFT_25_CSV.open(newline="") as f:
        for row in csv.DictReader(f):
            swift_rows.append(
                {
                    "model": "BT1" if row["model"] == "BT" else row["model"],
                    "z": float(row["z"]),
                    "mid_logM": float(row["mid_logMh_phys"]),
                    "dn_dlnM_mpc3": float(row["sim_dn_dlog10M"]) / math.log(10.0),
                    "count": int(row["count"]),
                }
            )
    comparisons: dict[str, Any] = {"available": True, "pairs": []}
    for mod, rid in [("PL", "PL_L25_N512_z50"), ("BT1", "BT1_L25_N512_z50")]:
        mod_swift = [r for r in swift_rows if r["model"] == mod]
        avail_zs = sorted({r["z"] for r in mod_swift})
        for zk, snap in runs[rid]["snapshots"].items():
            zg = snap["z_actual"]
            nearest_zs = min(avail_zs, key=lambda x: abs(x - zg))
            if abs(nearest_zs - zg) > 0.7:
                continue
            pts_s = [r for r in mod_swift if abs(r["z"] - nearest_zs) < 1e-4 and r["count"] >= 20]
            if not pts_s:
                continue
            logm_g = np.array([math.log10(b["M_mean_msun"]) for b in snap["hmf_bins"] if b["min_n_part_m200m"] >= 100])
            dn_g = np.array([b["dn_dlnM_mpc3"] for b in snap["hmf_bins"] if b["min_n_part_m200m"] >= 100])
            if logm_g.size < 2:
                continue
            ratios = []
            for rs in pts_s:
                if logm_g.min() <= rs["mid_logM"] <= logm_g.max():
                    dn_interp = float(np.exp(np.interp(rs["mid_logM"], logm_g, np.log(dn_g))))
                    ratios.append(
                        {
                            "log10_M": round(rs["mid_logM"], 3),
                            "gcu_over_swift": round(dn_interp / rs["dn_dlnM_mpc3"], 4),
                        }
                    )
            comparisons["pairs"].append(
                {
                    "model": mod,
                    "z_gcu": round(zg, 3),
                    "z_swift": round(nearest_zs, 3),
                    "note": "raw comparison across slightly different output z (no growth interpolation)",
                    "ratios": ratios,
                }
            )
    return comparisons


def analyze_fixed_m_vs_nu(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    pl = runs["PL_L25_N512_z50"]["snapshots"]
    bt = runs["BT1_L25_N512_z50"]["snapshots"]
    out: dict[str, Any] = {}
    for zk in pl:
        sp, sb = pl[zk], bt[zk]
        mp_m, mb_m = bias_mass_map(sp), bias_mass_map(sb)
        mp_nu, mb_nu = bias_nu_map(sp), bias_nu_map(sb)
        fixed_m = []
        for mth in sorted(set(mp_m) & set(mb_m)):
            if mp_m[mth]["n_halos"] >= 50 and mb_m[mth]["n_halos"] >= 50 and mp_m[mth]["min_n_part_m200m"] >= 100:
                fixed_m.append(
                    {
                        "log10_M_min": mth,
                        "b_PL": round(mp_m[mth]["b_lin"], 4),
                        "b_BT1": round(mb_m[mth]["b_lin"], 4),
                        "ratio_BT1_over_PL": round(mb_m[mth]["b_lin"] / mp_m[mth]["b_lin"], 4),
                        "nu_mean_PL": round(mp_m[mth]["nu_mean"], 3),
                        "nu_mean_BT1": round(mb_m[mth]["nu_mean"], 3),
                    }
                )
        fixed_nu = []
        for nuth in sorted(set(mp_nu) & set(mb_nu)):
            if (
                mp_nu[nuth]["n_halos"] >= 50
                and mb_nu[nuth]["n_halos"] >= 50
                and mp_nu[nuth]["min_n_part_m200m"] >= 100
                and mb_nu[nuth]["min_n_part_m200m"] >= 100
            ):
                fixed_nu.append(
                    {
                        "nu_min": nuth,
                        "b_PL": round(mp_nu[nuth]["b_lin"], 4),
                        "b_BT1": round(mb_nu[nuth]["b_lin"], 4),
                        "ratio_BT1_over_PL": round(mb_nu[nuth]["b_lin"] / mp_nu[nuth]["b_lin"], 4),
                        "log10_Mmin_PL": round(math.log10(mp_nu[nuth]["M_min_msun"]), 3),
                        "log10_Mmin_BT1": round(math.log10(mb_nu[nuth]["M_min_msun"]), 3),
                    }
                )
        out[zk] = {"fixed_mass": fixed_m, "fixed_nu": fixed_nu}
    return out


def main() -> None:
    runs = load_runs()
    timings = {
        rid: {
            "n_side": runs[rid]["n_side"],
            "num_gpus": runs[rid]["num_gpus"],
            "z_init": runs[rid]["z_init"],
            "ic_wall_s": runs[rid]["ic_verification"]["ic_wall_s"],
            "evo_wall_s": runs[rid]["evolution"]["evo_wall_s"],
            "total_wall_s": runs[rid]["evolution"]["total_wall_s"],
            "ic_pk_med_all": round(runs[rid]["ic_verification"]["ic_pk_median_ratio_all"], 4),
            "ic_pk_med_lowk": round(runs[rid]["ic_verification"]["ic_pk_median_ratio_lowk"], 4),
            "m_100part_log10": round(math.log10(runs[rid]["m_100part_msun"]), 3),
        }
        for rid in RUN_IDS
    }
    res_conv = analyze_resolution(runs)
    zinit_conv = analyze_zinit(runs)
    swift_ref = analyze_swift_reference(runs)
    fixed_m_vs_nu = analyze_fixed_m_vs_nu(runs)

    summary = {
        "timings_and_ic": timings,
        "resolution_convergence": res_conv,
        "zinit_convergence": zinit_conv,
        "swift_reference_overlay": swift_ref,
        "fixed_M_vs_fixed_nu_preview_512": fixed_m_vs_nu,
    }
    out_path = G0_DIR / "g0_gate_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("\n=== TIMINGS & IC ===")
    for rid, t in timings.items():
        print(f"  {rid:<24} N={t['n_side']} g={t['num_gpus']} z0={t['z_init']:<5} total={t['total_wall_s']:>6.1f}s evo={t['evo_wall_s']:>6.1f}s P_IC/P_lin={t['ic_pk_med_all']}")
    print("\n=== Z_INIT CONVERGENCE ===")
    for k, v in zinit_conv.items():
        print(f"  {k:<22} max_hmf={v['max_hmf_rel_diff_n20']:.4f} max_bias={v['max_bias_rel_diff_n50']:.4f} max_pmm={v['max_pmm_rel_diff_k10']:.4f} >5%={v['exceeds_5pct']}")
    print("\n=== RESOLUTION N_p MIN (within 10% of 512^3) ===")
    for mod in ("PL", "BT1"):
        print(f"  {mod}: min_np_384={res_conv[mod]['min_np_384_within_10pct_hmf']}, min_np_256={res_conv[mod]['min_np_256_within_10pct_hmf']}")


if __name__ == "__main__":
    main()
