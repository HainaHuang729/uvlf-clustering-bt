"""Unified 3-seed multi-box Fixed-UVLF SHAM & cross-spectrum bias analyzer for G1+G2.

Scans runs across both --g1-dir and --g2-dir for all 5 spectra
(PL, BT1, BT10, BT1_ms2, BT3_ms25) x 3 boxes (25, 50, 128 h^-1 Mpc) x 3 seeds,
computing per-seed and 3-seed phase-matched means/SEMs for:
1) b_g(< M_UV, z) and b_g(n_cum, z) with strict >= 100*m_p completeness,
2) phase-matched ratios b_g^model / b_g^PL and d(b_g)/d(m_s) at k_p = 1.0,
3) intrinsic-bias vs host-mass-reweighting decomposition, and
4) halo bias b_h(M, z) and b_h(nu, z) vs Tinker+2010 across all 5 spectra.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from measure_g1_fixedlf_sham import (
    DELTA_C,
    H,
    bin_power_from_dk,
    build_cumulative_lf_curve,
    build_sigma_interpolator,
    compute_dk_deconv,
    growth_factor,
    halo_bias_tinker10_200m,
    measure_sample_bias,
)

MODELS: list[tuple[str, float | None, float | None]] = [
    ("PL", None, None),
    ("BT1", 1.0, 1.5),
    ("BT10", 10.0, 1.5),
    ("BT1_ms2", 1.0, 2.0),
    ("BT3_ms25", 3.0, 2.5),
]
BOXES = [25, 50, 128]
SEEDS = ["s1", "s2", "s3"]


def find_run_dir(run_id: str, search_dirs: list[Path]) -> Path | None:
    for d in search_dirs:
        p = d / run_id
        if (p / "summary.json").exists():
            return p
    return None


def agg_stats(vals: list[float]) -> dict[str, float | int | None]:
    arr = np.array([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "sem": None}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    sem = float(std / math.sqrt(arr.size)) if arr.size > 1 else None
    return {"n": int(arr.size), "mean": round(mean, 4), "std": round(std, 4), "sem": round(sem, 4) if sem is not None else None}


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze 3-seed G1+G2 fixed-UVLF SHAM & halo bias.")
    ap.add_argument("--g1-dir", type=Path, required=True)
    ap.add_argument("--g2-dir", type=Path, required=True)
    ap.add_argument("--uvlf-json", type=Path, required=True)
    ap.add_argument("--pl-pk", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--z-list", default="5.0,6.0,7.0,8.0,9.0,10.0,10.6,11.0,12.5")
    args = ap.parse_args()

    obs_lf = json.loads(args.uvlf_json.read_text(encoding="utf-8"))
    z_list = [float(x.strip()) for x in args.z_list.split(",") if x.strip()]
    search_dirs = [args.g2_dir, args.g1_dir]
    sig_fns = {m: build_sigma_interpolator(args.pl_pk, kp, ms) for m, kp, ms in MODELS}

    # Inventory available runs
    run_paths: dict[tuple[str, int, str], Path] = {}
    for mod, _, _ in MODELS:
        for L in BOXES:
            for sname in SEEDS:
                rid = f"{mod}_L{L}_N512_{sname}"
                rp = find_run_dir(rid, search_dirs)
                if rp is not None:
                    run_paths[(mod, L, sname)] = rp
    print(f"Discovered {len(run_paths)} / 45 completed simulation directories", flush=True)

    ncum_targets_log10 = [-4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5]
    muv_thresh_targets = np.arange(-22.0, -15.99, 0.5).tolist()
    nu_thresh_targets = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    mass_thresh_targets = [9.5, 10.0, 10.5, 11.0, 11.5, 12.0]

    out: dict[str, Any] = {
        "meta": {
            "n_runs_found": len(run_paths),
            "runs_found": sorted([f"{m}_L{L}_{s}" for (m, L, s) in run_paths]),
            "boxes_hMpc": BOXES,
            "models": [m[0] for m in MODELS],
            "seeds": SEEDS,
            "z_list": z_list,
        },
        "by_z": {},
    }

    for z_t in z_list:
        z_str = f"{z_t:.1f}" if f"{z_t:.1f}" in obs_lf else f"{z_t:g}"
        z_tag = f"{z_t:05.2f}".replace(".", "p")
        d_z = growth_factor(z_t)
        lf_entry = obs_lf[z_str]
        bins_obs = sorted(lf_entry["bins"], key=lambda r: float(r["MUV"]))
        m_lf_grid, n_lf_cum, m_sup_bright, m_sup_faint = build_cumulative_lf_curve(bins_obs)

        z_out: dict[str, Any] = {"z_target": z_t, "m_uv_support": [m_sup_bright, m_sup_faint], "by_box": {}}
        for L in BOXES:
            box_hmpc = float(L)
            box_mpc = box_hmpc / H
            vol_mpc3 = box_mpc**3
            k_edges_mpc = np.geomspace(2.0 * math.pi / box_mpc * 0.99, 2.0 * H, 11)

            per_seed: dict[str, Any] = {}
            for sname in SEEDS:
                # Cache per-model measurements for this (L, seed)
                m_res: dict[str, dict[str, Any]] = {}
                m_cats: dict[str, dict[str, Any]] = {}
                for mod, _, _ in MODELS:
                    rp = run_paths.get((mod, L, sname))
                    if rp is None:
                        continue
                    hz = np.load(rp / f"snap_z{z_tag}_halos.npz")
                    p128 = rp / f"snap_z{z_tag}_deltam128.npy"
                    p256 = rp / f"snap_z{z_tag}_deltam256.npy"
                    dm = np.load(p128 if p128.exists() else p256)
                    mesh_grid = dm.shape[0]
                    m_part = float(hz["m_particle_msun"])
                    m200m = np.asarray(hz["m200m_msun"], dtype=np.float64)
                    com = np.asarray(hz["com_mpc"], dtype=np.float64)

                    comp_mask = m200m >= (100.0 * m_part)
                    m_comp = m200m[comp_mask]
                    com_comp = com[comp_mask]
                    order = np.argsort(-m_comp)
                    m_comp, com_comp = m_comp[order], com_comp[order]
                    n_comp = int(m_comp.size)
                    nu_comp = DELTA_C / (sig_fns[mod](np.log10(np.maximum(m_comp, 1e5))) * d_z) if n_comp > 0 else np.empty(0)
                    bt10_comp = halo_bias_tinker10_200m(nu_comp) if n_comp > 0 else np.empty(0)

                    dk_m, kmag, mult = compute_dk_deconv(dm, box_mpc, args.workers)
                    k_mm_mpc, p_mm, modes_mm = bin_power_from_dk(dk_m, None, kmag, mult, box_mpc, k_edges_mpc)
                    k_mm_h = k_mm_mpc / H
                    del dm

                    def eval_cut(mask_or_n: np.ndarray | int) -> tuple[float | None, float | None, float | None, float | None, int]:
                        if isinstance(mask_or_n, int):
                            cnt = mask_or_n
                            if cnt < 20 or cnt > n_comp:
                                return None, None, None, None, cnt
                            c_sub, m_sub, nu_sub, t10_sub = com_comp[:cnt], m_comp[:cnt], nu_comp[:cnt], bt10_comp[:cnt]
                        else:
                            cnt = int(np.sum(mask_or_n))
                            if cnt < 20:
                                return None, None, None, None, cnt
                            c_sub, m_sub, nu_sub, t10_sub = com_comp[mask_or_n], m_comp[mask_or_n], nu_comp[mask_or_n], bt10_comp[mask_or_n]
                        b_info = measure_sample_bias(
                            c_sub, dk_m, kmag, mult, k_mm_h, p_mm, modes_mm, k_edges_mpc, box_mpc, box_hmpc, mesh_grid, args.workers
                        )
                        return b_info["b_lin"], math.log10(float(m_sub[-1])), float(np.mean(nu_sub)), float(np.mean(t10_sub)), cnt

                    muv_map: dict[float, dict[str, Any]] = {}
                    for m_th in muv_thresh_targets:
                        if not (m_sup_bright + 0.05 <= m_th <= m_sup_faint + 1e-6):
                            continue
                        n_req = int(round(float(np.interp(m_th, m_lf_grid, n_lf_cum)) * vol_mpc3))
                        bl, lmt, num, bt10m, cnt = eval_cut(n_req)
                        if bl is not None:
                            muv_map[m_th] = {
                                "b_lin": bl,
                                "log10_M_thresh": lmt,
                                "nu_mean": num,
                                "b_T10_mean": bt10m,
                                "b_over_T10": bl / bt10m if bt10m else None,
                                "n_req": cnt,
                            }

                    ncum_map: dict[float, dict[str, Any]] = {}
                    for lgn in ncum_targets_log10:
                        n_req = int(round((10.0**lgn) * vol_mpc3))
                        bl, lmt, num, bt10m, cnt = eval_cut(n_req)
                        if bl is not None:
                            ncum_map[lgn] = {"b_lin": bl, "log10_M_thresh": lmt, "b_T10_mean": bt10m, "b_over_T10": bl / bt10m}

                    nu_map: dict[float, dict[str, Any]] = {}
                    for nuth in nu_thresh_targets:
                        bl, lmt, num, bt10m, cnt = eval_cut(nu_comp >= nuth)
                        if bl is not None:
                            nu_map[nuth] = {"b_lin": bl, "b_T10_mean": bt10m, "b_over_T10": bl / bt10m, "n_halos": cnt}

                    mass_map: dict[float, dict[str, Any]] = {}
                    for lmt_th in mass_thresh_targets:
                        if lmt_th < math.log10(100.0 * m_part) - 1e-6:
                            continue
                        bl, lmt, num, bt10m, cnt = eval_cut(m_comp >= (10.0**lmt_th))
                        if bl is not None:
                            mass_map[lmt_th] = {"b_lin": bl, "b_T10_mean": bt10m, "b_over_T10": bl / bt10m, "n_halos": cnt}

                    m_res[mod] = {"muv": muv_map, "ncum": ncum_map, "nu": nu_map, "mass": mass_map}
                    m_cats[mod] = {
                        "m_comp": m_comp, "com_comp": com_comp, "dk_m": dk_m, "kmag": kmag,
                        "mult": mult, "k_mm_h": k_mm_h, "p_mm": p_mm, "modes_mm": modes_mm, "mesh_grid": mesh_grid,
                    }

                # Phase-matched decomposition & ratios vs PL within the same seed
                decomp_seed: dict[str, dict[float, dict[str, float]]] = {}
                if "PL" in m_res:
                    pl_muv = m_res["PL"]["muv"]
                    for mod, _, _ in MODELS:
                        if mod == "PL" or mod not in m_res:
                            continue
                        decomp_seed[mod] = {}
                        c_bt = m_cats[mod]
                        for m_th, rb in m_res[mod]["muv"].items():
                            if m_th not in pl_muv:
                                continue
                            rp = pl_muv[m_th]
                            sel = c_bt["m_comp"] >= (10.0 ** rp["log10_M_thresh"])
                            if int(np.sum(sel)) < 20:
                                continue
                            b_intr = measure_sample_bias(
                                c_bt["com_comp"][sel], c_bt["dk_m"], c_bt["kmag"], c_bt["mult"],
                                c_bt["k_mm_h"], c_bt["p_mm"], c_bt["modes_mm"], k_edges_mpc,
                                box_mpc, box_hmpc, c_bt["mesh_grid"], args.workers,
                            )["b_lin"]
                            if b_intr is None:
                                continue
                            decomp_seed[mod][m_th] = {
                                "ratio_vs_PL": rb["b_lin"] / rp["b_lin"],
                                "delta_tot": rb["b_lin"] - rp["b_lin"],
                                "delta_intr": b_intr - rp["b_lin"],
                                "delta_rew": rb["b_lin"] - b_intr,
                                "dlogM": rb["log10_M_thresh"] - rp["log10_M_thresh"],
                            }
                per_seed[sname] = {"models": m_res, "vs_PL": decomp_seed}

            # Aggregate 3-seed phase-matched stats across seeds
            agg: dict[str, Any] = {"muv_by_model": {}, "ncum_by_model": {}, "nu_universality": {}, "mass_by_model": {}, "phase_matched_vs_PL": {}}
            for mod, _, _ in MODELS:
                all_mths = sorted({mth for s in SEEDS if mod in per_seed[s]["models"] for mth in per_seed[s]["models"][mod]["muv"]})
                agg["muv_by_model"][mod] = {
                    str(mth): {
                        "b_lin": agg_stats([per_seed[s]["models"][mod]["muv"][mth]["b_lin"] for s in SEEDS if mod in per_seed[s]["models"] and mth in per_seed[s]["models"][mod]["muv"]]),
                        "b_over_T10": agg_stats([per_seed[s]["models"][mod]["muv"][mth]["b_over_T10"] for s in SEEDS if mod in per_seed[s]["models"] and mth in per_seed[s]["models"][mod]["muv"]]),
                        "log10_M_thresh": agg_stats([per_seed[s]["models"][mod]["muv"][mth]["log10_M_thresh"] for s in SEEDS if mod in per_seed[s]["models"] and mth in per_seed[s]["models"][mod]["muv"]]),
                    }
                    for mth in all_mths
                }
                all_n = sorted({ln for s in SEEDS if mod in per_seed[s]["models"] for ln in per_seed[s]["models"][mod]["ncum"]})
                agg["ncum_by_model"][mod] = {
                    str(ln): agg_stats([per_seed[s]["models"][mod]["ncum"][ln]["b_lin"] for s in SEEDS if mod in per_seed[s]["models"] and ln in per_seed[s]["models"][mod]["ncum"]])
                    for ln in all_n
                }
                all_nu = sorted({nu for s in SEEDS if mod in per_seed[s]["models"] for nu in per_seed[s]["models"][mod]["nu"]})
                agg["nu_universality"][mod] = {
                    str(nu): {
                        "b_lin": agg_stats([per_seed[s]["models"][mod]["nu"][nu]["b_lin"] for s in SEEDS if mod in per_seed[s]["models"] and nu in per_seed[s]["models"][mod]["nu"]]),
                        "b_over_T10": agg_stats([per_seed[s]["models"][mod]["nu"][nu]["b_over_T10"] for s in SEEDS if mod in per_seed[s]["models"] and nu in per_seed[s]["models"][mod]["nu"]]),
                    }
                    for nu in all_nu
                }
                all_ms = sorted({ms for s in SEEDS if mod in per_seed[s]["models"] for ms in per_seed[s]["models"][mod]["mass"]})
                agg["mass_by_model"][mod] = {
                    str(ms): agg_stats([per_seed[s]["models"][mod]["mass"][ms]["b_lin"] for s in SEEDS if mod in per_seed[s]["models"] and ms in per_seed[s]["models"][mod]["mass"]])
                    for ms in all_ms
                }
                if mod != "PL":
                    mths_vs = sorted({mth for s in SEEDS if mod in per_seed[s]["vs_PL"] for mth in per_seed[s]["vs_PL"][mod]})
                    agg["phase_matched_vs_PL"][mod] = {
                        str(mth): {
                            key: agg_stats([per_seed[s]["vs_PL"][mod][mth][key] for s in SEEDS if mod in per_seed[s]["vs_PL"] and mth in per_seed[s]["vs_PL"][mod]])
                            for key in ("ratio_vs_PL", "delta_tot", "delta_intr", "delta_rew", "dlogM")
                        }
                        for mth in mths_vs
                    }

            z_out["by_box"][str(L)] = agg
        out["by_z"][f"{z_t:g}"] = z_out
        print(f"[z={z_t:g}] Aggregated across {len(run_paths)} runs", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out}", flush=True)


if __name__ == "__main__":
    main()
