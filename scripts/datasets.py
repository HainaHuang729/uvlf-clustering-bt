"""Verified multi-dataset UV luminosity function and clustering data catalog.

Keeps `/Users/amadeus/Documents/ChatGPT/论文/output/lf-kpms-As-z6to10-20261120/`
strictly read-only and untouched, while providing:
1. `uvlf_34_legacy`: exact v1 34-point z=6..10 (M_UV > -20) compilation;
2. `donnan24_full`: exact Donnan et al. (2024, PRIMER, arXiv:2403.03171, Table 2)
   z = 9, 10, 11, 12.5, 14.5 data with exact asymmetric errors & survey areas;
3. `bouwens21_z6to8`: exact Bouwens et al. (2021, AJ 162, 47, Table 4) z ~ 6, 7, 8
   data parsed from `bouwens2021_tables.json`;
4. `uvlf_42_z125`: `uvlf_34` + cosmology-matched Donnan+24 z=11, 12.5 (M_UV > -20);
5. `uvlf_ext_b21_d24`: unified Planck-2018-converted Bouwens+21 (z=5.9, 6.8, 7.9) +
   Donnan+24 (z=9, 10, 11, 12.5) down to M_UV >= -21.25 (with asymmetric errors
   and survey areas for block cosmic variance);
6. `clustering_ref`: Dalmasso et al. (2024, MNRAS 533, 2391, arXiv:2402.18052, Table 1)
   and Harikane et al. (2022) clustering datasets.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
from scipy.integrate import quad

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
PAPER_ROOT = HERE.parents[1]
V1_DIR = PAPER_ROOT / "output/lf-kpms-As-z6to10-20261120"
BOUWENS_JSON = PAPER_ROOT / "output/galaxy-25-native-multiz-20261119/bouwens2021_tables.json"
HARIKANE_CSV = (
    PAPER_ROOT / "output/galaxy-25-native-multiz-20261119/clustering_threshold_harikane2022.csv"
)

if str(V1_DIR) not in sys.path:
    sys.path.insert(0, str(V1_DIR))
import model as v1_model  # noqa: E402

C_KM_S = 299792.458


def _comoving_distance_mpc(z: float, h: float, om0: float) -> float:
    """Flat-LCDM comoving radial distance d_C(z) in physical Mpc."""
    ol0 = 1.0 - om0
    h0 = 100.0 * h
    val, _ = quad(
        lambda zp: C_KM_S / (h0 * np.sqrt(om0 * (1.0 + zp) ** 3 + ol0)),
        0.0,
        z,
        epsrel=1e-11,
    )
    return float(val)


def _hubble_km_s_mpc(z: float, h: float, om0: float) -> float:
    return 100.0 * h * float(np.sqrt(om0 * (1.0 + z) ** 3 + (1.0 - om0)))


def convert_lf_cosmology(
    z: float,
    muv: np.ndarray,
    phi: np.ndarray,
    sig_minus: np.ndarray,
    sig_plus: np.ndarray,
    *,
    h_ref: float = 0.70,
    om_ref: float = 0.30,
    h_new: float = v1_model.H,
    om_new: float = v1_model.OM0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert UV LF (M_UV, phi, errors) exactly between two flat-LCDM cosmologies."""
    dc_ref = _comoving_distance_mpc(z, h_ref, om_ref)
    dc_new = _comoving_distance_mpc(z, h_new, om_new)
    dl_ref = (1.0 + z) * dc_ref
    dl_new = (1.0 + z) * dc_new
    # Differential comoving volume per unit z per sr: dV/dz dOmega = (c/H(z)) * d_C(z)^2
    dv_ref = (C_KM_S / _hubble_km_s_mpc(z, h_ref, om_ref)) * (dc_ref ** 2)
    dv_new = (C_KM_S / _hubble_km_s_mpc(z, h_new, om_new)) * (dc_new ** 2)
    vol_ratio = dv_ref / dv_new
    muv_new = np.asarray(muv, dtype=float) - 5.0 * np.log10(dl_new / dl_ref)
    return (
        muv_new,
        np.asarray(phi, dtype=float) * vol_ratio,
        np.asarray(sig_minus, dtype=float) * vol_ratio,
        np.asarray(sig_plus, dtype=float) * vol_ratio,
    )


# Exact Donnan et al. (2024, PRIMER, arXiv:2403.03171) Table 2 values
# Units: phi, sig_plus, sig_minus in 10^-6 Mpc^-3 mag^-1; flat H0=70, Om=0.3, OL=0.7.
# Areas from Donnan+24 Table 1: PRIMER+NGDEEP+JADES total = 369.2 arcmin^2;
# JADES Deep+Medium+NGDEEP (deepest faint-end fields) = 50.5 arcmin^2.
DONNAN24_TABLE2: list[tuple[float, float, float, float, float, float, float]] = [
    # (z, M_UV, width, phi_1e6, sig_p_1e6, sig_m_1e6, eff_area_arcmin2)
    (9.0, -20.75, 0.50, 12.0, 8.0, 5.0, 369.2),
    (9.0, -20.25, 0.50, 32.0, 13.0, 10.0, 369.2),
    (9.0, -19.75, 0.50, 144.0, 30.0, 28.0, 369.2),
    (9.0, -19.25, 0.50, 235.0, 60.0, 49.0, 369.2),
    (9.0, -18.55, 0.50, 486.0, 157.0, 139.0, 50.5),
    (9.0, -18.05, 0.50, 1110.0, 310.0, 310.0, 50.5),
    (9.0, -17.55, 0.50, 1776.0, 578.0, 510.0, 50.5),
    (10.0, -20.75, 0.50, 4.0, 10.0, 4.0, 369.2),
    (10.0, -20.25, 0.50, 27.0, 13.0, 10.0, 369.2),
    (10.0, -19.75, 0.50, 92.0, 25.0, 20.0, 369.2),
    (10.0, -19.25, 0.50, 177.0, 53.0, 45.0, 369.2),
    (10.0, -18.55, 0.50, 321.0, 127.0, 111.0, 50.5),
    (10.0, -18.05, 0.50, 686.0, 245.0, 223.0, 50.5),
    (10.0, -17.55, 0.50, 1278.0, 486.0, 432.0, 50.5),
    (11.0, -21.25, 0.50, 7.0, 9.0, 5.0, 369.2),
    (11.0, -20.75, 0.50, 14.0, 11.0, 7.0, 369.2),
    (11.0, -20.25, 0.50, 38.0, 16.0, 13.0, 369.2),
    (11.0, -19.75, 0.50, 100.0, 37.0, 30.0, 369.2),
    (11.0, -19.25, 0.50, 144.0, 81.0, 63.0, 369.2),
    (11.0, -18.75, 0.50, 234.0, 118.0, 96.0, 50.5),
    (11.0, -18.25, 0.50, 641.0, 361.0, 281.0, 50.5),
    (12.5, -21.25, 0.50, 3.0, 4.0, 2.0, 369.2),
    (12.5, -20.75, 0.50, 4.0, 5.0, 3.0, 369.2),
    (12.5, -20.25, 0.50, 16.0, 9.0, 6.0, 369.2),
    (12.5, -19.75, 0.50, 34.0, 23.0, 15.0, 369.2),
    (12.5, -19.25, 0.50, 43.0, 35.0, 22.0, 369.2),
    (12.5, -18.75, 0.50, 80.0, 51.0, 36.0, 50.5),
    (12.5, -18.25, 0.50, 217.0, 153.0, 104.0, 50.5),
    (14.5, -20.25, 0.50, 3.0, 6.0, 2.0, 369.2),
]

# Dalmasso et al. (2024, MNRAS 533, 2391, arXiv:2402.18052, Table 1)
DALMASSO24_TABLE1: list[dict[str, float]] = [
    {"z_lo": 5.0, "z_hi": 6.0, "z_mean": 5.5, "N_tot": 3449, "N_sel": 2075, "Aw": 0.6, "Aw_err": 0.3, "r0": 1.5, "r0_err": 0.5, "b_obs": 2.1, "b_err": 0.6, "logMh_obs": 9.5, "Muv_lim": -15.5},
    {"z_lo": 6.0, "z_hi": 7.0, "z_mean": 6.5, "N_tot": 3880, "N_sel": 2786, "Aw": 0.8, "Aw_err": 0.3, "r0": 2.2, "r0_err": 0.6, "b_obs": 3.1, "b_err": 0.5, "logMh_obs": 9.9, "Muv_lim": -15.8},
    {"z_lo": 7.0, "z_hi": 8.0, "z_mean": 7.4, "N_tot": 1472, "N_sel": 1041, "Aw": 0.9, "Aw_err": 0.4, "r0": 3.1, "r0_err": 0.7, "b_obs": 4.1, "b_err": 0.8, "logMh_obs": 10.1, "Muv_lim": -16.2},
    {"z_lo": 8.0, "z_hi": 9.0, "z_mean": 8.5, "N_tot": 982, "N_sel": 631, "Aw": 1.8, "Aw_err": 0.4, "r0": 3.5, "r0_err": 0.7, "b_obs": 5.2, "b_err": 0.7, "logMh_obs": 10.15, "Muv_lim": -16.6},
    {"z_lo": 9.0, "z_hi": 10.0, "z_mean": 9.3, "N_tot": 426, "N_sel": 163, "Aw": 1.9, "Aw_err": 0.6, "r0": 4.8, "r0_err": 1.3, "b_obs": 7.2, "b_err": 1.5, "logMh_obs": 10.47, "Muv_lim": -17.0},
    {"z_lo": 10.0, "z_hi": 11.0, "z_mean": 10.6, "N_tot": 207, "N_sel": 55, "Aw": 2.5, "Aw_err": 1.1, "r0": 6.8, "r0_err": 1.4, "b_obs": 9.6, "b_err": 1.7, "logMh_obs": 10.60, "Muv_lim": -17.3},
]


def _pack_dataset(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    """Pack a list of LF bin dicts into aligned numpy arrays + per-redshift masks."""
    rows_sorted = sorted(rows, key=lambda r: (float(r["z"]), float(r["MUV"])))
    z_arr = np.array([float(r["z"]) for r in rows_sorted], dtype=float)
    muv_arr = np.array([float(r["MUV"]) for r in rows_sorted], dtype=float)
    w_arr = np.array([float(r["width"]) for r in rows_sorted], dtype=float)
    phi_arr = np.array([float(r["phi"]) for r in rows_sorted], dtype=float)
    sm_arr = np.array([float(r["sigma_minus"]) for r in rows_sorted], dtype=float)
    sp_arr = np.array([float(r["sigma_plus"]) for r in rows_sorted], dtype=float)
    sig_arr = 0.5 * (sm_arr + sp_arr)
    area_arr = np.array([float(r["area_arcmin2"]) for r in rows_sorted], dtype=float)
    src_arr = np.array([str(r["source_id"]) for r in rows_sorted])
    unique_z = sorted(np.unique(z_arr).tolist())
    z_masks = {zv: (z_arr == zv) for zv in unique_z}
    return {
        "name": name,
        "z": z_arr,
        "unique_z": unique_z,
        "z_masks": z_masks,
        "MUV": muv_arr,
        "width": w_arr,
        "phi": phi_arr,
        "sigma": sig_arr,
        "sigma_minus": sm_arr,
        "sigma_plus": sp_arr,
        "area_arcmin2": area_arr,
        "source_id": src_arr,
        "n_pts": len(rows_sorted),
    }


def load_uvlf_34_legacy() -> dict[str, Any]:
    """Load exact v1 34-point z=6..10 UV LF with symmetric errors."""
    v1 = v1_model.load_uvlf_34()
    rows = []
    # Conservative effective survey areas (arcmin^2) per redshift/survey
    for i in range(len(v1["z"])):
        zv = float(v1["z"][i])
        muv = float(v1["MUV"][i])
        if zv <= 8.0:
            # HUDF/XDF/HFF lensing faint end (~14 arcmin^2), CANDELS medium (~200)
            area = 14.0 if muv > -17.0 else 150.0
        else:
            area = 369.2 if muv <= -19.0 else 50.5
        rows.append(
            {
                "z": zv,
                "MUV": muv,
                "width": float(v1["width"][i]),
                "phi": float(v1["phi"][i]),
                "sigma_minus": float(v1["sigma"][i]),
                "sigma_plus": float(v1["sigma"][i]),
                "area_arcmin2": area,
                "source_id": str(v1["source_id"][i]),
            }
        )
    return _pack_dataset(rows, "uvlf_34")


def load_donnan24_full(*, convert_to_planck18: bool = True) -> list[dict[str, Any]]:
    """Load all 29 Donnan et al. (2024) PRIMER Table 2 bins (verified vs 21cmTB at z=9,10)."""
    legacy = load_uvlf_34_legacy()
    # Cross-check raw Donnan+24 z=9,10 (M_UV > -20) against legacy index.json
    for zv in (9.0, 10.0):
        leg_m = legacy["MUV"][legacy["z_masks"][zv]]
        leg_p = legacy["phi"][legacy["z_masks"][zv]]
        leg_s = legacy["sigma"][legacy["z_masks"][zv]]
        d_sub = [r for r in DONNAN24_TABLE2 if r[0] == zv and r[1] > -20.0]
        assert len(d_sub) == len(leg_m) == 5
        for lm, lp, ls, dr in zip(leg_m, leg_p, leg_s, d_sub):
            assert abs(lm - dr[1]) < 1e-12
            assert abs(lp - dr[3] * 1e-6) < 1e-12
            assert abs(ls - 0.5 * (dr[4] + dr[5]) * 1e-6) < 1e-12

    out: list[dict[str, Any]] = []
    by_z: dict[float, list[tuple[float, float, float, float, float, float, float]]] = {}
    for row in DONNAN24_TABLE2:
        by_z.setdefault(row[0], []).append(row)

    for zv, z_rows in sorted(by_z.items()):
        muv = np.array([r[1] for r in z_rows], dtype=float)
        width = np.array([r[2] for r in z_rows], dtype=float)
        phi = np.array([r[3] * 1e-6 for r in z_rows], dtype=float)
        sp = np.array([r[4] * 1e-6 for r in z_rows], dtype=float)
        sm = np.array([r[5] * 1e-6 for r in z_rows], dtype=float)
        area = np.array([r[6] for r in z_rows], dtype=float)
        if convert_to_planck18:
            muv, phi, sm, sp = convert_lf_cosmology(zv, muv, phi, sm, sp)
        for i in range(len(z_rows)):
            out.append(
                {
                    "z": zv,
                    "MUV": float(muv[i]),
                    "width": float(width[i]),
                    "phi": float(phi[i]),
                    "sigma_minus": float(sm[i]),
                    "sigma_plus": float(sp[i]),
                    "area_arcmin2": float(area[i]),
                    "source_id": "donnan24_primer",
                }
            )
    return out


def parse_bouwens21_z6to8(*, convert_to_planck18: bool = True) -> list[dict[str, Any]]:
    """Parse exact z ~ 6, 7, 8 UV LFs from Bouwens et al. (2021) S3.T4.4 JSON."""
    doc = json.loads(BOUWENS_JSON.read_text())
    t4 = next(t for t in doc if t["id"] == "S3.T4.4")["rows"]
    t5 = next(t for t in doc if t["id"] == "S3.T5.4")["rows"]

    # Extract exact <z> from Table 5: z~6 -> 5.9, z~7 -> 6.8, z~8 -> 7.9
    z_mean_map: dict[int, float] = {}
    sample_to_zint = {"i": 6, "z": 7, "Y": 8}
    for row in t5:
        if len(row) >= 2 and row[0] in sample_to_zint:
            z_mean_map[sample_to_zint[row[0]]] = float(row[1])
    assert z_mean_map == {6: 5.9, 7: 6.8, 8: 7.9}, f"Unexpected Bouwens T5 <z>: {z_mean_map}"

    # Assert exact header rows and parse exact (row_slice, col_pair) blocks for z~6, z~7, z~8
    assert "z\\sim 8 galaxies" in t4[1][2]
    assert "z\\sim 6 galaxies" in t4[15][2]
    assert "z\\sim 7 galaxies" in t4[26][1]

    block_spec = {
        6: (range(16, 26), 2),
        7: (range(27, 37), 2),
        8: (range(2, 9), 4),
    }
    raw_bins: dict[int, list[tuple[float, float, float, float]]] = {6: [], 7: [], 8: []}
    for zint, (r_idx_range, c_idx) in block_spec.items():
        for r_idx in r_idx_range:
            row = t4[r_idx]
            muv = float(row[c_idx])
            phi_s, err_s = row[c_idx + 1].split(r"\pm")
            phi, err = float(phi_s), float(err_s)
            raw_bins[zint].append((muv, phi, err, err))

    # Bin widths from Bouwens+21 Table 4 spacing (confirmed in observed_lf_by_snapshot.csv)
    widths_map = {
        6: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0],
        7: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0],
        8: [0.5, 0.5, 0.5, 0.75, 0.75, 0.75, 1.0],
    }
    out: list[dict[str, Any]] = []
    for zint in (6, 7, 8):
        z_eff = z_mean_map[zint]
        pts = raw_bins[zint]
        w = np.asarray(widths_map[zint], dtype=float)
        assert len(pts) == len(w), f"Length mismatch at z~{zint}: {len(pts)} vs {len(w)}"
        muv = np.array([p[0] for p in pts], dtype=float)
        phi = np.array([p[1] for p in pts], dtype=float)
        sm = np.array([p[2] for p in pts], dtype=float)
        sp = np.array([p[3] for p in pts], dtype=float)
        # Approximate effective HST+CANDELS+HUDF area by luminosity regime (Bouwens+21 Table 1)
        area = np.where(muv <= -20.5, 890.0, np.where(muv <= -18.5, 210.0, 14.0))
        if convert_to_planck18:
            muv, phi, sm, sp = convert_lf_cosmology(z_eff, muv, phi, sm, sp)
        for i in range(len(pts)):
            out.append(
                {
                    "z": z_eff,
                    "MUV": float(muv[i]),
                    "width": float(w[i]),
                    "phi": float(phi[i]),
                    "sigma_minus": float(sm[i]),
                    "sigma_plus": float(sp[i]),
                    "area_arcmin2": float(area[i]),
                    "source_id": "bouwens21_t4",
                }
            )
    return out


def build_uvlf_42_z125(*, convert_d24_highz: bool = True) -> dict[str, Any]:
    """Build v1 34-pt + Donnan+24 z=11 & z=12.5 faint (M_UV > -20) 42-point dataset."""
    leg = load_uvlf_34_legacy()
    rows: list[dict[str, Any]] = []
    for i in range(leg["n_pts"]):
        rows.append(
            {
                "z": float(leg["z"][i]),
                "MUV": float(leg["MUV"][i]),
                "width": float(leg["width"][i]),
                "phi": float(leg["phi"][i]),
                "sigma_minus": float(leg["sigma_minus"][i]),
                "sigma_plus": float(leg["sigma_plus"][i]),
                "area_arcmin2": float(leg["area_arcmin2"][i]),
                "source_id": str(leg["source_id"][i]),
            }
        )
    d24 = load_donnan24_full(convert_to_planck18=convert_d24_highz)
    for r in d24:
        if r["z"] in (11.0, 12.5) and r["MUV"] > -20.0:
            rows.append(r)
    ds = _pack_dataset(rows, "uvlf_42_z125")
    assert ds["n_pts"] == 42, f"Expected 42 points, got {ds['n_pts']}"
    return ds


def build_uvlf_ext_b21_d24(*, muv_bright_cut: float = -21.35) -> dict[str, Any]:
    """Build unified Planck-2018-converted Bouwens+21 (z=5.9..7.9) + Donnan+24 (z=9..12.5)."""
    b21 = parse_bouwens21_z6to8(convert_to_planck18=True)
    d24 = load_donnan24_full(convert_to_planck18=True)
    rows = [
        r
        for r in (b21 + d24)
        if r["z"] <= 12.5 and r["MUV"] >= muv_bright_cut and r["phi"] > 0.0
    ]
    return _pack_dataset(rows, "uvlf_ext_b21_d24")


def load_harikane22_clustering() -> list[dict[str, Any]]:
    with HARIKANE_CSV.open(newline="") as handle:
        return list(csv.DictReader(handle))


def export_all_datasets() -> dict[str, Any]:
    """Write clean verified CSV tables under `data/` and run internal sanity assertions."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds34 = load_uvlf_34_legacy()
    ds42 = build_uvlf_42_z125(convert_d24_highz=True)
    dsext = build_uvlf_ext_b21_d24(muv_bright_cut=-21.35)
    d24_all = load_donnan24_full(convert_to_planck18=True)

    # Sanity-check cosmology conversion against archived `observed_lf_by_snapshot.csv` at z=5.9
    b21_raw = parse_bouwens21_z6to8(convert_to_planck18=False)
    b21_p18 = parse_bouwens21_z6to8(convert_to_planck18=True)
    z59_bright_raw = b21_raw[0]
    z59_bright_p18 = b21_p18[0]
    assert abs(z59_bright_raw["MUV"] - (-22.52)) < 1e-9
    assert abs(z59_bright_p18["MUV"] - (-22.566824831281956)) < 1e-6
    assert abs(z59_bright_p18["phi"] - 1.8892927984835957e-6) < 1e-11

    def write_lf_csv(path: Path, ds: dict[str, Any]) -> None:
        fields = [
            "z",
            "MUV",
            "width",
            "phi",
            "sigma_sym",
            "sigma_minus",
            "sigma_plus",
            "area_arcmin2",
            "source_id",
        ]
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for i in range(ds["n_pts"]):
                w.writerow(
                    {
                        "z": f"{ds['z'][i]:.3f}",
                        "MUV": f"{ds['MUV'][i]:.6f}",
                        "width": f"{ds['width'][i]:.3f}",
                        "phi": f"{ds['phi'][i]:.8e}",
                        "sigma_sym": f"{ds['sigma'][i]:.8e}",
                        "sigma_minus": f"{ds['sigma_minus'][i]:.8e}",
                        "sigma_plus": f"{ds['sigma_plus'][i]:.8e}",
                        "area_arcmin2": f"{ds['area_arcmin2'][i]:.1f}",
                        "source_id": str(ds["source_id"][i]),
                    }
                )

    write_lf_csv(DATA_DIR / "uvlf_34_legacy.csv", ds34)
    write_lf_csv(DATA_DIR / "uvlf_42_z125.csv", ds42)
    write_lf_csv(DATA_DIR / "uvlf_ext_b21_d24.csv", dsext)
    write_lf_csv(DATA_DIR / "donnan24_all29_planck18.csv", _pack_dataset(d24_all, "d24_all"))

    with (DATA_DIR / "clustering_dalmasso24_jades.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(DALMASSO24_TABLE1[0].keys()))
        w.writeheader()
        w.writerows(DALMASSO24_TABLE1)

    summary = {
        "uvlf_34_npts": ds34["n_pts"],
        "uvlf_34_z": ds34["unique_z"],
        "uvlf_42_npts": ds42["n_pts"],
        "uvlf_42_z": ds42["unique_z"],
        "uvlf_ext_npts": dsext["n_pts"],
        "uvlf_ext_z": dsext["unique_z"],
        "uvlf_ext_muv_range": [float(dsext["MUV"].min()), float(dsext["MUV"].max())],
        "cosmology_check_b21_z5p9": {
            "MUV_raw": z59_bright_raw["MUV"],
            "MUV_planck18": z59_bright_p18["MUV"],
            "phi_raw": z59_bright_raw["phi"],
            "phi_planck18": z59_bright_p18["phi"],
        },
        "dalmasso24_n_zbins": len(DALMASSO24_TABLE1),
    }
    (DATA_DIR / "datasets_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    info = export_all_datasets()
    print(json.dumps(info, indent=2))
