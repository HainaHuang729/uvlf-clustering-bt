"""Fetch and parse verified external primary datasets from cached/live arXiv HTML tables
into `results/ext_datasets_20261201/`:
  1. Bouwens+22b (ApJ 940, 55; arXiv:2205.11526 Table 4): HFF lensing faint UV LFs (z~6,7,8).
  2. Finkelstein+24 (ApJL 969, L2; arXiv:2311.04279 Table 4): CEERS UV LFs (z~9,11,14).
  3. EIGER VI (Eilers+24; arXiv:2403.07986): z=6.25 [OIII] 3D clustering r0^GG & Table 2.
  4. Boera+19 (arXiv:1809.06980) + Nadler+21 (arXiv:2008.00022) small-scale k-ranges & bounds.
"""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import urllib.request
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = ROOT / "results/ext_datasets_20261201"
CACHE_DIR = Path(
    "/Users/amadeus/.gemini/antigravity/brain/3f315641-2394-46af-aa0f-8b8962189f01/scratch/ext_html"
)


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_tab = self.in_row = self.in_cell = False
        self.cur_tab: list[list[str]] = []
        self.cur_row: list[str] = []
        self.cur_cell: list[str] = []
        self.tables: list[list[list[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self.in_tab = True
            self.cur_tab = []
        elif tag == "tr" and self.in_tab:
            self.in_row = True
            self.cur_row = []
        elif tag in ("td", "th") and self.in_row:
            self.in_cell = True
            self.cur_cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self.in_cell:
            self.in_cell = False
            self.cur_row.append(" ".join("".join(self.cur_cell).split()))
        elif tag == "tr" and self.in_row:
            self.in_row = False
            self.cur_tab.append(self.cur_row)
        elif tag == "table" and self.in_tab:
            self.in_tab = False
            self.tables.append(self.cur_tab)

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.cur_cell.append(data)


def _get_html(arxiv_id: str) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"{arxiv_id}.html"
    if not p.exists() or p.stat().st_size < 10000:
        url = f"https://arxiv.org/html/{arxiv_id}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            p.write_bytes(resp.read())
    return p.read_text(errors="ignore")


def _parse_muv_cell(cell: str) -> float:
    clean = cell.replace("−", "-").replace("‡", "").strip()
    m = re.search(r"-?\d+\.\d+", clean)
    if not m:
        raise ValueError(f"Cannot parse MUV from {cell!r}")
    val = float(m.group(0))
    return -abs(val)


def _parse_val_pm(cell: str, scale: float = 1.0) -> dict[str, Any]:
    """Parse cells like '0.059+0.045−0.017{}_{-0.017}^{+0.045}' or '<<0.068'."""
    s = cell.replace("−", "-").replace(" ", "")
    if s.startswith("<<") or s.startswith("<"):
        m = re.search(r"([0-9.eE+-]+)", s)
        assert m is not None
        return {
            "is_upper_limit": True,
            "upper_1sigma": float(m.group(1)) * scale,
            "phi": None,
            "sigma_plus": None,
            "sigma_minus": None,
        }
    m = re.match(r"^([0-9.]+)\+([0-9.]+)-([0-9.]+)", s)
    if not m:
        raise ValueError(f"Cannot parse phi+sigp-sigm from {cell!r}")
    return {
        "is_upper_limit": False,
        "phi": float(m.group(1)) * scale,
        "sigma_plus": float(m.group(2)) * scale,
        "sigma_minus": float(m.group(3)) * scale,
        "upper_1sigma": None,
    }


def parse_bouwens22b() -> dict[str, Any]:
    tp = _TableParser()
    tp.feed(_get_html("2205.11526"))
    t4 = tp.tables[11]
    assert len(t4) == 32, f"Unexpected Bouwens22b T4 row count: {len(t4)}"
    # Upper block rows 3..18 contain z~2 (cols 0,1), z~4 (2,3), z~6 (4,5), z~8 (6,7)
    # Lower block rows 19..31 contain z~3 (0,1), z~5 (2,3), z~7 (4,5), z~9 (6,7)
    assert "z\\sim 6" in " ".join(t4[2])
    assert "z\\sim 7" in " ".join(t4[17])

    records: list[dict[str, Any]] = []
    block_defs = [
        (6, 5.9, range(3, 17), 4),
        (8, 7.9, range(3, 17), 6),
        (7, 6.8, range(18, 32), 4),
    ]
    for zint, zmean, r_idx_range, c_idx in block_defs:
        for r_i in r_idx_range:
            row = t4[r_i]
            if len(row) <= c_idx + 1:
                continue
            mcell, pcell = row[c_idx].strip(), row[c_idx + 1].strip()
            if not mcell or not pcell:
                continue
            muv = _parse_muv_cell(mcell)
            vals = _parse_val_pm(pcell, scale=1.0)
            records.append(
                {
                    "z_sample": f"z~{zint}",
                    "z": zmean,
                    "MUV": muv,
                    "width": 0.50,
                    "area_arcmin2": 29.4,  # 6 HFF clusters x 4.9 arcmin^2 (Table 1)
                    **vals,
                }
            )
    return {
        "source": "Bouwens et al. (2022b, ApJ 940, 55; arXiv:2205.11526, Table 4)",
        "cosmology": {"h": 0.70, "Om0": 0.30, "OL0": 0.70},
        "total_hff_area_arcmin2": 29.4,
        "records": records,
    }


def parse_finkelstein24() -> dict[str, Any]:
    tp = _TableParser()
    tp.feed(_get_html("2311.04279"))
    t4 = tp.tables[7]
    assert len(t4) == 24, f"Unexpected Finkelstein24 T4 row count: {len(t4)}"
    cur_z: float | None = None
    z_map = {"9": 9.0, "11": 11.0, "14": 14.0}
    records: list[dict[str, Any]] = []
    for row in t4[2:]:
        if len(row) == 1 and "z" in row[0]:
            m = re.search(r"(\d+)", row[0])
            assert m is not None and m.group(1) in z_map
            cur_z = z_map[m.group(1)]
            continue
        if len(row) < 4 or not row[0].strip():
            continue
        assert cur_z is not None
        muv = _parse_muv_cell(row[0])
        n_cand = int(row[1].strip())
        vals = _parse_val_pm(row[2], scale=1e-5)
        veff = float(row[3].strip())
        records.append(
            {
                "z": cur_z,
                "MUV": muv,
                "width": 0.50,
                "N_cand": n_cand,
                "V_eff_Mpc3": veff,
                "area_arcmin2": 88.1,
                **vals,
            }
        )
    return {
        "source": "Finkelstein et al. (2024, ApJL 969, L2; arXiv:2311.04279, Table 4)",
        "cosmology": {"h": 0.6736, "Om0": 0.3153, "OL0": 0.6847, "already_planck18": True},
        "area_arcmin2": 88.1,
        "records": records,
    }


def parse_eiger24() -> dict[str, Any]:
    tp = _TableParser()
    tp.feed(_get_html("2403.07986"))
    t2 = tp.tables[3]
    assert "Rmin" in t2[0][0], f"Unexpected EIGER T2 header: {t2[0]}"
    chi_rows = []
    for row in t2[2:]:
        if len(row) < 9:
            continue
        rmin, rmax = float(row[0]), float(row[1])
        chi_s, chi_e = row[8].replace("±", "+-").split("+-")
        chi_rows.append(
            {
                "R_min_hmpc": rmin,
                "R_max_hmpc": rmax,
                "chi_GG": float(chi_s),
                "chi_GG_err": float(chi_e),
            }
        )
    return {
        "source": "Eilers et al. (2024, EIGER VI; arXiv:2403.07986)",
        "cosmology_paper": {"h": 0.6766, "Om0": 0.3097, "OL0": 0.6889},
        "flamingo_cosmo": {"h": 0.681, "Om0": 0.306, "sigma8": 0.807},
        "z_mean": 6.25,
        "z_range": [5.95, 6.55],
        "r0_GG_hmpc": 4.1,
        "r0_GG_err_hmpc": 0.3,
        "gamma_GG_fixed": 1.8,
        "free_fit": {"r0_GG_hmpc": 3.9, "r0_GG_err": 0.4, "gamma_GG": 1.9, "gamma_err": 0.1},
        "flamingo_log10_Mhalo_min_OIII": {"median": 10.56, "err_plus": 0.05, "err_minus": 0.03},
        "chi_GG_table2": chi_rows,
    }


def parse_smallscale_lit() -> dict[str, Any]:
    tp18 = _TableParser()
    tp18.feed(_get_html("1809.06980"))
    log_k_kms = [float(r[0]) for r in tp18.tables[23][1:] if r and r[0]]
    return {
        "boera19_hires_lya": {
            "source": "Boera et al. (2019, ApJ 872, 101; arXiv:1809.06980)",
            "z_bins": [4.2, 4.6, 5.0],
            "log10_k_kms_range": [min(log_k_kms), max(log_k_kms)],
            "n_kbins": len(log_k_kms),
            "note": "Probes up to k_vel = 10^-0.7 = 0.200 s/km (k ~ 16.0 h/Mpc at z=5.0), thermal/WDM regime m_WDM > 5.3 keV.",
        },
        "nadler21_mw_sats": {
            "source": "Nadler et al. (2021, PRL 126, 091101; arXiv:2008.00022)",
            "m_WDM_95_keV": 6.5,
            "lambda_fs_95_hkpc": 10.0,
            "M_hm_formula": "5e8 * (m_WDM / 3 keV)^(-10/3) M_sun",
            "derived_M_hm_95_msun": 5e8 * ((6.5 / 3.0) ** (-10.0 / 3.0)),
            "note": "Milky Way satellite luminosity function constrains halo mass function down to ~10^8 M_sun (k_hm ~ 40 h/Mpc).",
        },
        "cobe_firas_and_pixie_mu": {
            "firas_95_abs_mu": 9.0e-5,
            "bianchini22_firas_reanalysis_95_abs_mu": 4.7e-5,
            "pixie_forecast_95_abs_mu": 2.0e-8,
            "window_formula_source": "Chluba, Erickcek & Ben-Dayan (2012, ApJ 758, 76)",
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    b22 = parse_bouwens22b()
    f24 = parse_finkelstein24()
    eig = parse_eiger24()
    lit = parse_smallscale_lit()

    (OUT_DIR / "bouwens22b_hff_faint.json").write_text(json.dumps(b22, indent=2))
    (OUT_DIR / "finkelstein24_ceers_uvlf.json").write_text(json.dumps(f24, indent=2))
    (OUT_DIR / "eiger_eilers24_clustering.json").write_text(json.dumps(eig, indent=2))
    (OUT_DIR / "smallscale_probes_lit.json").write_text(json.dumps(lit, indent=2))

    print("=== Bouwens+22b HFF Table 4 (detections at z~6,7,8 with M_UV > -16.5) ===")
    for r in b22["records"]:
        if (not r["is_upper_limit"]) and r["MUV"] > -16.5:
            print(f"  {r['z_sample']} z={r['z']} MUV={r['MUV']:6.2f} phi={r['phi']:.4f} +{r['sigma_plus']:.4f}/-{r['sigma_minus']:.4f}")
    print("=== Finkelstein+24 CEERS Table 4 (all rows) ===")
    for r in f24["records"]:
        if r["is_upper_limit"]:
            print(f"  z={r['z']:4.1f} MUV={r['MUV']:6.2f} N={r['N_cand']} 1sig_upper<{r['upper_1sigma']:.2e}")
        else:
            print(f"  z={r['z']:4.1f} MUV={r['MUV']:6.2f} N={r['N_cand']} phi={r['phi']:.2e} +{r['sigma_plus']:.2e}/-{r['sigma_minus']:.2e}")
    print("=== EIGER VI ===")
    print(f"  r0_GG={eig['r0_GG_hmpc']}±{eig['r0_GG_err_hmpc']} h^-1 cMpc, logM_min={eig['flamingo_log10_Mhalo_min_OIII']}")
    print("=== Small-scale lit ===")
    print(" ", lit)


if __name__ == "__main__":
    main()
