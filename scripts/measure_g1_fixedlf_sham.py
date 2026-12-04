"""Direct-catalog Fixed-UVLF SHAM and galaxy-bias measurement for G1 (gravityCU 512^3).

Reads compact halo catalogs (snap_z*_halos.npz) and CIC matter density fields
(snap_z*_deltam256.npy) across L = 25, 50, 128 h^-1 Mpc for PL, BT1, and BT10.
Enforces strict M200m >= 100 * m_part completeness and bounded observational UVLF
support (no silent extrapolation). Measures direct b_g(k) = P_gm(k)/P_mm(k) as
a function of both M_UV and cumulative number density n_cum, propagates LF
uncertainties, compares against Tinker+2010, and decomposes Delta b_g into
intrinsic halo-bias shift vs host-mass reweighting.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import rfftn
from scipy.integrate import quad
from scipy.interpolate import interp1d

H = 0.6736
OM0 = 0.3153
OL0 = 0.6847
NS = 0.9649
SIGMA8_PL = 0.8111
G_GRAV = 43.0092
H0 = 100.0 * H
DELTA_C = 1.686


def growth_factor(z: float) -> float:
    def unnorm(zv: float) -> float:
        a = 1.0 / (1.0 + zv)
        val, _ = quad(lambda ap: 1.0 / (ap * math.sqrt(OM0 / ap**3 + OL0)) ** 3, 0.0, a, epsrel=1e-10)
        return math.sqrt(OM0 / a**3 + OL0) * val

    return unnorm(z) / unnorm(0.0)


def halo_bias_tinker10_200m(nu: np.ndarray) -> np.ndarray:
    """Tinker et al. (2010) Delta=200m linear halo bias."""
    y = math.log10(200.0)
    xp = math.exp(-((4.0 / y) ** 4))
    A = 1.0 + 0.24 * y * xp
    a = 0.44 * y - 0.88
    B = 0.183
    b = 1.5
    C = 0.019 + 0.107 * y + 0.19 * xp
    c = 2.4
    nu_c = np.maximum(np.asarray(nu, dtype=np.float64), 1e-4)
    return 1.0 - A * (nu_c**a) / (nu_c**a + DELTA_C**a) + B * (nu_c**b) + C * (nu_c**c)


def build_sigma_interpolator(pl_pk_path: Path, kp: float | None, ms: float | None) -> interp1d:
    data = np.loadtxt(pl_pk_path, dtype=np.float64)
    k_h = np.asarray(data[:, 0], dtype=np.float64)
    p_h3 = np.asarray(data[:, 1], dtype=np.float64)
    order = np.argsort(k_h)
    k_h, p_h3 = k_h[order], p_h3[order].copy()
    if kp is not None and ms is not None and abs(ms - NS) > 1e-9:
        msk = k_h > float(kp)
        p_h3[msk] *= (k_h[msk] / float(kp)) ** (float(ms) - NS)

    rho_m0_msun_mpc3 = OM0 * (3.0 * (H0**2) / (8.0 * math.pi * G_GRAV)) * 1.0e10
    logm_grid = np.linspace(6.0, 16.0, 401)
    r_hmpc = ((3.0 * (10.0**logm_grid) / (4.0 * math.pi * rho_m0_msun_mpc3)) ** (1.0 / 3.0)) * H
    ln_k = np.log(k_h)
    k3_p = (k_h**3) * p_h3 / (2.0 * math.pi * math.pi)
    sig0 = np.empty_like(logm_grid)
    for i, r in enumerate(r_hmpc):
        x = k_h * r
        w = np.where(x < 1e-4, 1.0 - 0.1 * x * x, 3.0 * (np.sin(x) - x * np.cos(x)) / (x**3))
        sig0[i] = math.sqrt(max(float(np.trapezoid(k3_p * (w**2), ln_k)), 0.0))
    return interp1d(logm_grid, sig0, kind="cubic", bounds_error=False, fill_value="extrapolate")


def cic_deposit_3d(pos: np.ndarray, box: float, n_grid: int) -> np.ndarray:
    grid = np.zeros((n_grid, n_grid, n_grid), dtype=np.float32)
    inv_dx = float(n_grid) / box
    n_tot = pos.shape[0]
    chunk = 1_000_000
    for i0 in range(0, n_tot, chunk):
        i1 = min(n_tot, i0 + chunk)
        p = np.mod(pos[i0:i1] * inv_dx, float(n_grid))
        idx0 = np.floor(p).astype(np.int32)
        f = (p - idx0).astype(np.float32)
        idx1 = (idx0 + 1) % n_grid
        for ox in (0, 1):
            wx = f[:, 0] if ox else (1.0 - f[:, 0])
            ix = idx1[:, 0] if ox else idx0[:, 0]
            for oy in (0, 1):
                wy = wx * (f[:, 1] if oy else (1.0 - f[:, 1]))
                iy = idx1[:, 1] if oy else idx0[:, 1]
                for oz in (0, 1):
                    wxyz = wy * (f[:, 2] if oz else (1.0 - f[:, 2]))
                    iz = idx1[:, 2] if oz else idx0[:, 2]
                    np.add.at(grid, (ix, iy, iz), wxyz)
    mean_c = float(np.mean(grid, dtype=np.float64))
    if mean_c <= 0.0:
        return grid
    grid /= np.float32(mean_c)
    grid -= np.float32(1.0)
    return grid


def compute_dk_deconv(delta: np.ndarray, box_mpc: float, workers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = delta.shape[0]
    dk = (rfftn(delta, workers=workers) / float(n**3)).astype(np.complex64, copy=False)
    kf = 2.0 * math.pi / box_mpc
    kx = np.fft.fftfreq(n, d=1.0 / n) * kf
    ky = kx
    kz = np.fft.rfftfreq(n, d=1.0 / n) * kf

    sx = (np.sinc(kx * (box_mpc / (2.0 * math.pi * n))) ** 2).astype(np.float32)
    sy = (np.sinc(ky * (box_mpc / (2.0 * math.pi * n))) ** 2).astype(np.float32)
    sz = (np.sinc(kz * (box_mpc / (2.0 * math.pi * n))) ** 2).astype(np.float32)
    w_cic = sx[:, None, None] * sy[None, :, None] * sz[None, None, :]
    dk /= np.maximum(w_cic, np.float32(1.0e-6))

    k2 = (kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2).astype(np.float32)
    kmag = np.sqrt(k2)
    mult = np.full(kmag.shape, 2.0, dtype=np.float32)
    mult[:, :, 0] = 1.0
    if n % 2 == 0:
        mult[:, :, -1] = 1.0
    return dk, kmag, mult


def bin_power_from_dk(
    dk1: np.ndarray, dk2: np.ndarray | None, kmag: np.ndarray, mult: np.ndarray, box_mpc: float, k_edges_mpc: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if dk2 is None:
        p3d = (dk1.real**2 + dk1.imag**2) * np.float32(box_mpc**3)
    else:
        p3d = (dk1.real * dk2.real + dk1.imag * dk2.imag) * np.float32(box_mpc**3)

    k_flat = kmag.ravel()
    p_flat = p3d.ravel()
    m_flat = mult.ravel()
    nb = len(k_edges_mpc) - 1
    k_mean = np.full(nb, np.nan)
    p_mean = np.full(nb, np.nan)
    modes = np.zeros(nb)
    for b in range(nb):
        sel = (k_flat >= k_edges_mpc[b]) & (k_flat < k_edges_mpc[b + 1]) & (k_flat > 0.0)
        if np.any(sel):
            w = m_flat[sel].astype(np.float64)
            modes[b] = float(np.sum(w))
            k_mean[b] = float(np.sum(w * k_flat[sel]) / modes[b])
            p_mean[b] = float(np.sum(w * p_flat[sel]) / modes[b])
    return k_mean, p_mean, modes


def measure_sample_bias(
    com_sel: np.ndarray,
    dk_m: np.ndarray,
    kmag: np.ndarray,
    mult: np.ndarray,
    k_mm_h: np.ndarray,
    p_mm: np.ndarray,
    modes_mm: np.ndarray,
    k_edges_mpc: np.ndarray,
    box_mpc: float,
    box_hmpc: float,
    mesh_grid: int,
    workers: int,
) -> dict[str, Any]:
    delta_g = cic_deposit_3d(com_sel, box_mpc, mesh_grid)
    dk_g, _, _ = compute_dk_deconv(delta_g, box_mpc, workers)
    _, p_gm, _ = bin_power_from_dk(dk_g, dk_m, kmag, mult, box_mpc, k_edges_mpc)
    b_of_k = p_gm / p_mm

    def avg_window(k_lo: float, k_hi: float) -> float | None:
        sel = np.isfinite(b_of_k) & np.isfinite(k_mm_h) & (modes_mm > 0) & (k_mm_h >= k_lo) & (k_mm_h <= k_hi)
        if not np.any(sel):
            return None
        w = modes_mm[sel]
        return float(np.sum(w * b_of_k[sel]) / np.sum(w))

    # Native large-scale linear bias window adapted by box size
    lin_hi = 0.16 if box_hmpc >= 100.0 else (0.30 if box_hmpc >= 45.0 else 0.55)
    b_lin = avg_window(0.0, lin_hi)
    if b_lin is None:
        valid = np.where(np.isfinite(b_of_k) & (modes_mm > 0))[0]
        if valid.size > 0:
            sel_i = valid[:2]
            b_lin = float(np.sum(modes_mm[sel_i] * b_of_k[sel_i]) / np.sum(modes_mm[sel_i]))

    return {
        "b_lin": b_lin,
        "b_match_25_50_128": avg_window(0.24, 0.65),
        "b_match_50_128": avg_window(0.12, 0.35),
        "k_hmpc": [float(x) if np.isfinite(x) else None for x in k_mm_h],
        "b_of_k": [float(x) if np.isfinite(x) else None for x in b_of_k],
    }


def build_cumulative_lf_curve(bins: list[dict[str, Any]], phi_override: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return strictly increasing (M_grid, n_cum_Mpc3) strictly within observed bin support."""
    bs = sorted(bins, key=lambda r: float(r["MUV"]))
    phis = np.array([float(b["phi"]) for b in bs], dtype=float) if phi_override is None else phi_override
    widths = np.array([float(b["width"]) for b in bs], dtype=float)
    centers = np.array([float(b["MUV"]) for b in bs], dtype=float)

    edges_lo = centers - 0.5 * widths
    edges_hi = centers + 0.5 * widths
    m_min_sup = float(edges_lo[0])
    m_max_sup = float(edges_hi[-1])

    # Build monotonic cumulative density at exact upper edge of each bin, resolving small gaps smoothly
    m_pts = [m_min_sup]
    n_pts = [0.0]
    cum = 0.0
    for i in range(len(bs)):
        if edges_lo[i] > m_pts[-1] + 1e-6:
            # Small unobserved gap (e.g. -19.0 to -18.8 in Donnan+24): bridge linearly
            m_pts.append(float(edges_lo[i]))
            n_pts.append(cum)
        cum += max(float(phis[i]), 1e-15) * float(widths[i])
        m_pts.append(float(edges_hi[i]))
        n_pts.append(cum)

    m_pts_arr = np.asarray(m_pts, dtype=float)
    n_pts_arr = np.asarray(n_pts, dtype=float)
    # Dense uniform 0.01 mag grid with strictly monotonic cumulative density
    m_dense = np.arange(m_min_sup, m_max_sup + 0.005, 0.01)
    n_dense = np.interp(m_dense, m_pts_arr, n_pts_arr)
    # Enforce strict monotonicity for clean inversion
    n_dense = np.maximum.accumulate(np.maximum(n_dense, 0.0))
    return m_dense, n_dense, m_min_sup, m_max_sup


def sample_lf_realizations(bins: list[dict[str, Any]], n_draw: int, rng: np.random.Generator) -> np.ndarray:
    bs = sorted(bins, key=lambda r: float(r["MUV"]))
    phis = np.array([float(b["phi"]) for b in bs], dtype=float)
    sm = np.array([float(b["sigma_minus"]) for b in bs], dtype=float)
    sp = np.array([float(b["sigma_plus"]) for b in bs], dtype=float)
    draws = np.empty((n_draw, len(bs)), dtype=float)
    z_norm = rng.standard_normal((n_draw, len(bs)))
    sigs = np.where(z_norm >= 0.0, sp[None, :], sm[None, :])
    draws = np.maximum(phis[None, :] + z_norm * sigs, phis[None, :] * 0.05)
    return draws


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure fixed-UVLF SHAM galaxy bias for G1.")
    ap.add_argument("--g1-dir", type=Path, required=True)
    ap.add_argument("--uvlf-json", type=Path, required=True)
    ap.add_argument("--pl-pk", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-lf-mc", type=int, default=30)
    args = ap.parse_args()

    obs_lf = json.loads(args.uvlf_json.read_text(encoding="utf-8"))
    boxes = [25, 50, 128]
    models = [("PL", None, None), ("BT1", 1.0, 1.5), ("BT10", 10.0, 1.5)]
    z_list = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 10.6, 11.0, 12.5]

    sig_fns = {m: build_sigma_interpolator(args.pl_pk, kp, ms) for m, kp, ms in models}
    summaries: dict[tuple[int, str], dict[str, Any]] = {}
    for L in boxes:
        for m, _, _ in models:
            rid = f"{m}_L{L}_N512_s1"
            summaries[(L, m)] = json.loads((args.g1_dir / rid / "summary.json").read_text(encoding="utf-8"))

    rng = np.random.default_rng(20261203)
    ncum_targets_log10 = [-4.75, -4.5, -4.25, -4.0, -3.75, -3.5, -3.25, -3.0, -2.75, -2.5, -2.25, -2.0, -1.75, -1.5]
    muv_thresh_targets = np.arange(-22.5, -15.99, 0.5).tolist()

    results: dict[str, Any] = {
        "meta": {"boxes_hMpc": boxes, "models": [m[0] for m in models], "z_list": z_list, "completeness_npart_min": 100},
        "by_z": {},
    }

    for z_t in z_list:
        z_str = f"{z_t:.1f}" if f"{z_t:.1f}" in obs_lf else f"{z_t:g}"
        z_tag = f"{z_t:05.2f}".replace(".", "p")
        d_z = growth_factor(z_t)
        lf_entry = obs_lf[z_str]
        bins_obs = sorted(lf_entry["bins"], key=lambda r: float(r["MUV"]))
        m_lf_grid, n_lf_cum, m_sup_bright, m_sup_faint = build_cumulative_lf_curve(bins_obs)
        mc_phis = sample_lf_realizations(bins_obs, args.n_lf_mc, rng)
        mc_curves = [build_cumulative_lf_curve(bins_obs, mc_phis[r])[1] for r in range(args.n_lf_mc)]

        z_out: dict[str, Any] = {
            "z_target": z_t,
            "uvlf_source": lf_entry["source"],
            "m_uv_support": [m_sup_bright, m_sup_faint],
            "obs_bins": bins_obs,
            "by_box": {},
        }

        for L in boxes:
            box_hmpc = float(L)
            box_mpc = box_hmpc / H
            vol_mpc3 = box_mpc**3
            # Common log k_edges in Mpc^-1 spanning from k_fund up to 2.0 h/Mpc
            k_edges_mpc = np.geomspace(2.0 * math.pi / box_mpc * 0.99, 2.0 * H, 11)

            # Preload catalogs and density fields for PL, BT1, BT10 in box L
            cat_cache: dict[str, dict[str, Any]] = {}
            for m, _, _ in models:
                rid = f"{m}_L{L}_N512_s1"
                rdir = args.g1_dir / rid
                hz = np.load(rdir / f"snap_z{z_tag}_halos.npz")
                dm = np.load(rdir / f"snap_z{z_tag}_deltam256.npy")
                mesh_grid = dm.shape[0]
                m_part = float(hz["m_particle_msun"])
                m200m = np.asarray(hz["m200m_msun"], dtype=np.float64)
                com = np.asarray(hz["com_mpc"], dtype=np.float64)

                # Strict >= 100 particles completeness cut
                comp_mask = m200m >= (100.0 * m_part)
                m_comp = m200m[comp_mask]
                com_comp = com[comp_mask]
                order = np.argsort(-m_comp)  # descending mass
                m_comp = m_comp[order]
                com_comp = com_comp[order]
                n_comp = int(m_comp.size)
                nu_comp = (
                    DELTA_C / (sig_fns[m](np.log10(np.maximum(m_comp, 1e5))) * d_z)
                    if n_comp > 0
                    else np.empty(0, dtype=np.float64)
                )
                bt10_comp = halo_bias_tinker10_200m(nu_comp) if n_comp > 0 else np.empty(0, dtype=np.float64)

                dk_m, kmag, mult = compute_dk_deconv(dm, box_mpc, args.workers)
                k_mm_mpc, p_mm, modes_mm = bin_power_from_dk(dk_m, None, kmag, mult, box_mpc, k_edges_mpc)
                k_mm_h = k_mm_mpc / H
                del dm

                # 1) b_g(n_cum)
                ncum_rows = []
                for lgn in ncum_targets_log10:
                    ncum_val = 10.0**lgn
                    n_req = int(round(ncum_val * vol_mpc3))
                    if n_req < 20 or n_req > n_comp:
                        continue
                    b_res = measure_sample_bias(
                        com_comp[:n_req], dk_m, kmag, mult, k_mm_h, p_mm, modes_mm, k_edges_mpc, box_mpc, box_hmpc, mesh_grid, args.workers
                    )
                    b_res.update(
                        {
                            "log10_n_cum": lgn,
                            "n_req": n_req,
                            "log10_M_thresh": round(math.log10(float(m_comp[n_req - 1])), 4),
                            "log10_M_mean": round(math.log10(float(np.mean(m_comp[:n_req]))), 4),
                            "nu_mean": round(float(np.mean(nu_comp[:n_req])), 4),
                            "b_T10_mean": round(float(np.mean(bt10_comp[:n_req])), 4),
                        }
                    )
                    ncum_rows.append(b_res)

                # 2) Deterministic SHAM mapping M_UV(M_h) within observed LF support
                n_h_cum = (np.arange(n_comp, dtype=np.float64) + 0.5) / vol_mpc3
                in_sup = (n_h_cum >= max(n_lf_cum[0], 1e-15)) & (n_h_cum <= n_lf_cum[-1])
                muv_assigned = np.full(n_comp, np.nan, dtype=np.float64)
                if np.any(in_sup):
                    muv_assigned[in_sup] = np.interp(n_h_cum[in_sup], n_lf_cum, m_lf_grid)

                # Store compact M_UV(M_h) summary curve at log10_M grid
                muv_mh_curve = []
                for idx_pt in np.unique(np.geomspace(1, max(1, n_comp), num=min(40, max(1, n_comp)), dtype=int)) - 1:
                    if 0 <= idx_pt < n_comp and np.isfinite(muv_assigned[idx_pt]):
                        muv_mh_curve.append(
                            {
                                "log10_M_msun": round(math.log10(float(m_comp[idx_pt])), 4),
                                "nu": round(float(nu_comp[idx_pt]), 4),
                                "M_UV": round(float(muv_assigned[idx_pt]), 4),
                                "n_cum_mpc3": float(n_h_cum[idx_pt]),
                            }
                        )

                # Verify mock binned LF vs obs bins
                mock_lf_check = []
                if np.any(in_sup):
                    m_gal = muv_assigned[in_sup]
                    for b in bins_obs:
                        lo = float(b["MUV"]) - 0.5 * float(b["width"])
                        hi = float(b["MUV"]) + 0.5 * float(b["width"])
                        cnt_b = int(np.sum((m_gal >= lo) & (m_gal < hi)))
                        phi_mock = float(cnt_b) / (vol_mpc3 * float(b["width"]))
                        mock_lf_check.append(
                            {
                                "MUV": b["MUV"],
                                "obs_phi": b["phi"],
                                "mock_phi": phi_mock,
                                "mock_cnt": cnt_b,
                                "mock_over_obs": round(phi_mock / b["phi"], 4) if b["phi"] > 0 else None,
                            }
                        )

                # 3) b_g(< M_UV) at 0.5 mag thresholds + LF uncertainty Monte Carlo on n_req
                muv_rows = []
                for m_th in muv_thresh_targets:
                    if not (m_sup_bright + 0.05 <= m_th <= m_sup_faint + 1e-6):
                        continue
                    ncum_req = float(np.interp(m_th, m_lf_grid, n_lf_cum))
                    n_req = int(round(ncum_req * vol_mpc3))
                    if n_req < 20 or n_req > n_comp:
                        continue
                    b_res = measure_sample_bias(
                        com_comp[:n_req], dk_m, kmag, mult, k_mm_h, p_mm, modes_mm, k_edges_mpc, box_mpc, box_hmpc, mesh_grid, args.workers
                    )
                    # Propagate LF error via MC counts (reuse cached halo samples where valid)
                    b_mc = []
                    for n_mc in mc_curves:
                        nr_mc = int(round(float(np.interp(m_th, m_lf_grid, n_mc)) * vol_mpc3))
                        if 20 <= nr_mc <= n_comp:
                            # Fast mass-matched bias re-eval only on 10 unique percentile steps or direct T10-scaled delta
                            b_mc.append(nr_mc)
                    # Evaluate direct bias at 16th and 84th percentile N_req from LF MC
                    b_lo_mc, b_hi_mc = None, None
                    if len(b_mc) >= 5:
                        n_p16 = int(round(np.percentile(b_mc, 16)))
                        n_p84 = int(round(np.percentile(b_mc, 84)))
                        b16 = measure_sample_bias(
                            com_comp[:n_p16], dk_m, kmag, mult, k_mm_h, p_mm, modes_mm, k_edges_mpc, box_mpc, box_hmpc, mesh_grid, args.workers
                        )["b_lin"]
                        b84 = measure_sample_bias(
                            com_comp[:n_p84], dk_m, kmag, mult, k_mm_h, p_mm, modes_mm, k_edges_mpc, box_mpc, box_hmpc, mesh_grid, args.workers
                        )["b_lin"]
                        if b16 is not None and b84 is not None:
                            b_lo_mc, b_hi_mc = min(b16, b84), max(b16, b84)

                    b_res.update(
                        {
                            "MUV_lim": float(m_th),
                            "n_cum_mpc3": ncum_req,
                            "n_req": n_req,
                            "log10_M_thresh": round(math.log10(float(m_comp[n_req - 1])), 4),
                            "log10_M_mean": round(math.log10(float(np.mean(m_comp[:n_req]))), 4),
                            "nu_mean": round(float(np.mean(nu_comp[:n_req])), 4),
                            "b_T10_mean": round(float(np.mean(bt10_comp[:n_req])), 4),
                            "b_lin_lf_p16": round(b_lo_mc, 4) if b_lo_mc is not None else None,
                            "b_lin_lf_p84": round(b_hi_mc, 4) if b_hi_mc is not None else None,
                        }
                    )
                    muv_rows.append(b_res)

                cat_cache[m] = {
                    "m_comp": m_comp,
                    "com_comp": com_comp,
                    "n_comp": n_comp,
                    "m_100part_msun": 100.0 * m_part,
                    "dk_m": dk_m,
                    "kmag": kmag,
                    "mult": mult,
                    "k_mm_h": k_mm_h,
                    "p_mm": p_mm,
                    "modes_mm": modes_mm,
                    "mesh_grid": mesh_grid,
                    "ncum_rows": ncum_rows,
                    "muv_rows": muv_rows,
                    "muv_mh_curve": muv_mh_curve,
                    "mock_lf_check": mock_lf_check,
                }

            # 4) Exact Mass-Reweighting vs Intrinsic-Bias Decomposition (BT vs PL at fixed M_UV)
            decomp_rows: dict[str, list[dict[str, Any]]] = {"BT1": [], "BT10": []}
            pl_muv_map = {r["MUV_lim"]: r for r in cat_cache["PL"]["muv_rows"]}
            for bt_mod in ("BT1", "BT10"):
                bt_muv_map = {r["MUV_lim"]: r for r in cat_cache[bt_mod]["muv_rows"]}
                bc = cat_cache[bt_mod]
                for m_th in sorted(set(pl_muv_map) & set(bt_muv_map)):
                    rp, rb = pl_muv_map[m_th], bt_muv_map[m_th]
                    if rp["b_lin"] is None or rb["b_lin"] is None:
                        continue
                    m_th_pl_msun = 10.0 ** rp["log10_M_thresh"]
                    sel_same_m = bc["m_comp"] >= m_th_pl_msun
                    cnt_same_m = int(np.sum(sel_same_m))
                    if cnt_same_m < 20:
                        continue
                    b_bt_at_mpl = measure_sample_bias(
                        bc["com_comp"][sel_same_m],
                        bc["dk_m"],
                        bc["kmag"],
                        bc["mult"],
                        bc["k_mm_h"],
                        bc["p_mm"],
                        bc["modes_mm"],
                        k_edges_mpc,
                        box_mpc,
                        box_hmpc,
                        bc["mesh_grid"],
                        args.workers,
                    )["b_lin"]
                    if b_bt_at_mpl is None:
                        continue
                    db_tot = rb["b_lin"] - rp["b_lin"]
                    db_intrinsic = b_bt_at_mpl - rp["b_lin"]
                    db_reweight = rb["b_lin"] - b_bt_at_mpl
                    decomp_rows[bt_mod].append(
                        {
                            "MUV_lim": float(m_th),
                            "b_PL": round(rp["b_lin"], 4),
                            "b_BT": round(rb["b_lin"], 4),
                            "b_BT_at_M_PL": round(b_bt_at_mpl, 4),
                            "delta_b_total": round(db_tot, 4),
                            "delta_b_intrinsic_fixedM": round(db_intrinsic, 4),
                            "delta_b_host_reweight": round(db_reweight, 4),
                            "rel_diff": round(rb["b_lin"] / rp["b_lin"] - 1.0, 4),
                            "delta_log10M_thresh": round(rb["log10_M_thresh"] - rp["log10_M_thresh"], 4),
                        }
                    )

            # Strip heavy arrays from output dictionary
            box_summary: dict[str, Any] = {
                "box_hmpc": L,
                "k_fund_hmpc": round(2.0 * math.pi / box_hmpc, 4),
                "models": {},
                "decomposition_vs_PL": decomp_rows,
            }
            for m, _, _ in models:
                c = cat_cache[m]
                box_summary["models"][m] = {
                    "n_complete_halos": c["n_comp"],
                    "m_100part_log10": round(math.log10(c["m_100part_msun"]), 4),
                    "ncum_bias": c["ncum_rows"],
                    "muv_bias": c["muv_rows"],
                    "muv_mh_curve": c["muv_mh_curve"],
                    "mock_lf_check": c["mock_lf_check"],
                }
            z_out["by_box"][str(L)] = box_summary
        results["by_z"][f"{z_t:g}"] = z_out
        print(f"[z={z_t:g}] Done across boxes {boxes}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out}", flush=True)


if __name__ == "__main__":
    main()
