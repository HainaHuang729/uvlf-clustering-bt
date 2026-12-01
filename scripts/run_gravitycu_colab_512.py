"""Run 512^3 fixed-As high-z N-body + online nonlinear xi_gg(r)/w(theta) on Colab A100 via gravityCU.

Suite (L = 64 h^-1 Mpc = 95.0119 Mpc):
  1. PL       (z_init=50, 512^3)
  2. BT1      (kp=1.0, ms=1.5, z_init=50, 512^3)
  3. BT1_ms2  (kp=1.0, ms=2.0, z_init=50, 512^3)
  4. BT1_ms25 (kp=1.0, ms=2.5, z_init=50, 512^3)
  5. PL_z100  (z_init=100, 512^3 -> convergence check vs z_init=50)

Saves incremental checkpoint JSON after every completed model.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import time
from typing import Any

import numpy as np
from scipy.fft import irfftn, rfftn
from scipy.integrate import quad
from scipy.spatial import cKDTree
from scipy.special import j0, ndtr

H = 0.6736
H0 = 100.0 * H
OM0 = 0.3153
OB0 = 0.0493
OL0 = 0.6847
NS = 0.9649
SIGMA8_PL = 0.8111
G_GRAV = 43.0092
C_KM_S = 299792.458
KAPPA_UV = 1.15e-28
MUV_ZEROPOINT = 51.63
T_STAR_CAP_REF = 0.50
YR_PER_S = 365.25 * 86400.0
MPC_KM = 3.0856775814913673e19

SNAP_Z_TARGETS = [
    (10.0, 1.0 / 11.0),
    (8.0, 1.0 / 9.0),
    (6.0, 1.0 / 7.0),
]

DEFAULT_MODELS = [
    ("PL", None, None, 50.0),
    ("BT1", 1.0, 1.5, 50.0),
    ("PL_z100", None, None, 100.0),
    ("BT1_ms25", 1.0, 2.5, 50.0),
    ("BT1_ms2", 1.0, 2.0, 50.0),
]


class FofHaloRow(ctypes.Structure):
    _fields_ = [
        ("group_id", ctypes.c_int64),
        ("size", ctypes.c_uint64),
        ("mass", ctypes.c_double),
        ("com", ctypes.c_double * 3),
        ("bulk_vel", ctypes.c_double * 3),
        ("vel_disp", ctypes.c_double),
        ("r_max", ctypes.c_double),
    ]


HALO_ROW_DTYPE = np.dtype(
    [
        ("group_id", "<i8"),
        ("size", "<u8"),
        ("mass", "<f8"),
        ("com", "<f8", (3,)),
        ("bulk_vel", "<f8", (3,)),
        ("vel_disp", "<f8"),
        ("r_max", "<f8"),
    ]
)


class FofSoRow(ctypes.Structure):
    _fields_ = [
        ("m200c", ctypes.c_double),
        ("r200c", ctypes.c_double),
        ("m200m", ctypes.c_double),
        ("r200m", ctypes.c_double),
    ]


SO_ROW_DTYPE = np.dtype(
    [
        ("m200c", "<f8"),
        ("r200c", "<f8"),
        ("m200m", "<f8"),
        ("r200m", "<f8"),
    ]
)


def growth_factor(z: float) -> float:
    def unnorm(zv: float) -> float:
        a = 1.0 / (1.0 + zv)
        val, _ = quad(lambda ap: 1.0 / (ap * math.sqrt(OM0 / ap**3 + OL0)) ** 3, 0.0, a, epsrel=1e-10)
        return math.sqrt(OM0 / a**3 + OL0) * val

    return unnorm(z) / unnorm(0.0)


def growth_rate_and_hubble(a: float) -> tuple[float, float, float, float]:
    e_a = math.sqrt(OM0 / (a**3) + OL0)
    om_a = (OM0 / (a**3)) / (e_a**2)
    f1 = om_a ** (4.0 / 7.0)
    f2 = 2.0 * (om_a ** (6.0 / 11.0))
    h_a = H0 * e_a
    return h_a, om_a, f1, f2


def comoving_distance_mpc(z: float) -> float:
    val, _ = quad(lambda zp: C_KM_S / (H0 * math.sqrt(OM0 * (1.0 + zp) ** 3 + OL0)), 0.0, z, epsrel=1e-10)
    return float(val)


def h_per_yr(z: float) -> float:
    h_kms_mpc = H0 * math.sqrt(OM0 * (1.0 + z) ** 3 + OL0)
    return (h_kms_mpc / MPC_KM) * YR_PER_S


def load_trackd_spectrum(pl_spec_csv: Path, kp_hmpc: float | None, ms: float | None) -> tuple[np.ndarray, np.ndarray]:
    raw = np.genfromtxt(pl_spec_csv, delimiter=",", names=True, dtype=None, encoding="utf-8")
    pl = np.sort(raw[raw["model"] == "PL"], order="k_hMpc")
    k_h = np.asarray(pl["k_hMpc"], dtype=np.float64)
    p_h3 = np.asarray(pl["P_k_Mpc_over_h_cubed"], dtype=np.float64)

    kr = k_h * 8.0
    w = 3.0 * (np.sin(kr) - kr * np.cos(kr)) / (kr**3)
    s8_sq = float(np.trapezoid((k_h**3) * p_h3 * (w**2) / (2.0 * math.pi**2), np.log(k_h)))
    p_h3 = p_h3 * ((SIGMA8_PL**2) / s8_sq)

    if kp_hmpc is not None and ms is not None and abs(ms - NS) > 1e-9:
        msk = k_h > kp_hmpc
        p_h3 = p_h3.copy()
        p_h3[msk] *= (k_h[msk] / kp_hmpc) ** (ms - NS)

    return k_h * H, p_h3 / (H**3)


def cic_deposit_3d(pos: np.ndarray, box: float, n_grid: int) -> np.ndarray:
    grid = np.zeros((n_grid, n_grid, n_grid), dtype=np.float64)
    inv_dx = float(n_grid) / box
    n_tot = pos.shape[0]
    chunk = 2_000_000
    for i0 in range(0, n_tot, chunk):
        i1 = min(n_tot, i0 + chunk)
        p = (pos[i0:i1] * inv_dx) % float(n_grid)
        idx0 = np.floor(p).astype(np.int32)
        f = p - idx0
        idx1 = (idx0 + 1) % n_grid
        for ox in (0, 1):
            wx = f[:, 0] if ox else (1.0 - f[:, 0])
            ix = idx1[:, 0] if ox else idx0[:, 0]
            for oy in (0, 1):
                wy = f[:, 1] if oy else (1.0 - f[:, 1])
                wxy = wx * wy
                iy = idx1[:, 1] if oy else idx0[:, 1]
                for oz in (0, 1):
                    wz = f[:, 2] if oz else (1.0 - f[:, 2])
                    iz = idx1[:, 2] if oz else idx0[:, 2]
                    np.add.at(grid, (ix, iy, iz), wxy * wz)
    mean_val = float(np.mean(grid))
    if mean_val > 0.0:
        grid = grid / mean_val - 1.0
    return grid.astype(np.float32)


def measure_power_1d(
    delta1: np.ndarray,
    box: float,
    k_edges_mpc: np.ndarray,
    *,
    delta2: np.ndarray | None = None,
    workers: int = 8,
    cic_deconv: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = delta1.shape[0]
    dk1 = rfftn(delta1.astype(np.float32), workers=workers)
    if delta2 is None:
        p3 = (dk1.real**2 + dk1.imag**2).astype(np.float64)
    else:
        dk2 = rfftn(delta2.astype(np.float32), workers=workers)
        p3 = (dk1.real * dk2.real + dk1.imag * dk2.imag).astype(np.float64)
        del dk2
    del dk1

    p3 *= (box**3) / float(n**6)
    k1 = 2.0 * math.pi * np.fft.fftfreq(n, d=box / n)
    kz = 2.0 * math.pi * np.fft.rfftfreq(n, d=box / n)
    if cic_deconv:
        dx = box / n
        s1 = np.sinc(0.5 * k1 * dx / math.pi)
        sz = np.sinc(0.5 * kz * dx / math.pi)
        w_cic = np.maximum((s1[:, None, None] * s1[None, :, None] * sz[None, None, :]) ** 2, 1e-6)
        p3 /= w_cic**2

    wz = np.full(n // 2 + 1, 2.0, dtype=np.float64)
    wz[0] = 1.0
    if n % 2 == 0:
        wz[-1] = 1.0

    n_bins = len(k_edges_mpc) - 1
    sum_w = np.zeros(n_bins, dtype=np.float64)
    sum_kp = np.zeros(n_bins, dtype=np.float64)
    sum_pk = np.zeros(n_bins, dtype=np.float64)
    ky2, kz2 = k1**2, kz**2
    for i0 in range(0, n, 32):
        i1 = min(n, i0 + 32)
        km = np.sqrt((k1[i0:i1] ** 2)[:, None, None] + ky2[None, :, None] + kz2[None, None, :])
        wt = np.broadcast_to(wz[None, None, :], km.shape).copy()
        if i0 == 0:
            wt[0, 0, 0] = 0.0
        bi = np.searchsorted(k_edges_mpc, km, side="right") - 1
        valid = (bi >= 0) & (bi < n_bins) & (wt > 0.0)
        b_v, w_v = bi[valid], wt[valid]
        sum_w += np.bincount(b_v, weights=w_v, minlength=n_bins)
        sum_kp += np.bincount(b_v, weights=w_v * km[valid], minlength=n_bins)
        sum_pk += np.bincount(b_v, weights=w_v * p3[i0:i1][valid], minlength=n_bins)

    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            np.where(sum_w > 0, sum_kp / sum_w, np.nan),
            np.where(sum_w > 0, sum_pk / sum_w, np.nan),
            sum_w,
        )


def generate_2lpt_ic(
    *,
    out_bin: Path,
    n_side: int,
    box_mpc: float,
    k_tab: np.ndarray,
    p_tab_z0: np.ndarray,
    z_init: float,
    seed: int,
    workers: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    a_init = 1.0 / (1.0 + z_init)
    n_tot = n_side**3
    dx = box_mpc / float(n_side)
    d1 = growth_factor(z_init)
    h_a, om_a, f1, f2 = growth_rate_and_hubble(a_init)
    d2_over_d1sq = -(3.0 / 7.0) * (om_a ** (-1.0 / 143.0))

    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n_side, n_side, n_side), dtype=np.float32)
    wk = rfftn(white, workers=workers)
    del white

    k1 = 2.0 * math.pi * np.fft.fftfreq(n_side, d=dx)
    kz = 2.0 * math.pi * np.fft.rfftfreq(n_side, d=dx)
    log_k, log_p = np.log(k_tab), np.log(p_tab_z0)
    norm_fac = (d1**2) / (dx**3)

    deltak = np.empty_like(wk)
    ky2, kz2 = k1**2, kz**2
    for i0 in range(0, n_side, 32):
        i1 = min(n_side, i0 + 32)
        km = np.sqrt((k1[i0:i1] ** 2)[:, None, None] + ky2[None, :, None] + kz2[None, None, :])
        k_clip = np.clip(km, k_tab[0], k_tab[-1])
        p_k = np.exp(np.interp(np.log(k_clip), log_k, log_p)) * norm_fac
        if i0 == 0:
            p_k[0, 0, 0] = 0.0
        deltak[i0:i1] = wk[i0:i1] * np.sqrt(p_k).astype(np.float32)
    del wk

    def solve_vec_from_div(div_k: np.ndarray, axis: int, sign: float) -> np.ndarray:
        buf = np.empty_like(div_k)
        for i0 in range(0, n_side, 32):
            i1 = min(n_side, i0 + 32)
            k2 = (k1[i0:i1] ** 2)[:, None, None] + ky2[None, :, None] + kz2[None, None, :]
            inv_k2 = np.where(k2 > 0.0, sign / np.maximum(k2, 1e-30), 0.0)
            fac_k = k1[i0:i1][:, None, None] if axis == 0 else (k1[None, :, None] if axis == 1 else kz[None, None, :])
            buf[i0:i1] = div_k[i0:i1] * ((1j * fac_k) * inv_k2).astype(np.complex64)
        return irfftn(buf, s=(n_side, n_side, n_side), workers=workers).astype(np.float32)

    psi1 = [solve_vec_from_div(deltak, ax, +1.0) for ax in range(3)]

    def strain_ij(ax_a: int, ax_b: int) -> np.ndarray:
        buf = np.empty_like(deltak)
        for i0 in range(0, n_side, 32):
            i1 = min(n_side, i0 + 32)
            k2 = (k1[i0:i1] ** 2)[:, None, None] + ky2[None, :, None] + kz2[None, None, :]
            inv_k2 = np.where(k2 > 0.0, -1.0 / np.maximum(k2, 1e-30), 0.0)
            ka = k1[i0:i1][:, None, None] if ax_a == 0 else (k1[None, :, None] if ax_a == 1 else kz[None, None, :])
            kb = k1[i0:i1][:, None, None] if ax_b == 0 else (k1[None, :, None] if ax_b == 1 else kz[None, None, :])
            buf[i0:i1] = deltak[i0:i1] * (ka * kb * inv_k2).astype(np.complex64)
        return irfftn(buf, s=(n_side, n_side, n_side), workers=workers).astype(np.float32)

    p00, p11, p22 = strain_ij(0, 0), strain_ij(1, 1), strain_ij(2, 2)
    s2 = (p00 * p11 + p00 * p22 + p11 * p22).astype(np.float32)
    del p00, p11, p22
    for a_i, b_i in ((0, 1), (0, 2), (1, 2)):
        pij = strain_ij(a_i, b_i)
        s2 -= pij * pij
        del pij
    del deltak

    s2k = rfftn(s2, workers=workers)
    del s2
    psi2 = [solve_vec_from_div(s2k, ax, -1.0) for ax in range(3)]
    del s2k

    coords = (np.arange(n_side, dtype=np.float64) + 0.5) * dx
    pos = np.empty((n_tot, 3), dtype="<f8")
    vel = np.empty((n_tot, 3), dtype="<f4")
    v_pref1 = a_init * h_a * f1
    v_pref2 = a_init * h_a * f2 * d2_over_d1sq

    for ix in range(n_side):
        s = ix * n_side * n_side
        e = s + n_side * n_side
        qy = np.repeat(coords, n_side)
        qz = np.tile(coords, n_side)
        q_arr = (np.full(n_side * n_side, coords[ix]), qy, qz)
        for ax in range(3):
            p1_sl = psi1[ax][ix].ravel().astype(np.float64)
            p2_sl = psi2[ax][ix].ravel().astype(np.float64)
            disp = p1_sl + d2_over_d1sq * p2_sl
            pos[s:e, ax] = np.mod(q_arr[ax] + disp, box_mpc)
            vel[s:e, ax] = (v_pref1 * p1_sl + v_pref2 * p2_sl).astype(np.float32)
    del psi1, psi2

    delta_ic = cic_deposit_3d(pos, box_mpc, 256)
    k_edges = np.geomspace(0.15 * H, 2.0 * H, 10)
    k_m, pk_m, _ = measure_power_1d(delta_ic, box_mpc, k_edges, workers=workers, cic_deconv=True)
    del delta_ic
    valid = np.isfinite(k_m) & np.isfinite(pk_m)
    p_th = np.exp(np.interp(np.log(k_m[valid]), log_k, log_p)) * (d1**2)
    ic_pk_ratios = (pk_m[valid] / p_th).tolist()
    med_ratio = float(np.median(ic_pk_ratios))

    rho_crit0 = 3.0 * (H0**2) / (8.0 * math.pi * G_GRAV)
    m_part = OM0 * rho_crit0 * (box_mpc**3) / float(n_tot)
    softening = dx / 25.0
    masses = np.full(n_tot, np.float32(m_part), dtype="<f4")
    pids = np.arange(1, n_tot + 1, dtype="<u8")

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with out_bin.open("wb") as f:
        f.write(struct.pack("<Q3d", n_tot, box_mpc, a_init, softening))
        pos.tofile(f)
        vel.tofile(f)
        masses.tofile(f)
        pids.tofile(f)
    del pos, vel, masses, pids
    return {
        "n_side": n_side,
        "n_particles": n_tot,
        "box_mpc": box_mpc,
        "z_init": z_init,
        "m_particle_msun": float(m_part * 1e10),
        "softening_mpc": float(softening),
        "ic_pk_median_ratio": med_ratio,
        "ic_pk_ratios": ic_pk_ratios,
        "ic_gen_s": round(time.perf_counter() - t0, 3),
    }


def _cosmo_densities(a: float) -> tuple[float, float]:
    h_a = H0 * math.sqrt(OM0 * (a ** (-3.0)) + OL0)
    rho_crit0 = 3.0 * (H0**2) / (8.0 * math.pi * G_GRAV)
    return float((a**3) * 3.0 * (h_a**2) / (8.0 * math.pi * G_GRAV)), float(OM0 * rho_crit0)


def measure_xi_and_wtheta(
    pts: np.ndarray,
    box_mpc: float,
    z_snap: float,
    k_tab: np.ndarray,
    p_tab_z0: np.ndarray,
    b_eff: float,
    *,
    dz_shell: float = 1.0,
) -> dict[str, Any]:
    """Compute exact periodic 3D xi(r) via cKDTree and project nonlinear w(theta), A_w(theta)."""
    r_edges = np.geomspace(0.05, 18.0, 17)
    r_mid = np.sqrt(r_edges[:-1] * r_edges[1:])
    n_pts = len(pts)
    vol = box_mpc**3
    xi_vals = np.full(len(r_mid), np.nan, dtype=np.float64)
    if n_pts >= 40:
        pts_mod = np.mod(pts, box_mpc)
        tree = cKDTree(pts_mod, boxsize=box_mpc)
        cum = tree.count_neighbors(tree, r_edges, cumulative=True)
        pair_counts = np.diff(cum) - 0.0  # self pairs are at r=0 < r_edges[0]=0.05
        d_vol = (4.0 / 3.0) * math.pi * (r_edges[1:] ** 3 - r_edges[:-1] ** 3)
        rr_exp = float(n_pts) * float(n_pts - 1) * (d_vol / vol)
        xi_vals = pair_counts / np.maximum(rr_exp, 1e-12) - 1.0

    # Linear theory xi_m(r, z) = 1/(2 pi^2) int k^2 P(k) j0(kr) dk for large-scale splicing + comparison
    d_z = growth_factor(z_snap)
    k_fine = np.geomspace(1e-3, 120.0, 1200)
    p_fine = np.exp(np.interp(np.log(k_fine), np.log(k_tab), np.log(p_tab_z0))) * (d_z**2)
    r_grid = np.geomspace(0.04, 80.0, 220)
    xi_lin_r = np.trapezoid((k_fine[None, :] ** 3) * p_fine[None, :] * np.sin(r_grid[:, None] * k_fine[None, :]) / np.maximum(r_grid[:, None] * k_fine[None, :], 1e-9) / (2.0 * math.pi**2), np.log(k_fine), axis=1)
    xi_lin_gal = (b_eff**2) * xi_lin_r

    # Splice simulated xi(r) (r <= 8 Mpc) with linear theory xi_lin_gal (r > 8 Mpc)
    chi_z = comoving_distance_mpc(z_snap)
    chi_lo = comoving_distance_mpc(max(0.1, z_snap - 0.5 * dz_shell))
    chi_hi = comoving_distance_mpc(z_snap + 0.5 * dz_shell)
    dchi = max(chi_hi - chi_lo, 1.0)
    pi_grid = np.linspace(0.0, 50.0, 251)

    thetas_arcsec = [1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 100.0, 150.0]
    arcsec_rad = math.pi / (180.0 * 3600.0)
    fin_xi = np.isfinite(xi_vals)

    w_box = []
    w_spliced = []
    w_lin = []
    for th_as in thetas_arcsec:
        rp = chi_z * (th_as * arcsec_rad)
        r3d = np.sqrt(rp**2 + pi_grid**2)
        # Linear reference
        xi_l = np.interp(r3d, r_grid, xi_lin_gal, left=xi_lin_gal[0], right=0.0)
        w_l = float(2.0 * np.trapezoid(xi_l, pi_grid) / dchi)
        w_lin.append(w_l)
        if np.sum(fin_xi) >= 4:
            xi_s = np.interp(r3d, r_mid[fin_xi], xi_vals[fin_xi], left=xi_vals[fin_xi][0], right=0.0)
            xi_box_only = np.where(r3d <= 18.0, xi_s, 0.0)
            xi_spl = np.where(r3d <= 6.5, xi_s, xi_l)
            w_box.append(float(2.0 * np.trapezoid(xi_box_only, pi_grid) / dchi))
            w_spliced.append(float(2.0 * np.trapezoid(xi_spl, pi_grid) / dchi))
        else:
            w_box.append(None)
            w_spliced.append(None)

    aw_box = [None if w is None else float(w * (th**0.6)) for w, th in zip(w_box, thetas_arcsec)]
    aw_spliced = [None if w is None else float(w * (th**0.6)) for w, th in zip(w_spliced, thetas_arcsec)]
    aw_lin = [float(w * (th**0.6)) for w, th in zip(w_lin, thetas_arcsec)]

    return {
        "n_pts": n_pts,
        "r_mid_mpc": r_mid.tolist(),
        "xi_3d": [float(x) if np.isfinite(x) else None for x in xi_vals],
        "theta_arcsec": thetas_arcsec,
        "aw_box": aw_box,
        "aw_spliced": aw_spliced,
        "aw_lin_ref": aw_lin,
        "ratio_nl_1_10as_over_lin": (
            float(np.nanmean([a for a in aw_spliced[:4] if a is not None]) / np.mean(aw_lin[:4]))
            if all(a is not None for a in aw_spliced[:4])
            else None
        ),
    }


def analyze_snapshot(
    *,
    snap_bin: Path,
    fof_bin: Path,
    fof_lib: ctypes.CDLL,
    m_part_1e10: float,
    workers: int,
    k_tab: np.ndarray,
    p_tab_z0: np.ndarray,
    astro_fit: dict[str, Any] | None,
) -> dict[str, Any]:
    with snap_bin.open("rb") as f:
        n, box, a_scale = struct.unpack("<Q2d", f.read(24))
    with fof_bin.open("rb") as f:
        n_fof, ngrp, largest, min_sz, box_f, a_f, link = struct.unpack("<4Q3d", f.read(56))
    assert n == n_fof

    pos_mm = np.memmap(snap_bin, dtype="<f8", mode="r", offset=24, shape=(n, 3))
    vel_mm = np.memmap(snap_bin, dtype="<f4", mode="r", offset=24 + 24 * n, shape=(n, 3))
    fof_mm = np.memmap(fof_bin, dtype="<i8", mode="r", offset=56, shape=(n,))
    z_snap = 1.0 / a_scale - 1.0
    m200m_msun = np.empty(0, dtype=np.float64)
    com_all = np.empty((0, 3), dtype=np.float64)

    if ngrp > 0:
        halos = (FofHaloRow * ngrp)()
        rc = fof_lib.compute_fof_catalog(
            pos_mm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vel_mm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_float)(),
            ctypes.c_double(m_part_1e10),
            fof_mm.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_uint64(n),
            ctypes.c_uint64(ngrp),
            ctypes.c_double(box),
            ctypes.c_double(box),
            ctypes.c_double(box),
            halos,
        )
        assert rc == 0
        arr = np.frombuffer(halos, dtype=HALO_ROW_DTYPE, count=ngrp)
        rho_crit_com, rho_mean_com = _cosmo_densities(a_scale)
        centers = np.ascontiguousarray(arr["com"], dtype="<f8")
        sizes_u64 = np.ascontiguousarray(arr["size"], dtype="<u8")
        fof_m = np.ascontiguousarray(arr["mass"], dtype="<f8")
        rmax_f64 = np.ascontiguousarray(arr["r_max"], dtype="<f8")
        so_buf = (FofSoRow * ngrp)()
        rc_so = fof_lib.compute_fof_so(
            pos_mm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.POINTER(ctypes.c_float)(),
            ctypes.c_double(m_part_1e10),
            ctypes.c_uint64(n),
            centers.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sizes_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            fof_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rmax_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_uint64(ngrp),
            ctypes.c_double(box),
            ctypes.c_double(box),
            ctypes.c_double(box),
            ctypes.c_double(rho_crit_com),
            ctypes.c_double(rho_mean_com),
            ctypes.c_int(32),
            so_buf,
        )
        assert rc_so == 0
        so_arr = np.frombuffer(so_buf, dtype=SO_ROW_DTYPE, count=ngrp)
        m200m_msun = np.asarray(so_arr["m200m"], dtype=np.float64) * 1e10
        com_all = centers

    # HMF in 0.25 dex log10(M200m / Msun)
    logm_edges = np.arange(9.0, 14.01, 0.25)
    vol_mpc3 = box**3
    hmf_bins = []
    if m200m_msun.size > 0:
        pos_m = m200m_msun[m200m_msun > 0.0]
        logm = np.log10(pos_m)
        for ib in range(len(logm_edges) - 1):
            in_b = (logm >= logm_edges[ib]) & (logm < logm_edges[ib + 1])
            cnt = int(np.sum(in_b))
            if cnt >= 5:
                dlnm = (logm_edges[ib + 1] - logm_edges[ib]) * math.log(10.0)
                hmf_bins.append(
                    {
                        "log10_M_lo": float(logm_edges[ib]),
                        "log10_M_hi": float(logm_edges[ib + 1]),
                        "log10_M_mid": float(0.5 * (logm_edges[ib] + logm_edges[ib + 1])),
                        "M_mean_msun": float(np.mean(pos_m[in_b])),
                        "count": cnt,
                        "dn_dlnM_mpc3": float(cnt) / (vol_mpc3 * dlnm),
                    }
                )

    delta_m = cic_deposit_3d(pos_mm, box, 256)
    k_edges_full = np.geomspace(2.0 * math.pi / box, 2.5 * H, 16)
    k_mm, p_mm, modes_mm = measure_power_1d(delta_m, box, k_edges_full, workers=workers, cic_deconv=True)

    # Large-scale [0.07, 0.40] h/Mpc and extended k-dependent bias [0.07, 1.5] h/Mpc
    k_edges_bias = np.geomspace(0.07 * H, 0.40 * H, 5)
    k_mm_b, p_mm_b, w_b = measure_power_1d(delta_m, box, k_edges_bias, workers=workers, cic_deconv=True)
    k_edges_bk = np.geomspace(0.07 * H, 1.50 * H, 7)
    k_mm_bk, p_mm_bk, w_bk = measure_power_1d(delta_m, box, k_edges_bk, workers=workers, cic_deconv=True)

    bias_thresh = []
    xi_samples: dict[str, Any] = {}
    for log_m_min in (10.0, 10.3, 10.6, 11.0):
        sel = m200m_msun >= (10.0**log_m_min)
        n_sel = int(np.sum(sel))
        if n_sel >= 50:
            delta_h = cic_deposit_3d(com_all[sel], box, 256)
            _, p_hm_b, _ = measure_power_1d(delta_h, box, k_edges_bias, delta2=delta_m, workers=workers, cic_deconv=True)
            _, p_hm_bk, _ = measure_power_1d(delta_h, box, k_edges_bk, delta2=delta_m, workers=workers, cic_deconv=True)
            valid = np.isfinite(p_hm_b) & np.isfinite(p_mm_b) & (p_mm_b > 0) & (w_b > 0)
            if np.any(valid):
                b_k = p_hm_b[valid] / p_mm_b[valid]
                b_mean = float(np.average(b_k, weights=w_b[valid]))
                bk_curve = [float(ph / pm) if (np.isfinite(ph) and np.isfinite(pm) and pm > 0) else None for ph, pm in zip(p_hm_bk, p_mm_bk)]
                bias_thresh.append(
                    {
                        "log10_M_min": log_m_min,
                        "n_halos": n_sel,
                        "M_mean_msun": float(np.mean(m200m_msun[sel])),
                        "b_sim": b_mean,
                        "b_k_std": float(np.std(b_k)) if b_k.size > 1 else 0.0,
                        "k_mpc_bk": [float(x) if np.isfinite(x) else None for x in k_mm_bk],
                        "b_of_k": bk_curve,
                    }
                )
                if abs(log_m_min - 10.3) < 1e-4 or (abs(log_m_min - 10.0) < 1e-4 and n_sel >= 200):
                    xi_samples[f"Mge_{log_m_min:.1f}"] = measure_xi_and_wtheta(
                        com_all[sel], box, z_snap, k_tab, p_tab_z0, b_mean
                    )

    # Track D UV-populated galaxy clustering matching Dalmasso+24 M_UV,lim at snapshot z
    if astro_fit is not None and m200m_msun.size > 0:
        muv_lim = -17.15 if z_snap > 9.0 else (-16.40 if z_snap > 7.0 else -15.65)
        pos_mask = m200m_msun >= 20.0 * (m_part_1e10 * 1e10)
        mh = m200m_msun[pos_mask]
        ch = com_all[pos_mask]
        if mh.size >= 50:
            eta = float(astro_fit["eta_star"])
            astar = float(astro_fit["alpha_star"])
            mturn = float(astro_fit["M_turn"])
            sig_uv = float(astro_fit["sigma_uv"])
            gam_z = float(astro_fit["gamma_z"])
            f10_eff = (10.0**eta) * T_STAR_CAP_REF * (((1.0 + z_snap) / 7.0) ** gam_z)
            f_star = np.minimum(1.0, f10_eff * ((mh / 1e10) ** astar))
            sfr = f_star * mh * (OB0 / OM0) * h_per_yr(z_snap) / T_STAR_CAP_REF
            muv_int = MUV_ZEROPOINT - 2.5 * np.log10(np.maximum(sfr / KAPPA_UV, 1e-300))
            beta0 = float(np.clip(-2.00 - 0.09 * (z_snap - 6.0), -2.55, -1.80))
            muv_mean = muv_int + np.maximum(0.0, 1.1 * ((beta0 - 0.14 * (muv_int + 19.5)) + 2.23))
            p_det = np.exp(-10.0 ** np.clip(mturn - np.log10(mh), -300.0, 300.0)) * ndtr((muv_lim - muv_mean) / max(sig_uv, 0.05))
            # Draw pooled catalog (deterministic 4 realizations concatenated? No, distinct RNG single high-stat sample or 4x averaged xi)
            rng_uv = np.random.default_rng(90210 + int(round(z_snap * 10)))
            xi_acc = []
            b_uv_list = []
            n_g_list = []
            for _ in range(4):
                keep = rng_uv.random(mh.size) < p_det
                n_k = int(np.sum(keep))
                n_g_list.append(n_k)
                if n_k >= 80:
                    dg = cic_deposit_3d(ch[keep], box, 256)
                    _, p_gm, _ = measure_power_1d(dg, box, k_edges_bias, delta2=delta_m, workers=workers, cic_deconv=True)
                    val = np.isfinite(p_gm) & np.isfinite(p_mm_b) & (p_mm_b > 0) & (w_b > 0)
                    bg = float(np.average(p_gm[val] / p_mm_b[val], weights=w_b[val])) if np.any(val) else 5.0
                    b_uv_list.append(bg)
                    xi_acc.append(measure_xi_and_wtheta(ch[keep], box, z_snap, k_tab, p_tab_z0, bg))
            if xi_acc:
                aw_spl_mean = [
                    float(np.nanmean([x["aw_spliced"][i] for x in xi_acc if x["aw_spliced"][i] is not None]))
                    if any(x["aw_spliced"][i] is not None for x in xi_acc)
                    else None
                    for i in range(len(xi_acc[0]["theta_arcsec"]))
                ]
                aw_lin_mean = [
                    float(np.mean([x["aw_lin_ref"][i] for x in xi_acc]))
                    for i in range(len(xi_acc[0]["theta_arcsec"]))
                ]
                xi_samples["uv_dalmasso_lim"] = {
                    "muv_lim": muv_lim,
                    "n_gal_mean": float(np.mean(n_g_list)),
                    "b_sim_mean": float(np.mean(b_uv_list)),
                    "theta_arcsec": xi_acc[0]["theta_arcsec"],
                    "r_mid_mpc": xi_acc[0]["r_mid_mpc"],
                    "xi_3d_mean": [
                        float(np.nanmean([x["xi_3d"][i] for x in xi_acc if x["xi_3d"][i] is not None]))
                        if any(x["xi_3d"][i] is not None for x in xi_acc)
                        else None
                        for i in range(len(xi_acc[0]["r_mid_mpc"]))
                    ],
                    "aw_spliced_mean": aw_spl_mean,
                    "aw_lin_ref_mean": aw_lin_mean,
                    "ratio_nl_1_10as_over_lin": (
                        float(np.mean(aw_spl_mean[:4]) / np.mean(aw_lin_mean[:4]))
                        if all(a is not None for a in aw_spl_mean[:4])
                        else None
                    ),
                }

    del pos_mm, vel_mm, fof_mm, delta_m
    return {
        "z": float(z_snap),
        "a": float(a_scale),
        "n_fof_groups": int(ngrp),
        "largest_group": int(largest),
        "hmf_bins": hmf_bins,
        "pmm": {
            "k_mpc": [float(x) if np.isfinite(x) else None for x in k_mm],
            "p_mpc3": [float(x) if np.isfinite(x) else None for x in p_mm],
            "modes": [float(x) for x in modes_mm],
        },
        "bias_thresholds": bias_thresh,
        "nonlinear_clustering": xi_samples,
    }


def load_fof_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.compute_fof_catalog.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(FofHaloRow),
    ]
    lib.compute_fof_catalog.restype = ctypes.c_int
    lib.compute_fof_so.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(FofSoRow),
    ]
    lib.compute_fof_so.restype = ctypes.c_int
    return lib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pl-spec", type=Path, required=True)
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--multi-gpu-slab", type=Path, required=True)
    ap.add_argument("--fof-lib", type=Path, required=True)
    ap.add_argument("--tmpdir", type=Path, required=True)
    ap.add_argument("--n-side", type=int, default=512)
    ap.add_argument("--box-hmpc", type=float, default=64.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    targets = json.loads(args.targets.read_text())
    astro_by_model = {lm["name"]: lm for lm in targets["landmarks"]}
    astro_by_model["PL_z100"] = astro_by_model["PL"]

    df_tmp = subprocess.check_output(["df", "-h", str(args.tmpdir)], text=True).strip()
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).strip()

    fof_lib = load_fof_lib(args.fof_lib)
    box_mpc = float(args.box_hmpc) / H
    args.tmpdir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def run_model(m_name: str, kp: float | None, ms: float | None, z_init: float, ns: int) -> dict[str, Any]:
        ic_bin = args.tmpdir / f"ic_{m_name}.bin"
        out_bin = args.tmpdir / f"evo_{m_name}.bin"
        snap_prefix = args.tmpdir / f"evo_{m_name}_snap"

        k_tab, p_tab = load_trackd_spectrum(args.pl_spec, kp, ms)
        ic_meta = generate_2lpt_ic(
            out_bin=ic_bin,
            n_side=ns,
            box_mpc=box_mpc,
            k_tab=k_tab,
            p_tab_z0=p_tab,
            z_init=z_init,
            seed=20261128,
            workers=args.workers,
        )
        assert 0.90 <= ic_meta["ic_pk_median_ratio"] <= 1.10
        print(
            f"[{m_name} N={ns}^3 z_init={z_init:.0f}] IC done in {ic_meta['ic_gen_s']:.2f}s, P_IC/P_lin={ic_meta['ic_pk_median_ratio']:.4f}",
            flush=True,
        )

        env = os.environ.copy()
        env.update(
            {
                "GRAV_NUM_GPUS": "1",
                "GRAV_DOMAIN_MODE": "1d_slab",
                "GRAV_PM_GRID": "256",
                "GRAV_DYNAMIC_PM": "1",
                "GRAV_LAZY_TREE": "1",
                "GRAV_SPLIT_FORCE": "1",
                "GRAV_UNLINK_INPUT_AFTER_LOAD": "1",
                "GRAV_RUN_FOF": "1",
                "GRAV_FOF_LINK_RATIO": "0.2",
                "GRAV_FOF_MIN_SIZE": "32",
                "GRAV_COSMO_H0": f"{H0:.4f}",
                "GRAV_COSMO_OMEGA_M": f"{OM0:.6f}",
                "GRAV_COSMO_OMEGA_DE": f"{OL0:.6f}",
                "GRAV_G": f"{G_GRAV:.4f}",
                "GRAV_OUTPUT_SCALES": f"{SNAP_Z_TARGETS[0][1]:.12f},{SNAP_Z_TARGETS[1][1]:.12f}",
                "GRAV_OUTPUT_PREFIX": str(snap_prefix),
            }
        )
        t_evo = time.perf_counter()
        proc = subprocess.run(
            [str(args.multi_gpu_slab), str(ic_bin), str(out_bin), f"{SNAP_Z_TARGETS[2][1]:.12f}"],
            env=env,
            capture_output=True,
            text=True,
            timeout=5400,
        )
        evo_wall = time.perf_counter() - t_evo
        if proc.returncode != 0:
            for p in args.tmpdir.glob(f"*_{m_name}*"):
                p.unlink(missing_ok=True)
            raise RuntimeError(f"multi_gpu_slab failed rc={proc.returncode} for {m_name} N={ns}: {proc.stderr[-1000:]}\n{proc.stdout[-1000:]}")

        result_line, sanity_line = {}, {}
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT "):
                result_line = json.loads(line[len("RESULT ") :])
            elif line.startswith("SANITY "):
                sanity_line = json.loads(line[len("SANITY ") :])
        assert sanity_line.get("bad_count", 0) == 0

        m_part_1e10 = ic_meta["m_particle_msun"] / 1e10
        snap_paths = [
            (SNAP_Z_TARGETS[0][0], Path(f"{snap_prefix}_0000.bin"), Path(f"{snap_prefix}_0000.bin.fof.bin")),
            (SNAP_Z_TARGETS[1][0], Path(f"{snap_prefix}_0001.bin"), Path(f"{snap_prefix}_0001.bin.fof.bin")),
            (SNAP_Z_TARGETS[2][0], out_bin, Path(f"{out_bin}.fof.bin")),
        ]
        snaps_out = {}
        for z_t, sb, fb in snap_paths:
            sa = analyze_snapshot(
                snap_bin=sb,
                fof_bin=fb,
                fof_lib=fof_lib,
                m_part_1e10=m_part_1e10,
                workers=args.workers,
                k_tab=k_tab,
                p_tab_z0=p_tab,
                astro_fit=astro_by_model.get(m_name),
            )
            snaps_out[f"z{int(round(z_t))}"] = sa
            print(f"  [{m_name} z={z_t:.0f}] FoF={sa['n_fof_groups']}, hmf_bins={len(sa['hmf_bins'])}, bias={len(sa['bias_thresholds'])}", flush=True)
            sb.unlink(missing_ok=True)
            fb.unlink(missing_ok=True)
        ic_bin.unlink(missing_ok=True)

        return {
            "model": m_name,
            "kp": kp,
            "ms": ms,
            "z_init": z_init,
            "n_side_executed": ns,
            "ic": ic_meta,
            "evolution_subprocess_s": round(evo_wall, 3),
            "grav_result": result_line,
            "grav_sanity": sanity_line,
            "snapshots": snaps_out,
        }

    if args.resume and args.out.exists():
        results_doc = json.loads(args.out.read_text())
        results_doc.setdefault("meta", {})
        results_doc.setdefault("models", {})
    else:
        results_doc = {
            "meta": {
                "gpu": gpu_name,
                "df_tmp": df_tmp,
                "n_side_target": int(args.n_side),
                "box_hmpc": float(args.box_hmpc),
                "box_mpc": box_mpc,
                "cosmology": {"H": H, "OM0": OM0, "OL0": OL0, "NS": NS, "SIGMA8_PL": SIGMA8_PL},
            },
            "models": {},
        }

    for m_name, kp, ms, z_ini in DEFAULT_MODELS:
        if args.resume and m_name in results_doc["models"]:
            print(f"[Resume] skipping completed {m_name}", flush=True)
            continue
        try:
            res_m = run_model(m_name, kp, ms, z_ini, int(args.n_side))
        except Exception as exc:
            print(f"[Fallback {args.n_side} -> 384] {m_name} failed: {exc}", flush=True)
            res_m = run_model(m_name, kp, ms, z_ini, 384)
        results_doc["models"][m_name] = res_m
        results_doc["meta"]["total_elapsed_s"] = round(time.perf_counter() - t0_all, 3)
        args.out.write_text(json.dumps(results_doc, indent=2))
        print(f"[Checkpoint] wrote {m_name} to {args.out}", flush=True)

    print(f"[DONE] Saved {args.out} in {results_doc['meta']['total_elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
