"""Run phase-matched fixed-As high-z N-body simulations (PL, BT1, out-of-sample BT1_ms2)
on a single GPU via gravityCU (multi_gpu_slab + grav_cuda_fof.so) strictly inside /tmp.

Saves only compact M200m HMF, halo bias b(M, z) = P_hm / P_mm, and matter P_mm(k) JSON.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import time
from typing import Any

import numpy as np
from scipy.fft import irfftn, rfftn
from scipy.integrate import quad

# Exact Track D Planck 2018 cosmology
H = 0.6736
H0 = 100.0 * H
OM0 = 0.3153
OL0 = 0.6847
NS = 0.9649
SIGMA8_PL = 0.8111
G_GRAV = 43.0092

Z_INIT = 50.0
A_INIT = 1.0 / (1.0 + Z_INIT)
SNAP_Z_TARGETS = [
    (10.0, 1.0 / 11.0),
    (8.0, 1.0 / 9.0),
    (6.0, 1.0 / 7.0),
]

MODELS = [
    ("PL", None, None),
    ("BT1", 1.0, 1.5),
    ("BT1_ms2", 1.0, 2.0),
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
        val, _ = quad(
            lambda ap: 1.0 / (ap * math.sqrt(OM0 / ap**3 + OL0)) ** 3,
            0.0,
            a,
            epsrel=1e-10,
        )
        return math.sqrt(OM0 / a**3 + OL0) * val

    return unnorm(z) / unnorm(0.0)


def growth_rate_and_hubble(a: float) -> tuple[float, float, float]:
    e_a = math.sqrt(OM0 / (a**3) + OL0)
    om_a = (OM0 / (a**3)) / (e_a**2)
    f1 = om_a ** (4.0 / 7.0)  # accurate to <0.1% at z=50 (om_a=0.99998)
    f2 = 2.0 * (om_a ** (6.0 / 11.0))
    h_a = H0 * e_a
    return h_a, om_a, f1, f2


def load_trackd_spectrum(
    pl_spec_csv: Path, kp_hmpc: float | None, ms: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Load Planck-18 PL P(k) from CSV (k in h/Mpc, P in (Mpc/h)^3) and apply fixed-As BT."""
    raw = np.genfromtxt(pl_spec_csv, delimiter=",", names=True, dtype=None, encoding="utf-8")
    pl = np.sort(raw[raw["model"] == "PL"], order="k_hMpc")
    k_h = np.asarray(pl["k_hMpc"], dtype=np.float64)
    p_h3 = np.asarray(pl["P_k_Mpc_over_h_cubed"], dtype=np.float64)

    # Normalize PL to exact SIGMA8_PL = 0.8111 (R = 8 h^-1 Mpc)
    kr = k_h * 8.0
    w = 3.0 * (np.sin(kr) - kr * np.cos(kr)) / (kr**3)
    s8_sq = float(np.trapezoid((k_h**3) * p_h3 * (w**2) / (2.0 * math.pi**2), np.log(k_h)))
    p_h3 = p_h3 * ((SIGMA8_PL**2) / s8_sq)

    if kp_hmpc is not None and ms is not None and abs(ms - NS) > 1e-9:
        msk = k_h > kp_hmpc
        p_h3 = p_h3.copy()
        p_h3[msk] *= (k_h[msk] / kp_hmpc) ** (ms - NS)

    # Convert to physical Mpc^-1 and Mpc^3
    k_mpc = k_h * H
    p_mpc3 = p_h3 / (H**3)
    return k_mpc, p_mpc3


def cic_deposit_3d(
    pos: np.ndarray, box: float, n_grid: int, weights: np.ndarray | None = None
) -> np.ndarray:
    """Memory-efficient chunked CIC density deposition onto n_grid^3 float32 cube."""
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
        w = None if weights is None else weights[i0:i1]

        for ox in (0, 1):
            wx = f[:, 0] if ox else (1.0 - f[:, 0])
            ix = idx1[:, 0] if ox else idx0[:, 0]
            for oy in (0, 1):
                wy = f[:, 1] if oy else (1.0 - f[:, 1])
                wxy = wx * wy
                if w is not None:
                    wxy = wxy * w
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
    """Compute auto or cross 1D power spectrum P(k) in physical Mpc^3."""
    n = delta1.shape[0]
    dk1 = rfftn(delta1.astype(np.float32), workers=workers)
    if delta2 is None:
        p3 = (dk1.real**2 + dk1.imag**2).astype(np.float64)
    else:
        dk2 = rfftn(delta2.astype(np.float32), workers=workers)
        p3 = (dk1.real * dk2.real + dk1.imag * dk2.imag).astype(np.float64)
        del dk2
    del dk1

    vol = box**3
    p3 *= vol / float(n**6)

    k1 = 2.0 * math.pi * np.fft.fftfreq(n, d=box / n)
    kz = 2.0 * math.pi * np.fft.rfftfreq(n, d=box / n)
    if cic_deconv:
        dx = box / n
        s1 = np.sinc(0.5 * k1 * dx / math.pi)
        sz = np.sinc(0.5 * kz * dx / math.pi)
        w_cic = (s1[:, None, None] * s1[None, :, None] * sz[None, None, :]) ** 2
        w_cic = np.maximum(w_cic, 1e-6)
        p3 /= (w_cic**2)  # auto and cross of two CIC grids -> divide by W_CIC^4

    wz = np.full(n // 2 + 1, 2.0, dtype=np.float64)
    wz[0] = 1.0
    if n % 2 == 0:
        wz[-1] = 1.0

    n_bins = len(k_edges_mpc) - 1
    sum_w = np.zeros(n_bins, dtype=np.float64)
    sum_kp = np.zeros(n_bins, dtype=np.float64)
    sum_pk = np.zeros(n_bins, dtype=np.float64)

    ky2 = k1**2
    kz2 = kz**2
    for i0 in range(0, n, 32):
        i1 = min(n, i0 + 32)
        km = np.sqrt((k1[i0:i1] ** 2)[:, None, None] + ky2[None, :, None] + kz2[None, None, :])
        wt = np.broadcast_to(wz[None, None, :], km.shape).copy()
        if i0 == 0:
            wt[0, 0, 0] = 0.0
        bi = np.searchsorted(k_edges_mpc, km, side="right") - 1
        valid = (bi >= 0) & (bi < n_bins) & (wt > 0.0)
        b_v = bi[valid]
        w_v = wt[valid]
        sum_w += np.bincount(b_v, weights=w_v, minlength=n_bins)
        sum_kp += np.bincount(b_v, weights=w_v * km[valid], minlength=n_bins)
        sum_pk += np.bincount(b_v, weights=w_v * p3[i0:i1][valid], minlength=n_bins)

    with np.errstate(divide="ignore", invalid="ignore"):
        k_mean = np.where(sum_w > 0, sum_kp / sum_w, np.nan)
        pk_mean = np.where(sum_w > 0, sum_pk / sum_w, np.nan)
    return k_mean, pk_mean, sum_w


def generate_2lpt_ic(
    *,
    out_bin: Path,
    n_side: int,
    box_mpc: float,
    k_tab: np.ndarray,
    p_tab_z0: np.ndarray,
    seed: int,
    workers: int,
) -> dict[str, Any]:
    """Generate exact phase-matched 2LPT IC in gravityCU .bin format and verify P_IC(k)."""
    t0 = time.perf_counter()
    n_tot = n_side**3
    dx = box_mpc / float(n_side)
    d1 = growth_factor(Z_INIT)
    h_a, om_a, f1, f2 = growth_rate_and_hubble(A_INIT)
    d2_over_d1sq = -(3.0 / 7.0) * (om_a ** (-1.0 / 143.0))

    # Build shared deterministic Gaussian white noise field (float32)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n_side, n_side, n_side), dtype=np.float32)
    wk = rfftn(white, workers=workers)
    del white

    k1 = 2.0 * math.pi * np.fft.fftfreq(n_side, d=dx)
    kz = 2.0 * math.pi * np.fft.rfftfreq(n_side, d=dx)
    log_k = np.log(k_tab)
    log_p = np.log(p_tab_z0)
    dv = dx**3
    norm_fac = (d1**2) / dv

    # Construct linear density delta_1(k) scaled by sqrt(D1^2 P(k) / dV)
    deltak = np.empty_like(wk)
    ky2 = k1**2
    kz2 = kz**2
    for i0 in range(0, n_side, 32):
        i1 = min(n_side, i0 + 32)
        km = np.sqrt((k1[i0:i1] ** 2)[:, None, None] + ky2[None, :, None] + kz2[None, None, :])
        k_clip = np.clip(km, k_tab[0], k_tab[-1])
        p_k = np.exp(np.interp(np.log(k_clip), log_k, log_p)) * norm_fac
        if i0 == 0:
            p_k[0, 0, 0] = 0.0
        deltak[i0:i1] = wk[i0:i1] * np.sqrt(p_k).astype(np.float32)
    del wk

    # Compute 1LPT displacements Psi^(1)_i and 6 strain components Psi_{ij} sequentially
    def solve_vec_from_div(div_k: np.ndarray, axis: int, sign: float) -> np.ndarray:
        """Return real-space field with Fourier transform sign * i * k_axis / k^2 * div_k."""
        buf = np.empty_like(div_k)
        for i0 in range(0, n_side, 32):
            i1 = min(n_side, i0 + 32)
            k2 = (k1[i0:i1] ** 2)[:, None, None] + ky2[None, :, None] + kz2[None, None, :]
            inv_k2 = np.where(k2 > 0.0, sign / np.maximum(k2, 1e-30), 0.0)
            if axis == 0:
                fac = (1j * k1[i0:i1][:, None, None]) * inv_k2
            elif axis == 1:
                fac = (1j * k1[None, :, None]) * inv_k2
            else:
                fac = (1j * kz[None, None, :]) * inv_k2
            buf[i0:i1] = div_k[i0:i1] * fac.astype(np.complex64)
        out_r = irfftn(buf, s=(n_side, n_side, n_side), workers=workers).astype(np.float32)
        del buf
        return out_r

    # For div(Psi1) = -delta1 -> Psi1_k = +i * k / k^2 * delta1_k
    psi1 = [solve_vec_from_div(deltak, ax, +1.0) for ax in range(3)]

    # 2LPT source S2 = sum_{i<j} (Psi_{ii}*Psi_{jj} - Psi_{ij}^2)
    # where FT{Psi_{ij}} = -(k_i k_j / k^2) * deltak
    def strain_ij(ax_a: int, ax_b: int) -> np.ndarray:
        buf = np.empty_like(deltak)
        for i0 in range(0, n_side, 32):
            i1 = min(n_side, i0 + 32)
            k2 = (k1[i0:i1] ** 2)[:, None, None] + ky2[None, :, None] + kz2[None, None, :]
            inv_k2 = np.where(k2 > 0.0, -1.0 / np.maximum(k2, 1e-30), 0.0)
            ka = k1[i0:i1][:, None, None] if ax_a == 0 else (k1[None, :, None] if ax_a == 1 else kz[None, None, :])
            kb = k1[i0:i1][:, None, None] if ax_b == 0 else (k1[None, :, None] if ax_b == 1 else kz[None, None, :])
            buf[i0:i1] = deltak[i0:i1] * (ka * kb * inv_k2).astype(np.complex64)
        out_r = irfftn(buf, s=(n_side, n_side, n_side), workers=workers).astype(np.float32)
        del buf
        return out_r

    p00 = strain_ij(0, 0)
    p11 = strain_ij(1, 1)
    p22 = strain_ij(2, 2)
    s2 = (p00 * p11 + p00 * p22 + p11 * p22).astype(np.float32)
    del p00, p11, p22
    for a_i, b_i in ((0, 1), (0, 2), (1, 2)):
        pij = strain_ij(a_i, b_i)
        s2 -= pij * pij
        del pij
    del deltak

    s2k = rfftn(s2, workers=workers)
    del s2
    # div(Psi2) = +S2 -> Psi2_k = -i * k / k^2 * s2k
    psi2 = [solve_vec_from_div(s2k, ax, -1.0) for ax in range(3)]
    del s2k

    # Evaluate particle positions and velocities in chunks to limit memory
    coords = (np.arange(n_side, dtype=np.float64) + 0.5) * dx
    pos = np.empty((n_tot, 3), dtype="<f8")
    vel = np.empty((n_tot, 3), dtype="<f4")
    v_pref1 = A_INIT * h_a * f1
    v_pref2 = A_INIT * h_a * f2 * d2_over_d1sq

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

    # IC P(k) sanity check on 256^3 CIC grid over k in [0.2, 1.5] h/Mpc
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
        f.write(struct.pack("<Q3d", n_tot, box_mpc, A_INIT, softening))
        pos.tofile(f)
        vel.tofile(f)
        masses.tofile(f)
        pids.tofile(f)

    del pos, vel, masses, pids
    return {
        "n_side": n_side,
        "n_particles": n_tot,
        "box_mpc": box_mpc,
        "m_particle_msun": float(m_part * 1e10),
        "softening_mpc": float(softening),
        "ic_pk_median_ratio": med_ratio,
        "ic_pk_ratios": ic_pk_ratios,
        "ic_gen_s": round(time.perf_counter() - t0, 3),
    }


def _cosmo_densities(a: float) -> tuple[float, float]:
    a3 = a ** (-3.0)
    h_a = H0 * math.sqrt(OM0 * a3 + OL0)
    rho_crit0 = 3.0 * (H0**2) / (8.0 * math.pi * G_GRAV)
    rho_crit_com = (a**3) * 3.0 * (h_a**2) / (8.0 * math.pi * G_GRAV)
    rho_mean_com = OM0 * rho_crit0
    return float(rho_crit_com), float(rho_mean_com)


def analyze_snapshot(
    *,
    snap_bin: Path,
    fof_bin: Path,
    fof_lib: ctypes.CDLL,
    m_part_1e10: float,
    workers: int,
) -> dict[str, Any]:
    """Run GPU SO M200m catalog, HMF binning, matter P_mm(k), and halo bias b(M, z)."""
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
        assert rc == 0, f"compute_fof_catalog failed: {rc}"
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
        assert rc_so == 0, f"compute_fof_so failed: {rc_so}"
        so_arr = np.frombuffer(so_buf, dtype=SO_ROW_DTYPE, count=ngrp)
        m200m_msun = np.asarray(so_arr["m200m"], dtype=np.float64) * 1e10
        com_all = centers

    # HMF in 0.25 dex log10(M200m / Msun) bins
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
                m_mid = 10.0 ** (0.5 * (logm_edges[ib] + logm_edges[ib + 1]))
                dlnm = (logm_edges[ib + 1] - logm_edges[ib]) * math.log(10.0)
                dn_dlnm = float(cnt) / (vol_mpc3 * dlnm)
                hmf_bins.append(
                    {
                        "log10_M_lo": float(logm_edges[ib]),
                        "log10_M_hi": float(logm_edges[ib + 1]),
                        "log10_M_mid": float(0.5 * (logm_edges[ib] + logm_edges[ib + 1])),
                        "M_mean_msun": float(np.mean(pos_m[in_b])),
                        "count": cnt,
                        "dn_dlnM_mpc3": dn_dlnm,
                    }
                )

    # Matter P_mm(k) and halo-matter cross-power P_hm(k) -> b(M, z)
    delta_m = cic_deposit_3d(pos_mm, box, 256)
    k_edges_full = np.geomspace(2.0 * math.pi / box, 2.5 * H, 16)
    k_mm, p_mm, modes_mm = measure_power_1d(delta_m, box, k_edges_full, workers=workers, cic_deconv=True)

    # Large-scale bias bins k in [0.07, 0.40] h/Mpc (i.e. [0.07*H, 0.40*H] Mpc^-1)
    k_edges_bias = np.geomspace(0.07 * H, 0.40 * H, 5)
    k_mm_b, p_mm_b, w_b = measure_power_1d(delta_m, box, k_edges_bias, workers=workers, cic_deconv=True)

    bias_thresh = []
    for log_m_min in (10.0, 10.3, 10.6, 11.0):
        sel = m200m_msun >= (10.0**log_m_min)
        n_sel = int(np.sum(sel))
        if n_sel >= 50:
            delta_h = cic_deposit_3d(com_all[sel], box, 256)
            _, p_hm_b, _ = measure_power_1d(
                delta_h, box, k_edges_bias, delta2=delta_m, workers=workers, cic_deconv=True
            )
            valid = np.isfinite(p_hm_b) & np.isfinite(p_mm_b) & (p_mm_b > 0) & (w_b > 0)
            if np.any(valid):
                b_k = p_hm_b[valid] / p_mm_b[valid]
                b_mean = float(np.average(b_k, weights=w_b[valid]))
                b_std = float(np.std(b_k)) if b_k.size > 1 else 0.0
                bias_thresh.append(
                    {
                        "log10_M_min": log_m_min,
                        "n_halos": n_sel,
                        "M_mean_msun": float(np.mean(m200m_msun[sel])),
                        "b_sim": b_mean,
                        "b_k_std": b_std,
                    }
                )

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
    ap.add_argument("--multi-gpu-slab", type=Path, required=True)
    ap.add_argument("--fof-lib", type=Path, required=True)
    ap.add_argument("--tmpdir", type=Path, required=True)
    ap.add_argument("--n-side", type=int, default=512)
    ap.add_argument("--box-hmpc", type=float, default=64.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0_all = time.perf_counter()
    df_tmp = subprocess.check_output(["df", "-h", str(args.tmpdir)], text=True).strip()
    try:
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        gpu_name = "unknown"

    fof_lib = load_fof_lib(args.fof_lib)
    box_mpc = float(args.box_hmpc) / H
    n_side = int(args.n_side)

    def run_model(m_name: str, kp: float | None, ms: float | None, ns: int) -> dict[str, Any]:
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
            seed=20261128,
            workers=args.workers,
        )
        assert 0.90 <= ic_meta["ic_pk_median_ratio"] <= 1.10, (
            f"IC P(k) ratio out of bounds for {m_name}: {ic_meta['ic_pk_median_ratio']}"
        )
        print(
            f"[{m_name} N={ns}^3] IC done in {ic_meta['ic_gen_s']:.2f}s, "
            f"P_IC/P_lin median={ic_meta['ic_pk_median_ratio']:.4f}",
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
        )
        evo_wall = time.perf_counter() - t_evo
        if proc.returncode != 0:
            # Clean any partial files before returning error
            for p in args.tmpdir.glob(f"*_{m_name}*"):
                p.unlink(missing_ok=True)
            raise RuntimeError(
                f"multi_gpu_slab failed rc={proc.returncode} for {m_name} N={ns}: "
                f"{proc.stderr[-1500:]}\n{proc.stdout[-1500:]}"
            )

        # Parse SANITY / RESULT lines
        result_line = {}
        sanity_line = {}
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT "):
                result_line = json.loads(line[len("RESULT ") :])
            elif line.startswith("SANITY "):
                sanity_line = json.loads(line[len("SANITY ") :])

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
            )
            snaps_out[f"z{z_t:.0f}"] = sa
            print(
                f"  [{m_name} z={z_t:.0f}] FoF groups={sa['n_fof_groups']}, "
                f"hmf_bins={len(sa['hmf_bins'])}, bias_pts={len(sa['bias_thresholds'])}",
                flush=True,
            )

        # Strict zero-disk cleanup in /tmp before next model
        for p in args.tmpdir.glob(f"*_{m_name}*"):
            p.unlink(missing_ok=True)

        return {
            "model": m_name,
            "kp": kp,
            "ms": ms,
            "ic": ic_meta,
            "evolution_subprocess_s": round(evo_wall, 3),
            "grav_result": result_line,
            "grav_sanity": sanity_line,
            "snapshots": snaps_out,
        }

    models_out = {}
    for idx_m, (m_name, kp, ms) in enumerate(MODELS):
        try:
            models_out[m_name] = run_model(m_name, kp, ms, n_side)
        except Exception as exc:
            if idx_m == 0 and n_side > 384:
                print(f"[Fallback N={n_side} -> 384] {m_name} failed: {exc}", flush=True)
                n_side = 384
                models_out[m_name] = run_model(m_name, kp, ms, n_side)
            else:
                raise

    out = {
        "meta": {
            "host": socket.gethostname(),
            "gpu": gpu_name,
            "df_tmp": df_tmp,
            "n_side": n_side,
            "box_hmpc": float(args.box_hmpc),
            "box_mpc": box_mpc,
            "z_init": Z_INIT,
            "cosmology": {"H": H, "OM0": OM0, "OL0": OL0, "NS": NS, "SIGMA8_PL": SIGMA8_PL},
            "total_elapsed_s": round(time.perf_counter() - t0_all, 3),
        },
        "models": models_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved {args.out} in {out['meta']['total_elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
