"""End-to-end CosmoCU -> ICU 3LPT -> gravityCU TreePM -> GPU FoF+SO runner.

Runs multi-redshift fixed-A_s dark-matter simulations on phy-gpus strictly
inside $TMPDIR, computes offline GPU FoF+SO (M200m), HMF, P_mm(k), and
halo bias binned by both mass (M200m) and peak height (nu), and archives
only compact halo catalogs (.npz), matter density grids (.npy), and JSON
summaries.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import time
from typing import Any

import numpy as np
from scipy.fft import rfftn
from scipy.integrate import quad
from scipy.interpolate import interp1d

# Exact Track D Planck 2018 cosmology
H = 0.6736
H0 = 100.0 * H
OM0 = 0.3153
OB0 = 0.0493
OL0 = 0.6847
NS = 0.9649
SIGMA8_PL = 0.8111
G_GRAV = 43.0092  # (Mpc/1e10 Msun) * (km/s)^2
DELTA_C = 1.686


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


def load_fof_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.whole_fof_ranked.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.whole_fof_ranked.restype = ctypes.c_int

    lib.whole_fof_slabbed.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.whole_fof_slabbed.restype = ctypes.c_int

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


def top_hat_sigma(r_hmpc: np.ndarray | float, k_h: np.ndarray, p_h3: np.ndarray) -> np.ndarray | float:
    """Alias-free top-hat RMS fluctuation sigma(R) for R in Mpc/h, k in h/Mpc."""
    scalar = np.ndim(r_hmpc) == 0
    r_arr = np.atleast_1d(np.asarray(r_hmpc, dtype=np.float64))
    ln_k = np.log(k_h)
    k3_p = (k_h ** 3) * p_h3 / (2.0 * math.pi * math.pi)
    out = np.empty_like(r_arr)
    for i, r in enumerate(r_arr):
        x = k_h * r
        w = np.where(x < 1.0e-4, 1.0 - 0.1 * x * x, 3.0 * (np.sin(x) - x * np.cos(x)) / (x ** 3))
        sig2 = float(np.trapezoid(k3_p * (w ** 2), ln_k))
        out[i] = math.sqrt(max(sig2, 0.0))
    return float(out[0]) if scalar else out


def growth_factor(z: float) -> float:
    """Normalized flat-LCDM linear growth factor D(z) / D(0)."""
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


def cosmo_densities_comoving(a_scale: float) -> tuple[float, float]:
    """Comoving critical and mean matter densities in 1e10 Msun / Mpc^3."""
    e2 = OM0 / (a_scale ** 3) + OL0
    h_a = H0 * math.sqrt(e2)
    rho_crit_com = (3.0 * h_a * h_a / (8.0 * math.pi * G_GRAV)) * (a_scale ** 3)
    om_a = (OM0 / (a_scale ** 3)) / e2
    return float(rho_crit_com), float(rho_crit_com * om_a)


def build_sigma_of_mass_fn(k_h: np.ndarray, p_h3: np.ndarray) -> interp1d:
    """Return interpolator log10(M_Msun_noh) -> sigma(M, z=0)."""
    rho_crit0_1e10_mpc3 = 3.0 * (H0 ** 2) / (8.0 * math.pi * G_GRAV)
    rho_m0_msun_mpc3 = OM0 * rho_crit0_1e10_mpc3 * 1.0e10
    logm_grid = np.linspace(6.0, 16.0, 401)
    m_grid = 10.0 ** logm_grid
    r_phys_mpc = (3.0 * m_grid / (4.0 * math.pi * rho_m0_msun_mpc3)) ** (1.0 / 3.0)
    r_hmpc = r_phys_mpc * H
    sig0 = top_hat_sigma(r_hmpc, k_h, p_h3)
    return interp1d(logm_grid, sig0, kind="cubic", bounds_error=False, fill_value="extrapolate")


def load_or_generate_pl_spectrum(pl_pk_path: Path | None, cosmocu_bin: Path | None, work_dir: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Load Planck-18 PL P(k, z=0) in (h/Mpc, (Mpc/h)^3), normalized to sigma8=0.8111."""
    if pl_pk_path is not None and pl_pk_path.exists():
        data = np.loadtxt(pl_pk_path, dtype=np.float64)
        k_h = np.asarray(data[:, 0], dtype=np.float64)
        p_h3 = np.asarray(data[:, 1], dtype=np.float64)
    else:
        if cosmocu_bin is None or not cosmocu_bin.exists():
            raise FileNotFoundError(f"Neither --pl-pk ({pl_pk_path}) nor --cosmocu-bin ({cosmocu_bin}) found.")
        ini_path = work_dir / "cosmocu_planck18.ini"
        out_prefix = work_dir / "cosmocu_planck18"
        ini_path.write_text(
            f"[cosmology]\nh = {H}\nomega_b = 0.02237\nomega_cdm = 0.1200\n"
            f"T_cmb = 2.7255\nN_ur = 3.044\nm_ncdm_eV = 0.0\nY_He = 0.2454\n"
            f"w0 = -1.0\nwa = 0.0\nA_s = 2.100e-9\nn_s = {NS}\nk_pivot = 0.05\ntau_reio = 0.0544\n\n"
            f"[precision]\nl_max_g = 12\nl_max_pol = 12\nl_max_ur = 12\n"
            f"k_min = 1.0e-4\nk_max = 200.0\nn_k = 2048\nrtol = 1.0e-5\natol = 1.0e-8\nz_out = 0.0\n\n"
            f"[output]\nprefix = {out_prefix}\nwrite_background = false\n"
            f"write_thermodynamics = false\nwrite_pk = true\nwrite_tk = false\n",
            encoding="utf-8",
        )
        subprocess.check_call([str(cosmocu_bin), "--config", str(ini_path)])
        dat = np.loadtxt(f"{out_prefix}_pk.dat", dtype=np.float64)
        k_h = np.asarray(dat[:, 0], dtype=np.float64)
        p_h3 = np.asarray(dat[:, 1], dtype=np.float64)

    order = np.argsort(k_h)
    k_h = k_h[order]
    p_h3 = p_h3[order]
    sig8_in = float(top_hat_sigma(8.0, k_h, p_h3))
    rescale = (SIGMA8_PL / sig8_in) ** 2
    return k_h, p_h3 * rescale, sig8_in


def apply_blue_tilt(k_h: np.ndarray, p_pl_h3: np.ndarray, kp: float | None, ms: float | None) -> tuple[np.ndarray, float]:
    """Apply fixed-A_s blue tilt max(1, k/kp)^(ms - ns) and return (P_h3, sigma8_eff)."""
    p_h3 = p_pl_h3.copy()
    if kp is not None and ms is not None and abs(ms - NS) > 1.0e-9:
        msk = k_h > float(kp)
        p_h3[msk] *= (k_h[msk] / float(kp)) ** (float(ms) - NS)
    sig8_eff = float(top_hat_sigma(8.0, k_h, p_h3))
    return p_h3, sig8_eff


def read_icu_bin_positions(ic_bin: Path) -> tuple[int, float, float, float, np.ndarray]:
    """Read ICU gravitycu-format .bin (<Q3d 32-byte header) and memmap positions."""
    with ic_bin.open("rb") as f:
        n, box_mpc, a_scale, soft_mpc = struct.unpack("<Q3d", f.read(32))
    pos = np.memmap(ic_bin, dtype="<f8", mode="r", offset=32, shape=(n, 3))
    return int(n), float(box_mpc), float(a_scale), float(soft_mpc), pos


def read_gravitycu_snapshot(snap_bin: Path) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Read multi_gpu_slab snapshot (<Q2d 24-byte header) and memmap pos/vel."""
    with snap_bin.open("rb") as f:
        n, box_mpc, a_scale = struct.unpack("<Q2d", f.read(24))
    pos = np.memmap(snap_bin, dtype="<f8", mode="r", offset=24, shape=(n, 3))
    vel = np.memmap(snap_bin, dtype="<f4", mode="r", offset=24 + 24 * n, shape=(n, 3))
    return float(box_mpc), float(a_scale), pos, vel


def cic_deposit_3d(pos: np.ndarray, box: float, n_grid: int) -> np.ndarray:
    """Memory-bounded chunked 3D CIC density contrast delta = rho/<rho> - 1 (float32)."""
    grid = np.zeros((n_grid, n_grid, n_grid), dtype=np.float32)
    inv_dx = float(n_grid) / box
    n_tot = pos.shape[0]
    chunk = 2_000_000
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


def compute_dk_deconv(delta: np.ndarray, box: float, workers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute CIC-deconvolved rfftn(delta)/N^3, |k| array, and Hermitian multiplicity."""
    n = delta.shape[0]
    dk = (rfftn(delta, workers=workers) / float(n ** 3)).astype(np.complex64, copy=False)
    kf = 2.0 * math.pi / box
    kx = np.fft.fftfreq(n, d=1.0 / n) * kf
    ky = kx
    kz = np.fft.rfftfreq(n, d=1.0 / n) * kf

    sx = (np.sinc(kx * (box / (2.0 * math.pi * n))) ** 2).astype(np.float32)
    sy = (np.sinc(ky * (box / (2.0 * math.pi * n))) ** 2).astype(np.float32)
    sz = (np.sinc(kz * (box / (2.0 * math.pi * n))) ** 2).astype(np.float32)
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
    dk1: np.ndarray,
    dk2: np.ndarray | None,
    kmag: np.ndarray,
    mult: np.ndarray,
    box: float,
    k_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin auto or cross 1D P(k) [Mpc^3] from precomputed deconvolved rfftn fields."""
    if dk2 is None:
        p3d = (dk1.real ** 2 + dk1.imag ** 2) * np.float32(box ** 3)
    else:
        p3d = (dk1.real * dk2.real + dk1.imag * dk2.imag) * np.float32(box ** 3)

    k_flat = kmag.ravel()
    p_flat = p3d.ravel()
    m_flat = mult.ravel()
    nb = len(k_edges) - 1
    k_mean = np.full(nb, np.nan)
    p_mean = np.full(nb, np.nan)
    modes = np.zeros(nb)
    for b in range(nb):
        sel = (k_flat >= k_edges[b]) & (k_flat < k_edges[b + 1]) & (k_flat > 0.0)
        if np.any(sel):
            w = m_flat[sel].astype(np.float64)
            modes[b] = float(np.sum(w))
            k_mean[b] = float(np.sum(w * k_flat[sel]) / modes[b])
            p_mean[b] = float(np.sum(w * p_flat[sel]) / modes[b])
    return k_mean, p_mean, modes


def measure_bias_sample(
    com_sel: np.ndarray,
    dk_m: np.ndarray,
    kmag: np.ndarray,
    mult: np.ndarray,
    p_mm_b: np.ndarray,
    modes_b: np.ndarray,
    k_mm_b: np.ndarray,
    box_mpc: float,
    mesh_grid: int,
    k_edges_b: np.ndarray,
    workers: int,
) -> dict[str, Any]:
    """Measure P_hm(k)/P_mm(k) and linear-scale summary b_lin for a halo subsample."""
    delta_h = cic_deposit_3d(com_sel, box_mpc, mesh_grid)
    dk_h, _, _ = compute_dk_deconv(delta_h, box_mpc, workers)
    _, p_hm_b, _ = bin_power_from_dk(dk_h, dk_m, kmag, mult, box_mpc, k_edges_b)
    ratio = p_hm_b / p_mm_b

    # Weighted mean over linear modes (k_hmpc <= 0.30, fallback to first 3 valid bins if high k_fund)
    lin_mask = np.isfinite(ratio) & np.isfinite(k_mm_b) & (k_mm_b <= 0.30 * H) & (modes_b > 0)
    if not np.any(lin_mask):
        lin_mask = np.isfinite(ratio) & (modes_b > 0)
        if np.sum(lin_mask) > 2:
            idx = np.where(lin_mask)[0][:2]
            lin_mask = np.zeros_like(lin_mask)
            lin_mask[idx] = True

    w = modes_b[lin_mask]
    b_lin = float(np.sum(w * ratio[lin_mask]) / np.sum(w)) if np.sum(w) > 0 else float("nan")
    return {
        "b_lin": b_lin,
        "b_lin_kmax_hmpc": float(np.max(k_mm_b[lin_mask] / H)) if np.any(lin_mask) else None,
        "k_hmpc": [float(x / H) if np.isfinite(x) else None for x in k_mm_b],
        "b_of_k": [float(x) if np.isfinite(x) else None for x in ratio],
        "modes": [float(m) for m in modes_b],
    }


def run_fof_and_so(
    *,
    fof_lib: ctypes.CDLL,
    pos: np.ndarray,
    vel: np.ndarray,
    box_mpc: float,
    n_side: int,
    a_scale: float,
    m_part_1e10: float,
    min_group_size: int = 32,
    use_slabbed: bool = False,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Run offline GPU FoF (slabbed for N>=512 or --slabbed-fof) + catalog + SO."""
    n = int(pos.shape[0])
    link = 0.2 * (box_mpc / float(n_side))
    ids_host = np.empty(n, dtype=np.int64)
    out_ngrp = ctypes.c_uint64(0)
    out_grouped = ctypes.c_uint64(0)
    out_largest = ctypes.c_uint64(0)
    elapsed = (ctypes.c_double * 9)()
    info = (ctypes.c_uint64 * 7)()

    if use_slabbed or n_side >= 512:
        rc = fof_lib.whole_fof_slabbed(
            pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_uint64(n),
            ctypes.c_double(box_mpc),
            ctypes.c_double(box_mpc),
            ctypes.c_double(box_mpc),
            ctypes.c_double(link),
            ctypes.c_int(min_group_size),
            ctypes.c_int(8),
            ids_host.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(out_ngrp),
            ctypes.byref(out_grouped),
            ctypes.byref(out_largest),
            elapsed,
            info,
        )
    else:
        rc = fof_lib.whole_fof_ranked(
            pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(n),
            ctypes.c_double(box_mpc),
            ctypes.c_double(box_mpc),
            ctypes.c_double(box_mpc),
            ctypes.c_double(link),
            ctypes.c_int(min_group_size),
            ids_host.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(out_ngrp),
            ctypes.byref(out_grouped),
            ctypes.byref(out_largest),
            elapsed,
            info,
        )
    if rc != 0:
        raise RuntimeError(f"Offline GPU FoF failed with rc={rc} (n={n}, n_side={n_side})")

    ngrp = int(out_ngrp.value)
    largest = int(out_largest.value)
    if ngrp == 0:
        return 0, 0, np.empty(0, dtype=HALO_ROW_DTYPE), np.empty(0, dtype=SO_ROW_DTYPE)

    cat_buf = (FofHaloRow * ngrp)()
    rc_cat = fof_lib.compute_fof_catalog(
        pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vel.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.POINTER(ctypes.c_float)(),
        ctypes.c_double(m_part_1e10),
        ids_host.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_uint64(n),
        ctypes.c_uint64(ngrp),
        ctypes.c_double(box_mpc),
        ctypes.c_double(box_mpc),
        ctypes.c_double(box_mpc),
        cat_buf,
    )
    if rc_cat != 0:
        raise RuntimeError(f"compute_fof_catalog failed rc={rc_cat}")
    cat_arr = np.array(np.frombuffer(cat_buf, dtype=HALO_ROW_DTYPE, count=ngrp), copy=True)

    rho_c, rho_m = cosmo_densities_comoving(a_scale)
    centers = np.ascontiguousarray(cat_arr["com"], dtype="<f8")
    sizes_u64 = np.ascontiguousarray(cat_arr["size"], dtype="<u8")
    fof_m = np.ascontiguousarray(cat_arr["mass"], dtype="<f8")
    rmax_f64 = np.ascontiguousarray(cat_arr["r_max"], dtype="<f8")
    so_buf = (FofSoRow * ngrp)()
    rc_so = fof_lib.compute_fof_so(
        pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_float)(),
        ctypes.c_double(m_part_1e10),
        ctypes.c_uint64(n),
        centers.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sizes_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        fof_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rmax_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_uint64(ngrp),
        ctypes.c_double(box_mpc),
        ctypes.c_double(box_mpc),
        ctypes.c_double(box_mpc),
        ctypes.c_double(rho_c),
        ctypes.c_double(rho_m),
        ctypes.c_int(min_group_size),
        so_buf,
    )
    if rc_so != 0:
        raise RuntimeError(f"compute_fof_so failed rc={rc_so}")
    so_arr = np.array(np.frombuffer(so_buf, dtype=SO_ROW_DTYPE, count=ngrp), copy=True)
    return ngrp, largest, cat_arr, so_arr


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CosmoCU -> ICU 3LPT -> gravityCU -> offline FoF+SO suite.")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--box-hmpc", type=float, required=True)
    ap.add_argument("--n-side", type=int, required=True)
    ap.add_argument("--kp", type=float, default=None, help="Pivot k_p [h/Mpc]; omit for PL.")
    ap.add_argument("--ms", type=float, default=None, help="Small-scale spectral index m_s; omit for PL.")
    ap.add_argument("--model", default=None, help="Label (defaults to PL or BT_kp_ms).")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--z-init", type=float, default=50.0)
    ap.add_argument("--z-targets", default="12.5,11.0,10.6,10.0,9.0,8.0,7.0,6.0,5.0")
    ap.add_argument("--num-gpus", type=int, choices=[1, 2], default=1)
    ap.add_argument("--pm-grid", type=int, default=0, help="0 => auto (256 for N<=384, 512 for N>=512)")
    ap.add_argument("--mesh-grid", type=int, default=256)
    ap.add_argument("--slabbed-fof", action="store_true", help="Force whole_fof_slabbed even for N<512")
    ap.add_argument("--save-mesh", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pl-pk", type=Path, default=None)
    ap.add_argument("--cosmocu-bin", type=Path, default=None)
    ap.add_argument("--icu-bin", type=Path, required=True)
    ap.add_argument("--icu-cpu-bin", type=Path, required=True)
    ap.add_argument("--multi-gpu-slab", type=Path, required=True)
    ap.add_argument("--fof-lib", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tmpdir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    z_targets = sorted([float(x.strip()) for x in args.z_targets.split(",") if x.strip()], reverse=True)
    assert len(z_targets) >= 2, "Need at least 2 redshift targets"
    assert z_targets[0] < args.z_init, f"Highest z_target={z_targets[0]} must be < z_init={args.z_init}"

    model_label = args.model or ("PL" if (args.kp is None or args.ms is None or abs(args.ms - NS) < 1e-9) else f"BT_kp{args.kp:g}_ms{args.ms:g}")
    pm_grid = args.pm_grid if args.pm_grid > 0 else (256 if args.n_side <= 384 else 512)
    box_hmpc = float(args.box_hmpc)
    box_mpc = box_hmpc / H
    n_side = int(args.n_side)
    softening_mpc = 0.04 * (box_mpc / float(n_side))

    run_out_dir = args.out_dir / args.run_id
    run_out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.tmpdir / f"work_{args.run_id}_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        gpu_name = "unknown"

    try:
        # 1) Linear spectrum (CosmoCU Planck18 + fixed-As BT)
        k_h, p_pl_h3, sig8_pl_raw = load_or_generate_pl_spectrum(args.pl_pk, args.cosmocu_bin, work_dir)
        p_bt_h3, sig8_eff = apply_blue_tilt(k_h, p_pl_h3, args.kp, args.ms)
        sigma_of_m_fn = build_sigma_of_mass_fn(k_h, p_bt_h3)

        pk_file = work_dir / f"pk_{args.run_id}.txt"
        np.savetxt(
            pk_file,
            np.column_stack([k_h, p_bt_h3]),
            fmt="%.10e",
            header=f"# {args.run_id} ({model_label}) col1=k[h/Mpc] col2=P_lin(z=0)[(Mpc/h)^3] sigma8_eff={sig8_eff:.6f}",
            comments="",
        )

        # 2) ICU 3LPT initial conditions
        ic_prefix = work_dir / f"ic_{args.run_id}"
        ic_bin = Path(f"{ic_prefix}.bin")
        ic_diag = work_dir / f"ic_{args.run_id}.diag.json"
        icu_conf = work_dir / f"icu_{args.run_id}.conf"
        icu_conf.write_text(
            f"# Auto-generated for {args.run_id}\n"
            f"[setup]\n"
            f"grid_res = {n_side}\n"
            f"box_mpc = {box_mpc:.8f}\n"
            f"z_start = {float(args.z_init):.2f}\n"
            f"lpt_order = 3\n"
            f"include_transverse_3lpt = yes\n"
            f"dealias = phase4\n"
            f"precision = mixed\n\n"
            f"[cosmology]\n"
            f"h = {H:.6f}\n"
            f"omega_m = {OM0:.6f}\n"
            f"omega_b = {OB0:.6f}\n"
            f"omega_de = {OL0:.6f}\n"
            f"n_s = {NS:.6f}\n"
            f"sigma_8 = {sig8_eff:.6f}\n"
            f"transfer = tabulated\n"
            f"pk_file = {pk_file.resolve()}\n"
            f"pk_z = 0.0\n"
            f"pk_k_in_h_mpc = yes\n"
            f"pk_p_in_mpc3_h3 = yes\n\n"
            f"[random]\n"
            f"seed = {int(args.seed)}\n"
            f"do_fixing = no\n"
            f"do_inversion = no\n\n"
            f"[output]\n"
            f"output_format = gravitycu\n"
            f"output_prefix = {ic_prefix}\n"
            f"softening_mpc = {softening_mpc:.8f}\n"
            f"write_cosmo_env = yes\n"
            f"diag_json = {ic_diag}\n",
            encoding="utf-8",
        )

        t0_ic = time.perf_counter()
        try:
            subprocess.check_call([str(args.icu_bin), "--config", str(icu_conf), "--backend", "cuda"])
            ic_backend = "cuda"
        except subprocess.CalledProcessError:
            subprocess.check_call(
                [str(args.icu_cpu_bin), "--config", str(icu_conf), "--backend", "cpu", "--threads", str(args.workers)]
            )
            ic_backend = "cpu"
        ic_wall_s = time.perf_counter() - t0_ic
        diag_info = json.loads(ic_diag.read_text()) if ic_diag.exists() else {}

        # Verify IC P(k) against linear P_BT(k, z_init) from <Q3d binary
        n_ic, box_ic_mpc, a_ic, _soft_ic, pos_ic = read_icu_bin_positions(ic_bin)
        assert n_ic == n_side ** 3, f"IC particle mismatch {n_ic} vs {n_side**3}"
        d_init = growth_factor(1.0 / a_ic - 1.0)
        ic_mesh = min(256, args.mesh_grid)
        delta_ic = cic_deposit_3d(pos_ic, box_ic_mpc, ic_mesh)
        dk_ic, kmag_ic, mult_ic = compute_dk_deconv(delta_ic, box_ic_mpc, args.workers)
        k_edges_ic = np.geomspace(2.0 * math.pi / box_ic_mpc, 0.45 * math.pi * ic_mesh / box_ic_mpc, 13)
        k_ic, pk_ic, modes_ic = bin_power_from_dk(dk_ic, None, kmag_ic, mult_ic, box_ic_mpc, k_edges_ic)
        p_lin_ic_exp = np.interp(k_ic / H, k_h, p_bt_h3) / (H ** 3) * (d_init ** 2)
        ratio_ic = pk_ic / p_lin_ic_exp
        valid_ic = np.isfinite(ratio_ic) & (modes_ic >= 8)
        kp_cut = float(args.kp) if args.kp is not None else 999.0
        lowk_ic = valid_ic & ((k_ic / H) <= min(kp_cut, 0.5 * k_ic[valid_ic][-1] / H))
        ic_pk_med_all = float(np.nanmedian(ratio_ic[valid_ic])) if np.any(valid_ic) else float("nan")
        ic_pk_med_lowk = float(np.nanmedian(ratio_ic[lowk_ic])) if np.any(lowk_ic) else ic_pk_med_all
        del delta_ic, dk_ic, kmag_ic, mult_ic, pos_ic
        print(
            f"[{args.run_id}] ICU 3LPT ({ic_backend}) in {ic_wall_s:.2f}s | "
            f"P_IC/P_lin median(all)={ic_pk_med_all:.4f}, median(low-k)={ic_pk_med_lowk:.4f}",
            flush=True,
        )

        # 3) gravityCU TreePM evolution (offline FoF later -> GRAV_RUN_FOF=0)
        a_targets = [1.0 / (1.0 + z) for z in z_targets]
        snap_prefix = work_dir / f"snap_{args.run_id}"
        out_final_bin = work_dir / f"final_{args.run_id}.bin"

        env = os.environ.copy()
        env.update(
            {
                "GRAV_NUM_GPUS": str(args.num_gpus),
                "GRAV_DOMAIN_MODE": "1d_slab",
                "GRAV_PM_GRID": str(pm_grid),
                "GRAV_DYNAMIC_PM": "1",
                "GRAV_LAZY_TREE": "1",
                "GRAV_SPLIT_FORCE": "1",
                "GRAV_UNLINK_INPUT_AFTER_LOAD": "1",
                "GRAV_RUN_FOF": "0",
                "GRAV_COSMO_H0": f"{H0:.4f}",
                "GRAV_COSMO_OMEGA_M": f"{OM0:.6f}",
                "GRAV_COSMO_OMEGA_DE": f"{OL0:.6f}",
                "GRAV_G": f"{G_GRAV:.4f}",
                "GRAV_OUTPUT_SCALES": ",".join(f"{a:.12f}" for a in a_targets[:-1]),
                "GRAV_OUTPUT_PREFIX": str(snap_prefix),
            }
        )
        t0_evo = time.perf_counter()
        proc = subprocess.run(
            [str(args.multi_gpu_slab), str(ic_bin), str(out_final_bin), f"{a_targets[-1]:.12f}"],
            env=env,
            capture_output=True,
            text=True,
        )
        evo_wall_s = time.perf_counter() - t0_evo
        if proc.returncode != 0:
            raise RuntimeError(
                f"multi_gpu_slab failed rc={proc.returncode} for {args.run_id}:\n"
                f"STDERR:\n{proc.stderr[-2000:]}\nSTDOUT:\n{proc.stdout[-1500:]}"
            )
        result_line: dict[str, Any] = {}
        sanity_line: dict[str, Any] = {}
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT "):
                result_line = json.loads(line[len("RESULT ") :])
            elif line.startswith("SANITY "):
                sanity_line = json.loads(line[len("SANITY ") :])
        print(f"[{args.run_id}] gravityCU ({args.num_gpus} GPU, PM={pm_grid}) done in {evo_wall_s:.2f}s", flush=True)

        # 4) Offline GPU FoF + SO + P_mm + b_h(M) & b_h(nu) + compact archive
        fof_lib = load_fof_lib(args.fof_lib)
        rho_crit0 = 3.0 * (H0 ** 2) / (8.0 * math.pi * G_GRAV)
        m_part_1e10 = (OM0 * rho_crit0 * (box_mpc ** 3)) / float(n_side ** 3)
        m_part_msun = m_part_1e10 * 1.0e10

        snap_files: list[tuple[float, float, Path]] = []
        for idx_s, (z_t, a_t) in enumerate(zip(z_targets[:-1], a_targets[:-1])):
            snap_files.append((z_t, a_t, Path(f"{snap_prefix}_{idx_s:04d}.bin")))
        snap_files.append((z_targets[-1], a_targets[-1], out_final_bin))

        snaps_out: dict[str, Any] = {}
        vol_mpc3 = box_mpc ** 3
        vol_h3 = box_hmpc ** 3
        k_edges_pmm = np.geomspace(2.0 * math.pi / box_mpc, min(math.pi * args.mesh_grid / box_mpc, 20.0 * H), 17)
        k_edges_bias = np.geomspace(2.0 * math.pi / box_mpc, 0.8 * H, 7)

        for z_t, a_t, sb in snap_files:
            t0_post = time.perf_counter()
            sbox_mpc, sa, pos, vel = read_gravitycu_snapshot(sb)
            assert abs(sbox_mpc - box_mpc) < 1e-4
            z_actual = (1.0 / sa) - 1.0
            d_z = growth_factor(z_actual)

            ngrp, largest, cat_arr, so_arr = run_fof_and_so(
                fof_lib=fof_lib,
                pos=pos,
                vel=vel,
                box_mpc=box_mpc,
                n_side=n_side,
                a_scale=sa,
                m_part_1e10=m_part_1e10,
                min_group_size=32,
                use_slabbed=args.slabbed_fof,
            )

            m200m_msun = np.asarray(so_arr["m200m"], dtype=np.float64) * 1.0e10 if ngrp > 0 else np.empty(0, dtype=np.float64)
            m200c_msun = np.asarray(so_arr["m200c"], dtype=np.float64) * 1.0e10 if ngrp > 0 else np.empty(0, dtype=np.float64)
            r200m_mpc = np.asarray(so_arr["r200m"], dtype=np.float64) if ngrp > 0 else np.empty(0, dtype=np.float64)
            fof_mass_msun = np.asarray(cat_arr["mass"], dtype=np.float64) * 1.0e10 if ngrp > 0 else np.empty(0, dtype=np.float64)
            sizes_arr = np.asarray(cat_arr["size"], dtype=np.uint64) if ngrp > 0 else np.empty(0, dtype=np.uint64)
            com_mpc = np.asarray(cat_arr["com"], dtype=np.float64) if ngrp > 0 else np.empty((0, 3), dtype=np.float64)

            z_tag = f"{z_t:05.2f}".replace(".", "p")
            halo_npz = run_out_dir / f"snap_z{z_tag}_halos.npz"
            np.savez_compressed(
                halo_npz,
                m200m_msun=m200m_msun,
                m200c_msun=m200c_msun,
                r200m_mpc=r200m_mpc,
                fof_mass_msun=fof_mass_msun,
                size=sizes_arr,
                com_mpc=com_mpc,
                z_target=np.float64(z_t),
                z_actual=np.float64(z_actual),
                box_mpc=np.float64(box_mpc),
                box_hmpc=np.float64(box_hmpc),
                m_particle_msun=np.float64(m_part_msun),
            )

            # CIC matter density field & power spectrum
            delta_m = cic_deposit_3d(pos, box_mpc, args.mesh_grid)
            mesh_file = None
            if args.save_mesh:
                mesh_path = run_out_dir / f"snap_z{z_tag}_deltam{args.mesh_grid}.npy"
                np.save(mesh_path, delta_m.astype(np.float32, copy=False))
                mesh_file = mesh_path.name

            # Drop raw particle memmaps & delete multi-GB .bin immediately
            del pos, vel
            sb.unlink(missing_ok=True)

            dk_m, kmag, mult = compute_dk_deconv(delta_m, box_mpc, args.workers)
            del delta_m
            k_mm, p_mm, modes_mm = bin_power_from_dk(dk_m, None, kmag, mult, box_mpc, k_edges_pmm)
            k_mm_b, p_mm_b, modes_b = bin_power_from_dk(dk_m, None, kmag, mult, box_mpc, k_edges_bias)

            # Positive M200m halos for HMF & bias
            pos_mask = m200m_msun > 0.0
            m_pos = m200m_msun[pos_mask]
            com_pos = com_mpc[pos_mask]
            npart_eff = m_pos / m_part_msun
            nu_pos = DELTA_C / (sigma_of_m_fn(np.log10(np.maximum(m_pos, 1.0e5))) * d_z) if m_pos.size > 0 else np.empty(0)

            logm_edges = np.arange(8.5, 14.51, 0.25)
            hmf_bins = []
            if m_pos.size > 0:
                logm = np.log10(m_pos)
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
                                "M_mean_msun": float(np.mean(m_pos[in_b])),
                                "nu_mean": float(np.mean(nu_pos[in_b])),
                                "min_n_part_m200m": float(np.min(npart_eff[in_b])),
                                "count": cnt,
                                "dn_dlnM_mpc3": float(cnt) / (vol_mpc3 * dlnm),
                                "dn_dlnM_h3": float(cnt) / (vol_h3 * dlnm),
                            }
                        )

            bias_by_mass = []
            for logm_th in [9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0]:
                sel = np.log10(np.maximum(m_pos, 1.0)) >= logm_th
                cnt = int(np.sum(sel))
                if cnt >= 20:
                    bm = measure_bias_sample(
                        com_pos[sel], dk_m, kmag, mult, p_mm_b, modes_b, k_mm_b, box_mpc, args.mesh_grid, k_edges_bias, args.workers
                    )
                    bm.update(
                        {
                            "log10_M_min": float(logm_th),
                            "n_halos": cnt,
                            "M_mean_msun": float(np.mean(m_pos[sel])),
                            "nu_mean": float(np.mean(nu_pos[sel])),
                            "min_n_part_m200m": float(np.min(npart_eff[sel])),
                        }
                    )
                    bias_by_mass.append(bm)

            bias_by_nu = []
            for nu_th in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
                sel = nu_pos >= nu_th
                cnt = int(np.sum(sel))
                if cnt >= 20:
                    bn = measure_bias_sample(
                        com_pos[sel], dk_m, kmag, mult, p_mm_b, modes_b, k_mm_b, box_mpc, args.mesh_grid, k_edges_bias, args.workers
                    )
                    bn.update(
                        {
                            "nu_min": float(nu_th),
                            "n_halos": cnt,
                            "M_min_msun": float(np.min(m_pos[sel])),
                            "M_mean_msun": float(np.mean(m_pos[sel])),
                            "nu_mean": float(np.mean(nu_pos[sel])),
                            "min_n_part_m200m": float(np.min(npart_eff[sel])),
                        }
                    )
                    bias_by_nu.append(bn)

            post_s = time.perf_counter() - t0_post
            snaps_out[f"z{z_t:g}"] = {
                "z_target": float(z_t),
                "z_actual": float(z_actual),
                "a_scale": float(sa),
                "D_z": float(d_z),
                "n_fof_groups": int(ngrp),
                "n_m200m_pos": int(m_pos.size),
                "largest_fof_group": int(largest),
                "halo_file": halo_npz.name,
                "mesh_file": mesh_file,
                "post_wall_s": round(post_s, 3),
                "hmf_bins": hmf_bins,
                "pmm": {
                    "k_hmpc": [float(x / H) if np.isfinite(x) else None for x in k_mm],
                    "p_h3": [float(x * (H ** 3)) if np.isfinite(x) else None for x in p_mm],
                    "k_mpc": [float(x) if np.isfinite(x) else None for x in k_mm],
                    "p_mpc3": [float(x) if np.isfinite(x) else None for x in p_mm],
                    "modes": [float(m) for m in modes_mm],
                },
                "bias_by_mass": bias_by_mass,
                "bias_by_nu": bias_by_nu,
            }
            print(
                f"  [{args.run_id} z={z_actual:.2f}] FoF={ngrp}, SO+={m_pos.size}, "
                f"hmf_bins={len(hmf_bins)}, bM={len(bias_by_mass)}, bNu={len(bias_by_nu)} ({post_s:.1f}s)",
                flush=True,
            )

        summary = {
            "run_id": args.run_id,
            "model": model_label,
            "kp_hmpc": args.kp,
            "ms": args.ms,
            "seed": int(args.seed),
            "box_hmpc": box_hmpc,
            "box_mpc": box_mpc,
            "n_side": n_side,
            "pm_grid": pm_grid,
            "mesh_grid": int(args.mesh_grid),
            "num_gpus": int(args.num_gpus),
            "softening_mpc": softening_mpc,
            "z_init": float(args.z_init),
            "z_targets": z_targets,
            "m_particle_msun": m_part_msun,
            "m_100part_msun": 100.0 * m_part_msun,
            "k_fund_hmpc": 2.0 * math.pi / box_hmpc,
            "k_nyq_hmpc": math.pi * float(n_side) / box_hmpc,
            "cosmology": {
                "h": H,
                "omega_m": OM0,
                "omega_b": OB0,
                "omega_de": OL0,
                "n_s": NS,
                "sigma8_pl_ref": SIGMA8_PL,
                "sigma8_pl_raw": sig8_pl_raw,
                "sigma8_eff": sig8_eff,
            },
            "ic_verification": {
                "ic_backend": ic_backend,
                "ic_wall_s": round(ic_wall_s, 3),
                "ic_pk_median_ratio_all": ic_pk_med_all,
                "ic_pk_median_ratio_lowk": ic_pk_med_lowk,
                "k_ic_hmpc": [float(x / H) if np.isfinite(x) else None for x in k_ic],
                "pk_ic_over_lin": [float(x) if np.isfinite(x) else None for x in ratio_ic],
                "icu_diag": diag_info,
            },
            "evolution": {
                "host": socket.gethostname(),
                "gpu": gpu_name,
                "evo_wall_s": round(evo_wall_s, 3),
                "total_wall_s": round(time.perf_counter() - t_all0, 3),
                "grav_result": result_line,
                "grav_sanity": sanity_line,
            },
            "snapshots": snaps_out,
        }
        (run_out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[DONE] {args.run_id} finished in {time.perf_counter() - t_all0:.2f}s -> {run_out_dir}", flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
