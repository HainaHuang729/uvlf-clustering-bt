"""Measure true 3D elongated JWST/HST pencil-beam cosmic variance and cross-bin
correlations at Track D redshifts using 21cmCU 2LPT GPU density realizations.

Runs strictly zero-disk in /tmp with write=False and outputs only a compact JSON
receipt matching Track D's Planck 2018 cosmology (model.py).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
from scipy.fft import rfftn
from scipy.integrate import quad, trapezoid

import py21cmcu as p21

# Exact Track D Planck 2018 cosmology (output/lf-kpms-As-z6to10-20261120/model.py)
H = 0.6736
OM0 = 0.3153
OB0 = 0.0493
OL0 = 0.6847
NS = 0.9649
SIGMA8_PL = 0.8111
C_KM_S = 299792.458
ARCMIN2_TO_SR = (math.pi / (180.0 * 60.0)) ** 2

# Exact uvlf_ext_b21_d24 redshift slices (z, dz, unique survey areas in arcmin^2)
Z_SPECS: list[tuple[float, float, list[float]]] = [
    (12.5, 2.0, [50.5, 369.2]),
    (11.0, 1.0, [50.5, 369.2]),
    (10.0, 1.0, [50.5, 369.2]),
    (9.0, 1.0, [50.5, 369.2]),
    (7.9, 1.0, [14.0, 210.0, 890.0]),
    (6.8, 1.0, [14.0, 210.0, 890.0]),
    (5.9, 1.0, [14.0, 210.0, 890.0]),
]

SEEDS = [4200, 4201, 4202, 4203, 4204, 4205, 4206, 4207]


def comoving_distance_mpc(z: float) -> float:
    """Flat-LCDM comoving radial distance d_C(z) in physical Mpc."""
    h0 = 100.0 * H
    val, _ = quad(
        lambda zp: C_KM_S / (h0 * math.sqrt(OM0 * (1.0 + zp) ** 3 + OL0)),
        0.0,
        z,
        epsrel=1e-11,
    )
    return float(val)


def growth_factor(z: float) -> float:
    """Flat-LCDM linear growth factor D(z)/D(0)."""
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


def survey_geometry(z: float, dz: float, area_arcmin2: float) -> dict[str, float]:
    """Compute physical Mpc survey dimensions matching physics_v2.py."""
    n_fields = 3.0 if area_arcmin2 >= 150.0 else 2.0
    area_field_sr = (area_arcmin2 / n_fields) * ARCMIN2_TO_SR
    dc_lo = comoving_distance_mpc(z - 0.5 * dz)
    dc_hi = comoving_distance_mpc(z + 0.5 * dz)
    dc_mid = comoving_distance_mpc(z)
    l_los = dc_hi - dc_lo
    l_perp = dc_mid * math.sqrt(area_field_sr)
    # Match physics_v2.py equivalent sphere from (chi_hi^3 - chi_lo^3)/3 * area_sr
    vol_mpc3 = ((dc_hi**3 - dc_lo**3) / 3.0) * area_field_sr
    r_eff = (3.0 * vol_mpc3 / (4.0 * math.pi)) ** (1.0 / 3.0)
    # Also record rectangular-prism equivalent R_eff for cross-check
    r_eff_rect = (3.0 * (l_perp**2) * l_los / (4.0 * math.pi)) ** (1.0 / 3.0)
    return {
        "area_arcmin2": float(area_arcmin2),
        "n_fields": int(n_fields),
        "l_perp_mpc": float(l_perp),
        "l_los_mpc": float(l_los),
        "r_eff_mpc": float(r_eff),
        "r_eff_rect_mpc": float(r_eff_rect),
    }


def _sinc_rad(x: np.ndarray) -> np.ndarray:
    """Exact sin(x)/x where numpy sinc(u) = sin(pi*u)/(pi*u)."""
    return np.sinc(x / math.pi)


def _sph_tophat(x: np.ndarray) -> np.ndarray:
    """Spherical top-hat window W(x) = 3(sin x - x cos x)/x^3."""
    out = np.ones_like(x, dtype=np.float64)
    nz = x > 1e-6
    xz = x[nz]
    out[nz] = 3.0 * (np.sin(xz) - xz * np.cos(xz)) / (xz**3)
    return out


def compute_dc_missing_power(
    z_specs: list[tuple[float, float, list[float]]],
    geoms_by_z: dict[float, list[dict[str, float]]],
    box_len: float,
) -> dict[float, dict[str, Any]]:
    """Compute exact k < k_min = 2*pi/L missing variance & cross-cov via CLASS."""
    from classy import Class

    k_min = 2.0 * math.pi / box_len
    cosmo = Class()
    cosmo.set(
        {
            "h": H,
            "Omega_b": OB0,
            "Omega_cdm": OM0 - OB0,
            "n_s": NS,
            "sigma8": SIGMA8_PL,
            "output": "mPk",
            "P_k_max_1/Mpc": 30.0,
            "z_max_pk": 15.0,
        }
    )
    cosmo.compute()

    # k grid in 1/Mpc for k in [1e-5, k_min]
    k_grid = np.geomspace(1e-5, k_min, 240)
    # Gauss-Legendre angular quadrature over (mu in [0, 1], phi in [0, pi/2])
    mu_pts, mu_w = np.polynomial.legendre.leggauss(16)
    mu_pts = 0.5 * (mu_pts + 1.0)
    mu_w = 0.5 * mu_w
    phi_pts, phi_w = np.polynomial.legendre.leggauss(16)
    phi_pts = 0.25 * math.pi * (phi_pts + 1.0)
    phi_w = 0.5 * phi_w  # normalized weights summing to 1 over [0, pi/2]

    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - mu_pts**2))[:, None]
    cos_phi = np.cos(phi_pts)[None, :]
    sin_phi = np.sin(phi_pts)[None, :]
    w_ang = mu_w[:, None] * phi_w[None, :]

    out: dict[float, dict[str, Any]] = {}
    for z, _, _ in z_specs:
        pk_lin = np.array([cosmo.pk_lin(float(kv), float(z)) for kv in k_grid], dtype=np.float64)
        measure = (k_grid**2) * pk_lin / (2.0 * math.pi**2)
        glist = geoms_by_z[z]
        n_a = len(glist)

        w_rect_ang = []
        w_sph_k = []
        for g in glist:
            l_perp = g["l_perp_mpc"]
            l_los = g["l_los_mpc"]
            r_eff = g["r_eff_mpc"]
            # Evaluate angular W_rect(k, mu, phi) for k[:, None, None]
            kx_u = k_grid[:, None, None] * sin_theta[None, :, :] * cos_phi[None, :, :]
            ky_u = k_grid[:, None, None] * sin_theta[None, :, :] * sin_phi[None, :, :]
            kz_u = k_grid[:, None, None] * mu_pts[None, :, None]
            w_r = (
                _sinc_rad(0.5 * kx_u * l_perp)
                * _sinc_rad(0.5 * ky_u * l_perp)
                * _sinc_rad(0.5 * kz_u * l_los)
            )
            w_rect_ang.append(w_r)
            w_sph_k.append(_sph_tophat(k_grid * r_eff))

        dc_pb_cov = np.zeros((n_a, n_a), dtype=np.float64)
        dc_sph_var = np.zeros(n_a, dtype=np.float64)
        for ia in range(n_a):
            integ_s = measure * (w_sph_k[ia] ** 2)
            dc_sph_var[ia] = float(trapezoid(integ_s, k_grid))
            for ib in range(ia, n_a):
                ang_avg = np.sum(w_ang[None, :, :] * w_rect_ang[ia] * w_rect_ang[ib], axis=(1, 2))
                cov_ab = float(trapezoid(measure * ang_avg, k_grid))
                dc_pb_cov[ia, ib] = cov_ab
                dc_pb_cov[ib, ia] = cov_ab

        # Single-field linear sigma_m(R_eff, z) integral over [1e-5, 20.0] Mpc^-1 for reference
        k_full = np.geomspace(1e-5, 20.0, 1200)
        pk_full = np.array([cosmo.pk_lin(float(kv), float(z)) for kv in k_full], dtype=np.float64)
        meas_full = (k_full**2) * pk_full / (2.0 * math.pi**2)
        sig_lin_sph = [
            float(math.sqrt(trapezoid(meas_full * (_sph_tophat(k_full * g["r_eff_mpc"]) ** 2), k_full)))
            for g in glist
        ]

        out[z] = {
            "dc_pb_cov": dc_pb_cov.tolist(),
            "dc_sph_var": dc_sph_var.tolist(),
            "class_linear_sph_sigma": sig_lin_sph,
        }

    cosmo.struct_cleanup()
    cosmo.empty()
    return out


def parseval_window_stats(
    delta: np.ndarray,
    box_len: float,
    geoms: list[dict[str, float]],
    *,
    workers: int = 8,
    include_aspect2_check: bool = False,
    verify_parseval: bool = False,
) -> dict[str, Any]:
    """Compute exact 3D Fourier window variances & nested cross-covariances."""
    n = delta.shape[0]
    n_z = n // 2 + 1
    delta_f32 = np.asarray(delta, dtype=np.float32)
    dk = rfftn(delta_f32, workers=workers)
    pk3 = (dk.real**2 + dk.imag**2).astype(np.float32) * np.float32(1.0 / float(n**6))
    del dk

    # rfftn weight: 1 for iz=0 and iz=n/2, 2 for interior kz modes
    w_z = np.full(n_z, 2.0, dtype=np.float64)
    w_z[0] = 1.0
    if n % 2 == 0:
        w_z[-1] = 1.0

    parseval_rel_err = None
    if verify_parseval:
        var_real = float(np.mean(delta_f32.astype(np.float64) ** 2))
        var_k = float(np.sum(pk3 * w_z[None, None, :], dtype=np.float64))
        parseval_rel_err = abs(var_k - var_real) / max(var_real, 1e-30)
        assert parseval_rel_err < 1e-4, f"Parseval mismatch: {var_k} vs {var_real}"

    # Zero out k=0 DC mode (any uniform box residual)
    pk3[0, 0, 0] = 0.0

    dx = box_len / float(n)
    k_1d = 2.0 * math.pi * np.fft.fftfreq(n, d=dx)
    kz_1d = 2.0 * math.pi * np.fft.rfftfreq(n, d=dx)

    n_a = len(geoms)
    l_perps = [g["l_perp_mpc"] for g in geoms]
    l_loss = [g["l_los_mpc"] for g in geoms]
    r_effs = [g["r_eff_mpc"] for g in geoms]

    # Precompute 1D sinc tables for (k_1d, l) and (kz_1d, l)
    sx_perp = [_sinc_rad(0.5 * k_1d * lp) for lp in l_perps]
    sy_perp = sx_perp
    sz_perp = [_sinc_rad(0.5 * kz_1d * lp) for lp in l_perps]

    sx_los = [_sinc_rad(0.5 * k_1d * ll) for ll in l_loss]
    sy_los = sx_los
    sz_los = [_sinc_rad(0.5 * kz_1d * ll) for ll in l_loss]

    if include_aspect2_check:
        sx_a2_w = [_sinc_rad(0.5 * k_1d * (lp * math.sqrt(2.0))) for lp in l_perps]
        sy_a2_n = [_sinc_rad(0.5 * k_1d * (lp / math.sqrt(2.0))) for lp in l_perps]
        var_aspect2 = np.zeros(n_a, dtype=np.float64)
    else:
        sx_a2_w = []
        sy_a2_n = []
        var_aspect2 = np.zeros(0, dtype=np.float64)

    # Accumulate across slabs along axis 0 to keep memory < 150 MB
    pb_cov_3orient = np.zeros((3, n_a, n_a), dtype=np.float64)
    sph_var = np.zeros(n_a, dtype=np.float64)

    ky2 = k_1d**2
    kz2 = kz_1d**2

    slab = 32
    for i0 in range(0, n, slab):
        i1 = min(n, i0 + slab)
        pw = pk3[i0:i1].astype(np.float64) * w_z[None, None, :]
        kx2_s = (k_1d[i0:i1] ** 2)[:, None, None]
        kmag = np.sqrt(kx2_s + ky2[None, :, None] + kz2[None, None, :])

        for ia in range(n_a):
            ws = _sph_tophat(kmag * r_effs[ia])
            sph_var[ia] += float(np.sum(pw * (ws * ws)))

        # 3 LOS orientations: 0=z, 1=y, 2=x
        w_z_los = [
            sx_perp[ia][i0:i1, None, None] * sy_perp[ia][None, :, None] * sz_los[ia][None, None, :]
            for ia in range(n_a)
        ]
        w_y_los = [
            sx_perp[ia][i0:i1, None, None] * sy_los[ia][None, :, None] * sz_perp[ia][None, None, :]
            for ia in range(n_a)
        ]
        w_x_los = [
            sx_los[ia][i0:i1, None, None] * sy_perp[ia][None, :, None] * sz_perp[ia][None, None, :]
            for ia in range(n_a)
        ]

        for o_idx, w_list in enumerate((w_z_los, w_y_los, w_x_los)):
            for ia in range(n_a):
                for ib in range(ia, n_a):
                    c = float(np.sum(pw * w_list[ia] * w_list[ib]))
                    pb_cov_3orient[o_idx, ia, ib] += c
                    if ib != ia:
                        pb_cov_3orient[o_idx, ib, ia] += c

        if include_aspect2_check:
            for ia in range(n_a):
                wa = (
                    sx_a2_w[ia][i0:i1, None, None]
                    * sy_a2_n[ia][None, :, None]
                    * sz_los[ia][None, None, :]
                )
                var_aspect2[ia] += float(np.sum(pw * wa * wa))

    pb_cov_mean = np.mean(pb_cov_3orient, axis=0)
    out: dict[str, Any] = {
        "pb_cov": pb_cov_mean,
        "sph_var": sph_var,
        "parseval_rel_err": parseval_rel_err,
    }
    if include_aspect2_check:
        out["aspect2_var_zlos"] = var_aspect2
        out["sq_var_zlos"] = np.diag(pb_cov_3orient[0])
    return out


def run_benchmark(out_path: Path) -> dict[str, Any]:
    t0_all = time.perf_counter()
    df_tmp = subprocess.check_output(["df", "-h", "/tmp"], text=True).strip()
    try:
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        gpu_name = "unknown"

    box_len = 512.0
    redshifts_desc = [z for z, _, _ in Z_SPECS]
    geoms_by_z = {
        z: [survey_geometry(z, dz, a) for a in areas] for z, dz, areas in Z_SPECS
    }

    # Precompute missing DC k < 2*pi/L power and linear CLASS sigma_m
    dc_by_z = compute_dc_missing_power(Z_SPECS, geoms_by_z, box_len)

    # Probe grid resolution and CLASS vs EH
    power_mode = "CLASS"
    dim, hii_dim = 512, 512

    def make_inputs(seed: int, ps_mode: str, d_val: int, h_val: int) -> Any:
        return p21.InputParameters(
            random_seed=seed,
            node_redshifts=redshifts_desc,
        ).evolve_input_structs(
            HII_DIM=h_val,
            DIM=d_val,
            BOX_LEN=box_len,
            N_THREADS=8,
            hlittle=H,
            OMm=OM0,
            OMb=OB0,
            SIGMA_8=SIGMA8_PL,
            POWER_INDEX=NS,
            POWER_SPECTRUM=ps_mode,
            PERTURB_ALGORITHM="2LPT",
            PERTURB_ON_HIGH_RES=False,
        )

    # Accumulators: per z -> list over seeds
    pb_cov_samples: dict[float, list[np.ndarray]] = {z: [] for z in redshifts_desc}
    sph_var_samples: dict[float, list[np.ndarray]] = {z: [] for z in redshifts_desc}
    aspect_checks: list[dict[str, Any]] = []
    clipping_checks: list[dict[str, Any]] = []
    parseval_errs: list[float] = []
    seed_timings: list[dict[str, float]] = []

    with tempfile.TemporaryDirectory(prefix="p21_trackd_cv_", dir="/tmp") as tmpdir, p21.use_mode(
        "fast", use_cuda=True, lazy_d2h=False, direc=tmpdir
    ):
        # Probe first seed for CLASS/resolution compatibility
        probe_ok = False
        for try_ps, try_dim, try_hii in [
            ("CLASS", 512, 512),
            ("CLASS", 512, 256),
            ("EH", 512, 256),
        ]:
            try:
                p21.reset_cuda_stats()
                t_ic = time.perf_counter()
                inp_probe = make_inputs(SEEDS[0], try_ps, try_dim, try_hii)
                ics_probe = p21.compute_initial_conditions(
                    inputs=inp_probe, write=False, regenerate=True
                )
                pf_probe = p21.perturb_field(
                    redshift=redshifts_desc[0],
                    initial_conditions=ics_probe,
                    write=False,
                    regenerate=True,
                )
                _ = np.asarray(pf_probe.get("density"), dtype=np.float32)
                power_mode, dim, hii_dim = try_ps, try_dim, try_hii
                probe_ok = True
                print(
                    f"[Probe OK] mode={power_mode}, DIM={dim}, HII_DIM={hii_dim}, "
                    f"1-snap probe in {time.perf_counter() - t_ic:.2f}s",
                    flush=True,
                )
                p21.cleanup_cuda()
                break
            except Exception as exc:
                print(f"[Probe fallback] ({try_ps}, {try_dim}/{try_hii}) failed: {exc}", flush=True)
                p21.cleanup_cuda()

        if not probe_ok:
            raise RuntimeError("All 21cmCU probe configurations failed.")

        for i_s, seed in enumerate(SEEDS):
            ts0 = time.perf_counter()
            inp = make_inputs(seed, power_mode, dim, hii_dim)
            t_ic0 = time.perf_counter()
            ics = p21.compute_initial_conditions(inputs=inp, write=False, regenerate=True)
            t_ic_done = time.perf_counter()

            t_pf_tot = 0.0
            t_fft_tot = 0.0
            for iz, z in enumerate(redshifts_desc):
                tp0 = time.perf_counter()
                pf = p21.perturb_field(
                    redshift=z, initial_conditions=ics, write=False, regenerate=True
                )
                delta = np.asarray(pf.get("density"), dtype=np.float32)
                t_pf_tot += time.perf_counter() - tp0

                tf0 = time.perf_counter()
                st = parseval_window_stats(
                    delta,
                    box_len,
                    geoms_by_z[z],
                    workers=8,
                    include_aspect2_check=(seed == SEEDS[0] and abs(z - 10.0) < 1e-6),
                    verify_parseval=(seed == SEEDS[0] and iz == 0),
                )
                t_fft_tot += time.perf_counter() - tf0

                pb_cov_samples[z].append(st["pb_cov"])
                sph_var_samples[z].append(st["sph_var"])
                if st["parseval_rel_err"] is not None:
                    parseval_errs.append(float(st["parseval_rel_err"]))
                if "aspect2_var_zlos" in st:
                    for g, v2, vsq in zip(
                        geoms_by_z[z], st["aspect2_var_zlos"], st["sq_var_zlos"]
                    ):
                        aspect_checks.append(
                            {
                                "z": z,
                                "area_arcmin2": g["area_arcmin2"],
                                "sigma_square": float(math.sqrt(vsq)),
                                "sigma_aspect2to1": float(math.sqrt(v2)),
                                "ratio_aspect2_over_sq": float(math.sqrt(v2 / max(vsq, 1e-30))),
                            }
                        )

                # Non-linear delta_g >= -1 clipping check on seed 4200 at z=10.0 (b=8) and z=6.8 (b=5)
                if seed == SEEDS[0] and (abs(z - 10.0) < 1e-6 or abs(z - 6.8) < 1e-6):
                    b_test = 8.0 if abs(z - 10.0) < 1e-6 else 5.0
                    raw_over = np.maximum(-1.0, b_test * delta)
                    delta_clip = (1.0 + raw_over) / float(np.mean(1.0 + raw_over)) - 1.0
                    st_clip = parseval_window_stats(
                        delta_clip.astype(np.float32),
                        box_len,
                        geoms_by_z[z],
                        workers=8,
                    )
                    cov_lin = st["pb_cov"]
                    cov_clp = st_clip["pb_cov"]
                    rho_lin = cov_lin[0, -1] / math.sqrt(cov_lin[0, 0] * cov_lin[-1, -1])
                    rho_clp = cov_clp[0, -1] / math.sqrt(cov_clp[0, 0] * cov_clp[-1, -1])
                    clipping_checks.append(
                        {
                            "z": z,
                            "bias_test": b_test,
                            "areas": [g["area_arcmin2"] for g in geoms_by_z[z]],
                            "sigma_g_clipped_over_b": [
                                float(math.sqrt(cov_clp[k, k]) / b_test)
                                for k in range(len(geoms_by_z[z]))
                            ],
                            "sigma_m_linear": [
                                float(math.sqrt(cov_lin[k, k])) for k in range(len(geoms_by_z[z]))
                            ],
                            "frac_diff_sigma": [
                                float((math.sqrt(cov_clp[k, k]) / b_test) / math.sqrt(cov_lin[k, k]) - 1.0)
                                for k in range(len(geoms_by_z[z]))
                            ],
                            "rho1_linear": float(rho_lin),
                            "rho1_clipped": float(rho_clp),
                        }
                    )

            del ics
            p21.cleanup_cuda()
            seed_wall = time.perf_counter() - ts0
            seed_timings.append(
                {
                    "seed": seed,
                    "ic_s": round(t_ic_done - t_ic0, 3),
                    "perturb_s": round(t_pf_tot, 3),
                    "fft_window_s": round(t_fft_tot, 3),
                    "total_s": round(seed_wall, 3),
                }
            )
            print(
                f"[Seed {i_s+1}/{len(SEEDS)} seed={seed}] ic={t_ic_done-t_ic0:.2f}s, "
                f"perturb7z={t_pf_tot:.2f}s, fft={t_fft_tot:.2f}s, total={seed_wall:.2f}s",
                flush=True,
            )

    # Aggregate statistics across 8 seeds
    by_z: dict[str, Any] = {}
    for z, dz, _ in Z_SPECS:
        cov_arr = np.asarray(pb_cov_samples[z], dtype=np.float64)  # (N_seed, n_a, n_a)
        sph_arr = np.asarray(sph_var_samples[z], dtype=np.float64)  # (N_seed, n_a)
        dc_cov = np.asarray(dc_by_z[z]["dc_pb_cov"], dtype=np.float64)
        dc_sph = np.asarray(dc_by_z[z]["dc_sph_var"], dtype=np.float64)
        sig_lin_sph = dc_by_z[z]["class_linear_sph_sigma"]

        n_s = cov_arr.shape[0]
        glist = geoms_by_z[z]
        n_a = len(glist)

        cov_box_mean = np.mean(cov_arr, axis=0)
        cov_tot_mean = cov_box_mean + dc_cov

        areas_summary = []
        for ia, g in enumerate(glist):
            pb_sig_per_seed = np.sqrt(cov_arr[:, ia, ia])
            sph_sig_per_seed = np.sqrt(sph_arr[:, ia])
            pb_tot_per_seed = np.sqrt(cov_arr[:, ia, ia] + dc_cov[ia, ia])
            sph_tot_per_seed = np.sqrt(sph_arr[:, ia] + dc_sph[ia])

            sig_pb_box = float(np.mean(pb_sig_per_seed))
            sig_pb_box_sem = float(np.std(pb_sig_per_seed, ddof=1) / math.sqrt(n_s))
            sig_pb_tot = float(np.mean(pb_tot_per_seed))
            sig_pb_tot_sem = float(np.std(pb_tot_per_seed, ddof=1) / math.sqrt(n_s))
            sig_sph_box = float(np.mean(sph_sig_per_seed))
            sig_sph_tot = float(np.mean(sph_tot_per_seed))

            areas_summary.append(
                {
                    **g,
                    "dz": float(dz),
                    "sigma_m_pb_box": sig_pb_box,
                    "sigma_m_pb_box_sem": sig_pb_box_sem,
                    "sigma_m_pb_total": sig_pb_tot,
                    "sigma_m_pb_total_sem": sig_pb_tot_sem,
                    "sigma_m_sph_box": sig_sph_box,
                    "sigma_m_sph_total": sig_sph_tot,
                    "sigma_m_sph_class_lin": float(sig_lin_sph[ia]),
                    "dc_frac_pb_var": float(dc_cov[ia, ia] / cov_tot_mean[ia, ia]),
                    "pb_over_sph_box": float(sig_pb_box / sig_sph_box),
                    "pb_over_sph_total": float(sig_pb_tot / sig_sph_tot),
                }
            )

        # Pairwise concentric correlation (single-field and multi-field overlap)
        rho1_box = np.zeros((n_a, n_a), dtype=np.float64)
        rho1_tot = np.zeros((n_a, n_a), dtype=np.float64)
        rho_mf_tot = np.zeros((n_a, n_a), dtype=np.float64)
        for ia in range(n_a):
            for ib in range(n_a):
                rho1_box[ia, ib] = cov_box_mean[ia, ib] / math.sqrt(cov_box_mean[ia, ia] * cov_box_mean[ib, ib])
                rho1_tot[ia, ib] = cov_tot_mean[ia, ib] / math.sqrt(cov_tot_mean[ia, ia] * cov_tot_mean[ib, ib])
                na = glist[ia]["n_fields"]
                nb = glist[ib]["n_fields"]
                # If min(na, nb) small deep fields sit inside max(na, nb) wide fields:
                overlap_fac = 1.0 if ia == ib else math.sqrt(min(na, nb) / max(na, nb))
                rho_mf_tot[ia, ib] = overlap_fac * rho1_tot[ia, ib]

        by_z[str(z)] = {
            "z": float(z),
            "dz": float(dz),
            "areas": areas_summary,
            "rho1_box": rho1_box.tolist(),
            "rho1_total": rho1_tot.tolist(),
            "rho_multifield_nested_total": rho_mf_tot.tolist(),
        }

    result = {
        "meta": {
            "host": socket.gethostname(),
            "gpu": gpu_name,
            "df_tmp": df_tmp,
            "py21cmcu_version": str(p21.__version__),
            "cuda_compiled": bool(p21.cuda_compiled()),
            "cuda_available": bool(p21.cuda_available()),
            "power_spectrum_mode": power_mode,
            "box_len_mpc": box_len,
            "dim": dim,
            "hii_dim": hii_dim,
            "cell_mpc": box_len / float(hii_dim),
            "n_seeds": len(SEEDS),
            "seeds": SEEDS,
            "cosmology": {
                "H": H,
                "OM0": OM0,
                "OB0": OB0,
                "OL0": OL0,
                "NS": NS,
                "SIGMA8_PL": SIGMA8_PL,
            },
            "parseval_rel_err": parseval_errs,
            "seed_timings": seed_timings,
            "total_elapsed_s": round(time.perf_counter() - t0_all, 3),
        },
        "by_z": by_z,
        "aspect2_checks": aspect_checks,
        "clipping_checks": clipping_checks,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"[DONE] Saved {out_path} in {result['meta']['total_elapsed_s']:.2f}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("cv_21cmcu_pencilbeam_20261128.json"),
    )
    args = parser.parse_args()
    run_benchmark(args.out)


if __name__ == "__main__":
    main()
