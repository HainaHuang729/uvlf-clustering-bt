"""Run 2 homogeneous 384^3 fixed-As N-body boxes (BT1_uv384, BT3_ms25) on Colab L4 via gravityCU (Item 8).

Reuses verified /KAPPA_UV-fixed helpers from run_gravitycu_colab_512.py:
  1. BT1_uv384 (kp=1.0, ms=1.5, z_init=50, 384^3) -> replaces legacy 512^3 proxy
  2. BT3_ms25  (kp=3.0, ms=2.5, z_init=50, 384^3) -> off-kp=1.0 nonlinear validation
Saves incremental checkpoint JSON after every completed model.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import run_gravitycu_colab_512 as base

EXT_MODELS = [
    ("BT1_uv384", 1.0, 1.5, 50.0),
    ("BT3_ms25", 3.0, 2.5, 50.0),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pl-spec", type=Path, required=True)
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--multi-gpu-slab", type=Path, required=True)
    ap.add_argument("--fof-lib", type=Path, required=True)
    ap.add_argument("--tmpdir", type=Path, required=True)
    ap.add_argument("--n-side", type=int, default=384)
    ap.add_argument("--box-hmpc", type=float, default=64.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    args.tmpdir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    targets = json.loads(args.targets.read_text())
    astro_by_model = {lm["name"]: lm for lm in targets["landmarks"]}

    df_tmp = subprocess.check_output(["df", "-h", str(args.tmpdir)], text=True).strip()
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).strip()

    fof_lib = base.load_fof_lib(args.fof_lib)
    box_mpc = float(args.box_hmpc) / base.H

    def run_model(m_name: str, kp: float | None, ms: float | None, z_init: float, ns: int) -> dict[str, Any]:
        ic_bin = args.tmpdir / f"ic_{m_name}.bin"
        out_bin = args.tmpdir / f"evo_{m_name}.bin"
        snap_prefix = args.tmpdir / f"evo_{m_name}_snap"

        k_tab, p_tab = base.load_trackd_spectrum(args.pl_spec, kp, ms)
        ic_meta = base.generate_2lpt_ic(
            out_bin=ic_bin,
            n_side=ns,
            box_mpc=box_mpc,
            k_tab=k_tab,
            p_tab_z0=p_tab,
            z_init=z_init,
            seed=20261201,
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
                "GRAV_COSMO_H0": f"{base.H0:.4f}",
                "GRAV_COSMO_OMEGA_M": f"{base.OM0:.6f}",
                "GRAV_COSMO_OMEGA_DE": f"{base.OL0:.6f}",
                "GRAV_G": f"{base.G_GRAV:.4f}",
                "GRAV_OUTPUT_SCALES": f"{base.SNAP_Z_TARGETS[0][1]:.12f},{base.SNAP_Z_TARGETS[1][1]:.12f}",
                "GRAV_OUTPUT_PREFIX": str(snap_prefix),
            }
        )
        t_evo = time.perf_counter()
        proc = subprocess.run(
            [str(args.multi_gpu_slab), str(ic_bin), str(out_bin), f"{base.SNAP_Z_TARGETS[2][1]:.12f}"],
            env=env,
            capture_output=True,
            text=True,
            timeout=5400,
        )
        evo_wall = time.perf_counter() - t_evo
        if proc.returncode != 0:
            for p in args.tmpdir.glob(f"*_{m_name}*"):
                p.unlink(missing_ok=True)
            raise RuntimeError(f"multi_gpu_slab failed rc={proc.returncode} for {m_name}: {proc.stderr[-1000:]}\n{proc.stdout[-1000:]}")

        result_line, sanity_line = {}, {}
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT "):
                result_line = json.loads(line[len("RESULT ") :])
            elif line.startswith("SANITY "):
                sanity_line = json.loads(line[len("SANITY ") :])
        assert sanity_line.get("bad_count", 0) == 0, f"bad_count != 0: {sanity_line}"

        m_part_1e10 = ic_meta["m_particle_msun"] / 1e10
        snap_paths = [
            (base.SNAP_Z_TARGETS[0][0], Path(f"{snap_prefix}_0000.bin"), Path(f"{snap_prefix}_0000.bin.fof.bin")),
            (base.SNAP_Z_TARGETS[1][0], Path(f"{snap_prefix}_0001.bin"), Path(f"{snap_prefix}_0001.bin.fof.bin")),
            (base.SNAP_Z_TARGETS[2][0], out_bin, Path(f"{out_bin}.fof.bin")),
        ]
        snaps_out = {}
        for z_t, sb, fb in snap_paths:
            sa = base.analyze_snapshot(
                snap_bin=sb,
                fof_bin=fb,
                fof_lib=fof_lib,
                m_part_1e10=m_part_1e10,
                workers=args.workers,
                k_tab=k_tab,
                p_tab_z0=p_tab,
                astro_fit=astro_by_model.get(m_name),
            )
            uv_nl = sa["nonlinear_clustering"].get("uv_dalmasso_lim")
            assert uv_nl is not None, f"Missing uv_dalmasso_lim for {m_name} z={z_t}"
            snaps_out[f"z{int(round(z_t))}"] = sa
            print(
                f"  [{m_name} z={z_t:.0f}] FoF={sa['n_fof_groups']}, "
                f"uv_n={uv_nl['n_gal_mean']:.1f}, R_1_10={uv_nl['ratio_nl_1_10as_over_lin']:.3f}",
                flush=True,
            )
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
                "cosmology": {"H": base.H, "OM0": base.OM0, "OL0": base.OL0, "NS": base.NS, "SIGMA8_PL": base.SIGMA8_PL},
            },
            "models": {},
        }

    for m_name, kp, ms, z_ini in EXT_MODELS:
        if args.resume and m_name in results_doc["models"]:
            print(f"[Resume] skipping completed {m_name}", flush=True)
            continue
        res_m = run_model(m_name, kp, ms, z_ini, int(args.n_side))
        results_doc["models"][m_name] = res_m
        results_doc["meta"]["total_elapsed_s"] = round(time.perf_counter() - t0_all, 3)
        args.out.write_text(json.dumps(results_doc, indent=2))
        print(f"[Checkpoint] wrote {m_name} to {args.out}", flush=True)

    print(f"[DONE] Saved {args.out} in {results_doc['meta']['total_elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
