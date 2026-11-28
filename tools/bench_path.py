#!/usr/bin/env python3
"""Time a sequence of geometries of a benchmark system, as a relaxation or molecular dynamics would visit
them: one system with warm restarts (set_positions) against a new system per geometry.

    python tools/bench_path.py si64 [--xc pbe] [--steps 8] [--step 0.01] [--set key=value ...]

The atoms follow a slowly turning velocity of --step Bohr per coordinate and step (root mean square), from
randomly displaced starting positions. Per geometry: SCF and force wall time, SCF iterations, and the
difference of energy and forces between the two ways. Timings belong on a quiet GPU (the workstations).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
from loupdft.system import System, split_params  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system", choices=sorted(bench.systems()))
    ap.add_argument("--xc", default="pbe")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--step", type=float, default=0.01, help="rms displacement per coordinate and step, Bohr")
    ap.add_argument("--displace", type=float, default=0.05, help="rms starting displacement, Bohr")
    ap.add_argument("--cold-every", type=int, default=2, help="compare every n-th geometry with a cold start")
    ap.add_argument("--set", nargs="*", default=[], help="engine parameters key=value (SCF or system)")
    args = ap.parse_args()

    st, defaults = bench.systems()[args.system]()
    scf = dict(defaults.get("scf", {}))
    for kv in args.set:
        k, v = kv.split("=", 1)
        try:
            val = int(v)
        except ValueError:
            try:
                val = float(v)
            except ValueError:
                val = v
        scf[k] = val
    sysk, scf = split_params(scf)
    build = dict(ecut=defaults["ecut"], kmesh=defaults.get("kmesh", (1, 1, 1)), symmetry=False, xc=args.xc,
                 profile=0, **sysk)

    rng = np.random.default_rng(7)
    inv = np.linalg.inv(st["cell"])  # Cartesian (rows) to fractional
    frac = st["frac"] + rng.normal(0.0, args.displace, st["frac"].shape) @ inv
    velocity = rng.normal(0.0, args.step, frac.shape)
    path = [frac.copy()]
    for _ in range(args.steps):
        velocity = velocity + 0.1 * rng.normal(0.0, args.step, frac.shape)
        frac = frac + velocity @ inv
        path.append(frac.copy())

    def timed(s):
        t0 = time.perf_counter()
        r = s.scf(**scf)
        t1 = time.perf_counter()
        f = s.forces()["forces"]
        t2 = time.perf_counter()
        if not r["converged"]:
            print("NOT CONVERGED")
            sys.exit(1)
        return r, f, t1 - t0, t2 - t1

    # warm-up of the process (library handles, plans)
    with System(**build, **{**st, "frac": path[0]}) as s:
        s.scf(**scf)

    warm_t, cold_t = [], []
    t0 = time.perf_counter()
    with System(**build, **{**st, "frac": path[0]}) as s:
        setup = time.perf_counter() - t0
        r, f, ts, tf = timed(s)
        print(f"system {args.system} ({args.xc}): {len(st['atom_species'])} atoms, bands {s.get_i('nbands')}, "
              f"step {args.step} Bohr rms")
        print(f"geometry 0 (cold): setup {setup:.3f} s, SCF {ts:.3f} s ({r['iterations']} it), forces {tf:.3f} s")
        warm = []
        for i in range(1, len(path)):
            t0 = time.perf_counter()
            s.set_positions(path[i])
            tm = time.perf_counter() - t0
            r, f, ts, tf = timed(s)
            warm.append((r["energy"], f.copy()))
            warm_t.append(tm + ts)
            print(f"geometry {i} (warm): move {tm:.3f} s, SCF {ts:.3f} s ({r['iterations']} it, first density error "
                  f"{r['rho_err_first']:.1e}, H per band "
                  f"{r['h_applications'] / (s.nk * s.get_i('nspin') * s.get_i('nbands')):.1f}), forces {tf:.3f} s")
    for i in range(args.cold_every, len(path), args.cold_every):
        t0 = time.perf_counter()
        with System(**build, **{**st, "frac": path[i]}) as s:
            setup = time.perf_counter() - t0
            r, f, ts, tf = timed(s)
            cold_t.append(setup + ts)
            e, fw = warm[i - 1]
            print(f"geometry {i} (cold): setup {setup:.3f} s, SCF {ts:.3f} s ({r['iterations']} it, H per band "
                  f"{r['h_applications'] / (s.nk * s.get_i('nspin') * s.get_i('nbands')):.1f}) | warm - cold: "
                  f"energy {e - r['energy']:+.2e} Ha, forces {np.abs(fw - f).max():.2e} Ha/Bohr")
    print(f"per geometry, setup or move plus SCF: warm {np.median(warm_t[1:]):.3f} s (median from the second move), "
          f"cold {np.median(cold_t):.3f} s: {np.median(cold_t) / np.median(warm_t[1:]):.2f}x")


if __name__ == "__main__":
    main()
