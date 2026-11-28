#!/usr/bin/env python3
"""Time an SCF calculation of a named benchmark system and print the per-phase profile.

    python tools/bench.py si64 [--ecut 15] [--kmesh 1 1 1] [--nbands N] [--solver davidson] [--set key=value ...]

Timings belong on a quiet GPU (the workstations): on the local card this is only a smoke test. The first
SCF of a process pays one-time costs (library handles, FFT plans); with --repeat 2 the second run is the
one to read. The per-phase profile synchronises the device at every timer, which costs time of its own:
wall times to quote come from --no-profile runs. A run that does not converge ends the script with status 1.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loupdft.system import System, split_params  # noqa: E402

PSEUDO = Path(os.environ.get("LOUPDFT_PSEUDO_DIR", Path.home() / "loupdft_pseudo"))


def upf(name):
    return str(PSEUDO / name)


def supercell(cell, frac, species, reps):
    """Repeat a cell: returns (cell, frac, species) of the supercell."""
    reps = np.asarray(reps)
    out_f, out_s = [], []
    for i in range(reps[0]):
        for j in range(reps[1]):
            for k in range(reps[2]):
                for f, s in zip(frac, species):
                    out_f.append((np.asarray(f) + [i, j, k]) / reps)
                    out_s.append(s)
    return np.asarray(cell) * reps[:, None], np.array(out_f), out_s


def diamond_conventional(a):
    cell = a * np.eye(3)
    base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    frac = np.concatenate([base, base + 0.25])
    return cell, frac


def systems():
    out = {}

    def si(reps):
        cell, frac = diamond_conventional(10.2)
        c, f, s = supercell(cell, frac, [0] * 8, reps)
        return dict(cell=c, species=[upf("Si_ONCV_PBE-1.1.upf")], atom_species=s, frac=f), dict(ecut=15.0)

    out["si8"] = lambda: si((1, 1, 1))
    out["si64"] = lambda: si((2, 2, 2))
    out["si216"] = lambda: si((3, 3, 3))

    def si2():
        a = 10.2
        cell = 0.5 * a * np.array([[0.0, 1, 1], [1, 0, 1], [1, 1, 0]])
        return dict(cell=cell, species=[upf("Si_ONCV_PBE-1.1.upf")], atom_species=[0, 0],
                    frac=np.array([[0, 0, 0], [0.25, 0.25, 0.25]])), dict(ecut=15.0, kmesh=(8, 8, 8))

    out["si2_k8"] = si2

    def lif(reps):
        a = 7.6
        cell = a * np.eye(3)
        base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
        frac = np.concatenate([base, base + [0.5, 0.5, 0.5]])
        c, f, s = supercell(cell, frac, [0] * 4 + [1] * 4, reps)
        return dict(cell=c, species=[upf("Li.upf"), upf("F.upf")], atom_species=s, frac=f), dict(ecut=30.0)

    out["lif8"] = lambda: lif((1, 1, 1))
    out["lif64"] = lambda: lif((2, 2, 2))

    def li_bcc(reps):
        a = 6.5
        c, f, s = supercell(a * np.eye(3), np.array([[0, 0, 0], [0.5, 0.5, 0.5]]), [0, 0], reps)
        return dict(cell=c, species=[upf("Li.upf")], atom_species=s, frac=f), dict(
            ecut=20.0, scf=dict(smearing="marzari-vanderbilt", smearing_width=0.01, mix_alpha=0.4, mix_kerker_q0=0.8))

    out["li54"] = lambda: li_bcc((3, 3, 3))

    def o2():
        # the triplet molecule in a 16 Bohr box: few bands on a large grid, where the work on the density grid
        # (exchange-correlation, potentials) weighs most
        box = 16.0
        frac = (np.array([[0.0, 0.0, -1.14], [0.0, 0.0, 1.14]]) + box / 2) / box
        return dict(cell=box * np.eye(3), species=[upf("O_ONCV_PBE-1.0.upf")], atom_species=[0, 0], frac=frac), dict(
            ecut=30.0, scf={"nspin": 2, "smearing": "gaussian", "smearing_width": 0.005, "start_mag:0": 0.5,
                            "nbands": 10})

    out["o2"] = o2

    # The seventh external review's systems for the eigensolver's search directions (28 Nov 2026): its
    # counterexample (displaced zinc-blende GaN took four more SCF steps with the Hamiltonian's diagonal),
    # two molecules or atoms in much vacuum, and a magnetic metal.
    def fcc(a):
        return 0.5 * a * np.array([[0.0, 1, 1], [1, 0, 1], [1, 1, 0]])

    def gan():
        return dict(cell=fcc(8.50), species=[upf("Ga_ONCV_LDA-1.0.upf"), upf("N_ONCV_LDA-1.0.upf")], atom_species=[0, 1],
                    frac=np.array([[0.0, 0.0, 0.0], [0.261, 0.248, 0.253]])), dict(ecut=26.0, kmesh=(2, 2, 2), kshift=(1, 1, 1))

    def ar():
        return dict(cell=fcc(10.0), species=[upf("Ar_ONCV_PBE-1.0.upf")], atom_species=[0],
                    frac=np.zeros((1, 3))), dict(ecut=25.0, kmesh=(3, 3, 3))

    def water():
        box = 8.0 / 0.529177210903  # 8 Angstrom
        pos = np.array([[0.0, 0.0, 0.119262], [0.0, 0.763239, -0.477047], [0.0, -0.763239, -0.477047]]) / 0.529177210903
        frac = (pos - pos.mean(axis=0)) / box + 0.5
        return dict(cell=box * np.eye(3), species=[upf("O_ONCV_PBE-1.0.upf"), upf("H.dojo-sr04-pbe-standard.upf")],
                    atom_species=[0, 1, 1], frac=frac), dict(ecut=24.0, scf=dict(nbands=7))

    def fe():
        a = 5.2
        cell = 0.5 * a * np.array([[-1.0, 1, 1], [1, -1, 1], [1, 1, -1]])
        return dict(cell=cell, species=[upf("Fe.pz-n-nc.UPF")], atom_species=[0], frac=np.zeros((1, 3))), dict(
            ecut=25.0, kmesh=(4, 4, 4), scf={"nbands": 14, "nspin": 2, "smearing": "gaussian", "smearing_width": 0.02,
                                             "mix_alpha": 0.5, "start_mag:0": 0.5})

    def h2():
        # the molecule in a 16 Bohr box at 36 Ha: the case that took 32 instead of 24 steps with the
        # Hamiltonian's diagonal from the first solve on (seventh review)
        box, bond = 16.0, 1.6
        direction = np.array([1.0, 0.29, -0.17])
        direction /= np.linalg.norm(direction)
        frac = 0.5 + np.array([-1, 1])[:, None] * (bond / 2 / box) * direction
        return dict(cell=box * np.eye(3), species=[upf("H.dojo-sr04-pbe-standard.upf")], atom_species=[0, 0],
                    frac=frac), dict(ecut=36.0, scf=dict(nbands=3, mix_alpha=0.35))

    out["h2"] = h2
    out["gan"] = gan
    out["ar"] = ar
    out["water"] = water
    out["fe"] = fe
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system", choices=sorted(systems()))
    ap.add_argument("--ecut", type=float)
    ap.add_argument("--kmesh", type=int, nargs=3)
    ap.add_argument("--nbands", type=int, default=0)
    ap.add_argument("--solver", default="lobpcg")
    ap.add_argument("--xc", default="pbe")
    ap.add_argument("--no-symmetry", action="store_true")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--forces", action="store_true")
    ap.add_argument("--no-profile", action="store_true", help="no per-phase timers (wall times to quote)")
    ap.add_argument("--set", nargs="*", default=[], help="engine parameters key=value (SCF or system)")
    args = ap.parse_args()

    st, defaults = systems()[args.system]()
    ecut = args.ecut or defaults["ecut"]
    kmesh = tuple(args.kmesh) if args.kmesh else defaults.get("kmesh", (1, 1, 1))
    kshift = defaults.get("kshift", (0, 0, 0))
    scf = dict(defaults.get("scf", {}))
    sysk = {}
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
    # parameters that shape the system go to its constructor (among them the smearing: it sets the bands)
    sysk, scf = split_params(scf)
    if args.nbands:
        sysk["nbands"] = args.nbands

    for rep in range(args.repeat):
        t0 = time.perf_counter()
        with System(ecut=ecut, kmesh=kmesh, kshift=kshift, symmetry=not args.no_symmetry, xc=args.xc, eigensolver=args.solver,
                    profile=0 if args.no_profile else 1, **sysk, **st) as s:
            t1 = time.perf_counter()
            r = s.scf(**scf)
            t2 = time.perf_counter()
            if args.forces:
                s.forces_and_stress()
            t3 = time.perf_counter()
            nat = len(st["atom_species"])
            if rep == 0:
                print(f"system {args.system}: {nat} atoms, {s.get_d('nelec'):.0f} electrons, nk {s.nk}, nsym {s.get_i('nsym')}, "
                      f"bands {s.get_i('nbands')}, npw {s.get_i('npw_max')}, fft {s.fft_dims}, "
                      f"fft batch {s.get_i('fft_batch')}, arena {s.get_d('arena_mb'):.0f} MiB "
                      f"(high water {s.get_d('arena_high_mb'):.0f} MiB), "
                      f"emulated double products from {s.get_d('gemm_emulation_work'):.2e} multiplications")
            print(f"run {rep}: setup {t1 - t0:.3f} s, SCF {t2 - t1:.3f} s ({r['iterations']} iterations, converged "
                  f"{r['converged']}, {r['fp32_iterations']} in single precision), H applications per band {r['h_applications'] / (s.nk * s.get_i('nspin') * s.get_i('nbands')):.1f}"
                  + (f", forces+stress {t3 - t2:.3f} s" if args.forces else "")
                  + f", E = {r['energy']:.10f} Ha")
            if not r["converged"]:
                print("NOT CONVERGED")
                sys.exit(1)
            if rep == args.repeat - 1 and not args.no_profile:
                print(s.profile())


if __name__ == "__main__":
    main()
