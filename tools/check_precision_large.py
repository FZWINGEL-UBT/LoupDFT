#!/usr/bin/env python3
"""The blueprint's silent failure 7 at its size: the mixed-precision schedule against native double
precision on a cell of about 100k plane waves (Si216 with random displacements, Gamma, real wavefunctions).

    python tools/check_precision_large.py [--ecut 18] [--pseudo-dir DIR]

The blueprint's bounds: 1e-7 eV/atom in the energy, 1e-4 eV/A in the forces. A workstation job (about four
minutes on an RTX 4000 Ada, most of it the double-precision run); tests/test_mixed_precision.py has the
small cells. Measured 30 Nov 2026 (murphy): 104415 plane waves, 518 bands, 15 steps each; the energy 2.2e-12
eV/atom, the forces 1.9e-8 eV/A, the stress 8.6e-14 Ha/Bohr^3 and the occupied eigenvalues 1.3e-11 Ha apart;
the SCF 25.6 s mixed against 183 s in double precision. Exit status 1 when a bound is missed.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench  # noqa: E402
from loupdft.system import System  # noqa: E402

EV = 27.211386245988
ANG = 0.529177210903


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ecut", type=float, default=18.0)
    ap.add_argument("--pseudo-dir", default=str(bench.PSEUDO))
    args = ap.parse_args()
    st, _ = bench.systems()["si216"]()
    st = dict(st, species=[str(Path(args.pseudo_dir) / Path(s).name) for s in st["species"]])
    rng = np.random.default_rng(11)
    st["frac"] = st["frac"] + rng.normal(0.0, 0.004, st["frac"].shape)
    nat = len(st["atom_species"])
    out = {}
    for precision in ("double", "mixed"):
        t0 = time.perf_counter()
        with System(ecut=args.ecut, xc="pbe", precision=precision, **st) as s:
            r = s.scf(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=200)
            t1 = time.perf_counter()
            fs = s.forces_and_stress()
            out[precision] = (r, np.asarray(fs["forces"]), np.asarray(fs["stress"]))
            print(f"{precision}: npw {s.get_i('npw_max')} bands {s.get_i('nbands')} E {r['energy']:.12f} "
                  f"steps {r['iterations']} ({r['fp32_iterations']} single) converged {r['converged']} "
                  f"SCF {t1 - t0:.2f} s", flush=True)
            if not r["converged"]:
                sys.exit(1)
    (rd, fd, sd), (rm, fm, sm) = out["double"], out["mixed"]
    occ = rd["occupations"] > 1e-6
    de = abs(rd["energy"] - rm["energy"]) * EV / nat
    df = np.abs(fd - fm).max() * EV / ANG
    print(f"dE {de:.2e} eV/atom, dF {df:.2e} eV/A, dS {np.abs(sd - sm).max():.2e} Ha/Bohr^3, "
          f"deig {np.abs(rd['eigenvalues'] - rm['eigenvalues'])[occ].max():.2e} Ha")
    sys.exit(0 if de < 1e-7 and df < 1e-4 else 1)


if __name__ == "__main__":
    main()
