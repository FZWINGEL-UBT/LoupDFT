"""Small calculations over the engine's main paths, for compute-sanitizer runs (tools/sanitize.sh).

    python tools/sanitize_cases.py [case ...]      (all cases without arguments)

Each case builds a system, solves it, takes forces and stress and, where named, follows a short path of
geometries with the extended-Lagrangian step budgets. The cutoffs are low: under memcheck a calculation
runs 10 to 50 times slower. With --repeat N the case runs N times and its energy, forces and stress must
agree bit for bit (blueprint, silent failure 10: nondeterministic energies from stream races).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from loupdft.system import System  # noqa: E402

import util  # noqa: E402


def path(st, t):
    rng = np.random.default_rng(5)
    d = rng.normal(0.0, 1.0, st["frac"].shape)
    d /= np.abs(d).max()
    return st["frac"] + 0.01 * np.sin(0.3 * t) * d


def cases():
    si = util.silicon(displace=0.02)
    fe2 = dict(cell=5.3 * np.eye(3), species=[util.upf("Fe")], atom_species=[0, 0],
               frac=np.array([[0.0, 0.0, 0.0], [0.52, 0.5, 0.49]]))
    si_paw = dict(cell=util.fcc_primitive(10.26), species=[util.upf("Si_paw")], atom_species=[0, 0],
                  frac=np.array([[0.0, 0.0, 0.0], [0.27, 0.256, 0.246]]))
    au = dict(cell=util.fcc_primitive(7.71), species=[util.upf("Au_us")], atom_species=[0],
              frac=np.zeros((1, 3)))
    a_al = 7.63 / np.sqrt(2.0)
    d_al = 7.63 / np.sqrt(3.0)
    hex_cell = lambda lz: np.array([[a_al, 0.0, 0.0], [-0.5 * a_al, 0.5 * np.sqrt(3.0) * a_al, 0.0], [0.0, 0.0, lz]])
    z_al_o = lambda lz: 0.5 + (np.array([0.0, d_al, d_al + 2.15]) - 0.5 * (d_al + 2.15)) / lz
    al_o_dip = dict(cell=hex_cell(22.0), species=[util.dojo("Al"), util.dojo("O")], atom_species=[0, 0, 1],
                    frac=np.array([[0.0, 0.0, z_al_o(22.0)[0]], [1.0 / 3.0, 2.0 / 3.0, z_al_o(22.0)[1]],
                                   [2.0 / 3.0, 1.0 / 3.0, z_al_o(22.0)[2]]]))
    al_o_2d = dict(cell=hex_cell(24.0), species=[util.dojo("Al"), util.dojo("O")], atom_species=[0, 0, 1],
                   frac=np.array([[0.0, 0.0, z_al_o(24.0)[0]], [1.0 / 3.0, 2.0 / 3.0, z_al_o(24.0)[1]],
                                  [2.0 / 3.0, 1.0 / 3.0, z_al_o(24.0)[2]]]))
    # name: (structure, build, scf, frames of a budgeted path)
    return {
        "si_k": (si, dict(ecut=8.0, kmesh=(2, 2, 2), symmetry=False, xc="pbe", nbands=8), {}, 4),
        "si_sym_double": (si, dict(ecut=8.0, kmesh=(2, 2, 2), symmetry=True, xc="pbe", nbands=8,
                                   precision="double"), {}, 0),
        "sio_gamma": (util.triclinic_sio(), dict(ecut=8.0, xc="pbe", nbands=12), {}, 4),
        "fe2_spin": (fe2, dict(ecut=18.0, kmesh=(2, 1, 1), symmetry=False, xc="lda_pw", nbands=20, nspin=2,
                               smearing="marzari-vanderbilt"),
                     {"smearing_width": 0.02, "start_mag:0": 0.4, "mix_alpha": 0.4}, 3),
        "si_r2scan": (si, dict(ecut=8.0, kmesh=(2, 1, 1), symmetry=False, xc="r2scan", nbands=8), {}, 0),
        "lif_hubbard": (util.lif(displace=0.03),
                        {"ecut": 14.0, "kmesh": (2, 1, 1), "symmetry": False, "xc": "pbe", "nbands": 10,
                         "hubbard_u:1": 0.2, "hubbard_shell:1": "2P"}, {}, 0),
        "si_paw": (si_paw, dict(ecut=12.0, ecut_rho=48.0, kmesh=(2, 1, 1), symmetry=False, xc="pbe_qe",
                                nbands=8), {}, 3),
        "au_us": (au, dict(ecut=10.0, ecut_rho=100.0, kmesh=(2, 1, 1), symmetry=False, xc="lda_pz", nbands=10,
                           smearing="marzari-vanderbilt"), {"smearing_width": 0.02}, 0),
        "dipole_slab": (al_o_dip, dict(ecut=10.0, kmesh=(2, 1, 1), symmetry=False, xc="pbe", nbands=10,
                                       smearing="marzari-vanderbilt", dipole_correction=True,
                                       dipole_emaxpos="auto", dipole_eopreg=0.1),
                        {"smearing_width": 0.02}, 2),
        "coulomb_2d_slab": (al_o_2d, dict(ecut=10.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=10,
                                          smearing="marzari-vanderbilt", coulomb_truncation="2d"),
                            {"smearing_width": 0.02}, 0),
    }


def run(name, st, build, scf, frames):
    out = []
    if frames:
        scf = {**scf, "restart_xl": 3, "restart_xl_steps": 3}
    with System(**build, **st) as s:
        r = s.scf(**scf)
        fs = s.forces_and_stress()
        out.append((r["energy"], np.asarray(fs["forces"]).copy(), np.asarray(fs["stress"]).copy()))
        for t in range(1, frames + 1):
            s.set_positions(path(st, t))
            r = s.scf(**scf)
            f = s.forces()["forces"]
            out.append((r["energy"], np.asarray(f).copy(), None))
    print(f"{name}: E = {out[0][0]:.12f}  ({len(out)} geometries)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    table = cases()
    names = a.names or list(table)
    bad = 0
    for name in names:
        first = None
        for _ in range(a.repeat):
            out = run(name, *table[name])
            if first is None:
                first = out
                continue
            for (e0, f0, s0), (e1, f1, s1) in zip(first, out):
                same = e0 == e1 and np.array_equal(f0, f1) and (s0 is None or np.array_equal(s0, s1))
                if not same:
                    bad += 1
                    print(f"{name}: NOT REPRODUCIBLE dE {e1 - e0:.3e} dF {np.abs(f1 - f0).max():.3e}", flush=True)
                    break
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
