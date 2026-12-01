"""The blueprint's four PAW regimes (Architecture.md.txt, "Regimes 1 to 3B"), as a workstation timing job.

  R1   small dense-k bulk: a 16-atom magnetic oxide, 8x8x8 k-points, spin-polarised r2SCAN, 680 eV (25 Ha).
       Here: rock-salt NiO in two conventional cells along z (Ni8O8, 145 A^3), AFM-I (alternate (001) Ni
       planes), JTH PAW.
  R2   a medium metal slab: 80 atoms with 15 A of vacuum, 4x4x1 k-points, PBE+D3, 544 eV (20 Ha).
       Here: Pt(111) 4x4, five layers (80 atoms), JTH PAW, cold smearing 0.01 Ha, D3(BJ) by simple-dftd3.
  R3A  a large defective cathode supercell at Gamma, PBE, 544 eV: here LiCoO2 (R-3m) 4x4x2 conventional
       cells less one Li (383 atoms, 3086 A^3), JTH PAW, Gaussian smearing 0.005 Ha (an odd electron count).
  R3B  the same with r2SCAN at 680 eV.

Reports per regime: the plane waves, bands, k-points, SCF steps, wall time of the SCF (and of forces and
stress), the arena's high water, the energy. One regime per process (the card's memory is the limit):
    python tools/regimes.py R1|R2|R3A|R3B [--steps N]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import util  # noqa: E402
from loupdft.system import System  # noqa: E402

ANG = 1.0 / 0.529177210903


def nio_afm1(a=4.17 * ANG):
    # rock salt, conventional cubic cell doubled along z: Ni planes at z = 0, 1/4, 1/2, 3/4 alternate in spin
    base = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
    frac, kinds = [], []
    for c in range(2):
        for x, y, z in base:
            zz = (z + c) / 2
            plane = int(round(zz * 4)) % 2  # 0: up, 1: down
            frac.append([x, y, zz])
            kinds.append(plane)
            frac.append([(x + 0.5) % 1, y, zz])  # O: shifted by a/2 along x
            kinds.append(2)
    return dict(cell=np.diag([a, a, 2 * a]), species=[util.jth("Ni"), util.jth("Ni"), util.jth("O")],
                atom_species=kinds, frac=np.array(frac))


def pt111(n=4, layers=5, vacuum=15.0 * ANG, a=3.92 * ANG):
    dnn, dz = a / np.sqrt(2.0), a / np.sqrt(3.0)
    c = (layers - 1) * dz + vacuum
    cell = np.array([[n * dnn, 0, 0], [n * dnn / 2, n * np.sqrt(3.0) * dnn / 2, 0], [0, 0, c]])
    stacking = [(0.0, 0.0), (1 / 3, 1 / 3), (2 / 3, 2 / 3)]
    frac = []
    for j in range(layers):
        o = stacking[j % 3]
        for i1 in range(n):
            for i2 in range(n):
                frac.append([(i1 + o[0]) / n, (i2 + o[1]) / n, (0.5 * vacuum + j * dz) / c])
    return dict(cell=cell, species=[util.jth("Pt")], atom_species=[0] * len(frac), frac=np.array(frac))


def licoo2(reps=(4, 4, 2), vacancy=True, a=2.816 * ANG, c=14.05 * ANG, z_o=0.2603):
    # R-3m in its hexagonal setting: Li 3a (0, 0, 0), Co 3b (0, 0, 1/2), O 6c (0, 0, +-z); centring (2/3, 1/3, 1/3)
    cent = [(0, 0, 0), (2 / 3, 1 / 3, 1 / 3), (1 / 3, 2 / 3, 2 / 3)]
    sites = [(0, (0, 0, 0)), (1, (0, 0, 0.5)), (2, (0, 0, z_o)), (2, (0, 0, -z_o))]
    frac, kinds = [], []
    for kind, p in sites:
        for t in cent:
            frac.append(np.mod(np.add(p, t), 1.0))
            kinds.append(kind)
    frac, kinds = np.array(frac), np.array(kinds)
    cell = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]])
    r = np.array(reps)
    shifts = np.array([[i, j, k] for i in range(r[0]) for j in range(r[1]) for k in range(r[2])])
    big = np.concatenate([(frac + s) / r for s in shifts])
    bk = np.tile(kinds, len(shifts))
    if vacancy:  # one Li missing
        drop = int(np.where(bk == 0)[0][0])
        big, bk = np.delete(big, drop, axis=0), np.delete(bk, drop)
    return dict(cell=cell * r[:, None], species=[util.jth("Li"), util.jth("Co"), util.jth("O")],
                atom_species=list(bk), frac=big)


REGIMES = {
    "R1": (nio_afm1, dict(ecut=25.0, xc="r2scan", nspin=2, kmesh=(8, 8, 8), symmetry=True,
                          smearing="marzari-vanderbilt"),
           {"smearing_width": 0.005, "mix_alpha": 0.4, "start_mag:0": 0.25, "start_mag:1": -0.25}),
    "R2": (pt111, dict(ecut=20.0, xc="pbe", kmesh=(4, 4, 1), symmetry=True, smearing="marzari-vanderbilt"),
           {"smearing_width": 0.01}),
    # (mix_alpha 0.15, history 12: the reduced cells converge in 49 steps against 128 at the defaults)
    "R3A": (licoo2, dict(ecut=20.0, xc="pbe", symmetry=False, smearing="gaussian"),
            {"smearing_width": 0.005, "mix_alpha": 0.15, "mix_history": 12}),
    "R3B": (licoo2, dict(ecut=25.0, xc="r2scan", symmetry=False, smearing="gaussian"),
            {"smearing_width": 0.005, "mix_alpha": 0.15, "mix_history": 12}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("regime", choices=sorted(REGIMES))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--no-derivatives", action="store_true")
    # The full regimes ask for arenas of 60 (R1) to 117 GB (R3B); --small runs each at a size a 20 GB card
    # holds (R1 on 4x4x4 k-points, R2 a 2x2 five-layer slab, R3A/R3B 2x2x2 cells less one Li) and reports
    # the arena's estimate against its high water, the measure of what the full size needs.
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--reps", type=int, nargs=3, help="R3A/R3B: the LiCoO2 supercell (full 4 4 2, --small 2 2 2)")
    ap.add_argument("--set", nargs="*", default=[], help="SCF parameters key=value")
    ap.add_argument("--build", nargs="*", default=[], help="System parameters key=value")
    a = ap.parse_args()
    make, build, run = REGIMES[a.regime]

    def parse(kvs):
        out = {}
        for kv in kvs:
            k, v = kv.split("=", 1)
            for conv in (int, float, str):
                try:
                    out[k] = conv(v)
                    break
                except ValueError:
                    pass
        return out

    build = {**build, **parse(a.build)}
    run = {**run, **parse(a.set)}
    if a.small:
        if a.regime == "R1":
            build = {**build, "kmesh": (4, 4, 4)}
        elif a.regime == "R2":
            make = lambda: pt111(n=2)  # noqa: E731
        else:
            make = lambda: licoo2(reps=(2, 2, 2))  # noqa: E731
    if a.reps and a.regime in ("R3A", "R3B"):
        make = lambda: licoo2(reps=tuple(a.reps))  # noqa: E731
    st = make()
    nat = len(st["atom_species"])
    t0 = time.time()
    with System(**build, **st) as s:
        t_build = time.time() - t0
        print(f"{a.regime}: {nat} atoms, volume {s.get_d('volume') / ANG**3:.0f} A^3, {s.nk} k-points, "
              f"{s.get_i('nbands')} bands, {s.npw_pad} plane waves (padded), grid {s.fft_dims}, "
              f"electrons {s.get_d('nelec'):.0f}; built in {t_build:.1f} s", flush=True)
        t0 = time.time()
        r = s.scf(scf_max_iter=a.steps, **run)
        t_scf = time.time() - t0
        print(f"{a.regime}: SCF {'converged' if r['converged'] else 'NOT converged'} in {r['iterations']} steps "
              f"({r['fp32_iterations']} single precision), {t_scf:.1f} s; F = {r['energy']:.8f} Ha, "
              f"drho {r['rho_err']:.1e}, final residual {r['final_residual']:.1e}, |m| {r['abs_magnetization']:.3f}, "
              f"arena high water {s.get_d('arena_high_mb'):.0f} MiB", flush=True)
        if not a.no_derivatives and r["converged"]:
            t0 = time.time()
            fs = s.forces_and_stress()
            t_der = time.time() - t0
            print(f"{a.regime}: forces and stress {t_der:.1f} s; |F|max {np.abs(fs['forces']).max():.2e} Ha/Bohr, "
                  f"net {np.linalg.norm(fs['forces'].sum(axis=0)) / nat:.1e}", flush=True)
        if a.regime == "R2":
            from loupdft.dispersion import d3
            numbers = [78] * nat
            t0 = time.time()
            disp = d3(st["cell"], numbers, st["frac"], "pbe")
            print(f"{a.regime}: D3(BJ) {disp['energy']:.6f} Ha with forces and stress, {time.time() - t0:.2f} s (CPU)",
                  flush=True)
        print(f"{a.regime}: arena reserved {s.get_d('arena_mb'):.0f} MiB (the estimate), high water "
              f"{s.get_d('arena_high_mb'):.0f} MiB", flush=True)
        print(s.profile())


if __name__ == "__main__":
    main()
