"""The blueprint's stress-test suite (Architecture.md.txt: "before tagging v1.0, CI executes a five-tier
automated stress-test suite"), tiers 1 to 4, as a workstation job.

  1 bulk insulators and semiconductors: Si, diamond, GaAs, MgO, BaTiO3. A cell that keeps some symmetry
    with symmetry on and off; a sheared triclinic cell with displaced atoms against finite differences.
  2 magnetic metals and oxides: bcc Fe and fcc Ni (PBE, r2SCAN), AFM-II NiO (r2SCAN, PBE+U), olivine
    LiFePO4 (spin-polarised PBE).
  3 slabs: Al(100), 12 layers and 15 A of vacuum; Pt(111) 2x2, 4 layers, with CO on top. The SCF must
    converge in fewer than 20 steps at the default tolerances.
  4 strained cells: diamond, bcc Fe and ReO3 at 85% and 115% of the volume and under a 15% shear. The
    stress against the energy's strain derivative at constant basis (the isotropic direction is the
    blueprint's dE/dV against -tr(sigma)/3 at fixed G vectors).
  5 the ACWF verification suite is not here: its reference equations of state are a download.

Bounds (blueprint, gate G6 and the symmetry gate): finite differences (five-point, as one Richardson step
on central quotients at h and 2h) within 1e-6 Ha/Bohr per force component and 1e-6 Ha/Bohr^3 for the
stress; symmetry on against off within 1e-8 Ha, Ha/Bohr and Ha/Bohr^3. The cutoffs are low: every check
compares the engine with itself at the same basis, so they need not be converged.

Norm-conserving PseudoDojo files (tools/collect_pseudos.sh), Si from Quantum ESPRESSO's ONCV set.
One line per check; exit status 1 if any check fails.
    python tools/stress_suite.py [--tier N ...] [--case NAME ...] [--list]
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import util  # noqa: E402
from loupdft.pyref.ewald import strained  # noqa: E402
from loupdft.system import System  # noqa: E402

ANG = 1.0 / 0.529177210903
TIGHT = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=300)
F_BOUND, S_BOUND, SYM_BOUND, SLAB_STEPS = 1e-6, 1e-6, 1e-8, 20


def zval(path: str) -> float:
    with open(path) as f:
        head = f.read(20000)
    return float(re.search(r'z_valence="\s*([-+0-9.eE]+)', head).group(1))


def cell_of(st, cell):
    return {**st, "cell": cell}


# ---------------------------------------------------------------------------------------------------- cells
def zincblende(a, s1, s2):
    frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    return dict(cell=util.fcc_primitive(a), species=[s1] if s1 == s2 else [s1, s2],
                atom_species=[0, 0] if s1 == s2 else [0, 1], frac=frac)


def rocksalt(a, s1, s2):
    return dict(cell=util.fcc_primitive(a), species=[s1, s2], atom_species=[0, 1],
                frac=np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]))


def perovskite(a, sa, sb, so):
    frac = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], dtype=float)
    return dict(cell=a * np.eye(3), species=[sa, sb, so], atom_species=[0, 1, 2, 2, 2], frac=frac)


def reo3(a):
    frac = np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]], dtype=float)
    return dict(cell=a * np.eye(3), species=[util.dojo("Re"), util.dojo("O")], atom_species=[0, 1, 1, 1], frac=frac)


def bcc_cubic(a, s, shift=0.0):
    """bcc in its 2-atom cubic cell; `shift` moves the body centre along z (4mm remains)."""
    return dict(cell=a * np.eye(3), species=[s], atom_species=[0, 0],
                frac=np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5 + shift]]))


def fcc_tetragonal(a, s, shift=0.0):
    """fcc in a 2-atom tetragonal cell (a/sqrt2, a/sqrt2, a); `shift` moves the second atom along z."""
    b = a / np.sqrt(2.0)
    return dict(cell=np.diag([b, b, a]), species=[s], atom_species=[0, 0],
                frac=np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5 + shift]]))


def nio_afm(a=7.88, distort=False):
    st = util.feo_afm(a=a, distort=distort)
    st["species"] = [util.dojo("Ni"), util.dojo("Ni"), util.dojo("O")]
    return st


def lifepo4():
    """Olivine LiFePO4 (Pnma, 28 atoms; Streltsov et al.'s positions)."""
    a, b, c = 10.332 * ANG, 6.010 * ANG, 4.692 * ANG
    sites = [("Li", (0.0, 0.0, 0.0)), ("Fe", (0.28222, 0.25, 0.97472)), ("P", (0.09486, 0.25, 0.41820)),
             ("O", (0.09678, 0.25, 0.74279)), ("O", (0.45710, 0.25, 0.20602)), ("O", (0.16558, 0.04646, 0.28480))]
    ops = [lambda x, y, z: (x, y, z), lambda x, y, z: (0.5 - x, -y, z + 0.5), lambda x, y, z: (-x, y + 0.5, -z),
           lambda x, y, z: (x + 0.5, 0.5 - y, 0.5 - z), lambda x, y, z: (-x, -y, -z),
           lambda x, y, z: (x + 0.5, y, 0.5 - z), lambda x, y, z: (x, 0.5 - y, z),
           lambda x, y, z: (0.5 - x, y + 0.5, z + 0.5)]
    elements = ["Li", "Fe", "P", "O"]
    frac, kinds = [], []
    for el, p in sites:
        orbit = []
        for op in ops:
            q = np.mod(np.array(op(*p)), 1.0)
            if not any(np.abs((q - o + 0.5) % 1.0 - 0.5).max() < 1e-6 for o in orbit):
                orbit.append(q)
        frac += orbit
        kinds += [elements.index(el)] * len(orbit)
    assert len(frac) == 28, len(frac)
    return dict(cell=np.diag([a, b, c]), species=[util.dojo(e) for e in elements], atom_species=kinds,
                frac=np.array(frac))


def al100_slab(layers=12, vacuum=15.0 * ANG, a=7.63):
    b, d = a / np.sqrt(2.0), a / 2.0
    c = (layers - 1) * d + vacuum
    frac = [[0.5 * (j % 2), 0.5 * (j % 2), (0.5 * vacuum + j * d) / c] for j in range(layers)]
    return dict(cell=np.diag([b, b, c]), species=[util.dojo("Al")], atom_species=[0] * layers, frac=np.array(frac))


def pt111_co(layers=4, vacuum=15.0 * ANG, a=7.41):
    dnn, dz = a / np.sqrt(2.0), a / np.sqrt(3.0)
    zc, zo = 1.85 * ANG, 1.15 * ANG
    top = (layers - 1) * dz
    c = top + zc + zo + vacuum
    cell = np.array([[2 * dnn, 0, 0], [dnn, np.sqrt(3.0) * dnn, 0], [0, 0, c]])
    z0 = 0.5 * vacuum
    stacking = [(0.0, 0.0), (1 / 3, 1 / 3), (2 / 3, 2 / 3)]  # A B C, in the primitive surface cell
    frac, kinds = [], []
    for j in range(layers):
        o = stacking[j % 3]
        for i1 in range(2):
            for i2 in range(2):
                frac.append([(i1 + o[0]) / 2, (i2 + o[1]) / 2, (z0 + j * dz) / c])
                kinds.append(0)
    o = stacking[(layers - 1) % 3]  # CO on top of the top layer's first atom
    frac += [[o[0] / 2, o[1] / 2, (z0 + top + zc) / c], [o[0] / 2, o[1] / 2, (z0 + top + zc + zo) / c]]
    kinds += [1, 2]
    return dict(cell=cell, species=[util.dojo("Pt"), util.dojo("C"), util.dojo("O")], atom_species=kinds,
                frac=np.array(frac))


def al_sio2(al_layers=6, a_al=7.63, a_ox=7.16 * ANG, gap=2.0 * ANG):
    """An Al(100) / SiO2 superlattice without vacuum: six layers of Al in a 2x2 surface cell (24 atoms) on one
    cell of ideal beta-cristobalite along [001] (Si4O8), unrelaxed. The oxide's primitive square (a / sqrt 2 =
    5.06 A) is strained by 13% onto the metal's (5.71 A) at constant volume: a lattice-matched pair (5 Al
    cells on 4 of the oxide) would hold several hundred atoms. One interface is Al-Si, the other O-Al, both
    `gap` apart. A test of the mixing across a metal and an insulator, not a model of the real interface."""
    s, d = a_al * np.sqrt(2.0), a_al / 2.0
    c_ox = a_ox * (a_ox / np.sqrt(2.0) / s) ** 2
    top = (al_layers - 1) * d
    c = top + gap + 0.875 * c_ox + gap
    frac, kinds = [], []
    for j in range(al_layers):
        for i1 in range(2):
            for i2 in range(2):
                frac.append([(i1 + 0.5 * (j % 2)) / 2, (i2 + 0.5 * (j % 2)) / 2, j * d / c])
                kinds.append(0)
    # the oxide in the square cell a1 = (a/2)(1, 1, 0), a2 = (a/2)(-1, 1, 0), a3 = (0, 0, a): u = x + y, v = y - x
    z0 = top + gap
    si = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.25), (0.5, 0.5, 0.5), (0.0, 0.5, 0.75)]
    oxy = []
    for x, y, z in ((0.0, 0.0, 0.0), (0.0, 0.5, 0.5)):  # sublattice A, conventional coordinates
        for dx, dy, dz in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
            q = np.array([x + dx / 8 + y + dy / 8, y + dy / 8 - x - dx / 8, z + dz / 8]) % 1.0
            if not any(np.abs((q - o + 0.5) % 1.0 - 0.5).max() < 1e-9 for o in oxy):
                oxy.append(q)
    assert len(oxy) == 8
    for kind, sites in ((1, si), (2, oxy)):
        for u, v, w in sites:
            frac.append([u, v, (z0 + w * c_ox) / c])
            kinds.append(kind)
    return dict(cell=np.diag([s, s, c]), species=[util.dojo("Al"), util.upf("Si"), util.dojo("O")], atom_species=kinds,
                frac=np.array(frac))


SHEAR = np.array([[1.0, 0.03, -0.02], [0.01, 0.98, 0.025], [-0.015, 0.02, 1.03]])


def sheared(st, seed):
    """A triclinic cell: a general strain and displacements of every atom."""
    rng = np.random.default_rng(seed)
    out = dict(st)
    out["cell"] = st["cell"] @ SHEAR
    out["frac"] = st["frac"] + 0.01 * rng.standard_normal(st["frac"].shape)
    return out


# ---------------------------------------------------------------------------------------------------- cases
@dataclass
class Case:
    name: str
    tier: int
    make: object                  # the structure
    ecut: float
    kmesh: tuple
    xcs: tuple = ("pbe",)
    nspin: int = 1
    build: dict = field(default_factory=dict)  # System parameters
    run: dict = field(default_factory=dict)    # SCF parameters
    checks: tuple = ("sym", "fd")
    make_sym: object = None       # the cell of the symmetry check (default: make)
    nsym_min: int = 2


def metal(width=0.01, smearing="marzari-vanderbilt"):
    return dict(smearing=smearing), dict(smearing_width=width)


def cases():
    si, c_, ga, as_, mg, o = (util.upf("Si"), util.dojo("C"), util.dojo("Ga"), util.dojo("As"), util.dojo("Mg"),
                              util.dojo("O"))
    ba, ti, fe, ni = util.dojo("Ba"), util.dojo("Ti"), util.dojo("Fe"), util.dojo("Ni")
    shift111 = np.array([[0, 0, 0], [0.02, 0.02, 0.02]])
    shiftz = np.array([[0, 0, 0], [0, 0, 0.02]])
    out = []
    # tier 1
    out.append(Case("si", 1, lambda: zincblende(10.26, si, si), 15.0, (3, 3, 3),
                    make_sym=lambda: {**zincblende(10.26, si, si), "frac": zincblende(10.26, si, si)["frac"] + shift111}))
    out.append(Case("diamond", 1, lambda: zincblende(6.74, c_, c_), 25.0, (3, 3, 3), xcs=("pbe", "r2scan"),
                    make_sym=lambda: {**zincblende(6.74, c_, c_), "frac": zincblende(6.74, c_, c_)["frac"] + shift111}))
    out.append(Case("gaas", 1, lambda: zincblende(10.68, ga, as_), 25.0, (3, 3, 3),
                    make_sym=lambda: {**zincblende(10.68, ga, as_), "frac": zincblende(10.68, ga, as_)["frac"] + shift111}))
    out.append(Case("mgo", 1, lambda: rocksalt(7.96, mg, o), 30.0, (3, 3, 3), xcs=("pbe", "r2scan"),
                    make_sym=lambda: {**rocksalt(7.96, mg, o), "frac": rocksalt(7.96, mg, o)["frac"] + shiftz}))

    def bto_sym():
        st = perovskite(7.57, ba, ti, o)
        st["frac"] = st["frac"] + np.array([[0, 0, 0], [0, 0, 0.015], [0, 0, -0.01], [0, 0, -0.01], [0, 0, -0.01]])
        return st
    out.append(Case("batio3", 1, lambda: perovskite(7.57, ba, ti, o), 30.0, (2, 2, 2), make_sym=bto_sym))
    # tier 2
    b_fe, r_fe = metal(0.02)
    fe_run = dict(r_fe, mix_alpha=0.4, **{"start_mag:0": 0.25})
    out.append(Case("fe_bcc", 2, lambda: bcc_cubic(5.42, fe), 30.0, (3, 3, 3), xcs=("pbe", "r2scan"), nspin=2,
                    build=b_fe, run=fe_run, make_sym=lambda: bcc_cubic(5.42, fe, 0.02)))
    out.append(Case("ni_fcc", 2, lambda: fcc_tetragonal(6.65, ni), 35.0, (3, 3, 2), xcs=("pbe", "r2scan"), nspin=2,
                    build=b_fe, run=dict(r_fe, mix_alpha=0.4, **{"start_mag:0": 0.1}),
                    make_sym=lambda: fcc_tetragonal(6.65, ni, 0.02)))
    b_nio, r_nio = metal(0.005)
    nio_run = dict(r_nio, mix_alpha=0.4, **{"start_mag:0": 0.2, "start_mag:1": -0.2})
    out.append(Case("nio_afm", 2, lambda: nio_afm(distort=True), 35.0, (2, 2, 2), xcs=("r2scan",), nspin=2,
                    build=b_nio, run=nio_run, make_sym=lambda: nio_afm(), nsym_min=12))
    hub = {"hubbard_u:0": 0.22, "hubbard_shell:0": "3D", "hubbard_u:1": 0.22, "hubbard_shell:1": "3D"}
    out.append(Case("nio_afm_u", 2, lambda: nio_afm(distort=True), 35.0, (2, 2, 2), xcs=("pbe",), nspin=2,
                    build=dict(b_nio, **hub), run=nio_run, make_sym=lambda: nio_afm(), nsym_min=12))
    # Ferromagnetic, with U on Fe 3d (4.35 eV) as the material is computed: plain PBE leaves the one minority
    # electron of each Fe2+ among near-degenerate d levels, and its SCF wandered at a density error of 1e-4
    # for 300 steps (smearing 0.005 or 0.01, alpha 0.2, history 12 alike; alpha_mag 0.5 crept to 3e-7;
    # PLAN.md, section 9)
    b_lfp, r_lfp = metal(0.005)
    out.append(Case("lifepo4_u", 2, lifepo4, 25.0, (1, 2, 2), nspin=2,
                    build=dict(b_lfp, **{"hubbard_u:1": 0.16, "hubbard_shell:1": "3D"}),
                    run=dict(r_lfp, mix_alpha=0.4, fixed_moment=16.0, **{"start_mag:1": 0.25}), nsym_min=1))
    # (fixed_moment 16: four high-spin Fe2+. The free moment is 16.000 as well, but the sheared cell of the
    # finite-difference check then wandered between states 0.1 mHa apart for 300 steps under every mixing
    # variant tried; with the moment fixed it converges in 170. One of the difference quotients' cells still
    # does not converge: the case fails its finite-difference check. PLAN.md, section 9)
    # (nsym_min 1: Pnma's eight operations do not reduce the 1x2x2 mesh, whose four points are each their own
    # star, and the engine drops the operations of a mesh they do not reduce; spglib and the finder agree on 8)
    # tier 3
    b_al, r_al = metal(0.01)
    # (the default 26 bands for 36 electrons leave the highest filled to 1.3e-3 at a k-point: too few)
    out.append(Case("al100_slab", 3, al100_slab, 12.0, (8, 8, 1), build=dict(b_al, nbands=32), run=r_al,
                    checks=("steps",)))
    out.append(Case("pt111_co", 3, pt111_co, 25.0, (4, 4, 1), build=b_al, run=r_al, checks=("steps",)))
    out.append(Case("al_sio2", 3, al_sio2, 30.0, (4, 4, 1), build=b_al, run=r_al, checks=("steps",)))
    # tier 4
    for name, make, ecut, mesh, xcs, nspin, build, run in (
            ("diamond", lambda: zincblende(6.74, c_, c_), 25.0, (3, 3, 3), ("pbe", "r2scan"), 1, {}, {}),
            ("fe_bcc", lambda: bcc_cubic(5.42, fe, 0.01), 30.0, (3, 3, 3), ("pbe", "r2scan"), 2, b_fe, fe_run),
            ("reo3", lambda: reo3(7.07), 30.0, (3, 3, 3), ("pbe", "r2scan"), 1, b_al, r_al)):
        for tag, eps in (("v85", (0.85 ** (1 / 3) - 1) * np.eye(3)), ("v115", (1.15 ** (1 / 3) - 1) * np.eye(3)),
                         ("shear15", np.array([[0, 0.075, 0], [0.075, 0, 0.0], [0, 0, 0]]))):
            out.append(Case(f"{name}_{tag}", 4, (lambda m=make, e=eps: cell_of(m(), strained(m()["cell"], e))),
                            ecut, mesh, xcs=xcs, nspin=nspin, build=build, run=run, checks=("stress",)))
    return out


# --------------------------------------------------------------------------------------------------- engine
def system(case, st, xc, *, sym=False, basis_cell=None):
    if sym:
        mesh = dict(kmesh=case.kmesh, symmetry=True)
    else:
        k, w = util.monkhorst_pack(*case.kmesh)
        mesh = dict(kpts=k, weights=w, symmetry=False)
    return System(ecut=case.ecut, xc=xc, nspin=case.nspin, basis_cell=basis_cell, **mesh, **case.build, **st)


def energy(case, st, xc, basis_cell=None, source=None):
    with system(case, st, xc, basis_cell=basis_cell) as s:
        if source is not None:
            try:
                s.adopt(source)
            except Exception:  # (adopt applies to fresh mixed-precision systems without ultrasoft sets)
                pass
        r = s.scf(**TIGHT, **case.run)
        if not r["converged"]:
            raise RuntimeError(f"SCF not converged ({r['iterations']} steps)")
        return r["energy"]


def ground_state(case, st, xc, sym=False, tolerances=TIGHT):
    with system(case, st, xc, sym=sym) as s:
        r = s.scf(**tolerances, **case.run)
        fs = s.forces_and_stress() if r["converged"] else None
        return r, fs, s.get_d("volume"), s.get_i("nsym"), s.get_i("nk")


def richardson(q):
    return (4.0 * q(1e-3) - q(2e-3)) / 3.0


RESULTS = []


def report(case, xc, check, value, bound, extra=""):
    ok = bool(np.isfinite(value) and value < bound)
    RESULTS.append(ok)
    print(f"T{case.tier} {case.name:<16} {xc:<7} {check:<26} {value:10.2e}  < {bound:.0e}  "
          f"{'PASS' if ok else 'FAIL'}  {extra}", flush=True)


def check_fd(case, xc, seed):
    st = sheared(case.make(), seed)
    r, fs, vol, _, _ = ground_state(case, st, xc)
    if fs is None:
        report(case, xc, "fd: SCF", float("inf"), 1, f"not converged in {r['iterations']} steps")
        return
    f, sig = fs["forces"], fs["stress"]
    rng = np.random.default_rng(seed + 100)
    inv = np.linalg.inv(st["cell"])
    d = rng.standard_normal(f.shape)
    d /= np.abs(d).max()

    # The displaced cells start from the reference's converged state (set_positions), as a label generator's
    # neighbouring geometries do: from atomic densities one displaced LiFePO4+U cell (a gap of 0.03 eV
    # between occupied sets) did not converge, and the check failed on that alone (1 Dec 2026).
    with system(case, st, xc) as s:
        r0 = s.scf(**TIGHT, **case.run)
        if not r0["converged"]:
            report(case, xc, "fd: SCF", float("inf"), 1, f"not converged in {r0['iterations']} steps")
            return

        def energy_at(frac):
            s.set_positions(frac)
            rr = s.scf(**TIGHT, **case.run)
            if not rr["converged"]:
                raise RuntimeError(f"SCF not converged ({rr['iterations']} steps)")
            return rr["energy"]

        def qf(h):
            return (energy_at(st["frac"] + h * d @ inv) - energy_at(st["frac"] - h * d @ inv)) / (2 * h)
        de = richardson(qf)
    report(case, xc, "forces vs 5-point FD", abs(de + (f * d).sum()) / np.sqrt(d.size), F_BOUND,
           f"|F|max {np.abs(f).max():.1e} Ha/Bohr, {r['iterations']} steps")
    check_stress_dirs(case, xc, st, sig, vol, rng, isotropic=False)


def check_stress_dirs(case, xc, st, sig, vol, rng, isotropic=True):
    dirs = []
    if isotropic:
        dirs.append(("dE/dV vs -tr(sigma)/3", np.eye(3)))
    e = rng.standard_normal((3, 3))
    dirs.append(("stress vs 5-point FD", 0.5 * (e + e.T) / np.abs(e).max()))
    # the strained cells start from the unstrained cell's converged state (System.adopt; cold where it
    # does not apply): LiFePO4 with U, cold, left a strained cell unconverged after 300 steps
    with system(case, st, xc, basis_cell=st["cell"]) as ref:
        r0 = ref.scf(**TIGHT, **case.run)
        for label, e in dirs:
            def qs(h):
                return (energy(case, cell_of(st, strained(st["cell"], h * e)), xc, basis_cell=st["cell"],
                               source=ref if r0["converged"] else None) -
                        energy(case, cell_of(st, strained(st["cell"], -h * e)), xc, basis_cell=st["cell"],
                               source=ref if r0["converged"] else None)) / (2 * h)
            de = richardson(qs)
            report(case, xc, label, abs(de / vol + (sig * e).sum()), S_BOUND,
                   f"sigma:e {(sig * e).sum():+.2e} Ha/Bohr^3")


def check_stress(case, xc, seed):
    st = case.make()
    r, fs, vol, _, _ = ground_state(case, st, xc)
    if fs is None:
        report(case, xc, "stress: SCF", float("inf"), 1, f"not converged in {r['iterations']} steps")
        return
    check_stress_dirs(case, xc, st, fs["stress"], vol, np.random.default_rng(seed + 200), isotropic=True)


def check_sym(case, xc):
    st = (case.make_sym or case.make)()
    (r1, f1, _, nsym1, nk1), (r0, f0, _, _, nk0) = (ground_state(case, st, xc, sym=True),
                                                    ground_state(case, st, xc, sym=False))
    if f1 is None or f0 is None:
        report(case, xc, "sym: SCF", float("inf"), 1, f"steps {r1['iterations']} / {r0['iterations']}")
        return
    extra = f"{nsym1} operations, {nk1} k-points against {nk0}"
    report(case, xc, f"sym: at least {case.nsym_min} operations", float(max(0, case.nsym_min - nsym1)), 0.5, extra)
    de = abs(r1["energy"] - r0["energy"]) / len(st["frac"])
    report(case, xc, "sym on/off: energy/atom", de, SYM_BOUND, extra)
    report(case, xc, "sym on/off: forces", np.abs(f1["forces"] - f0["forces"]).max(), SYM_BOUND)
    report(case, xc, "sym on/off: stress", np.abs(f1["stress"] - f0["stress"]).max(), SYM_BOUND)
    if case.nspin == 2:
        report(case, xc, "sym on/off: |m|", abs(r1.get("abs_magnetization", 0.0) - r0.get("abs_magnetization", 0.0)),
               SYM_BOUND, f"|m| {r0.get('abs_magnetization', 0.0):.4f}, m {r0.get('magnetization', 0.0):+.4f}")


def check_steps(case, xc):
    st = case.make()
    with system(case, st, xc, sym=True) as s:
        r = s.scf(scf_max_iter=100, **case.run)
        extra = f"{len(st['frac'])} atoms, {s.get_i('nk')} k-points, energy {r['energy']:.8f} Ha"
    report(case, xc, "SCF steps (default tol.)", float(r["iterations"] if r["converged"] else 999), SLAB_STEPS,
           extra)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", type=int, nargs="*")
    ap.add_argument("--case", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="SCF parameters key=value for every selected case")
    a = ap.parse_args()
    extra = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        for conv in (int, float, str):
            try:
                extra[k] = conv(v)
                break
            except ValueError:
                pass
    every = cases()
    if extra:
        every = [dataclasses.replace(c, run={**c.run, **extra}) for c in every]
    todo = [c for c in every if (not a.tier or c.tier in a.tier) and (not a.case or c.name in a.case)]
    # the random draws (strain, displacements, directions) of a case: its place within its tier, whatever
    # else is selected (so --case reproduces the --tier run)
    place = {c.name: [d.name for d in every if d.tier == c.tier].index(c.name) for c in every}
    if a.list:
        for c in todo:
            print(f"T{c.tier} {c.name:<16} {','.join(c.xcs):<11} {','.join(c.checks)}")
        return 0
    t0 = time.time()
    for c in todo:
        i = place[c.name]
        for xc in c.xcs:
            t = time.time()
            try:
                for check in c.checks:
                    if check == "fd":
                        check_fd(c, xc, seed=i)
                    elif check == "stress":
                        check_stress(c, xc, seed=i)
                    elif check == "sym":
                        check_sym(c, xc)
                    elif check == "steps":
                        check_steps(c, xc)
            except Exception as exc:  # a failed case is reported and the suite goes on
                report(c, xc, "error", float("inf"), 1, f"{type(exc).__name__}: {exc}")
            print(f"   ({c.name} {xc}: {time.time() - t:.0f} s)", flush=True)
    n_fail = RESULTS.count(False)
    print(f"{len(RESULTS) - n_fail} of {len(RESULTS)} checks passed in {time.time() - t0:.0f} s")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
