"""Electrode combinations: spin + fixed moment + slab dipole, DFT+U on Dojo Fe 3D, host D3,
1-vs-2-GPU parity through the ASE calculator, field-induced charge, work-function mirroring,
PSLibrary ultrasoft Au/Pt. Composes gated pieces (PLAN.md sections 4, 15, 18) on small slabs.

Neugebauer & Scheffler, PRB 46, 16067 (1992); Bengtsson, PRB 59, 12301 (1999);
Marzari & Vanderbilt, PRL 82, 3296 (1999); Dudarev et al., PRB 57, 1505 (1998);
Grimme et al., JCP 132, 154104 (2010).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.units import Bohr, Hartree

from loupdft import dispersion
from loupdft.calculator import LoupDFT as ASECalc
from loupdft.pyref.upf import read_upf
from loupdft.system import System

import util
from test_dipole import au111_co_slab, fe001_o_paw_slab
from test_hubbard import fe2

TIGHT = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=300)
TIGHT_US = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=300)
MV01 = 0.1 / Hartree  # 0.1 eV Marzari-Vanderbilt width
G2 = os.environ.get("LOUPDFT_TEST_GPUS2", "0,0")


def _run(st, build, scf, gpus=None):
    with System(**st, **build, **({} if gpus is None else dict(gpus=gpus))) as s:
        r = s.scf(**scf)
        return r, s.forces(), s.gpu_layout, s.nk, s.get_d("nelec")


def _ase(st, symbols, magmoms=None):
    atoms = Atoms(symbols=symbols, cell=np.asarray(st["cell"], dtype=float) * Bohr,
                  pbc=True, scaled_positions=np.asarray(st["frac"], dtype=float))
    if magmoms is not None:
        atoms.set_initial_magnetic_moments(magmoms)
    return atoms


def _h2o_au111(layers=3, lz=36.0):
    """Au(111) + H2O (O down on-top, H up), PseudoDojo NC PBE; rigid water, bond 1.80 Bohr."""
    a, d = 7.71 / np.sqrt(2.0), 7.71 / np.sqrt(3.0)
    stack = [(0.0, 0.0), (1 / 3, 2 / 3), (2 / 3, 1 / 3)]
    xy = [stack[i % 3] for i in range(layers)]
    z = [i * d for i in range(layers)] + [0.0, 0.0, 0.0]
    z[-3:] = [z[layers - 1] + 5.20] * 1 + [z[layers - 1] + 6.30] * 2
    coords = xy + [xy[-1]] * 3
    frac = np.array([[x, y, zz] for (x, y), zz in zip(coords, z)])
    frac[-2, 0] += 1.42 / a
    frac[-1, 0] -= 1.42 / a
    frac[:, 2] = 0.5 + (frac[:, 2] - 0.5 * (frac[0, 2] + frac[-2, 2])) / lz
    cell = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, lz]])
    return dict(cell=cell, species=[util.dojo("Au"), util.dojo("O"), util.dojo("H")],
                atom_species=[0] * layers + [1, 2, 2], frac=frac)


# (i) spin metallic slab, MV 0.1 eV, fixed total moments, dipole forces -------------------


def _common_scf():
    """Mixing/tolerance options shared by the ASE Au slab and the Fe System slab.

    Deliberately excludes smearing_width and start_mag: the ASE calculator supplies the
    width from its smearing parameter, while the Fe System test adds both explicitly.
    """
    return dict(TIGHT_US, fixed_moment=2.0,
                mix_alpha=0.35, mix_alpha_mag=0.2, eig_iter=8, mix_history=12,
                mix_ldos=0, mix_kerker_q0=0.5, eig_tol_factor=0.02)


def _stable_scf(moment, species=0):
    """Fe System slab: common options plus explicit smearing width and start_mag."""
    return dict(_common_scf(), fixed_moment=moment, smearing_width=MV01,
                **{f"start_mag:{species}": 0.125 if moment else 0.0})


@pytest.mark.parametrize("moment", [0.0, 2.0, 4.0])
def test_spin_metallic_slab_fixed_moments_with_dipole_forces(moment):
    r, f, *_ = _run(fe001_o_paw_slab(),
                    dict(ecut=20.0, ecut_rho=120.0, xc="pbe", kmesh=(2, 2, 1), kshift=(1, 1, 0),
                         symmetry=True, precision="double", nspin=2, nbands=28,
                         smearing="marzari-vanderbilt", dipole_correction=True,
                         dipole_emaxpos="auto", fixed_moment=moment),
                    _stable_scf(moment))
    assert r["converged"]
    assert abs(r["magnetization"] - moment) < 1e-6  # total moment, not a local Fe moment
    assert np.all(np.isfinite(f["forces"])) and np.all(np.isfinite(f["forces_dipole"]))
    assert np.abs(f["forces_dipole"]).max() > 1e-3  # nonzero dipole forces (probe: 0.033-0.037)


# (ii) Dojo Fe 3D is the PP_CHI label '3D' (l=2); spin +U forces vs finite differences -----


def test_dojo_fe_3d_chi_label_and_spin_u_forces():
    u = read_upf(util.dojo("Fe"))  # labels normalised to upper case by the parser
    assert u.wfc_l[u.wfc_label.index("3D")] == 2

    st = dict(fe2(), species=[util.dojo("Fe")])
    build = dict(ecut=20.0, xc="pbe", kmesh=(2, 2, 2), symmetry=False, nspin=2, nbands=24,
                 smearing="gaussian", **{"hubbard_u:0": 0.15, "hubbard_shell:0": "3D"})
    scf = dict(TIGHT, smearing_width=0.05, mix_alpha=0.5, **{"start_mag:0": 0.5})

    def energy_at(frac):
        r, f, *_ = _run(dict(st, frac=frac), build, scf)
        assert r["converged"]
        return r, f

    r, f = energy_at(st["frac"])
    assert np.abs(f["forces_hubbard"]).max() > 1e-4
    rng = np.random.default_rng(3)
    d = rng.standard_normal(np.asarray(st["frac"]).shape)
    d /= np.abs(d).max()
    inv = np.linalg.inv(np.asarray(st["cell"], dtype=float))

    def quotient(h):
        ep, _ = energy_at(st["frac"] + h * d @ inv)
        em, _ = energy_at(st["frac"] - h * d @ inv)
        return (ep["energy"] - em["energy"]) / (2 * h)

    de = (4.0 * quotient(1e-3) - quotient(2e-3)) / 3.0  # Richardson directional derivative
    assert abs(de + (f["forces"] * d).sum()) < 2e-5


# (iii) D3 through the ASE calculator: increment vs simple-dftd3, and 1 vs 2 listed GPUs --


def _auh_slab():
    """Au(111) 2L + on-top H: au111_co_slab geometry with C/O replaced by one H
    3.2 Bohr above the top Au atom (the converged Au(111)+H affected fixture)."""
    st = au111_co_slab(layers=2, lz=32.0)
    st["species"] = [util.dojo("Au"), util.dojo("H")]
    st["atom_species"] = [0, 0, 1]
    f = st["frac"] = st["frac"][:3].copy()
    f[2, 2] = f[1, 2] + 3.2 / 32.0
    f[:, 2] += 0.5 - 0.5 * (f[0, 2] + f[-1, 2])
    return st


def _auh_calc(d3=False, gpus=None, eamp=0.0):
    # The (1,1,0)-shifted 2x2x1 mesh with symmetry is reduced to nk=2 k-points, which
    # is what makes the k-split parity test distribute k-points over the listed ranks.
    st = _auh_slab()
    # tighter TIGHT tolerances on both ranks (as in test_multi_gpu.py parity): at
    # rtol=1e-9 the residual force difference was 1.48e-6 eV/Angstrom > the 1e-6 gate
    scf = dict(_common_scf(), ecut_rho=120.0, precision="double", **TIGHT)  # build keys routed by split_params
    if gpus is not None:
        scf["gpus"] = gpus
    atoms = _ase(st, ["Au", "Au", "H"], magmoms=[1.0, 1.0, 0.0])
    atoms.calc = ASECalc(pseudopotentials={"Au": util.dojo("Au"), "H": util.dojo("H")},
                         ecut=20.0 * Hartree, kpts=(2, 2, 1), kshift=(1, 1, 0), xc="pbe",
                         nbands=30, spinpol=True, smearing=("marzari-vanderbilt", 0.1),
                         symmetry=True, dipole_correction=True, dipole_eamp=eamp,
                         remove_net_force=False, d3=d3, scf=scf)
    return atoms, st


@pytest.mark.skipif(not dispersion.available(), reason="the dftd3 package is not installed")
def test_d3_increment_matches_simple_dftd3_on_spin_dipole_slab():
    st = _auh_slab()
    ref = dispersion.d3(np.asarray(st["cell"], dtype=float), [79, 79, 1],
                        np.asarray(st["frac"], dtype=float), "pbe")
    out = {}
    for flag in (False, True):
        atoms, _ = _auh_calc(d3=flag)
        out[flag] = (atoms.get_potential_energy(), atoms.get_forces())
        atoms.calc.close()
    assert abs((out[True][0] - out[False][0]) - ref["energy"] * Hartree) < 1e-6
    assert np.abs((out[True][1] - out[False][1]) - ref["forces"] * Hartree / Bohr).max() < 1e-5


@pytest.mark.skipif(not dispersion.available(), reason="the dftd3 package is not installed")
def test_spin_mv_dipole_d3_forces_one_vs_two_listed_gpus():
    a1, _ = _auh_calc(d3=True)
    e1, f1 = a1.get_potential_energy(), a1.get_forces()
    a1.calc.close()
    a2, _ = _auh_calc(d3=True, gpus=G2)
    e2, f2 = a2.get_potential_energy(), a2.get_forces()
    layout = a2.calc._system.gpu_layout
    a2.calc.close()
    assert abs(e1 - e2) / Hartree < 1e-9
    assert np.abs(f1 - f2).max() < 1e-6  # eV/Angstrom
    assert layout["backend"] not in ("", "single", "none")  # labels per src/core/comm.hpp; not pinned
    assert layout["split"] == "k" and len(layout["ranks"]) == 2
    assert all(rank["count"] > 0 for rank in layout["ranks"])  # both ranks own k-points


# (iv) external field: spin forces respond; induced charge equal and opposite -------------


def test_dipole_eamp_spin_forces_and_induced_charge():
    zero, _ = _auh_calc(eamp=0.0)
    f0 = zero.get_forces()
    field, _ = _auh_calc(eamp=0.05)  # V/Angstrom (calculator convention)
    f1 = field.get_forces()
    assert np.all(np.isfinite(f0)) and np.all(np.isfinite(f1))
    assert np.abs(f1 - f0).max() > 1e-7
    lz = float(field.cell[2, 2])  # Angstrom
    q_lo = field.calc.get_induced_charge(zero.calc, 0.0, 0.5 * lz)  # direct call, by design
    q_hi = field.calc.get_induced_charge(zero.calc, 0.5 * lz, lz)
    zero.calc.close()
    field.calc.close()
    assert q_lo * q_hi < 0.0
    assert abs(q_lo + q_hi) < 1e-6  # e; numerical absolute tolerance (same net charge)


# (v) work functions swap under mirroring an asymmetric H2O/metal slab ---------------------


def test_work_functions_flip_with_mirrored_h2o_slab():
    st = _h2o_au111()
    pp = {"Au": util.dojo("Au"), "O": util.dojo("O"), "H": util.dojo("H")}
    common = dict(pseudopotentials=pp, ecut=16.0 * Hartree, kpts=(2, 2, 1), xc="pbe", nbands=40,
                  smearing=("marzari-vanderbilt", 0.2), symmetry=False, dipole_correction=True,
                  reuse=False, scf=dict(TIGHT_US, mix_alpha=0.4))
    atoms = _ase(st, ["Au"] * 3 + ["O", "H", "H"])
    atoms.calc = ASECalc(**common)
    e0, wf0 = atoms.get_potential_energy(), atoms.calc.get_work_functions()
    atoms.calc.close()
    atoms.positions[:, 2] = float(atoms.cell[2, 2]) - atoms.positions[:, 2]
    atoms.calc = ASECalc(**common)
    e1, wf1 = atoms.get_potential_energy(), atoms.calc.get_work_functions()
    atoms.calc.close()
    assert all(np.isfinite(wf0)) and all(np.isfinite(wf1))
    assert abs(wf0[1] - wf0[0]) > 0.02  # surfaces genuinely differ
    assert abs(wf1[0] - wf0[1]) < 1e-4 and abs(wf1[1] - wf0[0]) < 1e-4
    assert abs(e1 - e0) < 1e-5


# (vi) PSLibrary scalar-PBE ultrasoft Au/Pt (z=11/10): valence + spin forces ---------------


PSL_SHA256 = {
    "Au.pbe-n-rrkjus_psl.1.0.0.UPF": "5c3328067d73e0429a82cbd3080c8922393cd023380930a368751f604b9ca060",
    "Pt.pbe-n-rrkjus_psl.1.0.0.UPF": "3eebd33149c0382a6ff16b9929bf4c55f74c4aa0bc5b95d296bff5f9ea131e3d",
}
PSL_DIR = Path(os.environ.get("LOUPDFT_ELECTRODE_PP_DIR", Path.home() / "loupdft_electrode_pp"))


def _psl_file(name):
    p = PSL_DIR / name
    if not p.is_file():
        pytest.skip(f"optional PSLibrary file missing: {p}. Fetch it (isolated data folder, not "
                    f"version control): curl -fL -o {p} https://pseudopotentials.quantum-espresso.org/"
                    f"upf_files/{name} (expected sha256 {PSL_SHA256[name]}), or set "
                    "LOUPDFT_ELECTRODE_PP_DIR")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == PSL_SHA256[name]
    return str(p)


@pytest.mark.parametrize("element,zval,ecut,ecut_rho", [
    ("Au", 11.0, 20.5, 182.0),  # PSLibrary suggested 41/364 Ry; ecut_rho in Ha here
    ("Pt", 10.0, 19.5, 200.5),  # 39/401 Ry
])
def test_pslibrary_uspp_au_pt_spin_forces_and_valence(element, zval, ecut, ecut_rho):
    """UPF 2.0.1 with PP_AUGMENTATION q_with_l=true, nqf=0 (PP_QIJL): the layout the engine
    reads. Lower valence alone does not imply a smaller footprint (grid follows ecut_rho)."""
    path = _psl_file(f"{element}.pbe-n-rrkjus_psl.1.0.0.UPF")
    assert read_upf(path).zval == zval
    box, bond = 12.0, 4.7
    st = dict(cell=box * np.eye(3), species=[path], atom_species=[0, 0],
              frac=np.array([[0.5 - bond / (2 * box), 0.500, 0.500],
                             [0.5 + bond / (2 * box), 0.512, 0.494]]))
    r, f, _, _, nelec = _run(st, dict(ecut=ecut, ecut_rho=ecut_rho, xc="pbe", kmesh=(1, 1, 1),
                                      symmetry=False, nspin=2, nbands=16, smearing="gaussian",
                                      fixed_moment=2.0),
                             dict(TIGHT_US, smearing_width=0.01, mix_alpha=0.5, fixed_moment=2.0))
    assert r["converged"] and nelec == 2 * zval
    assert abs(r["magnetization"] - 2.0) < 1e-6
    assert np.all(np.isfinite(f["forces"]))
    assert np.abs(f["forces"].sum(axis=0)).max() < 1e-3  # translation invariance (egg-box only)
