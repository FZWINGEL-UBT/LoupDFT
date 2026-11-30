"""A fixed total moment (fixed_moment, QE's tot_magnetization): each spin filled with its own electron count,
to its own Fermi level. With fixed occupations it is what makes a spin-polarised insulator a calculation
without smearing; the direct minimisation then runs with unequal occupied sets in the two spins."""

import numpy as np
import pytest

from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)
BOX = 12.0


def o2():
    return dict(cell=BOX * np.eye(3), species=[util.upf("O")], atom_species=[0, 0],
                frac=(np.array([[0.1, -0.05, -1.14], [0.0, 0.05, 1.16]]) + BOX / 2) / BOX)


BUILD = dict(ecut=22.0, xc="pbe", nspin=2, nbands=10)


def run(build, **scf):
    with System(**BUILD, **build, **o2()) as s:
        r = s.scf(**{**TIGHT, **scf})
        f = s.forces_and_stress()
    return r, f


@pytest.fixture(scope="module")
def free_triplet():
    # a Gaussian smearing far below the gaps: the occupations are whole (the triplet, m = 2)
    r, f = run(dict(smearing="gaussian"), smearing_width=0.002, **{"start_mag:0": 0.5})
    assert r["converged"] and abs(r["magnetization"] - 2.0) < 1e-8
    assert abs(r["smearing_term"]) < 1e-12
    return r, f


def test_fixed_occupations_at_a_fixed_moment_give_the_triplet(free_triplet):
    r0, f0 = free_triplet
    r, f = run(dict(fixed_moment=2.0), fixed_moment=2.0)
    assert r["converged"]
    assert abs(r["magnetization"] - 2.0) < 1e-10
    occ = r["occupations"]
    assert np.allclose(occ[0, :7], 1.0) and np.allclose(occ[0, 7:], 0.0)  # 7 up
    assert np.allclose(occ[1, :5], 1.0) and np.allclose(occ[1, 5:], 0.0)  # 5 down
    assert abs(r["energy"] - r0["energy"]) < 1e-9
    assert np.abs(f["forces"] - f0["forces"]).max() < 1e-7
    # each spin's level lies in its own gap; the gap is taken per spin
    e = r["eigenvalues"]
    assert e[0, 6] < r["fermi_up"] < e[0, 7] and e[1, 4] < r["fermi_down"] < e[1, 5]
    assert r["gap"] > 0.0


def test_a_fixed_moment_with_a_smearing_fills_the_spins_apart(free_triplet):
    r0, _ = free_triplet
    r, _ = run(dict(smearing="gaussian", fixed_moment=2.0), smearing_width=0.002, fixed_moment=2.0)
    assert r["converged"] and abs(r["magnetization"] - 2.0) < 1e-10
    assert abs(r["energy"] - r0["energy"]) < 1e-9
    assert r["fermi_up"] > r["fermi_down"]
    # the free run reports one level, these runs two
    assert np.isnan(r0["fermi_up"]) and np.isnan(r0["fermi_down"])


def test_direct_minimisation_with_unequal_spin_channels(free_triplet):
    r0, f0 = free_triplet
    r, f = run(dict(fixed_moment=2.0, direct_min=2), fixed_moment=2.0, direct_min=2)
    assert r["converged"] and r["direct_iterations"] > 0
    assert abs(r["energy"] - r0["energy"]) < 2e-9
    assert np.abs(f["forces"] - f0["forces"]).max() < 2e-6
    assert abs(r["magnetization"] - 2.0) < 1e-10


def test_fixed_occupations_with_two_spins_need_the_moment():
    with System(**BUILD, **o2()) as s:
        with pytest.raises(RuntimeError, match="fixed total moment"):
            s.scf(scf_max_iter=2)
    # the moment must leave whole electrons in each spin
    with System(**BUILD, fixed_moment=1.5, **o2()) as s:
        with pytest.raises(RuntimeError, match="whole number of electrons"):
            s.scf(fixed_moment=1.5, scf_max_iter=2)


def test_direct_minimisation_with_u_and_unequal_spins_reaches_the_scf_ground_state():
    # triplet O2 with U on O 2p: 7 and 5 occupied bands, the occupation matrices of both spins from the vectors
    # (the PseudoDojo oxygen: it carries its atomic wavefunctions; at 22 Ha not even its SCF converges)
    hub = {"hubbard_u:0": 0.15, "hubbard_shell:0": "2P"}
    st = dict(o2(), species=[util.dojo("O")])

    def go(**more):
        with System(**dict(BUILD, ecut=40.0), fixed_moment=2.0, **hub, **more, **st) as s:
            r = s.scf(**TIGHT, fixed_moment=2.0, **more)
            return r, s.forces_and_stress()
    r0, f0 = go()
    r1, f1 = go(direct_min=2)
    assert r0["converged"] and r1["converged"] and r1["direct_iterations"] > 0
    assert abs(r0["e_hubbard"]) > 1e-4 and abs(r1["e_hubbard"] - r0["e_hubbard"]) < 1e-8
    assert abs(r1["energy"] - r0["energy"]) < 4e-9
    assert np.abs(f1["forces"] - f0["forces"]).max() < 2e-6
