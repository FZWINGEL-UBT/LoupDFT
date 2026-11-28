"""Starting guesses of a cold SCF (start_guess): 1 low plane waves, 2 atomic orbitals, 3 both with a Ritz
step in the first Hamiltonian. Every start must reach the state of the random one; what differs is the
work on the way, which the benchmarks measure."""

import numpy as np
import pytest

from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)


def cases():
    box = 12.0
    o2 = dict(cell=box * np.eye(3), species=[util.upf("O")], atom_species=[0, 0],
              frac=(np.array([[0, 0, -1.14], [0, 0, 1.14]]) + box / 2) / box)
    li2 = dict(cell=6.5 * np.eye(3), species=[util.upf("Li")], atom_species=[0, 0],
               frac=np.array([[0.0, 0.0, 0.0], [0.52, 0.49, 0.5]]))
    return {
        # real wavefunctions at Gamma; a species without atomic orbitals in its file takes Gaussians
        "sio_gamma": (util.triclinic_sio(), dict(ecut=12.0, xc="pbe", nbands=12), {}),
        "lif_gamma": (util.lif(displace=0.03), dict(ecut=18.0, xc="pbe", nbands=9), {}),
        "sio_gamma_r2scan": (util.triclinic_sio(), dict(ecut=12.0, xc="r2scan", nbands=12), {}),
        # complex wavefunctions on a shifted mesh
        "si_k": (util.silicon(displace=0.03), dict(ecut=10.0, kmesh=(2, 2, 2), kshift=(1, 1, 1), symmetry=False,
                                                   xc="pbe", nbands=8), {}),
        "li2_metal": (li2, dict(ecut=14.0, xc="pbe", smearing="marzari-vanderbilt"), dict(smearing_width=0.02)),
        "o2_triplet": (o2, dict(ecut=22.0, xc="pbe", nspin=2, smearing="gaussian", nbands=10),
                       {"smearing_width": 0.005, "start_mag:0": 0.5}),
    }


@pytest.mark.parametrize("name", sorted(cases()))
def test_every_starting_guess_reaches_the_state_of_the_random_start(name):
    st, build, run = cases()[name]
    out = {}
    for mode in (0, 1, 2, 3):
        with System(**build, **st) as s:
            r = s.scf(start_guess=mode, **TIGHT, **run)
            assert r["converged"], (name, mode)
            # the start that was built: the one asked for, or the kinetic one where the trial space of the
            # others would pass two functions per band
            assert r["start_guess"] in ((mode, 1) if mode >= 2 else (mode,)), (name, mode, r["start_guess"])
            out[mode] = (r, s.forces_and_stress())
    r0, f0 = out[0]
    for mode in (1, 2, 3):
        r, f = out[mode]
        assert abs(r["energy"] - r0["energy"]) < 5e-9, (name, mode)
        assert np.abs(f["forces"] - f0["forces"]).max() < 5e-7, (name, mode)
        assert np.abs(f["stress"] - f0["stress"]).max() < 5e-8, (name, mode)
        assert abs(r["magnetization"] - r0["magnetization"]) < 1e-5, (name, mode)
        # no start may cost a multiple of the random one's steps
        assert r["iterations"] <= r0["iterations"] + 8, (name, mode, r["iterations"], r0["iterations"])


def test_the_atomic_start_spends_less_on_the_first_step_of_an_insulator():
    # LiF with the orbitals of its files: the first eigensolve reaches its tolerance in fewer applications
    # of the Hamiltonian than from random numbers, the Ritz step of the start included
    st = util.lif(displace=0.03)
    first = {}
    for mode in (0, 2):
        with System(ecut=18.0, xc="pbe", nbands=9, **st) as s:
            r = s.scf(start_guess=mode, scf_max_iter=1)
            first[mode] = (r["h_applications"], r["start_guess"])
    assert first[2][1] == 2, first
    assert first[2][0] < first[0][0], first


def test_a_start_is_refused_out_of_range_and_ignored_in_double_precision():
    st = util.silicon(displace=0.03)
    with System(ecut=10.0, kmesh=(2, 2, 2), symmetry=False, nbands=8, precision="double", **st) as s:
        r = s.scf(start_guess=2)
        assert r["converged"] and r["start_guess"] == 0
        with pytest.raises(RuntimeError, match="start_guess"):
            s.scf(start_guess=4)
