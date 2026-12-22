"""k-points in windows (k_window; solvers/kwindows.hpp): the wavefunctions of all k-points in host memory, the
device holding a window of them at a time. The same SCF and forces as with every k-point resident."""

import numpy as np
import pytest

from loupdft._lib import LoupDFTError
from loupdft.system import System

import util
from test_dipole import al111_slab

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)

CASES = {
    # irreducible k-points of a 4x4x4 mesh: windows of 1, 3, 4 and all but one (the last window overlaps)
    "silicon": (lambda: util.silicon(displace=0.02), dict(ecut=10.0, kmesh=(4, 4, 4), symmetry=True, xc="pbe"), {}),
    # a metal with a smearing (the occupations need every k-point's eigenvalues before any density)
    "aluminium": (lambda: dict(cell=util.fcc_primitive(7.63), species=[util.dojo("Al")], atom_species=[0],
                               frac=np.zeros((1, 3))),
                  dict(ecut=12.0, kmesh=(6, 6, 6), symmetry=True, xc="pbe", smearing="fermi-dirac", nbands=10),
                  dict(smearing_width=0.01)),
    # two spins and a meta-GGA: tau accumulated over the windows
    "lif_r2scan_spin": (lambda: util.lif(displace=0.03), dict(ecut=14.0, kmesh=(2, 2, 2), xc="r2scan", nspin=2,
                                                                    smearing="gaussian"),
                        dict(smearing_width=0.01, **{"start_mag:1": 0.2})),
}


def check_forces(actual, reference):
    for key, expected in reference.items():
        np.testing.assert_allclose(actual[key], expected, atol=1e-7, rtol=0, err_msg=key)


@pytest.mark.parametrize("name", list(CASES))
def test_windows_give_the_resident_calculation(name):
    make, build, run = CASES[name]
    st = make()
    with System(precision="double", **build, **st) as s:
        ref = s.scf(**TIGHT, **run)
        nk = s.nk
        assert ref["converged"] and s.get_i("k_windows") == 1
        ref_forces = s.forces()
    assert nk >= 4
    for window in sorted({1, 3, 4, nk - 1}):
        if window >= nk:
            continue
        with System(k_window=window, **build, **st) as s:
            assert s.get_i("k_windows") == -(-nk // window)
            r = s.scf(**TIGHT, **run)
            assert r["converged"], (name, window)
            assert abs(r["energy"] - ref["energy"]) < 1e-9, (name, window, r["energy"] - ref["energy"])
            assert np.abs(r["eigenvalues"] - ref["eigenvalues"])[ref["occupations"] > 1e-6].max() < 1e-7
            assert np.abs(r["occupations"] - ref["occupations"]).max() < 1e-7
            check_forces(s.forces(), ref_forces)
            # a second SCF on the same system starts from the stored vectors (and, like the resident one, from
            # the atoms' densities)
            r2 = s.scf(**TIGHT, **run)
            assert r2["converged"] and abs(r2["energy"] - ref["energy"]) < 1e-9
            check_forces(s.forces(), ref_forces)


def test_overlapping_spin_slab_forces():
    # Four k-points, windows [0,1,2] and [1,2,3]. Different spin fillings, nonzero dipole and
    # projector forces make stale weights, repeated common terms and double-counted overlap visible.
    # Shift away from the Gamma-centred slab's degeneracies and damp both spin and charge mixing.
    build = dict(**al111_slab(layers=2, adsorbate="O", lz=28.0), ecut=12.0, kmesh=(2, 2, 1),
                 kshift=(1, 1, 0), symmetry=False, precision="double", xc="pbe", nspin=2, nbands=12,
                 smearing="marzari-vanderbilt", dipole_correction=True)
    run = dict(**TIGHT, smearing_width=0.015, fixed_moment=1.0, eig_iter=8, mix_alpha=0.3,
               mix_alpha_mag=0.15, mix_ldos=0, mix_kerker_q0=0.5)
    with System(**build) as s:
        ref = s.scf(**run)
        assert ref["converged"] and s.nk == 4
        expected = s.forces()
        assert np.abs(expected["forces_dipole"]).max() > 1e-7
        assert np.abs(expected["forces_nonlocal"]).max() > 1e-7
    with System(k_window=3, **build) as s:
        r = s.scf(**run)
        assert r["converged"] and s.get_i("k_windows") == 2
        assert abs(r["energy"] - ref["energy"]) < 1e-9
        np.testing.assert_allclose(r["occupations"], ref["occupations"], atol=1e-7, rtol=0)
        check_forces(s.forces(), expected)
        for request in (s.stress, s.forces_and_stress):
            with pytest.raises(LoupDFTError, match="k_window"):
                request()
        check_forces(s.forces(), expected)


def test_a_window_of_all_k_points_is_the_resident_mode():
    st = util.silicon()
    with System(ecut=8.0, kmesh=(2, 2, 2), k_window=64, **st) as s:
        assert s.get_i("k_windows") == 1
        r = s.scf(**TIGHT)
        assert r["converged"]
        fs = s.forces_and_stress()
        assert np.abs(fs["forces"]).max() < 1e-6
        np.testing.assert_allclose(fs["stress"], s.stress()["stress"], atol=1e-12, rtol=0)


def test_windows_refuse_what_needs_all_wavefunctions():
    st = dict(cell=util.fcc_primitive(7.67), species=[util.upf("Au_us")], atom_species=[0], frac=np.zeros((1, 3)))
    with pytest.raises(LoupDFTError, match="k_window"):
        System(ecut=12.5, ecut_rho=100.0, kmesh=(2, 2, 2), k_window=2, xc="lda_pz", **st)
