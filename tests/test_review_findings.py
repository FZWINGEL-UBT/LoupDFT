"""Regression tests for the findings of the external review of 28 November 2026 (commit aace513):

1. symmetry on a k-mesh that the crystal's operations do not all keep;
2. build-time parameters passed after the system exists (the ASE calculator dropped the Hubbard U);
3. the band guard and the Fermi level with non-monotonic smearings.
"""

import numpy as np
import pytest
from ase import Atoms
from ase.units import Bohr, Hartree
from scipy import special

from loupdft import hooks
from loupdft.calculator import LoupDFT
from loupdft.system import System, split_params

import util

TIGHT = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=200)


@pytest.mark.parametrize("mesh,shift", [((4, 1, 1), (0, 0, 0)), ((3, 2, 1), (0, 0, 0)), ((2, 2, 1), (1, 1, 0))])
def test_symmetry_on_an_anisotropic_mesh_equals_the_calculation_without(mesh, shift):
    # measured before the fix on (4, 1, 1): 4.2e-5 Ha/atom in the energy and 2.5e-4 Ha/Bohr^3 in the stress,
    # because sums over the mesh were averaged over operations that do not keep it
    st = util.silicon()
    st["frac"] = st["frac"] + np.array([[0.0, 0.0, 0.0], [0.02, 0.02, 0.02]])
    out = {}
    for sym in (False, True):
        with System(ecut=10.0, kmesh=mesh, kshift=shift, symmetry=sym, xc="pbe", nbands=8, precision="double",
                    **st) as s:
            r = s.scf(**TIGHT)
            assert r["converged"]
            out[sym] = (r, s.forces_and_stress(), s.nk, s.get_i("nsym"))
    (r0, f0, nk0, _), (r1, f1, nk1, nsym) = out[False], out[True]
    assert nsym < 6  # fewer than the crystal's operations: only those that keep the mesh
    assert nk1 <= nk0
    assert abs(r1["energy"] - r0["energy"]) < 2e-8
    assert np.abs(f1["forces"] - f0["forces"]).max() < 1e-7
    assert np.abs(f1["stress"] - f0["stress"]).max() < 1e-8
    # the full mesh does carry what averaging over the whole group would erase
    if mesh == (4, 1, 1):
        sig = f0["stress"]
        assert max(np.abs(sig - np.diag(np.diag(sig))).max(), np.ptp(np.diag(sig))) > 1e-5


def test_build_time_parameters_are_refused_once_the_system_exists():
    st = util.silicon()
    with System(ecut=8.0, xc="pbe", nbands=8, **st) as s:
        for key, value in (("precision", "double"), ("xc", "lda_pw"), ("nbands", 12), ("hubbard_u:0", 0.1),
                           ("nspin", 2), ("eigensolver", "davidson")):
            with pytest.raises(RuntimeError, match="fixed when the system is built"):
                s.scf(**{key: value})
        assert s.scf(scf_etol=1e-6, scf_rtol=1e-5)["converged"]
    build, run = split_params({"hubbard_u:1": 0.2, "precision": "double", "scf_etol": 1e-9, "smearing": "gaussian",
                               "smearing_width": 0.01})
    assert set(build) == {"hubbard_u:1", "precision", "smearing"} and set(run) == {"scf_etol", "smearing_width"}


def test_the_ase_calculator_applies_hubbard_parameters_given_in_its_scf_dictionary():
    structure = util.lif(displace=0.03)
    hubbard = {"hubbard_u:1": 0.2, "hubbard_shell:1": "2P"}
    tight = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=160)
    with System(ecut=18.0, nbands=10, xc="pbe_qe", kmesh=(2, 2, 2), symmetry=False, **hubbard, **structure) as s:
        ref = s.scf(**tight)
    atoms = Atoms("LiF", scaled_positions=structure["frac"], cell=structure["cell"] * Bohr, pbc=True)
    atoms.calc = LoupDFT(pseudopotentials=dict(zip(("Li", "F"), structure["species"])), kpts=(2, 2, 2),
                         symmetry=False, ecut=18.0 * Hartree, nbands=10, xc="pbe_qe", scf={**hubbard, **tight})
    energy = atoms.get_potential_energy() / Hartree
    assert ref["e_hubbard"] > 5e-3
    assert abs(atoms.calc.last["e_hubbard"] - ref["e_hubbard"]) < 1e-9
    assert abs(energy - ref["energy"]) < 1e-8


def gaussian_fermi(eps, nelec, width):
    lo, hi = eps.min() - 10 * width, eps.max() + 10 * width
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (2 * 0.5 * special.erfc(-(mid - eps) / width)).sum() < nelec:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_methfessel_paxton_tails_count_in_the_band_guard_and_the_fermi_level_does_not_jump():
    width = 0.01
    # one k-point, two electrons, levels at 0 and 2.5 widths: the upper band is filled to -3.0%
    occ, mu = hooks.occupations(np.array([[0.0, 2.5 * width]]), [1.0], 2.0, "methfessel-paxton", width)
    assert abs(occ.sum() - 2.0) < 1e-12
    # a negative filling of a few per cent of the band's two electrons (-3.5% here; the review measured -3.0%
    # with the Fermi level the old bisection chose): the guard takes its size
    assert -0.09 < occ[0, 1] < -0.04
    # an empty level far above must not move the Fermi level: before the fix it went from 0.866 to 2.20
    # widths when the top level of [0, 3, 4, 20] widths moved to 21
    mus = []
    for top in (20.0, 21.0, 40.0):
        eps = np.array([[0.0, 3.0, 4.0, top]]) * width
        o, m = hooks.occupations(eps, [1.0], 2.0, "methfessel-paxton", width)
        assert abs(o.sum() - 2.0) < 1e-12
        mus.append(m / width)
        # the root next to the Gaussian Fermi level
        assert abs(m - gaussian_fermi(eps.ravel(), 2.0, width)) < 1.5 * width
    assert np.ptp(mus) < 1e-9
    # monotone smearings are untouched: the Gaussian level is the bisection's
    eps = np.array([[0.0, 3.0, 4.0, 20.0]]) * width
    o, m = hooks.occupations(eps, [1.0], 2.0, "gaussian", width)
    assert abs(m - gaussian_fermi(eps.ravel(), 2.0, width)) < 1e-12


def test_the_band_guard_reports_the_size_of_the_filling_under_methfessel_paxton():
    # bcc Li with Methfessel-Paxton smearing and two bands for three electrons
    st = dict(cell=util.bcc_primitive(6.5), species=[util.upf("Li")], atom_species=[0], frac=np.zeros((1, 3)))
    with System(ecut=12.0, kmesh=(3, 3, 3), symmetry=True, xc="pbe", nbands=2, **st) as s:
        scf = dict(smearing="methfessel-paxton", smearing_width=0.05, scf_etol=1e-7, scf_rtol=1e-5, scf_max_iter=80)
        with pytest.raises(RuntimeError, match="too few bands"):
            s.scf(**scf)
        r = s.scf(max_top_occupation=10.0, **scf)  # (parameters stay set: the refusal is tested first)
        assert r["top_occupation"] > 1e-3


def test_the_arena_holds_a_calculation_with_many_k_points():
    # 512 k-points without symmetry failed with "device arena exhausted: need 1268 MiB of 1225 MiB"
    # (28 Nov 2026): the library's batched eigensolver takes about 1.2 MiB of workspace per matrix of a
    # batch, whatever its size. Batches are now solved in chunks of 64, and the estimate counts them.
    st = util.silicon(displace=0.02)
    with System(ecut=15.0, kmesh=(8, 8, 8), symmetry=False, xc="pbe", **st) as s:
        assert s.nk == 512
        r = s.scf(scf_etol=1e-8, scf_rtol=1e-6, scf_max_iter=30)
        assert r["converged"]
        s.forces_and_stress()
        capacity, peak = s.get_d("arena_mb"), s.get_d("arena_high_mb")
        assert peak < 0.9 * capacity, (peak, capacity)
        # what the eigensolver's scratch would have been unchunked: 512 x 1.3 MiB
        assert peak - s.get_d("arena_used_mb") < 300.0
