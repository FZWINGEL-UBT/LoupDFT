"""Gate G5, part 2: converged SCF free energies against Quantum ESPRESSO 7.6 (pw.x).

Both codes run the same cell, pseudopotential files, cutoff, FFT grid, k-points and band count, without
symmetry. Bound of the gate: 1e-7 Ha per atom. For oracle runs the engine uses the functional variants
that carry QE's constants (the 1992 Perdew-Wang amplitudes: "pbe_qe", "lda_pw_qe").
QE prints energies to 1e-8 Ry, so differences near 5e-9 Ha are its print resolution.
"""

import numpy as np
import pytest

from loupdft import qe

import util
from qe_compare import both, report

pytestmark = [pytest.mark.qe, pytest.mark.skipif(not qe.available(), reason="pw.x not found")]

GATE = 1e-7  # Ha per atom


def li2o():
    return dict(cell=util.fcc_primitive(8.7), species=[util.upf("O"), util.upf("Li")], atom_species=[0, 1, 1],
                frac=np.array([[0, 0, 0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]]))


def sif2():
    return dict(cell=util.fcc_primitive(9.0), species=[util.upf("Si"), util.upf("F")], atom_species=[0, 1, 1],
                frac=np.array([[0, 0, 0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]]))


CASES = {
    # name: (structure, engine xc, QE xc, bands, cutoff / Ha, k-mesh)
    "si_pbe": (lambda: util.silicon(), "pbe_qe", "pbe", 8, 10.0, (2, 2, 2)),
    "si_lda_pz": (lambda: util.silicon(), "lda_pz", "lda_pz", 8, 10.0, (2, 2, 2)),
    "si_lda_pw": (lambda: util.silicon(), "lda_pw_qe", "lda_pw", 8, 10.0, (2, 2, 2)),
    "si_displaced_pbe": (lambda: util.silicon(displace=0.03), "pbe_qe", "pbe", 8, 10.0, (2, 2, 2)),
    "lif_pbe_nlcc": (lambda: util.lif(), "pbe_qe", "pbe", 10, 20.0, (2, 2, 2)),
    "lif_lda_nlcc": (lambda: util.lif(displace=0.02), "lda_pz", "lda_pz", 10, 20.0, (2, 2, 2)),
    "li2o_lda": (li2o, "lda_pz", "lda_pz", 10, 20.0, (2, 2, 2)),
    "sif2_lda_nlcc": (sif2, "lda_pz", "lda_pz", 14, 20.0, (2, 2, 2)),
    "triclinic_sio_pbe": (lambda: util.triclinic_sio(), "pbe_qe", "pbe", 14, 12.0, (2, 2, 1)),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_scf_free_energy_matches_quantum_espresso(name):
    make, xc, qe_xc, nb, ecut, mesh = CASES[name]
    st = make()
    k, w = util.monkhorst_pack(*mesh)
    mine, ref = both(st, ecut, k, w, xc, nb, qe_xc=qe_xc)
    print(report(mine, ref))
    assert mine["converged"] and ref["converged"]
    assert tuple(mine["fft"]) == tuple(ref["fft"])
    nat = mine["natoms"]
    assert abs(mine["energy"] - ref["energy"]) < GATE * nat, report(mine, ref)
    assert abs(mine["e_ewald"] - ref["e_ewald"]) < GATE * nat
    # The other terms are not stationary one by one: the two codes split the same total differently at
    # the 1e-6 level (QE evaluates them on its last input density). They are checked loosely.
    for key in ("e_one", "e_hartree", "e_xc"):
        assert abs(mine[key] - ref[key]) < 1e-5 * nat, (key, report(mine, ref))


def li_bcc():
    return dict(cell=util.bcc_primitive(6.5), species=[util.upf("Li")], atom_species=[0], frac=np.zeros((1, 3)))


def fe_bcc():
    return dict(cell=util.bcc_primitive(5.2), species=[util.upf("Fe")], atom_species=[0], frac=np.zeros((1, 3)))


METALS = {
    # name: (structure, engine xc, QE xc, bands, cutoff / Ha, k-mesh, nspin, smearing, width / Ha, start_mag)
    "li_gaussian": (li_bcc, "pbe_qe", "pbe", 8, 20.0, (4, 4, 4), 1, "gaussian", 0.01, None),
    "li_methfessel_paxton": (li_bcc, "pbe_qe", "pbe", 8, 20.0, (4, 4, 4), 1, "methfessel-paxton", 0.01, None),
    "li_cold": (li_bcc, "pbe_qe", "pbe", 8, 20.0, (4, 4, 4), 1, "marzari-vanderbilt", 0.01, None),
    "li_fermi_dirac": (li_bcc, "pbe_qe", "pbe", 8, 20.0, (4, 4, 4), 1, "fermi-dirac", 0.01, None),
    "fe_spin_lda_pz_cold": (fe_bcc, "lda_pz", "lda_pz", 14, 30.0, (3, 3, 3), 2, "marzari-vanderbilt", 0.01, [0.5]),
    "fe_spin_lda_pw_gaussian": (fe_bcc, "lda_pw_qe", "lda_pw", 14, 30.0, (3, 3, 3), 2, "gaussian", 0.01, [0.5]),
    # the LDA data set with PBE in both codes (a test of the spin-polarised functional, not of the data set):
    # QE's pbec_spin rounds gamma to 0.031091, which pbe_qe's two-spin kernel follows (7.4e-7 Ha off without)
    "fe_spin_pbe_gaussian": (fe_bcc, "pbe_qe", "pbe", 14, 30.0, (3, 3, 3), 2, "gaussian", 0.01, [0.5]),
}


@pytest.mark.parametrize("name", sorted(METALS))
def test_metallic_and_spin_polarised_scf_matches_quantum_espresso(name):
    make, xc, qe_xc, nb, ecut, mesh, nspin, smearing, width, mag = METALS[name]
    st = make()
    k, w = util.monkhorst_pack(*mesh)
    mine, ref = both(st, ecut, k, w, xc, nb, nspin=nspin, smearing=smearing, width=width, start_mag=mag, qe_xc=qe_xc,
                     scf=dict(mix_alpha=0.5))
    print(report(mine, ref))
    assert mine["converged"] and ref["converged"]
    nat = mine["natoms"]
    assert abs(mine["energy"] - ref["energy"]) < GATE * nat, report(mine, ref)
    assert abs(mine["smearing_term"] - ref["smearing_term"]) < GATE * nat
    assert abs(mine["fermi"] * 27.211386245988 - ref["fermi_ev"]) < 2e-4  # QE prints four decimals (eV)
    if nspin == 2:
        assert abs(mine["magnetization"] - ref["magnetization"]) < 6e-3   # QE prints two decimals
        assert mine["magnetization"] > 1.0
