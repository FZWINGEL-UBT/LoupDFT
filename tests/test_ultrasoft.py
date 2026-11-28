"""Ultrasoft data sets: augmentation charges, the overlap operator and the screened coupling matrices,
against Quantum ESPRESSO with the same file (Au.pz-rrkjus_aewfc.UPF, shipped with QE: LDA, 11 electrons,
one p and two d projectors, augmentation functions given on the mesh)."""

import numpy as np
import pytest

from loupdft import qe
from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)


def gold(a=7.67, displace=0.0):
    st = dict(cell=util.fcc_primitive(a), species=[util.upf("Au_us")], atom_species=[0], frac=np.zeros((1, 3)))
    if displace:
        st["frac"] = st["frac"] + displace
    return st


def test_the_augmentation_charge_completes_the_electron_count():
    st = gold()
    k, w = util.monkhorst_pack(2, 2, 2)
    with System(ecut=12.5, ecut_rho=100.0, kpts=k, weights=w, xc="lda_pz", nbands=10, smearing="marzari-vanderbilt",
                **st) as s:
        assert s.get_i("ultrasoft") == 1 and s.get_i("real_gamma") == 0
        r = s.scf(smearing_width=0.02, **TIGHT)
        assert r["converged"]
        rho = s.array("rho", np.float64, (s.nfft,))
        nelec = rho.sum() * s.get_d("volume") / s.nfft
        # the wavefunctions are S-orthonormal: soft charge plus augmentation charge is the electron count
        assert abs(nelec - 11.0) < 1e-9
        assert 0.5 < s.get_d("aug_charge") < 11.0
        with pytest.raises(RuntimeError, match="not built yet"):
            s.forces_and_stress()


@pytest.mark.parametrize("name", ["fcc", "fcc_double"])
def test_ultrasoft_gold_matches_quantum_espresso(name):
    st = gold()
    k, w = util.monkhorst_pack(2, 2, 2)
    ecut, ecut_rho, nb, width = 12.5, 150.0, 10, 0.02
    extra = dict(precision="double") if name.endswith("double") else {}
    with System(ecut=ecut, ecut_rho=ecut_rho, kpts=k, weights=w, xc="lda_pz", nbands=nb,
                smearing="marzari-vanderbilt", **extra, **st) as s:
        fft = s.fft_dims
        r = s.scf(smearing_width=width, **TIGHT)
        assert r["converged"]
    ref = qe.run(cell=st["cell"], species=st["species"], atom_species=st["atom_species"], frac=st["frac"], ecut=ecut,
                 ecut_rho=ecut_rho, kpts=k, weights=w, xc="lda_pz", nbnd=nb, fft=fft, forces=False,
                 smearing="marzari-vanderbilt", width=width)
    assert tuple(ref["fft"]) == tuple(fft)
    assert abs(r["energy"] - ref["energy"]) < 1e-7, (r["energy"], ref["energy"], r["energy"] - ref["energy"])
