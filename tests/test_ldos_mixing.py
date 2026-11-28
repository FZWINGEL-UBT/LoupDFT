"""LDOS-preconditioned mixing (Herbst and Levitt): the preconditioner's linear solve against a NumPy
application of the same operator, and its effect on the SCF iteration count of metallic slabs."""

import numpy as np
import pytest

from loupdft.pyref import basis as rb
from loupdft.pyref import fields as rf
from loupdft.system import System

import util
from test_g2_fields import hermitian_field


def apply_reference(cell, miller, dims, dloc, y):
    """(1 - chi0 v_c) y with chi0 V = -D V + D <D V> / <D>."""
    g2 = ((miller @ rb.reciprocal(np.asarray(cell))) ** 2).sum(1)
    v = np.where(g2 > 1e-14, 4 * np.pi * y / np.where(g2 > 1e-14, g2, 1.0), 0.0)
    vr = rf.to_grid(miller, v, dims).real
    mean = (dloc * vr).sum() / dloc.sum()
    return y + rf.from_grid(dloc * (vr - mean), miller, dims)


def li_slab(layers, vacuum, a=6.5):
    """bcc Li (100) slab: one atom per layer, vacuum along z (Bohr)."""
    c = layers * a / 2 + vacuum
    frac = [[0.5 * (j % 2), 0.5 * (j % 2), (j * a / 2 + 0.5 * vacuum) / c] for j in range(layers)]
    return dict(cell=np.diag([a, a, c]), species=[util.upf("Li")], atom_species=[0] * layers, frac=np.array(frac))


def test_the_preconditioner_solve_inverts_the_screening_operator():
    st = util.triclinic_sio()
    with System(ecut=7.0, **st) as s:
        rng = np.random.default_rng(61)
        miller = s.array("rho_miller", np.int32, (s.ng, 3)).astype(int)
        dims = s.fft_dims
        # a local density of states: positive, smooth, with a region where it vanishes ("vacuum")
        d = rf.to_grid(miller, hermitian_field(miller, rng, decay=1.0), dims).real
        dloc = np.maximum(d - np.quantile(d, 0.4), 0.0)
        dloc *= 0.3 / dloc.mean()  # about 20 states per Hartree in this cell
        b = hermitian_field(miller, rng, decay=0.3)
        out = s.op("ldos_solve", np.concatenate([dloc.view(np.uint8), b.view(np.uint8)]), np.complex128, (s.ng + 1,))
        y, its = out[:-1], int(out[-1].real)
        resid = apply_reference(st["cell"], miller, dims, dloc, y) - b
        assert np.linalg.norm(resid) < 1e-9 * np.linalg.norm(b)
        assert 3 < its < 60
        # screening: the solution is smaller than the right-hand side, and the charge (G = 0) is kept
        assert np.linalg.norm(y) < np.linalg.norm(b)
        g0 = int(np.nonzero((miller == 0).all(1))[0][0])
        assert abs(y[g0] - b[g0]) < 1e-9 * np.linalg.norm(b)  # to the tolerance of the solve
        # without a density of states the operator is the identity
        out0 = s.op("ldos_solve", np.concatenate([np.zeros(s.nfft).view(np.uint8), b.view(np.uint8)]), np.complex128,
                    (s.ng + 1,))
        assert np.array_equal(out0[:-1], b) and out0[-1].real == 0


@pytest.mark.parametrize("layers", [8, 14])
def test_ldos_mixing_converges_a_metal_slab_in_fewer_steps_to_the_same_energy(layers):
    # measured (28 Nov 2026): 8 layers 35 plain, 26-29 Kerker (q0 = 0.8), 19-20 LDOS; 14 layers 51, 28, 19
    st = li_slab(layers, 22.0)
    scf = dict(smearing_width=0.01, scf_etol=1e-9, scf_rtol=1e-7, scf_max_iter=150)
    out = {}
    for key, kw in (("plain", dict(mix_ldos=0)), ("kerker", dict(mix_ldos=0, mix_kerker_q0=0.8)), ("ldos", {})):
        with System(ecut=12.0, kmesh=(4, 4, 1), symmetry=True, xc="pbe", smearing="gaussian", **st) as s:
            out[key] = s.scf(**scf, **kw)
            assert out[key]["converged"], key
    for key in ("kerker", "ldos"):
        assert abs(out[key]["energy"] - out["plain"]["energy"]) < 1e-8 * layers, key
    assert out["ldos"]["iterations"] < out["kerker"]["iterations"] < out["plain"]["iterations"]
    assert out["ldos"]["iterations"] <= 24


def test_too_few_bands_with_a_smearing_fail_loudly():
    """Blueprint, silent failures: a metal run with too few bands converges to a wrong energy.

    Measured on the 14-layer slab: with 25 bands (21 doubly occupied in an insulator's count, plus 4) the
    highest band is filled to 0.35 at a k-point and the converged energy is 5.2e-4 Ha above the right one,
    with nothing else amiss. The engine refuses such a result."""
    st = li_slab(14, 22.0)
    scf = dict(smearing_width=0.01, scf_etol=1e-9, scf_rtol=1e-7, scf_max_iter=60)
    with System(ecut=12.0, kmesh=(4, 4, 1), symmetry=True, xc="pbe", smearing="gaussian", **st) as s:
        assert s.get_i("nbands") >= 29  # the default allows for the smearing
        good = s.scf(**scf)
        assert good["converged"] and good["top_occupation"] < 1e-20
    with System(ecut=12.0, kmesh=(4, 4, 1), symmetry=True, xc="pbe", smearing="gaussian", nbands=25, **st) as s:
        with pytest.raises(RuntimeError, match="too few bands"):
            s.scf(**scf)
        # accepted on request: the state it describes is not the ground state (and its SCF is erratic:
        # it need not converge)
        bad = s.scf(max_top_occupation=1.0, **scf)
        assert bad["top_occupation"] > 0.3
        assert bad["energy"] - good["energy"] > 1e-4
