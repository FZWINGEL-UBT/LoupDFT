"""The dielectric model of the mixing preconditioner (Herbst and Levitt's second term; Resta's model in DFTK's
form): its GMRES solve against a NumPy application of the operator, alone and with the LDOS term, the uniform
model's diagonal step, and the SCF steps of an insulating slab."""

import numpy as np
import pytest

from loupdft.pyref import basis as rb
from loupdft.pyref import fields as rf
from loupdft.system import System

import util
from test_g2_fields import hermitian_field

EPS, KTF = 12.0, 1.1


def apply_reference(cell, miller, dims, dloc, lloc, y, eps=EPS, ktf=KTF):
    """(1 - chi0 v_c) y with chi0 V = -D V + D <D V> / <D> + w - L <w> / <L>, w = sqrt(L) K sqrt(L) V,
    K(G) = -(eps - 1) kTF^2 G^2 / (4 pi (kTF^2 + (eps - 1) G^2))."""
    g2 = ((miller @ rb.reciprocal(np.asarray(cell))) ** 2).sum(1)
    v = np.where(g2 > 1e-14, 4 * np.pi * y / np.where(g2 > 1e-14, g2, 1.0), 0.0)
    vr = rf.to_grid(miller, v, dims).real
    t = np.zeros_like(vr)
    if dloc.any():
        t += dloc * (vr - (dloc * vr).sum() / dloc.sum())
    sl = np.sqrt(lloc)
    kd = (eps - 1) * ktf**2 * g2 / (4 * np.pi * (ktf**2 + (eps - 1) * g2))
    w = sl * rf.to_grid(miller, rf.from_grid(sl * vr, miller, dims) * kd, dims).real
    t += w - lloc * w.sum() / lloc.sum()
    return y + rf.from_grid(t, miller, dims)


def solve(s, dloc, lloc, b):
    """The engine's solve and its diagonal step (L = 1, no LDOS); lloc None: L = 1 in the solve."""
    n, ng = s.nfft, s.ng
    lin = np.full(n, -1.0) if lloc is None else np.ascontiguousarray(lloc, dtype=np.float64).ravel()
    inp = np.concatenate([np.ascontiguousarray(dloc, dtype=np.float64).ravel().view(np.uint8), lin.view(np.uint8),
                          b.view(np.uint8)])
    out = s.op("screening_solve", inp, np.complex128, (2 * ng + 1,))
    return out[:ng], int(out[ng].real), out[ng + 1:]


def fields(s, rng):
    miller = s.array("rho_miller", np.int32, (s.ng, 3)).astype(int)
    dims = s.fft_dims
    # a localisation: 1 in a region, 0 in "vacuum", smooth in between
    f = rf.to_grid(miller, hermitian_field(miller, rng, decay=1.0), dims).real
    f = (f - f.mean()) / f.std()
    lloc = 1.0 / (1.0 + np.exp(-3.0 * f))
    lloc[lloc < 0.05] = 0.0
    d = rf.to_grid(miller, hermitian_field(miller, rng, decay=1.0), dims).real
    dloc = np.maximum(d - np.quantile(d, 0.6), 0.0)
    dloc *= 0.2 / dloc.mean()
    return miller, dims, lloc, dloc


@pytest.mark.parametrize("with_ldos", [False, True])
def test_the_dielectric_solve_inverts_its_operator(with_ldos):
    st = util.triclinic_sio()
    with System(ecut=7.0, mix_diel_eps=EPS, mix_diel_ktf=KTF, **st) as s:
        rng = np.random.default_rng(67)
        miller, dims, lloc, dloc = fields(s, rng)
        if not with_ldos:
            dloc = np.zeros_like(dloc)
        b = hermitian_field(miller, rng, decay=0.3)
        y, its, _ = solve(s, dloc, lloc, b)
        resid = apply_reference(st["cell"], miller, dims, dloc, lloc, y) - b
        assert np.linalg.norm(resid) < 1e-9 * np.linalg.norm(b)
        assert 1 < its < 60
        # screening: the solution is smaller than the right-hand side, and the charge (G = 0) is kept
        assert np.linalg.norm(y) < np.linalg.norm(b)
        g0 = int(np.nonzero((miller == 0).all(1))[0][0])
        assert abs(y[g0] - b[g0]) < 1e-9 * np.linalg.norm(b)


def test_the_uniform_dielectric_is_the_diagonal_step():
    st = util.triclinic_sio()
    with System(ecut=7.0, mix_diel_eps=EPS, mix_diel_ktf=KTF, **st) as s:
        rng = np.random.default_rng(71)
        miller = s.array("rho_miller", np.int32, (s.ng, 3)).astype(int)
        b = hermitian_field(miller, rng, decay=0.3)
        g2 = ((miller @ rb.reciprocal(np.asarray(st["cell"]))) ** 2).sum(1)
        em1, k2 = EPS - 1, KTF**2
        expect = np.where(g2 > 1e-14, b * (k2 + em1 * g2) / (EPS * k2 + em1 * g2), b)
        zero = np.zeros(s.nfft)
        y, its, ydiag = solve(s, zero, None, b)
        assert np.allclose(ydiag, expect, rtol=0, atol=1e-14 * np.abs(b).max())
        # the solve with L = 1: its right preconditioner is the exact inverse
        assert its <= 2
        assert np.linalg.norm(y - expect) < 1e-10 * np.linalg.norm(b)
        y1, _, _ = solve(s, zero, np.ones(s.nfft), b)
        assert np.linalg.norm(y1 - expect) < 1e-10 * np.linalg.norm(b)


def hsi111(nbl, vacuum, a=10.26):
    """H-terminated Si(111) 1x1 slab of nbl bilayers, vacuum along z (Bohr)."""
    a_s = a / np.sqrt(2)
    b = a * np.sqrt(3) / 4  # the Si-Si bond
    sites = [(0.0, 0.0), (1 / 3, 1 / 3), (2 / 3, 2 / 3)]
    z, site, atoms = 0.0, 0, []
    for j in range(2 * nbl):
        atoms.append((site, z))
        if j % 2 == 0:  # three tilted bonds within the bilayer
            z += b / 3
            site = (site + 1) % 3
        else:  # the vertical bond to the next bilayer
            z += b
    dsh = 2.83  # Si-H
    allat = [(atoms[0][0], atoms[0][1] - dsh, 1)] + [(s, zz, 0) for s, zz in atoms] + [(atoms[-1][0], atoms[-1][1] + dsh, 1)]
    zmin, zmax = allat[0][1], allat[-1][1]
    c = zmax - zmin + vacuum
    cell = np.array([[a_s, 0, 0], [a_s / 2, a_s * np.sqrt(3) / 2, 0], [0, 0, c]])
    frac = np.array([[sites[s][0], sites[s][1], (zz - zmin + vacuum / 2) / c] for s, zz, _ in allat])
    return dict(cell=cell, species=[util.upf("Si"), util.upf("H")], atom_species=[sp for _, _, sp in allat], frac=frac)


def lif001(layers, vacuum, a=7.6):
    """LiF(001) slab in its 1x1 surface cell, Li and F alternating in each layer."""
    s, d = a / np.sqrt(2), a / 2
    c = (layers - 1) * d + vacuum
    frac = []
    for j in range(layers):
        off = 0.5 * (j % 2)
        frac += [[off, off, (j * d + vacuum / 2) / c], [0.5 - off, 0.5 - off, (j * d + vacuum / 2) / c]]
    return dict(cell=np.diag([s, s, c]), species=[util.upf("Li"), util.upf("F")], atom_species=[0, 1] * layers,
                frac=np.array(frac))


def test_the_automatic_model_converges_an_insulating_slab_in_fewer_steps_to_the_same_energy():
    # measured (leto, 29 Nov 2026, 15 Ha, 6x6x1): 8 bilayers 33-43 steps plain, 20 Kerker, 14 dielectric (eps 12);
    # 16 bilayers no convergence in 80 steps plain, 28 Kerker, 16-19 dielectric
    st = hsi111(8, 20.0)
    out = {}
    for key, kw in (("plain", dict(mix_diel_eps=0)), ("auto", {})):
        with System(ecut=10.0, kmesh=(4, 4, 1), symmetry=True, xc="pbe", **st) as s:
            out[key] = s.scf(scf_etol=1e-9, scf_rtol=1e-7, scf_max_iter=80, **kw)
            assert out[key]["converged"], key
    assert out["plain"]["mix_diel_local"] == -1 and out["plain"]["mix_alpha"] == pytest.approx(0.6)
    assert out["auto"]["mix_diel_local"] == 1 and out["auto"]["mix_alpha"] == pytest.approx(0.9)
    # a gap of about 1 eV: a permittivity like silicon's
    assert 4.0 < out["auto"]["mix_diel_eps"] < 15.0, out["auto"]["mix_diel_eps"]
    assert abs(out["auto"]["energy"] - out["plain"]["energy"]) < 1e-8
    assert out["auto"]["iterations"] <= 0.7 * out["plain"]["iterations"], (out["auto"]["iterations"], out["plain"]["iterations"])


def test_the_automatic_permittivity_follows_the_gap_and_molecules_keep_the_plain_step():
    # an ionic slab: a gap of about 9 eV, eps about 2 (LiF: 1.9)
    with System(ecut=20.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", **lif001(4, 16.0)) as s:
        r = s.scf(scf_max_iter=2)
        assert r["mix_diel_local"] == 1 and 1.2 < r["mix_diel_eps"] < 3.0, r["mix_diel_eps"]
    # a molecule in a long box: vacuum on every axis, no material that spans the cell
    box = 16.0
    frac = 0.5 + np.array([[-0.7, 0, 0], [0.7, 0, 0]]) / box
    with System(ecut=8.0, xc="pbe", cell=box * np.eye(3), species=[util.upf("H")], atom_species=[0, 0], frac=frac) as s:
        r = s.scf(scf_max_iter=1)
        assert r["mix_diel_local"] == -1 and r["mix_diel_eps"] == 0.0 and r["mix_alpha"] == pytest.approx(0.6)
    # a metal keeps its LDOS rule, a bulk insulator its Kerker filter
    with System(ecut=10.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", smearing="gaussian", **hsi111(4, 20.0)) as s:
        r = s.scf(scf_max_iter=1, smearing_width=0.01)
        assert r["mix_diel_local"] == -1


def test_a_kerker_filter_with_the_dielectric_model_is_refused():
    st = util.triclinic_sio()
    with System(ecut=7.0, **st) as s:
        with pytest.raises(RuntimeError, match="Kerker filter and the dielectric model"):
            s.scf(mix_diel_eps=EPS, mix_kerker_q0=0.65, scf_max_iter=2)
