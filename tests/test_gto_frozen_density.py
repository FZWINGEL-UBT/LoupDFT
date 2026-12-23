"""PBE of frozen neighbours on the solver's grid, against PySCF."""
import ctypes

import numpy as np
import pytest
from pyscf import gto
from pyscf.dft import numint

from loupdft._lib import check, lib
from loupdft.gto import _ptr
from loupdft.gto_scf import NativeRKS

SOLUTE = "C 0 0 0; O 1.2 0 0; N -.7 1.13 0; H -.55 -.93 0; H -1.7 1.1 0; H -.25 2.03 0"
WATER = "O 2.9 1.9 .2; H 2.3 1.2 .1; H 3.7 1.5 .4"


@pytest.fixture(scope="module")
def solved():
    mf = NativeRKS(gto.M(atom=SOLUTE, basis="6-31g*", verbose=0), xc="pbe0", grid_level=1)
    mf.kernel()
    return mf


def _vxc(mf, c):
    n, api = c.shape[0], lib()
    v, u, e, ne = np.empty((n, n)), np.empty((3, n, n)), ctypes.c_double(), ctypes.c_double()
    scale = ctypes.c_double(0.75), ctypes.c_double(1.0)
    check(api.ldft_gto_vxc(mf.fit._h, 1, *scale, _ptr(c), _ptr(c), c.shape[1], _ptr(v), ctypes.byref(e),
                           ctypes.byref(ne)))
    check(api.ldft_gto_vxc_giao(mf.fit._h, 1, *scale, _ptr(c), _ptr(c), c.shape[1], _ptr(u)))
    return v, e.value, u


def test_density_values_and_frozen_potential(solved):
    mf, mol, g, api = solved, solved.mol, solved.grids, lib()
    ni, w = numint.NumInt(), g.weights
    ao = ni.eval_ao(mol, g.coords, deriv=1)
    c = np.asfortranarray(np.asarray(mf.mo_coeff)[:, :mol.nelectron // 2])
    values = np.empty((len(w), 4))
    check(api.ldft_gto_density_values(mf.fit._h, _ptr(c), c.shape[1], _ptr(values)))
    rho = ni.eval_rho(mol, ao, 2 * c @ c.T, xctype="GGA")
    assert abs(values.T - rho).max() < 1e-6 * abs(rho).max()

    water = gto.M(atom=WATER, basis="6-31g*", verbose=0)
    frozen = ni.eval_rho(water, ni.eval_ao(water, g.coords, deriv=1), water.RKS(xc="pbe").run().make_rdm1(),
                         xctype="GGA")
    orb = np.asfortranarray(np.sqrt(2.0) * c)
    v0, e0, u0 = _vxc(mf, orb)
    check(api.ldft_gto_set_frozen_density(mf.fit._h, _ptr(np.ascontiguousarray(frozen.T))))
    v1, e1, u1 = _vxc(mf, orb)
    check(api.ldft_gto_set_frozen_density(mf.fit._h, None))
    v2, e2, u2 = _vxc(mf, orb)

    def pbe(r):
        return ni.eval_xc_eff("pbe,pbe", r, deriv=1, xctype="GGA")[:2]

    (et, vt), (ea, va), (eb, _) = pbe(rho + frozen), pbe(rho), pbe(frozen)
    wv = (vt - va) * w
    wv[0] *= 0.5
    ref = np.einsum("xgm,xg,gn->mn", ao, wv, ao[0], optimize=True)
    assert abs(v1 - v0 - ref - ref.T).max() < 1e-7
    assert abs(e1 - e0 - (et * (rho + frozen)[0] - ea * rho[0] - eb * frozen[0]) @ w) < 1e-7
    assert abs(u1 - u0).max() > 1e-4 and abs(u1 + u1.swapaxes(1, 2)).max() < 1e-12
    assert abs(v2 - v0).max() < 1e-12 and e2 == e0 and abs(u2 - u0).max() < 1e-12

    points = np.empty_like(values)
    check(api.ldft_gto_pbe_points(mf.fit._h, ctypes.c_longlong(len(w)), _ptr(np.ascontiguousarray(rho.T)),
                                  _ptr(points)))
    keep = rho[0] > 1e-8
    assert abs(points.T - va)[:, keep].max() < 1e-6 * abs(va[:, keep]).max()


def test_frozen_orbitals_from_another_basis(solved):
    """The one-step route on the device against the density handed over by the host, for two sources in turn."""
    from loupdft.gto_grad import _atom_of

    mf, g, api = solved, solved.grids, lib()
    orb = np.asfortranarray(np.sqrt(2.0) * np.asarray(mf.mo_coeff)[:, :mf.mol.nelectron // 2])
    points = np.ascontiguousarray(np.column_stack([g.coords, g.weights]))
    for basis in ("6-31g*", "sto-3g"):
        water = NativeRKS(gto.M(atom=WATER, basis=basis, verbose=0), xc="pbe0", grid_level=0)
        water.kernel()
        c = np.asfortranarray(np.asarray(water.mo_coeff)[:, :5])
        centres = np.ascontiguousarray(water.mol.atom_coords()[_atom_of(water.mol)])
        check(api.ldft_gto_set_grid(water.fit._h, len(points), _ptr(points), _ptr(centres), ctypes.c_int(0)))
        values = np.empty((len(points), 4))
        check(api.ldft_gto_density_values(water.fit._h, _ptr(c), 5, _ptr(values)))
        check(api.ldft_gto_set_frozen_density(mf.fit._h, _ptr(values)))
        v0, e0, u0 = _vxc(mf, orb)
        check(api.ldft_gto_set_frozen_density(mf.fit._h, None))
        check(api.ldft_gto_set_frozen_orbitals(mf.fit._h, water.fit._h, _ptr(c), 5))
        v1, e1, u1 = _vxc(mf, orb)
        check(api.ldft_gto_set_frozen_density(mf.fit._h, None))
        water.close()
        assert abs(v1 - v0).max() < 1e-12 and abs(e1 - e0) < 1e-11 and abs(u1 - u0).max() < 1e-12


def test_projected_field_with_external_fit(solved):
    """An RI potential in the projected J/K field pass equals its own J pass."""
    fit, mol = solved.fit, solved.mol
    co = np.asarray(solved.mo_coeff)[:, :mol.nelectron // 2]
    dm = 2 * co @ co.T
    c = np.random.default_rng(1).normal(size=fit.naux_raw) * 1e-2
    plain, both = fit._giao_jk_project(co, dm, 0.25), fit._giao_jk_project(co, dm, 0.25, c)
    alone = fit.giao_jk(None, c_ext_far=c, need_k=False)[0]
    assert abs(alone @ co).max() > 1e-4
    assert abs(both - plain + alone @ co).max() < 1e-10 * max(1.0, abs(plain).max())
