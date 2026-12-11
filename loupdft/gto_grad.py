"""Analytic nuclear gradients of the native Gaussian engine (PLAN.md section 16).

The exact derivative of the energy NativeRKS minimises: the one-electron terms (kinetic, nuclear attraction,
ECP, the energy-weighted density against the overlap derivative) and the nuclear repulsion from PySCF / libcint
on the host; the density-fitted J and K (the derivative three-centre integrals by Rys quadrature and the metric
derivative, on the GPU: GtoDf::grad_jk) and the grid XC energy with its points moving with their atoms and the
Becke weights' response (GtoGrid::xc_grad). Hartree / Bohr."""

import time

import numpy as np


def becke_radii_table(grids):
    """Treutler-Ahlrichs (or Becke) size adjustments a_AB of PySCF's partition (nu = mu + a_AB (1 - mu^2))."""
    from pyscf.dft import gen_grid
    mol = grids.mol
    if grids.becke_scheme is not gen_grid.original_becke:
        raise NotImplementedError("grid response: Becke's original partition only")
    natm = mol.natm
    if callable(grids.radii_adjust) and grids.atomic_radii is not None:
        f = grids.radii_adjust(mol, grids.atomic_radii)
        return np.array([[f(i, j, 0.0) if i != j else 0.0 for j in range(natm)] for i in range(natm)], float)
    return np.zeros((natm, natm))


def _atom_of(mol):
    """Each AO's atom."""
    out = np.empty(mol.nao, np.int32)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        out[p0:p1] = ia
    return out


def nuc_grad(mf, timings=None):
    """dE/dR (natm, 3), Hartree / Bohr, of a converged NativeRKS (its mo_coeff, mo_occ, mo_energy)."""
    from pyscf import scf
    from pyscf.grad import rhf as rhf_grad

    if len(mf.fit.gpus) > 1 or mf.fit.fit_method != "dense" or mf.k_method == "cosx" or mf.k_local:
        raise NotImplementedError("analytic nuclear gradients require single-GPU dense DF, not COSX or local K")
    if mf.neural_xc_hook is not None:
        raise NotImplementedError("analytic nuclear gradients do not include neural_xc_hook derivatives")

    mol = mf.mol
    t0 = time.perf_counter()
    occ, c, e = mf.mo_occ, mf.mo_coeff, mf.mo_energy
    sel = occ > 0
    x = c[:, sel] * np.sqrt(occ[sel])
    dm = x @ x.T
    dme = (c[:, sel] * (occ[sel] * e[sel])) @ c[:, sel].T
    gobj = rhf_grad.Gradients(scf.RHF(mol))
    hcore_deriv = gobj.hcore_generator(mol)
    s1 = gobj.get_ovlp(mol)
    de = np.zeros((mol.natm, 3))
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        de[ia] += np.einsum("xij,ij->x", hcore_deriv(ia), dm)
        de[ia] -= 2.0 * np.einsum("xij,ij->x", s1[:, p0:p1], dme[p0:p1])
    de += rhf_grad.grad_nuc(mol)
    t1 = time.perf_counter()
    ho, ha = mf.fit.grad_jk(x, mf.hyb)
    np.add.at(de, _atom_of(mol), ho)
    np.add.at(de, _atom_of(mf.auxmol), ha)
    t2 = time.perf_counter()
    if mf.kind is not None:
        g = mf.grids
        mf._use_grid(g)
        exc, gxc = mf.fit.xc_grad(x, mf.kind, mf.x_scale, mf.c_scale, mol.atom_coords(), _atom_of(mol), g.atm_idx,
                                  g.quadrature_weights, becke_radii_table(g))
        de += gxc
        mf.exc_grad_grid = exc
    t3 = time.perf_counter()
    if timings is not None:
        timings.update(grad_1e=t1 - t0, grad_jk=t2 - t1, grad_xc=t3 - t2, grad=t3 - t0)
    return de
