"""Analytic nuclear gradients of the native Gaussian engine (PLAN.md section 16).

The exact derivative of the energy NativeRKS / NativeUKS minimises: the one-electron terms (kinetic, nuclear
attraction, ECP, the energy-weighted density against the overlap derivative) and the nuclear repulsion from
PySCF / libcint on the host; the density-fitted J and K (the derivative three-centre integrals by Rys
quadrature and the metric derivative, on the GPU: GtoDf::grad_jk / grad_jk_uks, including range-separated
omega != 0); and the grid XC energy (LDA, GGA, meta-GGA r2SCAN, and short-range functionals) with its points
moving with their atoms and the Becke weights' response (GtoGrid::xc_grad / xc_grad_uks). Hartree / Bohr."""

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


def _one_electron_and_nuc_grad(mol, dm, dme):
    """Host 1e (kinetic, nuclear attraction, ECP), overlap energy-weighted density, and nuclear repulsion gradient."""
    from pyscf import scf
    from pyscf.grad import rhf as rhf_grad

    gobj = rhf_grad.Gradients(scf.RHF(mol))
    hcore_deriv = gobj.hcore_generator(mol)
    s1 = gobj.get_ovlp(mol)
    de = np.zeros((mol.natm, 3), dtype=float)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        de[ia] += np.einsum("xij,ij->x", hcore_deriv(ia), dm)
        de[ia] -= 2.0 * np.einsum("xij,ij->x", s1[:, p0:p1], dme[p0:p1])
    de += rhf_grad.grad_nuc(mol)
    return de


def nuc_grad(mf, timings=None, return_mm=False):
    """dE/dR (natm, 3), Hartree / Bohr, of a converged NativeRKS or NativeUKS (with optional solvent/embedding).
    Supports HF, LDA, PBE, PBE0, r2SCAN, r2SCAN0, r2SCAN50 (and range-separated fits with omega != 0).
    If return_mm is True, returns (g_qm, g_mm) where g_mm is the embedding MM-site gradient (or None)."""
    if len(mf.fit.gpus) > 1 or mf.fit.fit_method != "dense" or mf.k_method == "cosx" or mf.k_local:
        raise NotImplementedError("analytic nuclear gradients require single-GPU dense DF, not COSX or local K")
    if mf.neural_xc_hook is not None:
        raise NotImplementedError("analytic nuclear gradients do not include neural_xc_hook derivatives")

    mol = mf.mol
    t0 = time.perf_counter()
    occ, c, e = mf.mo_occ, mf.mo_coeff, mf.mo_energy
    is_uks = np.asarray(c).ndim == 3
    if is_uks:
        sela, selb = occ[0] > 0, occ[1] > 0
        ca = c[0][:, sela] * np.sqrt(occ[0][sela])
        cb = c[1][:, selb] * np.sqrt(occ[1][selb])
        nao = mol.nao
        dm_a = ca @ ca.T if ca.shape[1] > 0 else np.zeros((nao, nao), dtype=float)
        dm_b = cb @ cb.T if cb.shape[1] > 0 else np.zeros((nao, nao), dtype=float)
        dm = dm_a + dm_b
        dme = (
            ((c[0][:, sela] * (occ[0][sela] * e[0][sela])) @ c[0][:, sela].T if sela.any() else 0.0)
            + ((c[1][:, selb] * (occ[1][selb] * e[1][selb])) @ c[1][:, selb].T if selb.any() else 0.0)
        )
        if np.ndim(dme) == 0:
            dme = np.zeros((nao, nao), dtype=float)
    else:
        sel = occ > 0
        x = c[:, sel] * np.sqrt(occ[sel])
        dm = x @ x.T
        dme = (c[:, sel] * (occ[sel] * e[sel])) @ c[:, sel].T
    de = _one_electron_and_nuc_grad(mol, dm, dme)
    t1 = time.perf_counter()
    ao_atom = _atom_of(mol)
    if is_uks:
        ho, ha = mf.fit.grad_jk_uks(ca, cb, mf.hyb, dm_tot=dm)
    else:
        ho, ha = mf.fit.grad_jk(x, mf.hyb)
    np.add.at(de, ao_atom, ho)
    np.add.at(de, _atom_of(mf.auxmol), ha)
    fit_lr = getattr(mf, "fit_lr", None)
    w_klr = float(getattr(mf, "w_klr", 0.0))
    if fit_lr is not None and w_klr != 0.0:
        if is_uks:
            ho_lr, ha_lr = fit_lr.grad_jk_uks(ca, cb, w_klr, dm_tot=None, j_scale=0.0)
        else:
            ho_lr, ha_lr = fit_lr.grad_jk(x, w_klr, j_scale=0.0)
        np.add.at(de, ao_atom, ho_lr)
        np.add.at(de, _atom_of(getattr(mf, "auxmol_lr", mf.auxmol)), ha_lr)
    t2 = time.perf_counter()
    if mf.kind is not None:
        g = mf.grids
        mf._use_grid(g)
        omega = float(getattr(mf, "omega", 0.0))
        if is_uks:
            exc, gxc = mf.fit.xc_grad_uks(ca, cb, mf.kind, mf.x_scale, mf.c_scale, mol.atom_coords(), ao_atom,
                                          g.atm_idx, g.quadrature_weights, becke_radii_table(g), omega=omega)
        else:
            exc, gxc = mf.fit.xc_grad(x, mf.kind, mf.x_scale, mf.c_scale, mol.atom_coords(), ao_atom, g.atm_idx,
                                      g.quadrature_weights, becke_radii_table(g), omega=omega)
        de += gxc
        mf.exc_grad_grid = exc
    t3 = time.perf_counter()
    g_mm = None
    if getattr(mf, "solvent", None) is not None:
        ts = time.perf_counter()
        g_qm_s, _ = mf.solvent.grad(mf)
        de += np.asarray(g_qm_s, dtype=np.float64)
        if timings is not None:
            timings["grad_solvent"] = time.perf_counter() - ts
    if getattr(mf, "embedding", None) is not None:
        te = time.perf_counter()
        g_qm_e, g_mm = mf.embedding.grad(mf)
        de += np.asarray(g_qm_e, dtype=np.float64)
        mf.grad_mm = g_mm
        if timings is not None:
            timings["grad_embedding"] = time.perf_counter() - te
    t4 = time.perf_counter()
    if timings is not None:
        timings.update(grad_1e=t1 - t0, grad_jk=t2 - t1, grad_xc=t3 - t2, grad=t4 - t0)
    if return_mm:
        return de, g_mm
    return de
