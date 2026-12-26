"""TenXC v11: two-level GIAO shieldings with the v10 energy model.

v11 adds, for every nucleus alike,

    sigma = sigma_mean-field[large] + sigma_correlation[small].

Both levels use the unmodified v10 energy model, and the small level supplies the
correlation part with its own orbital relaxation. The bases are an empirical choice,
not a converged limit: on hydrogen both parts depend on the basis, and correlation
with pcSseg-1 is closer to pcSseg-3 on average than pcSseg-2 is, but with more scatter.
"""

import numpy as np

# Basis of hydrogen at the mean-field and correlation levels; other elements use HEAVY at both.
HEAVY, H_LARGE, H_SMALL = "pcSseg-2", "pcSseg-3", "pcSseg-1"


def _build_lean_nmr_grids(mol):
    """Hydrogen-lean radial-preserving NMR grid: (18, 74) on H, (30, 86) on Z<=10, (40, 86) on Z>10."""
    from pyscf import dft, gto

    g = dft.gen_grid.Grids(mol)
    rad = (18, 30, 40)
    ang = (74, 86, 86)
    g.atom_grid = {
        s: (rad[0 if s == "H" else (1 if gto.charge(s) <= 10 else 2)],
            ang[0 if s == "H" else (1 if gto.charge(s) <= 10 else 2)])
        for s in {mol.atom_symbol(i) for i in range(mol.natm)}
    }
    g.prune = dft.gen_grid.nwchem_prune
    g.build()
    return g


def transfer_density(source, target, occupied):
    """Closed-shell density in ``target`` from occupied orbitals of ``source`` (least squares, orthonormalized)."""
    from pyscf import gto

    s = target.intor_symmetric("int1e_ovlp")
    x = np.linalg.solve(s, gto.intor_cross("int1e_ovlp", target, source) @ occupied)
    w, v = np.linalg.eigh(x.T @ s @ x)
    x = x @ (v / np.sqrt(w))
    return 2.0 * x @ x.T


def two_level_shielding(large, small, *, auxbasis="def2-universal-jkfit", grid_level=1, nomega=10, conv_tol=1e-6,
                        conv_tol_grad=1e-4, tol=1e-5, max_cycle=80, probes=None, lean_grid=True):
    """Shielding tensors (natm, 3, 3) in ppm and a dict of their parts, from two PySCF molecules of one geometry.

    ``large=None`` takes both parts from ``small`` (the two bases agree, as without hydrogen).
    Both levels share one centred molecular grid and run fast 1-FP64-polish SCF and FP32
    correlated/inner contractions.
    """
    from .tenxc_v7 import TenXCV7

    options = dict(auxbasis=auxbasis, grid_level=grid_level, dyson_grid_level=grid_level,
                   coarse_grid_level=None if lean_grid else 0, nomega=nomega,
                   conv_tol=conv_tol, conv_tol_grad=conv_tol_grad)

    def level(mol, dm0, correlated, shared_grids=None, **changes):
        with TenXCV7.v10(mol, fast=True, **options | changes) as tx:
            tx._v11 = True
            if shared_grids is not None:
                tx._shared_grids = shared_grids
            elif lean_grid:
                tx._grid_builder = _build_lean_nmr_grids
            tx.run_scf_only(dm0)
            if not tx.converged:
                raise RuntimeError(f"TenXC v11 SCF did not converge in {tx.result.n_iter} cycles")
            _, parts = tx.giao_shielding(correlated=correlated, tol=tol, max_cycle=max_cycle, return_parts=True,
                                         probes=probes)
            parts.update(n_iter=tx.result.n_iter, e_scf=tx.e_scf)
            grids = tx._scf_grids if correlated else None
            return parts, tx.result.mo_coeff[:, :mol.nelectron // 2], grids

    correlation, occupied, shared_grids = level(small, None, True)
    if large is None:
        mean_field = correlation
    else:
        mean_field, _, _ = level(large, transfer_density(small, large, occupied), False,
                                 shared_grids=shared_grids, single_switch=2e-4,
                                 conv_tol_grad=0.5 * conv_tol_grad)
    return mean_field["gks"] + correlation["corr"], dict(mean_field=mean_field, correlation=correlation)


def shielding(symbols, positions, *, charge=0, auxbasis="def2-universal-jkfit", probes=None):
    """v11 shielding tensors and parts of a closed-shell molecule; positions in Angstrom."""
    from pyscf import gto
    from .molecular_nmr import _v10_pcsseg_basis

    elems = set(symbols)
    heavy = _v10_pcsseg_basis(HEAVY, elems - {"H"}) if elems - {"H"} else {}
    h_large = _v10_pcsseg_basis(H_LARGE, {"H"}) if "H" in elems else {}
    h_small = _v10_pcsseg_basis(H_SMALL, {"H"}) if "H" in elems else {}

    def load_fallback(name, s):
        import basis_set_exchange as bse
        return gto.basis.parse(bse.get_basis(name, elements=[s], fmt="nwchem", header=False), s, optimize=False)

    def molecule(hydrogen, h_map):
        basis = {s: (h_map[s] if h_map and s in h_map else load_fallback(hydrogen, s)) if s == "H"
                 else (heavy[s] if heavy and s in heavy else load_fallback(HEAVY, s))
                 for s in elems}
        return gto.M(atom=list(zip(symbols, np.asarray(positions, float))), charge=charge, unit="Angstrom", verbose=0,
                     basis=basis)

    return two_level_shielding(molecule(H_LARGE, h_large) if "H" in elems else None, molecule(H_SMALL, h_small),
                               auxbasis=auxbasis, probes=probes)
