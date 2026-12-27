"""TenXC v11: two-level GIAO shieldings with the v10 energy model.

v11 adds, for every nucleus alike,

    sigma = sigma_mean-field[large] + sigma_correlation[small].

Both levels use the unmodified v10 energy model, and the small level supplies the
correlation part with its own orbital relaxation. The bases are an empirical choice,
not a converged limit: on hydrogen both parts depend on the basis, and correlation
with pcSseg-1 is closer to pcSseg-3 on average than pcSseg-2 is, but with more scatter.
"""

import functools

import numpy as np

# Basis of hydrogen at the mean-field and correlation levels; other elements use HEAVY at both.
HEAVY, H_LARGE, H_SMALL = "pcSseg-2", "pcSseg-3", "pcSseg-1"


@functools.lru_cache(maxsize=64)
def _cached_atomic_grid(el, rad, ang):
    """Unpartitioned single-atom quadrature nodes and weights (cached per element and order)."""
    from pyscf import dft, gto

    z = gto.charge(el)
    # Minimal dummy basis avoids element coverage limits (e.g. sto-3g ends at Xe) while
    # gen_atomic_grids depends only on the nuclear charge Z and (rad, ang).
    m1 = gto.M(atom=f"{el} 0 0 0", basis={el: [[0, (1.0, 1.0)]]}, spin=z % 2, verbose=0)
    g1 = dft.gen_grid.Grids(m1)
    g1.atom_grid = {el: (rad, ang)}
    g1.prune = dft.gen_grid.nwchem_prune
    xyz, w = g1.gen_atomic_grids(m1, g1.atom_grid, g1.radi_method, g1.level, g1.prune)[el]
    return np.ascontiguousarray(xyz, dtype=np.float64), np.ascontiguousarray(w, dtype=np.float64)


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


def _build_gpu_lean_nmr_grids(mol, fit_j):
    """Hydrogen-lean radial-preserving NMR grid built with GPU Becke partition weights.

    Orders: (18, 74) on H, (30, 86) on Z <= 10, (40, 86) on Z > 10 with NWChem pruning.
    Matches PySCF's CPU Becke weights to machine precision (~1e-16).
    """
    from pyscf import dft, gto

    from ._lib import check, lib
    from .gto import _ptr
    from .gto_grad import becke_radii_table

    g = dft.gen_grid.Grids(mol)
    g.prune = dft.gen_grid.nwchem_prune
    rad = (18, 30, 40)
    ang = (74, 86, 86)
    coords_list, w_list, counts = [], [], []
    atom_coords = np.ascontiguousarray(mol.atom_coords(), dtype=np.float64)
    for i in range(mol.natm):
        s = mol.atom_symbol(i)
        idx = 0 if s == "H" else (1 if gto.charge(s) <= 10 else 2)
        xyz, w = _cached_atomic_grid(s, rad[idx], ang[idx])
        coords_list.append(xyz + atom_coords[i])
        w_list.append(w)
        counts.append(len(w))
    coords = np.vstack(coords_list)
    quad_w = np.concatenate(w_list)
    atm_idx = np.repeat(np.arange(mol.natm, dtype=np.int32), counts)
    n = len(quad_w)
    pts = np.ascontiguousarray(np.column_stack((coords, quad_w)), dtype=np.float64)
    radii = np.asfortranarray(becke_radii_table(g), dtype=np.float64)
    weights = np.empty(n, dtype=np.float64)
    check(lib().ldft_gto_grid_weights(fit_j._h, mol.natm, _ptr(atom_coords), _ptr(radii), n,
                                      _ptr(pts), _ptr(atm_idx, "i"), _ptr(weights)))
    g.coords = np.ascontiguousarray(coords, dtype=np.float64)
    g.weights = np.ascontiguousarray(weights, dtype=np.float64)
    return g


def transfer_density(source, target, occupied):
    """Closed-shell density in ``target`` from occupied orbitals of ``source`` (least squares, orthonormalized)."""
    from pyscf import gto

    s = target.intor_symmetric("int1e_ovlp")
    x = np.linalg.solve(s, gto.intor_cross("int1e_ovlp", target, source) @ occupied)
    w, v = np.linalg.eigh(x.T @ s @ x)
    x = x @ (v / np.sqrt(w))
    return 2.0 * x @ x.T


def _same_geometry(a, b):
    return (a.natm == b.natm
            and [a.atom_symbol(i) for i in range(a.natm)] == [b.atom_symbol(i) for i in range(b.natm)]
            and np.allclose(a.atom_coords(), b.atom_coords(), atol=1e-12, rtol=0.0))


def two_level_shielding(large, small, *, auxbasis="def2-universal-jkfit", grid_level=1, nomega=6, conv_tol=1e-6,
                        conv_tol_grad=1e-4, tol=5e-5, m_tol=3e-4, max_cycle=80, m_max_cycle=40,
                        probes=None, lean_grid=True, gpu_grid=True):
    """Shielding tensors (natm, 3, 3) in ppm and a dict of their parts, from two PySCF molecules of one geometry.

    ``large=None`` takes both parts from ``small`` (the two bases agree, as without hydrogen).
    Both levels share one centred molecular grid (GPU Becke weights when ``lean_grid=True``,
    ``gpu_grid=True`` and ``small.natm <= 128``; CPU PySCF Becke weights otherwise), reuse the
    precomputed common-window fitting matrix across levels, and use fixed tangent-mapped
    Gauss-Legendre quadrature, ``V_lo``/``V_hi`` rank reduction with a ``1e-5`` eigenvalue cutoff,
    FP32 3-center/GIAO/correlated contractions, ``O(N^2 n_occ)`` DIIS, and FP32 SCF on the
    warm-started mean-field level.
    """
    from .tenxc_v7 import TenXCV7

    base_opts = dict(auxbasis=auxbasis, grid_level=grid_level, dyson_grid_level=grid_level,
                     coarse_grid_level=None if lean_grid else 0, nomega=nomega)
    fast_opts = (True, True, 1e-5)

    with TenXCV7.v10(small, fast=True, conv_tol=conv_tol, conv_tol_grad=conv_tol_grad,
                     max_cycle=max_cycle, **base_opts) as tx:
        tx._v11 = True
        tx._nmr_fast_opts = fast_opts
        tx._fast_diis = True
        tx._fixed_gl_quad = True
        tx._cphf_verify = False
        tx._zvec_tol = 5e-4
        if lean_grid:
            if gpu_grid and small.natm <= 128:
                tx._gpu_grid_builder = _build_gpu_lean_nmr_grids
            else:
                tx._grid_builder = _build_lean_nmr_grids
        tx.run_scf_only()
        if not tx.converged:
            raise RuntimeError(f"TenXC v11 SCF did not converge in {tx.result.n_iter} cycles")
        _, correlation = tx.giao_shielding(correlated=True, tol=tol, max_cycle=max_cycle,
                                           include_quad_deriv=False, return_parts=True, probes=probes)
        correlation.update(n_iter=tx.result.n_iter, e_scf=tx.e_scf)
        occupied = tx.result.mo_coeff[:, :small.nelectron // 2].copy()
        shared_grids = tx._scf_grids
        win_pre = None
        if (large is not None and _same_geometry(small, large)
                and getattr(tx.fit_j, "_wfit", None) is not None
                and hasattr(tx.fit_j, "_window_scale")
                and tx.fit_j._in_core_df and not tx.fit_j.direct and not tx.fit_j.work_host):
            win_pre = (tx.fit_j._wfit.copy(), tx.fit_j._window_scale.copy())

    if large is None:
        mean_field = correlation
    else:
        dm0 = transfer_density(small, large, occupied)
        with TenXCV7.v10(large, fast=True, conv_tol=5e-5, conv_tol_grad=5e-4,
                         max_cycle=m_max_cycle, **base_opts) as txm:
            txm._v11 = True
            txm._nmr_fast_opts = fast_opts
            txm._fast_diis = True
            txm._fixed_gl_quad = True
            txm._cphf_verify = False
            txm._fp32_scf_only = True
            txm._shared_grids = shared_grids
            txm._window_pre = win_pre
            txm.run_scf_only(dm0)
            if not txm.converged:
                raise RuntimeError(f"TenXC v11 mean-field SCF did not converge in {txm.result.n_iter} cycles")
            _, mean_field = txm.giao_shielding(correlated=False, tol=m_tol, max_cycle=max_cycle,
                                               include_quad_deriv=False, return_parts=True, probes=probes)
            mean_field.update(n_iter=txm.result.n_iter, e_scf=txm.e_scf)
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
