"""Gaussian basis sets for the native molecular engine (PLAN.md section 14).

PySCF parses basis sets and ECPs on the host; the engine takes the shells as flat arrays."""

import numpy as np

# libcint's extra factor of Cartesian s and p functions (CINTcommon_fac_sp)
_COMMON_FAC = {0: 0.282094791773878143, 1: 0.488602511902919921}


def shells_from_mol(mol, prim_offset=0):
    """Shells of a PySCF Mole, general contractions split into one shell per contraction (the AO order is
    PySCF's): (ints (nshell, 3) [l, nprim, prim offset], doubles (nshell, 4) [x, y, z, fac], exps, coefs)."""
    ints, dbls, exps, coefs = [], [], [], []
    off = prim_offset
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        e = mol.bas_exp(ib)
        c = mol._libcint_ctr_coeff(ib)  # (nprim, nctr), radial normalisation included
        xyz = mol.bas_coord(ib)
        for k in range(c.shape[1]):
            ints.append((l, len(e), off))
            dbls.append((*xyz, _COMMON_FAC.get(l, 1.0)))
            exps.extend(e)
            coefs.extend(c[:, k])
            off += len(e)
    return (np.asarray(ints, np.int32).reshape(-1, 3), np.asarray(dbls, float).reshape(-1, 4),
            np.asarray(exps, float), np.asarray(coefs, float))


def _ptr(a, t="d"):
    import ctypes
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double if t == "d" else ctypes.c_int))


class DensityFit:
    """Density-fitted J and K on the GPU over a PySCF orbital basis `mol` and auxiliary basis `auxmol`
    (spherical functions; PySCF's AO order). B = W (Q|mn) with W the pseudo-inverse square root of the metric
    over eigenvalues above `lindep` (PySCF's linear-dependence threshold)."""

    def __init__(self, mol, auxmol, arena_gib=None, lindep=1e-9):
        import ctypes

        from ._lib import check, lib
        self.mol, self.auxmol = mol, auxmol
        si, sd, e, c = shells_from_mol(mol)
        ai, ad, ae, ac = shells_from_mol(auxmol)
        c2s = np.ascontiguousarray(mol.cart2sph_coeff())
        a2s = np.ascontiguousarray(auxmol.cart2sph_coeff())
        self.nao, self.naux = c2s.shape[1], a2s.shape[1]
        if arena_gib is None:
            need = 8.0 * self.naux * self.nao ** 2 * 1.6 + 8.0 * self.naux ** 2 * 3 + 2e8
            arena_gib = need / 2 ** 30
        h = ctypes.c_void_p()
        self._keep = (si, sd, e, c, ai, ad, ae, ac, c2s, a2s)
        check(lib().ldft_gto_create(len(si), _ptr(si, "i"), _ptr(sd), _ptr(e), _ptr(c), _ptr(c2s), self.nao,
                                    len(ai), _ptr(ai, "i"), _ptr(ad), _ptr(ae), _ptr(ac), _ptr(a2s), self.naux,
                                    ctypes.c_double(arena_gib), ctypes.byref(h)))
        self._h = h
        m = np.zeros((self.naux, self.naux))
        check(lib().ldft_gto_metric(self._h, _ptr(m)))
        self.metric = m
        w, v = np.linalg.eigh(m)
        keep = w > lindep
        x = v[:, keep] / np.sqrt(w[keep])
        wfit = np.ascontiguousarray(x @ v[:, keep].T)
        check(lib().ldft_gto_build_df(self._h, _ptr(wfit)))

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            from ._lib import lib
            lib().ldft_gto_free(h)
            self._h = None

    def get_j(self, dm):
        from ._lib import check, lib
        d = np.asfortranarray(dm, float)
        j = np.zeros((self.nao, self.nao), order="F")
        check(lib().ldft_gto_coulomb(self._h, _ptr(d), _ptr(j)))
        return np.ascontiguousarray(j)

    def get_k_factors(self, x, y=None):
        """K of the density X Y^T (Y = X when None)."""
        from ._lib import check, lib
        xf = np.asfortranarray(x, float)
        yf = xf if y is None else np.asfortranarray(y, float)
        k = np.zeros((self.nao, self.nao), order="F")
        check(lib().ldft_gto_exchange(self._h, _ptr(xf), _ptr(yf), xf.shape[1], _ptr(k)))
        return np.ascontiguousarray(k)

    def get_k(self, dm):
        """K of any density matrix (D = D I^T; nao columns)."""
        return self.get_k_factors(dm, np.eye(self.nao))
