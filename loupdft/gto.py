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
