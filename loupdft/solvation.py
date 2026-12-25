"""GPU implicit solvation, polarizable embedding, and external-potential engine for LoupDFT.

Provides native GPU implementations (via ``libloupdft.so`` C ABI in ``include/loupdft_solv.h``) of:
  - Unified 1e external-potential Rys engine (bare & Gaussian-smeared charges, dipoles, fields,
    Hessians / traceless spin-dipole hyperfine tensors, GIAO H^(1,B), QM Pulay gradients,
    O(N_aux N_MM) Lagrange charge-constrained RI far-field, and local Gaussian Pauli walls).
  - ``ImplicitSolvent``: SwIG C-PCM, COSMO, IEF-PCM, SS(V)PE, SMD (IEF-PCM + intrinsic Coulomb radii
    + smooth analytical CDS SASA energy/gradient), and O(N) ddCOSMO / ddPCM.
  - ``Embedding``: static electrostatic embedding (bare/smeared charges + dipoles), Lagrange RI
    far-field splitting, Track 3B variational Thole-damped induced-dipole PE, and Track 3A
    bidirectional external polarizer callback (e.g. MACE-POLAR-1-M).

References:
  - York & Karplus, J. Phys. Chem. A 103, 11060 (1999) (Smooth COSMO / Gaussian surface charges).
  - Lange & Herbert, J. Chem. Phys. 133, 244111 (2010) (SwIG / ISWIG PCM & smooth gradients).
  - Marenich, Cramer, Truhlar, J. Phys. Chem. B 113, 6378 (2009) (SMD universal solvation model).
  - Cances, Maday, Stamm, J. Chem. Phys. 139, 054111 (2013) (ddCOSMO).
  - Lipparini, Stamm, Cances, Maday, Mennucci, J. Chem. Theory Comput. 9, 3637 (2013).
  - Lipparini et al., J. Chem. Phys. 141, 184108 (2014) (ddCOSMO linear-scaling SCF).
  - Stamm, Cances, Lipparini, Maday, J. Chem. Phys. 144, 054101 (2016) (ddPCM).
  - Laio, VandeVondele, Rothlisberger, J. Chem. Phys. 116, 6941 (2002) (smeared QM/MM).
  - Thole, Chem. Phys. 59, 341 (1981); van Duijnen & Swart, J. Phys. Chem. A 102, 2399 (1998).
  - Olsen, Aidas, Kongsted, J. Chem. Theory Comput. 6, 3721 (2010) (Polarizable Embedding).
"""

from __future__ import annotations

import ctypes
import math
import re
import weakref
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
from scipy.special import erf

from ._lib import check, lib
from .gto import shells_from_mol

BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
HA_TO_EV = 27.211386245988
HA_TO_KCAL = 627.5094740631
HA_TO_CAL = HA_TO_KCAL * 1000.0
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)

# York & Karplus 1999 / Lange & Herbert 2010 (Table II, JCP 122, 194110 (2005)) Gaussian exponents XI.
_SWIG_XI = {
    6: 4.84566077868,
    14: 4.86458714334,
    26: 4.85478226219,
    38: 4.90105812685,
    50: 4.89250673295,
    86: 4.89741372580,
    110: 4.90101060987,
    146: 4.89825187392,
    170: 4.90685517725,
    194: 4.90337644248,
    302: 4.90498088169,
    350: 4.86879474832,
    434: 4.90567349080,
    590: 4.90624071359,
    770: 4.90656435779,
    974: 4.90685167998,
    1202: 4.90704098216,
    1454: 4.90721023869,
    1730: 4.90733270691,
    2030: 4.90744499142,
    2354: 4.90753082825,
    2702: 4.90760972766,
    3074: 4.90767282394,
    3470: 4.90773141371,
    3890: 4.90777965981,
    4334: 4.90782469526,
    4802: 4.90749125553,
    5294: 4.90762073452,
    5810: 4.90792902522,
}

# SMD solvent descriptor database from Marenich, Cramer, Truhlar 2009 (JPCB 113, 6378) and the
# Minnesota Solvent Descriptor Database: key -> (n, alpha, beta, gamma [cal/mol/A^2], eps, phi, psi).
SOLVENT_DB: dict[str, tuple[float, float, float, float, float, float, float]] = {
    "water": (1.3328, 0.82, 0.35, 103.62, 78.3553, 0.0, 0.0),
    "dimethylsulfoxide": (1.4783, 0.00, 0.88, 61.78, 46.826, 0.0, 0.0),
    "chloroform": (1.4459, 0.15, 0.02, 38.39, 4.7113, 0.0, 0.75),
    "toluene": (1.4961, 0.00, 0.14, 40.20, 2.3741, 0.857, 0.0),
    "acetonitrile": (1.3442, 0.07, 0.32, 41.25, 35.688, 0.0, 0.0),
    "methanol": (1.3288, 0.43, 0.47, 31.77, 32.613, 0.0, 0.0),
    "ethanol": (1.3611, 0.37, 0.48, 31.62, 24.852, 0.0, 0.0),
    "benzene": (1.5011, 0.00, 0.14, 40.62, 2.2706, 1.0, 0.0),
    "tetrahydrofuran": (1.4050, 0.00, 0.48, 39.44, 7.4257, 0.0, 0.0),
    "dichloromethane": (1.4242, 0.10, 0.05, 39.15, 8.93, 0.0, 0.667),
    "acetone": (1.3588, 0.04, 0.49, 33.77, 20.493, 0.0, 0.0),
    "dimethylformamide": (1.4305, 0.00, 0.74, 49.56, 37.219, 0.0, 0.0),
    "diethylether": (1.3526, 0.00, 0.41, 23.96, 4.2400, 0.0, 0.0),
    "hexane": (1.3749, 0.00, 0.00, 25.75, 1.8819, 0.0, 0.0),
    "heptane": (1.3876, 0.00, 0.00, 28.60, 1.9113, 0.0, 0.0),
    "cyclohexane": (1.4266, 0.00, 0.00, 35.48, 2.0165, 0.0, 0.0),
    "14dioxane": (1.4224, 0.00, 0.64, 47.14, 2.2099, 0.0, 0.0),
    "carbontetrachloride": (1.4601, 0.00, 0.00, 38.04, 2.2280, 0.0, 0.80),
    "pyridine": (1.5095, 0.00, 0.52, 52.62, 12.978, 0.833, 0.0),
    "aniline": (1.5863, 0.26, 0.41, 60.62, 6.8882, 0.857, 0.0),
    "nitromethane": (1.3817, 0.06, 0.31, 52.58, 36.562, 0.0, 0.0),
    "chlorobenzene": (1.5241, 0.00, 0.07, 47.48, 5.6968, 0.857, 0.143),
    "aceticacid": (1.3720, 0.61, 0.44, 39.01, 6.2528, 0.0, 0.0),
    "formamide": (1.4472, 0.62, 0.60, 82.08, 108.94, 0.0, 0.0),
    "1octanol": (1.4295, 0.37, 0.48, 39.01, 9.8629, 0.0, 0.0),
    "12dichloroethane": (1.4448, 0.10, 0.11, 45.86, 10.125, 0.0, 0.50),
    "1propanol": (1.3850, 0.37, 0.48, 33.57, 20.524, 0.0, 0.0),
    "2propanol": (1.3776, 0.33, 0.56, 30.13, 19.264, 0.0, 0.0),
    "1butanol": (1.3993, 0.37, 0.48, 35.88, 17.332, 0.0, 0.0),
    "ethylethanoate": (1.3724, 0.00, 0.45, 33.63, 5.9867, 0.0, 0.0),
    "benzonitrile": (1.5289, 0.00, 0.33, 55.83, 25.592, 0.75, 0.0),
    "nitrobenzene": (1.5562, 0.00, 0.28, 57.54, 34.809, 0.667, 0.0),
    "carbondisulfide": (1.6319, 0.00, 0.07, 45.45, 2.6105, 0.0, 0.0),
    "222trifluoroethanol": (1.2907, 0.57, 0.25, 42.02, 26.726, 0.0, 0.50),
    "12ethanediol": (1.4318, 0.58, 0.78, 69.07, 40.245, 0.0, 0.50),
    "dimethylacetamide": (1.4384, 0.00, 0.78, 49.00, 37.781, 0.0, 0.0),
}

_SOLVENT_ALIASES = {
    "h2o": "water",
    "d2o": "water",
    "dmso": "dimethylsulfoxide",
    "dmsod6": "dimethylsulfoxide",
    "chcl3": "chloroform",
    "cdcl3": "chloroform",
    "mecn": "acetonitrile",
    "ch3cn": "acetonitrile",
    "meoh": "methanol",
    "etoh": "ethanol",
    "thf": "tetrahydrofuran",
    "dcm": "dichloromethane",
    "ch2cl2": "dichloromethane",
    "dmf": "dimethylformamide",
    "dmfa": "dimethylformamide",
    "nndimethylformamide": "dimethylformamide",
    "dma": "dimethylacetamide",
    "nndimethylacetamide": "dimethylacetamide",
    "ether": "diethylether",
    "et2o": "diethylether",
    "nhexane": "hexane",
    "nheptane": "heptane",
    "dioxane": "14dioxane",
    "ccl4": "carbontetrachloride",
    "octanol": "1octanol",
    "noctanol": "1octanol",
    "dce": "12dichloroethane",
    "ipa": "2propanol",
    "isopropanol": "2propanol",
    "ethylacetate": "ethylethanoate",
    "etoac": "ethylethanoate",
    "cs2": "carbondisulfide",
    "tfe": "222trifluoroethanol",
}


def resolve_solvent(name: str) -> tuple[str, tuple[float, float, float, float, float, float, float]]:
    """Resolve a solvent name/alias (case-, space-, and punctuation-insensitive) to SMD descriptors."""
    key = re.sub(r"[^a-z0-9]", "", name.strip().lower())
    key = _SOLVENT_ALIASES.get(key, key)
    if key in SOLVENT_DB:
        return key, SOLVENT_DB[key]
    # Fallback to PySCF's Minnesota database if installed
    try:
        from pyscf.solvent import _solvent_data
        pname = _solvent_data.resolve_solvent_name(name)
        n, _, a, b, g, eps, phi, psi = _solvent_data.solvent_db[pname]
        return pname.lower(), (float(n), float(a), float(b), float(g), float(eps), float(phi), float(psi))
    except Exception as exc:
        raise ValueError(f"Unknown solvent {name!r}; known solvents include {', '.join(sorted(SOLVENT_DB)[:12])}, ...") from exc


# ========================================================================================================
# ctypes binding to ldft_solv_* (additive, zero edits to loupdft/_lib.py)
# ========================================================================================================

_solv_bound = False


def _solv_lib():
    global _solv_bound
    L = lib()
    if _solv_bound:
        return L
    vp = ctypes.c_void_p
    ip = ctypes.POINTER(ctypes.c_int)
    dp = ctypes.POINTER(ctypes.c_double)
    ci = ctypes.c_int
    cd = ctypes.c_double

    L.ldft_solv_create.argtypes = [
        ci, ip, dp, dp, dp, dp, ip, ci, dp,
        ci, ip, dp, dp, dp, dp, ip, ci, cd, ctypes.POINTER(vp),
    ]
    L.ldft_solv_create.restype = ci
    L.ldft_solv_free.argtypes = [vp]
    L.ldft_solv_free.restype = None

    L.ldft_solv_ext_vmat.argtypes = [vp, ci, dp, dp, dp, dp, dp]
    L.ldft_solv_ext_vmat.restype = ci
    L.ldft_solv_ext_phi_field.argtypes = [vp, dp, ci, dp, dp, dp, dp, dp]
    L.ldft_solv_ext_phi_field.restype = ci
    L.ldft_solv_ext_phi_field_multi.argtypes = [vp, dp, ci, dp, ci, dp, dp, dp, dp]
    L.ldft_solv_ext_phi_field_multi.restype = ci
    L.ldft_solv_ext_giao_h1.argtypes = [vp, ci, dp, dp, dp, dp, dp]
    L.ldft_solv_ext_giao_h1.restype = ci
    L.ldft_solv_ext_grad_qm.argtypes = [vp, dp, ci, dp, dp, dp, dp, ci, dp]
    L.ldft_solv_ext_grad_qm.restype = ci
    L.ldft_solv_ext_vmat_pauli.argtypes = [vp, ci, dp, dp, dp, dp, dp, dp, dp]
    L.ldft_solv_ext_vmat_pauli.restype = ci
    L.ldft_solv_ext_giao_h1_pauli.argtypes = [vp, ci, dp, dp, dp, dp, dp, dp, dp]
    L.ldft_solv_ext_giao_h1_pauli.restype = ci
    L.ldft_solv_ext_grad_qm_pauli.argtypes = [vp, dp, ci, dp, dp, dp, dp, dp, dp, ci, dp]
    L.ldft_solv_ext_grad_qm_pauli.restype = ci
    L.ldft_solv_ext_vmat_sites.argtypes = [vp, ci, dp, dp, dp, dp, dp, dp, dp, dp]
    L.ldft_solv_ext_vmat_sites.restype = ci
    L.ldft_solv_ext_giao_h1_sites.argtypes = [vp, ci, dp, dp, dp, dp, dp, dp, dp, dp]
    L.ldft_solv_ext_giao_h1_sites.restype = ci
    L.ldft_solv_ext_grad_qm_sites.argtypes = [vp, dp, ci, dp, dp, dp, dp, dp, dp, dp, ci, dp]
    L.ldft_solv_ext_grad_qm_sites.restype = ci

    L.ldft_solv_aux_v_from_sites.argtypes = [vp, ci, dp, dp, dp, dp, dp]
    L.ldft_solv_aux_v_from_sites.restype = ci
    L.ldft_solv_aux_phi_field.argtypes = [vp, dp, ci, dp, dp, dp, dp, dp]
    L.ldft_solv_aux_phi_field.restype = ci
    L.ldft_solv_aux_grad_qm.argtypes = [vp, dp, ci, dp, dp, dp, dp, ci, dp]
    L.ldft_solv_aux_grad_qm.restype = ci

    L.ldft_solv_pauli_vmat_giao.argtypes = [vp, ci, dp, dp, dp, dp, dp]
    L.ldft_solv_pauli_vmat_giao.restype = ci
    L.ldft_solv_pauli_grad.argtypes = [vp, dp, ci, dp, dp, dp, ci, dp, dp]
    L.ldft_solv_pauli_grad.restype = ci

    L.ldft_solv_pcm_setup.argtypes = [vp, ci, dp, dp, dp, ci, dp, dp, cd, ci, cd, ci, ip]
    L.ldft_solv_pcm_setup.restype = ci
    L.ldft_solv_pcm_set_sites.argtypes = [vp, ci, dp, dp, dp, dp]
    L.ldft_solv_pcm_set_sites.restype = ci
    L.ldft_solv_pcm_solve.argtypes = [vp, dp, cd, ci, dp, dp, ip, dp]
    L.ldft_solv_pcm_solve.restype = ci
    L.ldft_solv_pcm_giao_h1.argtypes = [vp, dp]
    L.ldft_solv_pcm_giao_h1.restype = ci
    L.ldft_solv_pcm_grad.argtypes = [vp, dp, dp]
    L.ldft_solv_pcm_grad.restype = ci
    L.ldft_solv_pcm_get_state.argtypes = [vp, dp, dp, dp, dp]
    L.ldft_solv_pcm_get_state.restype = ci

    L.ldft_solv_ddcosmo_setup.argtypes = [vp, ci, dp, dp, dp, ci, dp, dp, ci, cd, cd, ci, ip]
    L.ldft_solv_ddcosmo_setup.restype = ci
    L.ldft_solv_ddcosmo_set_grid.argtypes = [vp, ci, dp, dp, ip, dp, dp]
    L.ldft_solv_ddcosmo_set_grid.restype = ci
    L.ldft_solv_ddcosmo_solve.argtypes = [vp, dp, cd, ci, dp, dp, ip, dp]
    L.ldft_solv_ddcosmo_solve.restype = ci
    L.ldft_solv_ddcosmo_giao_h1.argtypes = [vp, dp]
    L.ldft_solv_ddcosmo_giao_h1.restype = ci
    L.ldft_solv_ddcosmo_grad.argtypes = [vp, dp, dp]
    L.ldft_solv_ddcosmo_grad.restype = ci

    L.ldft_solv_pe_setup.argtypes = [vp, ci, dp, dp, dp, dp, ci, cd, ip, ci]
    L.ldft_solv_pe_setup.restype = ci
    L.ldft_solv_pe_solve.argtypes = [vp, dp, cd, ci, dp, dp, ip, dp]
    L.ldft_solv_pe_solve.restype = ci
    L.ldft_solv_pe_grad.argtypes = [vp, dp, dp, dp]
    L.ldft_solv_pe_grad.restype = ci

    L.ldft_solv_proj_setup.argtypes = [vp, ci, ci, ip, dp, dp, dp, ci, dp, dp, dp]
    L.ldft_solv_proj_setup.restype = ci
    L.ldft_solv_proj_eval.argtypes = [vp, dp, dp, dp, dp, dp]
    L.ldft_solv_proj_eval.restype = ci

    _solv_bound = True
    return L


def _check_shape(name, a, shape):
    if a is not None and np.shape(a) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {np.shape(a)}")


def _check_sites(n, charges, dipoles, zetas, pauli_amps=None, pauli_betas=None, zval=None):
    """The native interface gets just one site count for every buffer."""
    _check_shape("charges", charges, (n,))
    _check_shape("dipoles", dipoles, (n, 3))
    _check_shape("zetas", zetas, (n,))
    _check_shape("zval", zval, (n,))
    if (pauli_amps is None) != (pauli_betas is None):
        raise ValueError("pauli_amps and pauli_betas must be supplied together")
    _check_shape("pauli_amps", pauli_amps, (n,))
    _check_shape("pauli_betas", pauli_betas, (n,))


def _dp(arr: Optional[np.ndarray]):
    if arr is None:
        return None
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ip(arr: Optional[np.ndarray]):
    if arr is None:
        return None
    a = np.ascontiguousarray(arr, dtype=np.int32)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _shell_atoms_from_mol(mol) -> np.ndarray:
    """Owning atom index per split shell, matching loupdft.gto.shells_from_mol order."""
    out = []
    for ib in range(mol.nbas):
        atm = int(mol.bas_atom(ib))
        nctr = mol._libcint_ctr_coeff(ib).shape[1]
        out.extend([atm] * nctr)
    return np.asarray(out, dtype=np.int32)


def _c2s_from_mol(mol) -> np.ndarray:
    if mol.cart:
        return np.eye(mol.nao_cart(), dtype=np.float64)
    return np.ascontiguousarray(mol.cart2sph_coeff(normalized="sp"), dtype=np.float64)


def _ao_centers_from_mol(mol) -> np.ndarray:
    coords = mol.atom_coords()
    out = np.empty((mol.nao, 3), dtype=np.float64)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        out[p0:p1] = coords[ia]
    return out


def _dm_total(mf) -> np.ndarray:
    """Return total spin-summed density matrix (nao, nao) for both NativeRKS and NativeUKS."""
    dm = mf.make_rdm1()
    if isinstance(dm, tuple) or (isinstance(dm, np.ndarray) and dm.ndim == 3):
        return np.asarray(dm[0], dtype=np.float64) + np.asarray(dm[1], dtype=np.float64)
    return np.asarray(dm, dtype=np.float64)


def _aux_monopole_integrals(auxmol) -> np.ndarray:
    """Exact analytic monopole integral s_P = int chi_P(r) dr for every spherical/Cartesian auxiliary AO."""
    si, sd, exps, coefs = shells_from_mol(auxmol)
    c2s = _c2s_from_mol(auxmol)
    nc = c2s.shape[0]
    s_cart = np.zeros(nc, dtype=np.float64)
    pos = 0
    for idx in range(len(si)):
        l, nprim, prim = int(si[idx, 0]), int(si[idx, 1]), int(si[idx, 2])
        fac = float(sd[idx, 3])
        if l == 0:
            al = exps[prim : prim + nprim]
            co = coefs[prim : prim + nprim]
            s_cart[pos] = fac * float(np.sum(co * (np.pi / al) ** 1.5))
        elif l % 2 == 0:
            # Higher even-l Cartesian Gaussians (x^(2a) y^(2b) z^(2c)) also have non-zero integrals
            # before spherical contraction; spherical l>0 harmonic integrals vanish identically,
            # while Cartesian bases keep their exact non-zero monopole moments.
            al = exps[prim : prim + nprim]
            co = coefs[prim : prim + nprim]
            rad_base = (np.pi / al) ** 1.5
            m = 0
            for i in range(l, -1, -1):
                for j in range(l - i, -1, -1):
                    k = l - i - j
                    if (i % 2 == 0) and (j % 2 == 0) and (k % 2 == 0):
                        # int x^(2a) exp(-al x^2) dx / sqrt(pi/al) = (2a-1)!! / (2 al)^a
                        def _dfact(n):
                            v = 1.0
                            for t in range(1, n, 2):
                                v *= t
                            return v
                        num = _dfact(i) * _dfact(j) * _dfact(k)
                        p2 = (i + j + k) // 2
                        s_cart[pos + m] = fac * float(np.sum(co * rad_base * num / ((2.0 * al) ** p2)))
                    m += 1
        pos += (l + 1) * (l + 2) // 2
    return c2s.T @ s_cart


# ========================================================================================================
# SolvEngine: Low-level GPU handle wrapper
# ========================================================================================================

class SolvEngine:
    """Thin Python wrapper over an opaque GPU ``ldft_solv*`` handle."""

    def __init__(self, mol, auxmol=None, arena_mib: float = 256.0):
        self.mol = mol
        self.auxmol = auxmol
        self.nao = int(mol.nao)
        self.natm = int(mol.natm)
        self.naux = int(auxmol.nao) if auxmol is not None else 0
        self._h = ctypes.c_void_p()

        si, sd, exps, coefs = shells_from_mol(mol)
        c2s = _c2s_from_mol(mol)
        sa = _shell_atoms_from_mol(mol)
        aoc = _ao_centers_from_mol(mol)

        if auxmol is not None:
            asi, asd, aexps, acoefs = shells_from_mol(auxmol)
            ac2s = _c2s_from_mol(auxmol)
            asa = _shell_atoms_from_mol(auxmol)
            naux_sh = len(asi)
        else:
            asi = asd = aexps = acoefs = ac2s = asa = None
            naux_sh = 0

        L = _solv_lib()
        keep = [
            _ip(si), _dp(sd), _dp(exps), _dp(coefs), _dp(c2s), _ip(sa), _dp(aoc),
            _ip(asi) if asi is not None else (None, None),
            _dp(asd) if asd is not None else (None, None),
            _dp(aexps) if aexps is not None else (None, None),
            _dp(acoefs) if acoefs is not None else (None, None),
            _dp(ac2s) if ac2s is not None else (None, None),
            _ip(asa) if asa is not None else (None, None),
        ]
        check(L.ldft_solv_create(
            len(si), keep[0][1], keep[1][1], keep[2][1], keep[3][1], keep[4][1], keep[5][1],
            self.nao, keep[6][1],
            naux_sh, keep[7][1], keep[8][1], keep[9][1], keep[10][1], keep[11][1], keep[12][1],
            self.naux, ctypes.c_double(arena_mib), ctypes.byref(self._h),
        ))

    def close(self) -> None:
        if getattr(self, "_h", None) and self._h.value:
            _solv_lib().ldft_solv_free(self._h)
            self._h = ctypes.c_void_p()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def ext_vmat(self, coords: np.ndarray, charges: Optional[np.ndarray] = None,
                 dipoles: Optional[np.ndarray] = None, zetas: Optional[np.ndarray] = None,
                 pauli_amps: Optional[np.ndarray] = None, pauli_betas: Optional[np.ndarray] = None,
                 zval: Optional[np.ndarray] = None) -> np.ndarray:
        """V_ext (nao, nao); with ``pauli_amps``/``pauli_betas`` the Gaussian Pauli wall at the same sites is added
        in the same pass over shell pairs (fused kernel). With ``zval`` every site is a bare nucleus +zval plus a
        Gaussian cloud (charges - zval, exponent zetas) carrying the dipole and the wall; charges = total charge."""
        coords = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
        n = len(coords)
        _check_sites(n, charges, dipoles, zetas, pauli_amps, pauli_betas, zval)
        v = np.zeros((self.nao, self.nao), dtype=np.float64)
        if n == 0:
            return v
        kc, pc = _dp(coords)
        kq, pq = _dp(charges) if charges is not None else (None, None)
        kp, pp = _dp(dipoles) if dipoles is not None else (None, None)
        kz, pz = _dp(zetas) if zetas is not None else (None, None)
        kv, pv = _dp(v)
        if zval is not None:
            kzv, pzv = _dp(zval)
            ka, pa = _dp(pauli_amps) if pauli_amps is not None else (None, None)
            kb, pb = _dp(pauli_betas) if pauli_betas is not None else (None, None)
            check(_solv_lib().ldft_solv_ext_vmat_sites(self._h, n, pc, pq, pp, pz, pzv, pa, pb, pv))
        elif pauli_amps is not None:
            ka, pa = _dp(pauli_amps)
            kb, pb = _dp(pauli_betas)
            check(_solv_lib().ldft_solv_ext_vmat_pauli(self._h, n, pc, pq, pp, pz, pa, pb, pv))
        else:
            check(_solv_lib().ldft_solv_ext_vmat(self._h, n, pc, pq, pp, pz, pv))
        return kv

    def ext_phi_field(self, dm: np.ndarray, coords: np.ndarray, zetas: Optional[np.ndarray] = None,
                      need_phi: bool = True, need_field: bool = False, need_hess: bool = False):
        coords = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
        n = len(coords)
        _check_shape("dm", dm, (self.nao, self.nao))
        _check_shape("zetas", zetas, (n,))
        phi = np.zeros(n, dtype=np.float64) if need_phi else None
        ef = np.zeros((n, 3), dtype=np.float64) if need_field else None
        hs = np.zeros((n, 6), dtype=np.float64) if need_hess else None
        if n == 0:
            return phi, ef, hs
        kd, pd = _dp(dm)
        kc, pc = _dp(coords)
        kz, pz = _dp(zetas) if zetas is not None else (None, None)
        kphi, pphi = _dp(phi) if phi is not None else (None, None)
        kef, pef = _dp(ef) if ef is not None else (None, None)
        khs, phs = _dp(hs) if hs is not None else (None, None)
        check(_solv_lib().ldft_solv_ext_phi_field(self._h, pd, n, pc, pz, pphi, pef, phs))
        return kphi, kef, khs

    def ext_phi_field_multi(self, dm: np.ndarray, coords: np.ndarray, zetas: Sequence[float],
                            need_phi: bool = True, need_field: bool = False, need_hess: bool = False):
        """Electronic potential / field / Hessian at ``coords`` for up to 4 uniform probe exponents ``zetas``
        (<= 0: bare 1/r) in one GPU pass. Shapes (S, N), (S, N, 3), (S, N, 6); unrequested outputs are None."""
        coords = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
        n, ns = len(coords), len(zetas)
        _check_shape("dm", dm, (self.nao, self.nao))
        _check_shape("zetas", zetas, (ns,))
        phi = np.zeros((ns, n), dtype=np.float64) if need_phi else None
        ef = np.zeros((ns, n, 3), dtype=np.float64) if need_field else None
        hs = np.zeros((ns, n, 6), dtype=np.float64) if need_hess else None
        if n == 0 or ns == 0:
            return phi, ef, hs
        kd, pd = _dp(np.ascontiguousarray(dm, dtype=np.float64))
        kc, pc = _dp(coords)
        kz, pz = _dp(np.ascontiguousarray(zetas, dtype=np.float64))
        kphi, pphi = _dp(phi) if phi is not None else (None, None)
        kef, pef = _dp(ef) if ef is not None else (None, None)
        khs, phs = _dp(hs) if hs is not None else (None, None)
        check(_solv_lib().ldft_solv_ext_phi_field_multi(self._h, pd, n, pc, ns, pz, pphi, pef, phs))
        return kphi, kef, khs

    def ext_giao_h1(self, coords: np.ndarray, charges: Optional[np.ndarray] = None,
                 dipoles: Optional[np.ndarray] = None, zetas: Optional[np.ndarray] = None,
                 pauli_amps: Optional[np.ndarray] = None, pauli_betas: Optional[np.ndarray] = None,
                 zval: Optional[np.ndarray] = None) -> np.ndarray:
        coords = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
        n = len(coords)
        _check_sites(n, charges, dipoles, zetas, pauli_amps, pauli_betas, zval)
        h1 = np.zeros((3, self.nao, self.nao), dtype=np.float64)
        if n == 0:
            return h1
        kc, pc = _dp(coords)
        kq, pq = _dp(charges) if charges is not None else (None, None)
        kp, pp = _dp(dipoles) if dipoles is not None else (None, None)
        kz, pz = _dp(zetas) if zetas is not None else (None, None)
        kh, ph = _dp(h1)
        if zval is not None:
            kzv, pzv = _dp(zval)
            ka, pa = _dp(pauli_amps) if pauli_amps is not None else (None, None)
            kb, pb = _dp(pauli_betas) if pauli_betas is not None else (None, None)
            check(_solv_lib().ldft_solv_ext_giao_h1_sites(self._h, n, pc, pq, pp, pz, pzv, pa, pb, ph))
        elif pauli_amps is not None:
            ka, pa = _dp(pauli_amps)
            kb, pb = _dp(pauli_betas)
            check(_solv_lib().ldft_solv_ext_giao_h1_pauli(self._h, n, pc, pq, pp, pz, pa, pb, ph))
        else:
            check(_solv_lib().ldft_solv_ext_giao_h1(self._h, n, pc, pq, pp, pz, ph))
        return kh

    def ext_grad_qm(self, dm: np.ndarray, coords: np.ndarray, charges: Optional[np.ndarray] = None,
                    dipoles: Optional[np.ndarray] = None, zetas: Optional[np.ndarray] = None,
                    pauli_amps: Optional[np.ndarray] = None, pauli_betas: Optional[np.ndarray] = None,
                    zval: Optional[np.ndarray] = None) -> np.ndarray:
        coords = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
        n = len(coords)
        _check_sites(n, charges, dipoles, zetas, pauli_amps, pauli_betas, zval)
        _check_shape("dm", dm, (self.nao, self.nao))
        g = np.zeros((self.natm, 3), dtype=np.float64)
        if n == 0:
            return g
        kd, pd = _dp(dm)
        kc, pc = _dp(coords)
        kq, pq = _dp(charges) if charges is not None else (None, None)
        kp, pp = _dp(dipoles) if dipoles is not None else (None, None)
        kz, pz = _dp(zetas) if zetas is not None else (None, None)
        kg, pg = _dp(g)
        if zval is not None:
            kzv, pzv = _dp(zval)
            ka, pa = _dp(pauli_amps) if pauli_amps is not None else (None, None)
            kb, pb = _dp(pauli_betas) if pauli_betas is not None else (None, None)
            check(_solv_lib().ldft_solv_ext_grad_qm_sites(self._h, pd, n, pc, pq, pp, pz, pzv, pa, pb, self.natm, pg))
        elif pauli_amps is not None:
            ka, pa = _dp(pauli_amps)
            kb, pb = _dp(pauli_betas)
            check(_solv_lib().ldft_solv_ext_grad_qm_pauli(self._h, pd, n, pc, pq, pp, pz, pa, pb, self.natm, pg))
        else:
            check(_solv_lib().ldft_solv_ext_grad_qm(self._h, pd, n, pc, pq, pp, pz, self.natm, pg))
        return kg

    def aux_v_from_sites(self, coords: np.ndarray, charges: Optional[np.ndarray] = None,
                         dipoles: Optional[np.ndarray] = None, zetas: Optional[np.ndarray] = None) -> np.ndarray:
        coords = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
        n = len(coords)
        va = np.zeros(self.naux, dtype=np.float64)
        if n == 0:
            return va
        kc, pc = _dp(coords)
        kq, pq = _dp(charges) if charges is not None else (None, None)
        kp, pp = _dp(dipoles) if dipoles is not None else (None, None)
        kz, pz = _dp(zetas) if zetas is not None else (None, None)
        kv, pv = _dp(va)
        check(_solv_lib().ldft_solv_aux_v_from_sites(self._h, n, pc, pq, pp, pz, pv))
        return kv

    def aux_phi_field(self, c_aux: np.ndarray, coords: np.ndarray, zetas: Optional[np.ndarray] = None,
                      need_phi: bool = True, need_field: bool = False, need_hess: bool = False):
        coords = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
        n = len(coords)
        phi = np.zeros(n, dtype=np.float64) if need_phi else None
        ef = np.zeros((n, 3), dtype=np.float64) if need_field else None
        hs = np.zeros((n, 6), dtype=np.float64) if need_hess else None
        if n == 0:
            return phi, ef, hs
        kca, pca = _dp(c_aux)
        kc, pc = _dp(coords)
        kz, pz = _dp(zetas) if zetas is not None else (None, None)
        kphi, pphi = _dp(phi) if phi is not None else (None, None)
        kef, pef = _dp(ef) if ef is not None else (None, None)
        khs, phs = _dp(hs) if hs is not None else (None, None)
        check(_solv_lib().ldft_solv_aux_phi_field(self._h, pca, n, pc, pz, pphi, pef, phs))
        return kphi, kef, khs

    def aux_grad_qm(self, c_aux: np.ndarray, coords: np.ndarray, charges: Optional[np.ndarray] = None,
                    dipoles: Optional[np.ndarray] = None, zetas: Optional[np.ndarray] = None) -> np.ndarray:
        coords = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
        n = len(coords)
        g = np.zeros((self.natm, 3), dtype=np.float64)
        if n == 0:
            return g
        kca, pca = _dp(c_aux)
        kc, pc = _dp(coords)
        kq, pq = _dp(charges) if charges is not None else (None, None)
        kp, pp = _dp(dipoles) if dipoles is not None else (None, None)
        kz, pz = _dp(zetas) if zetas is not None else (None, None)
        kg, pg = _dp(g)
        check(_solv_lib().ldft_solv_aux_grad_qm(self._h, pca, n, pc, pq, pp, pz, self.natm, pg))
        return kg

    def pauli_vmat_giao(self, coords: np.ndarray, amps: np.ndarray, betas: np.ndarray,
                        need_v: bool = True, need_h1: bool = False):
        coords = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
        n = len(coords)
        v = np.zeros((self.nao, self.nao), dtype=np.float64) if need_v else None
        h1 = np.zeros((3, self.nao, self.nao), dtype=np.float64) if need_h1 else None
        if n == 0:
            return v, h1
        kc, pc = _dp(coords)
        ka, pa = _dp(amps)
        kb, pb = _dp(betas)
        kv, pv = _dp(v) if v is not None else (None, None)
        kh, ph = _dp(h1) if h1 is not None else (None, None)
        check(_solv_lib().ldft_solv_pauli_vmat_giao(self._h, n, pc, pa, pb, pv, ph))
        return kv, kh

    def proj_setup(self, tmol, coords: np.ndarray, c_cart: np.ndarray, weights: np.ndarray,
                   centers: np.ndarray) -> None:
        """Frozen orbitals of the molecules at coords (M, natm, 3) Bohr, all with tmol's shells; loupdft_solv.h."""
        nmol = len(coords)
        _check_shape("projector coords", coords, (nmol, tmol.natm, 3))
        if np.ndim(c_cart) != 3:
            raise ValueError("projector c_cart must have shape (nmol, nocc, nao_cart)")
        nocc = c_cart.shape[1]
        _check_shape("projector c_cart", c_cart, (nmol, nocc, tmol.nao_cart()))
        _check_shape("projector weights", weights, (nmol * nocc,))
        _check_shape("projector centers", centers, (nmol * nocc, 3))
        si, sd, exps, coefs = shells_from_mol(tmol)
        sd = np.tile(np.asarray(sd, dtype=np.float64), (nmol, 1, 1))
        sd[:, :, :3] = coords[:, _shell_atoms_from_mol(tmol)]
        args = [_ip(np.tile(si, (nmol, 1))), _dp(sd), _dp(exps), _dp(coefs)]
        orbs = [_dp(c_cart), _dp(weights), _dp(centers)]
        check(_solv_lib().ldft_solv_proj_setup(self._h, nmol, len(si), *(a[1] for a in args), nocc,
                                               *(a[1] for a in orbs)))
        self._proj_norb = nmol * nocc

    def proj_eval(self, dm: Optional[np.ndarray] = None, v=False, h1=False, e=False, grad_ao=False):
        """(v, h1, e, grad_ao) of the frozen-orbital projector, None where not requested."""
        n = self.nao
        _check_shape("projector dm", dm, (n, n))
        if (e or grad_ao) and dm is None:
            raise ValueError("projector energy and gradients require dm")
        out = [np.zeros(s) if want else None for want, s in
               ((v, (n, n)), (h1, (3, n, n)), (e, (self._proj_norb,)), (grad_ao, (n, 3)))]
        keep = [_dp(a) if a is not None else (None, None) for a in [dm] + out]
        check(_solv_lib().ldft_solv_proj_eval(self._h, *(k[1] for k in keep)))
        return tuple(out)

    def pauli_grad(self, dm: np.ndarray, coords: np.ndarray, amps: np.ndarray, betas: np.ndarray,
                   need_qm: bool = True, need_mm: bool = True):
        coords = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
        n = len(coords)
        gq = np.zeros((self.natm, 3), dtype=np.float64) if need_qm else None
        gm = np.zeros((n, 3), dtype=np.float64) if need_mm else None
        if n == 0:
            return gq, gm
        kd, pd = _dp(dm)
        kc, pc = _dp(coords)
        ka, pa = _dp(amps)
        kb, pb = _dp(betas)
        kgq, pgq = _dp(gq) if gq is not None else (None, None)
        kgm, pgm = _dp(gm) if gm is not None else (None, None)
        check(_solv_lib().ldft_solv_pauli_grad(self._h, pd, n, pc, pa, pb, self.natm, pgq, pgm))
        return kgq, kgm

    def pcm_setup(self, atom_coords: np.ndarray, atom_charges: np.ndarray, atom_radii: np.ndarray,
                  leb_xyz: np.ndarray, leb_w: np.ndarray, xi_leb: float, method_id: int, eps: float,
                  swig_mode: int = 0) -> int:
        _check_shape("PCM coordinates", atom_coords, (len(atom_radii), 3))
        _check_shape("PCM charges", atom_charges, (len(atom_radii),))
        _check_shape("PCM Lebedev points", leb_xyz, (len(leb_w), 3))
        kac, pac = _dp(atom_coords)
        kaz, paz = _dp(atom_charges)
        kar, par = _dp(atom_radii)
        klx, plx = _dp(leb_xyz)
        klw, plw = _dp(leb_w)
        npts = ctypes.c_int()
        check(_solv_lib().ldft_solv_pcm_setup(
            self._h, len(atom_radii), pac, paz, par, len(leb_w), plx, plw,
            ctypes.c_double(xi_leb), method_id, ctypes.c_double(eps), swig_mode, ctypes.byref(npts),
        ))
        return int(npts.value)

    def pcm_set_sites(self, coords, charges=None, dipoles=None, zetas=None) -> None:
        """External multipoles that polarize the continuum together with the solute (loupdft_solv.h)."""
        coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
        _check_sites(len(coords), charges, dipoles, zetas)
        keep = [_dp(a) if a is not None else (None, None) for a in (coords, charges, dipoles, zetas)]
        check(_solv_lib().ldft_solv_pcm_set_sites(self._h, len(coords), *(k[1] for k in keep)))

    def pcm_solve(self, dm: np.ndarray, tol: float = 1e-12, max_iter: int = 200):
        kd, pd = _dp(dm)
        v = np.zeros((self.nao, self.nao), dtype=np.float64)
        kv, pv = _dp(v)
        e_out = ctypes.c_double()
        iters = ctypes.c_int()
        res = ctypes.c_double()
        check(_solv_lib().ldft_solv_pcm_solve(
            self._h, pd, ctypes.c_double(tol), max_iter, ctypes.byref(e_out), pv,
            ctypes.byref(iters), ctypes.byref(res),
        ))
        return float(e_out.value), kv, int(iters.value), float(res.value)

    def pcm_giao_h1(self) -> np.ndarray:
        h1 = np.zeros((3, self.nao, self.nao), dtype=np.float64)
        kh, ph = _dp(h1)
        check(_solv_lib().ldft_solv_pcm_giao_h1(self._h, ph))
        return kh

    def pcm_grad(self, dm: np.ndarray) -> np.ndarray:
        kd, pd = _dp(dm)
        g = np.zeros((self.natm, 3), dtype=np.float64)
        kg, pg = _dp(g)
        check(_solv_lib().ldft_solv_pcm_grad(self._h, pd, pg))
        return kg

    def pcm_get_state(self, npts: int):
        q = np.zeros(npts, dtype=np.float64)
        c = np.zeros((npts, 3), dtype=np.float64)
        a = np.zeros(npts, dtype=np.float64)
        phi = np.zeros(npts, dtype=np.float64)
        kq, pq = _dp(q)
        kc, pc = _dp(c)
        ka, pa = _dp(a)
        kp, pp = _dp(phi)
        check(_solv_lib().ldft_solv_pcm_get_state(self._h, pq, pc, pa, pp))
        return kq, kc, ka, kp

    def ddcosmo_setup(self, atom_coords: np.ndarray, atom_charges: np.ndarray, atom_radii: np.ndarray,
                      leb_xyz: np.ndarray, leb_w: np.ndarray, lmax: int, eta: float, eps: float,
                      is_ddpcm: bool) -> int:
        kac, pac = _dp(atom_coords)
        kaz, paz = _dp(atom_charges)
        kar, par = _dp(atom_radii)
        klx, plx = _dp(leb_xyz)
        klw, plw = _dp(leb_w)
        nexp = ctypes.c_int()
        check(_solv_lib().ldft_solv_ddcosmo_setup(
            self._h, len(atom_radii), pac, paz, par, len(leb_w), plx, plw,
            lmax, ctypes.c_double(eta), ctypes.c_double(eps), int(is_ddpcm), ctypes.byref(nexp),
        ))
        return int(nexp.value)

    def ddcosmo_set_grid(self, coords: np.ndarray, weights: np.ndarray, owner: np.ndarray,
                         vol: Optional[np.ndarray] = None, becke_radii_a: Optional[np.ndarray] = None) -> None:
        kc, pc = _dp(coords)
        kw, pw = _dp(weights)
        ko, po = _ip(owner)
        kv, pv = _dp(vol) if vol is not None else (None, None)
        kr, pr = _dp(becke_radii_a) if becke_radii_a is not None else (None, None)
        check(_solv_lib().ldft_solv_ddcosmo_set_grid(self._h, len(weights), pc, pw, po, pv, pr))

    def ddcosmo_solve(self, dm: np.ndarray, tol: float = 1e-11, max_iter: int = 200):
        kd, pd = _dp(dm)
        v = np.zeros((self.nao, self.nao), dtype=np.float64)
        kv, pv = _dp(v)
        e_out = ctypes.c_double()
        iters = ctypes.c_int()
        res = ctypes.c_double()
        check(_solv_lib().ldft_solv_ddcosmo_solve(
            self._h, pd, ctypes.c_double(tol), max_iter, ctypes.byref(e_out), pv,
            ctypes.byref(iters), ctypes.byref(res),
        ))
        return float(e_out.value), kv, int(iters.value), float(res.value)

    def ddcosmo_giao_h1(self) -> np.ndarray:
        h1 = np.zeros((3, self.nao, self.nao), dtype=np.float64)
        kh, ph = _dp(h1)
        check(_solv_lib().ldft_solv_ddcosmo_giao_h1(self._h, ph))
        return kh

    def ddcosmo_grad(self, dm: np.ndarray) -> np.ndarray:
        kd, pd = _dp(dm)
        g = np.zeros((self.natm, 3), dtype=np.float64)
        kg, pg = _dp(g)
        check(_solv_lib().ldft_solv_ddcosmo_grad(self._h, pd, pg))
        return kg

    def pe_setup(self, coords: np.ndarray, charges: Optional[np.ndarray], perm_dipoles: Optional[np.ndarray],
                 alphas_pol: np.ndarray, aniso: bool, thole_a: float = 2.1304,
                 mol_ids: Optional[np.ndarray] = None, damp_perm: bool = True) -> None:
        kc, pc = _dp(coords)
        kq, pq = _dp(charges) if charges is not None else (None, None)
        kp, pp = _dp(perm_dipoles) if perm_dipoles is not None else (None, None)
        ka, pa = _dp(alphas_pol)
        km, pm = _ip(mol_ids) if mol_ids is not None else (None, None)
        check(_solv_lib().ldft_solv_pe_setup(
            self._h, len(coords), pc, pq, pp, pa, int(aniso), ctypes.c_double(thole_a), pm, int(damp_perm),
        ))

    def pe_solve(self, e_qm: np.ndarray, tol: float = 1e-12, max_iter: int = 200):
        ke, pe = _dp(e_qm)
        mu = np.zeros_like(ke)
        kmu, pmu = _dp(mu)
        e_ind = ctypes.c_double()
        iters = ctypes.c_int()
        res = ctypes.c_double()
        check(_solv_lib().ldft_solv_pe_solve(
            self._h, pe, ctypes.c_double(tol), max_iter, ctypes.byref(e_ind), pmu,
            ctypes.byref(iters), ctypes.byref(res),
        ))
        return float(e_ind.value), kmu, int(iters.value), float(res.value)

    def pe_grad(self, e_qm: np.ndarray, hess_qm: np.ndarray) -> np.ndarray:
        ke, pe = _dp(e_qm)
        kh, ph = _dp(hess_qm)
        g = np.zeros_like(ke)
        kg, pg = _dp(g)
        check(_solv_lib().ldft_solv_pe_grad(self._h, pe, ph, pg))
        return kg


# ========================================================================================================
# Exact nuclear electrostatic potential, field, Hessian, and gradients at external sites (smeared or bare)
# ========================================================================================================
# ------------------------------------------------------------------------------------------------------------------
# "Nucleus + electron cloud" embedding sites
# ------------------------------------------------------------------------------------------------------------------

# Valence charge Z_val of the point nucleus.
NC_ZVAL = {"H": 1.0, "C": 4.0, "N": 5.0, "O": 6.0, "F": 7.0, "Na": 1.0, "P": 5.0, "S": 6.0, "Cl": 7.0}
# (n, orbital exponent in bohr^-1): np (Na: 3s), Clementi & Raimondi, JCP 38, 2686 (1963),
# https://doi.org/10.1063/1.1733573. H: STO-3G molecular 1s, Hehre, Stewart & Pople, JCP 51, 2657 (1969).
NC_SLATER = {"H": (1, 1.24), "C": (2, 1.5679), "N": (2, 1.9170), "O": (2, 2.2266), "F": (2, 2.5500),
             "Na": (3, 0.8358), "P": (3, 1.6288), "S": (3, 1.8273), "Cl": (3, 2.0387)}


def nc_cloud_sigma_bohr(symbol: str) -> float:
    """Match 3 sigma^2 to <r^2> of R(r) proportional to r^(n-1) exp(-zeta r).

    The radial probability r^2 |R|^2 is proportional to r^(2n) exp(-2 zeta r),
    so <r^2> = (2n+2)! / ((2n)! (2 zeta)^2).
    """
    n, zeta = NC_SLATER[symbol]
    return math.sqrt((n + 0.5) * (n + 1.0) / 3.0) / zeta


def nucleus_cloud_params(symbols: Sequence[str], zval: Optional[dict] = None,
                         sigma_ang: Optional[dict] = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-site (Z_val, cloud exponent zeta in bohr^-1) for ``Embedding(site_zval=..., alphas=...)``.

    Each site becomes a bare point nucleus +Z_val plus a normalized Gaussian cloud of charge q - Z_val and width
    sigma (exponent zeta = 1 / (sqrt(2) sigma), the ``smearing_sigma`` convention) that carries the site dipole.
    ``zval`` / ``sigma_ang`` override the defaults per element (sigma in Angstrom)."""
    zv, sigma = _cloud_widths(symbols, zval, sigma_ang)
    return zv, 1.0 / (math.sqrt(2.0) * sigma)


def _cloud_widths(symbols, zval=None, sigma_ang=None):
    zv = np.empty(len(symbols), dtype=np.float64)
    sigma = np.empty(len(symbols), dtype=np.float64)
    for i, sym in enumerate(symbols):
        if zval is not None and sym in zval:
            zv[i] = float(zval[sym])
        elif sym in NC_ZVAL:
            zv[i] = NC_ZVAL[sym]
        else:
            raise KeyError(f"nucleus_cloud_params: no Z_val for element {sym!r}; pass zval={{{sym!r}: ...}}")
        if sigma_ang is not None and sym in sigma_ang:
            sig = float(sigma_ang[sym]) * ANG_TO_BOHR
        elif sym in NC_SLATER:
            sig = nc_cloud_sigma_bohr(sym)
        else:
            raise KeyError(f"nucleus_cloud_params: no cloud width for element {sym!r}; pass sigma_ang={{{sym!r}: ...}}")
        if not math.isfinite(sig) or sig <= 0.0:
            raise ValueError(f"cloud width for {sym!r} must be finite and positive")
        sigma[i] = sig
    return zv, sigma


def _erf_kernel_derivs(r: np.ndarray, zeta: np.ndarray):
    """For f(r) = erf(zeta * r) / r (zeta=0 -> 1/r), returns (f, a1, da1_r) where:
        grad_r f(r) = -a1 * r_vec
        d_i d_j f(r) = -a1 * delta_ij - da1_r * r_i r_j.
    Note: for bare 1/r, a1 = 1/r^3, da1_r = -3/r^5, so d_i d_j (1/r) = (3 r_i r_j - r^2 delta_ij) / r^5.
    """
    z = zeta * r
    bare = zeta <= 0.0
    small = (~bare) & (z < 1e-3)
    reg = (~bare) & (~small)

    f = np.zeros_like(r)
    a1 = np.zeros_like(r)
    da1_r = np.zeros_like(r)

    if np.any(bare):
        rb = r[bare]
        inv_r = 1.0 / rb
        inv_r2 = inv_r * inv_r
        f[bare] = inv_r
        a1[bare] = inv_r * inv_r2
        da1_r[bare] = -3.0 * a1[bare] * inv_r2

    if np.any(small):
        zs = z[small]
        zt = zeta[small]
        z2 = zs * zs
        z4 = z2 * z2
        z6 = z4 * z2
        zt3 = zt * zt * zt
        f[small] = 2.0 * _INV_SQRT_PI * zt * (1.0 - z2 / 3.0 + z4 / 10.0 - z6 / 42.0)
        a1[small] = (4.0 / 3.0) * _INV_SQRT_PI * zt3 * (1.0 - 0.6 * z2 + (3.0 / 14.0) * z4 - z6 / 18.0)
        da1_r[small] = 4.0 * _INV_SQRT_PI * zt3 * zt * zt * (-0.4 + (2.0 / 7.0) * z2 - z4 / 9.0)

    if np.any(reg):
        rr = r[reg]
        zr = z[reg]
        zt = zeta[reg]
        inv_r = 1.0 / rr
        inv_r2 = inv_r * inv_r
        ez = np.exp(-zr * zr)
        sv = erf(zr) * inv_r
        g = 2.0 * _INV_SQRT_PI * zt * ez
        a1v = (sv - g) * inv_r2
        f[reg] = sv
        a1[reg] = a1v
        da1_r[reg] = (-3.0 * a1v + 4.0 * _INV_SQRT_PI * (zt ** 3) * ez) * inv_r2

    return f, a1, da1_r


def _nuclear_fields_at_sites(atom_coords: np.ndarray, atom_charges: np.ndarray,
                             sites: np.ndarray, zetas: Optional[np.ndarray] = None,
                             need_hess: bool = False):
    """Nuclear electrostatic potential phi_n (N,), electric field E_n = -grad phi_n (N, 3),
    and optional symmetric Hessian H_n = d_i d_j phi_n (N, 6: xx,xy,xz,yy,yz,zz) at sites (Bohr)."""
    sites = np.asarray(sites, dtype=np.float64).reshape(-1, 3)
    n = len(sites)
    if n == 0:
        return np.zeros(0), np.zeros((0, 3)), (np.zeros((0, 6)) if need_hess else None)
    zt = np.zeros(n, dtype=np.float64) if zetas is None else np.broadcast_to(np.asarray(zetas, float), (n,))
    # d[a, I, :] = R_a - R_I
    d = sites[:, None, :] - atom_coords[None, :, :]
    r = np.linalg.norm(d, axis=-1)
    zmat = np.broadcast_to(zt[:, None], r.shape)
    f, a1, da1_r = _erf_kernel_derivs(r, zmat)

    phi_n = f @ atom_charges
    # grad_{R_a} f(r) = -a1 * d  =>  E_n = -grad phi_n = +sum_I Z_I a1 * (R_a - R_I)
    e_n = np.einsum("ai,aix,i->ax", a1, d, atom_charges)

    h_n = None
    if need_hess:
        # d_i d_j phi_n = sum_I Z_I (-a1 delta_ij - da1_r * d_i d_j)
        s_a1 = a1 @ atom_charges
        zw = -da1_r * atom_charges[None, :]
        h_n = np.zeros((n, 6), dtype=np.float64)
        h_n[:, 0] = -s_a1 + np.einsum("ai,ai,ai->a", zw, d[:, :, 0], d[:, :, 0])
        h_n[:, 1] = np.einsum("ai,ai,ai->a", zw, d[:, :, 0], d[:, :, 1])
        h_n[:, 2] = np.einsum("ai,ai,ai->a", zw, d[:, :, 0], d[:, :, 2])
        h_n[:, 3] = -s_a1 + np.einsum("ai,ai,ai->a", zw, d[:, :, 1], d[:, :, 1])
        h_n[:, 4] = np.einsum("ai,ai,ai->a", zw, d[:, :, 1], d[:, :, 2])
        h_n[:, 5] = -s_a1 + np.einsum("ai,ai,ai->a", zw, d[:, :, 2], d[:, :, 2])
    return phi_n, e_n, h_n


def _nuclear_multipole_grad_qm(atom_coords: np.ndarray, atom_charges: np.ndarray,
                               sites: np.ndarray, charges: Optional[np.ndarray],
                               dipoles: Optional[np.ndarray], zetas: Optional[np.ndarray]) -> np.ndarray:
    """Exact QM nuclear gradient d/dR_I sum_a [q_a phi_nuc(R_a) + p_a . grad_{R_a} phi_nuc(R_a)]."""
    natm = len(atom_coords)
    n = len(sites)
    if n == 0 or (charges is None and dipoles is None):
        return np.zeros((natm, 3), dtype=np.float64)
    zt = np.zeros(n, dtype=np.float64) if zetas is None else np.broadcast_to(np.asarray(zetas, float), (n,))
    d = sites[:, None, :] - atom_coords[None, :, :]  # R_a - R_I
    r = np.linalg.norm(d, axis=-1)
    f, a1, da1_r = _erf_kernel_derivs(r, np.broadcast_to(zt[:, None], r.shape))

    g_qm = np.zeros((natm, 3), dtype=np.float64)
    if charges is not None:
        # d/dR_I [q_a Z_I f(|R_a - R_I|)] = +q_a Z_I a1 * (R_a - R_I)
        g_qm += np.einsum("a,i,ai,aix->ix", charges, atom_charges, a1, d)
    if dipoles is not None:
        # E_dip = sum_{a,I} Z_I p_a . (-a1 * d) = -sum_{a,I} Z_I a1 * (p_a . d)
        # d/dR_I (-a1 * (p_a . d)) = +a1 * p_a + da1_r * (p_a . d) * d
        pd = np.einsum("ax,aix->ai", dipoles, d)
        g_qm += np.einsum("i,ai,ax->ix", atom_charges, a1, dipoles)
        g_qm += np.einsum("i,ai,ai,aix->ix", atom_charges, da1_r, pd, d)
    return g_qm


def eval_spin_dipole_matrix(mol, dm_spin: np.ndarray, atom_coords: Optional[np.ndarray] = None,
                            engine: Optional[SolvEngine] = None) -> np.ndarray:
    """Exact traceless spin-dipole hyperfine tensor T_sd (N, 3, 3) in a.u. on GPU:
        T_{a, ij} = sum_{mu,nu} D_{s, mu, nu} <mu| (3 r_{a,i} r_{a,j} - r_a^2 delta_{ij}) / r_a^5 |nu>.
    Uses ext1e_phi_field Hessian at zeta=0 (where removing the trace cancels the -4pi/3 delta term exactly).
    """
    coords = mol.atom_coords() if atom_coords is None else np.asarray(atom_coords, dtype=np.float64).reshape(-1, 3)
    own = engine is None
    eng = SolvEngine(mol) if own else engine
    try:
        _, _, h6 = eng.ext_phi_field(dm_spin, coords, zetas=None, need_phi=False, need_field=False, need_hess=True)
    finally:
        if own:
            eng.close()
    n = len(coords)
    T = np.zeros((n, 3, 3), dtype=np.float64)
    tr3 = (h6[:, 0] + h6[:, 3] + h6[:, 5]) / 3.0
    T[:, 0, 0] = -(h6[:, 0] - tr3)
    T[:, 1, 1] = -(h6[:, 3] - tr3)
    T[:, 2, 2] = -(h6[:, 5] - tr3)
    T[:, 0, 1] = T[:, 1, 0] = -h6[:, 1]
    T[:, 0, 2] = T[:, 2, 0] = -h6[:, 2]
    T[:, 1, 2] = T[:, 2, 1] = -h6[:, 4]
    return T


def eval_qm_fields(mol, dm_tot: np.ndarray, sites_bohr: np.ndarray, sigmas_bohr: Sequence[float],
                   need_hess: bool = True, engine: Optional[SolvEngine] = None):
    """Evaluate total (nuclear + electronic) Gaussian-convolved QM potential, gradient, and optional Hessian
    at sites_bohr (N, 3) for each Gaussian width sigma_s in sigmas_bohr (zeta_s = 1 / (sqrt(2) * sigma_s),
    or bare 1/r when sigma_s <= 0).

    Returns (phi_s, grad_phi_s, hess_phi_s) in atomic units (Ha/e, Ha/(e*Bohr), Ha/(e*Bohr^2)):
      - phi_s:      (N, S)
      - grad_phi_s: (N, S, 3)  (+grad_{R_a} phi_QM = -E_QM)
      - hess_phi_s: (N, S, 6)  (xx, xy, xz, yy, yz, zz) or None if need_hess=False.
    """
    sites = np.ascontiguousarray(sites_bohr, dtype=np.float64).reshape(-1, 3)
    sigmas = [float(s) for s in sigmas_bohr]
    n, ns = len(sites), len(sigmas)
    phi_all = np.zeros((n, ns), dtype=np.float64)
    grad_all = np.zeros((n, ns, 3), dtype=np.float64)
    hess_all = np.zeros((n, ns, 6), dtype=np.float64) if need_hess else None
    if n == 0:
        return phi_all, grad_all, hess_all

    atom_coords = mol.atom_coords()
    atom_charges = np.asarray(mol.atom_charges(), dtype=np.float64)

    own = engine is None
    eng = SolvEngine(mol) if own else engine
    try:
        # Electronic part: all widths in one GPU pass (up to 4 at a time)
        zw = [1.0 / (math.sqrt(2.0) * sig) if sig > 0.0 else 0.0 for sig in sigmas]
        for w0 in range(0, ns, 4):
            ws = slice(w0, min(ns, w0 + 4))
            phi_e, e_e, h_e = eng.ext_phi_field_multi(dm_tot, sites, zw[ws], need_phi=True, need_field=True,
                                                      need_hess=need_hess)
            phi_all[:, ws] = phi_e.T
            grad_all[:, ws, :] = -e_e.transpose(1, 0, 2)
            if need_hess:
                hess_all[:, ws, :] = h_e.transpose(1, 0, 2)
        for s_idx, sig in enumerate(sigmas):
            zetas = None if sig <= 0.0 else np.full(n, zw[s_idx], dtype=np.float64)
            phi_n, e_n, h_n = _nuclear_fields_at_sites(atom_coords, atom_charges, sites, zetas, need_hess=need_hess)
            phi_all[:, s_idx] += phi_n
            grad_all[:, s_idx, :] -= e_n
            if need_hess:
                hess_all[:, s_idx, :] += h_n
    finally:
        if own:
            eng.close()
    return phi_all, grad_all, hess_all


# ========================================================================================================
# SMD Intrinsic Coulomb Radii & Smooth Analytical CDS SASA Model (Marenich, Cramer, Truhlar 2009)
# ========================================================================================================

# Standard Bondi VDW radii in Angstrom (used for SMD CDS SASA + probe 0.4 A, and modified Bondi for PCM).
_BONDI_ANG = {
    1: 1.20, 2: 1.40, 3: 1.82, 4: 1.53, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 10: 1.54,
    11: 2.27, 12: 1.73, 13: 1.84, 14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75, 18: 1.88,
    19: 2.75, 20: 2.31, 31: 1.87, 32: 2.11, 33: 1.85, 34: 1.90, 35: 1.85, 36: 2.02,
    53: 1.98, 54: 2.16,
}


def smd_coulomb_radii_bohr(atom_charges: Sequence[int], alpha: float) -> np.ndarray:
    """SMD intrinsic Coulomb radii in Bohr (Marenich, Cramer, Truhlar 2009 JPCB 113, 6378 Eq. 16; Br/I SMD18)."""
    from pyscf.data import radii as pyscf_radii
    r_O = 1.52 if alpha >= 0.43 else 1.52 + 1.8 * (0.43 - alpha)
    smd_ang = {
        1: 1.20, 6: 1.85, 7: 1.89, 8: r_O, 9: 1.73,
        14: 2.47, 15: 2.12, 16: 2.49, 17: 2.38, 35: 2.60, 53: 2.74,
    }
    out = np.empty(len(atom_charges), dtype=np.float64)
    for i, z in enumerate(atom_charges):
        zi = int(z)
        if zi in smd_ang:
            out[i] = smd_ang[zi] * ANG_TO_BOHR
        elif zi < len(pyscf_radii.VDW):
            out[i] = float(pyscf_radii.VDW[zi])
        else:
            out[i] = 2.0 * ANG_TO_BOHR
    return out


# Marenich, Cramer, Truhlar 2009 (JPCB 113, 6378, Tables 3–5) atomic surface tension parameters [cal mol^-1 A^-2].
_SMD_WATER_Z = {1: 48.69, 6: 129.74, 9: 38.18, 16: -9.10, 17: 9.82, 35: -8.72}
_SMD_NONAQ_Z = {
    6: (58.10, 48.10, 32.87),
    7: (32.62, 0.0, 0.0),
    8: (-17.56, 193.06, -43.79),
    14: (-18.04, 0.0, 0.0),
    16: (-33.17, 0.0, 0.0),
    17: (-24.31, 0.0, 0.0),
    35: (-35.42, 0.0, 0.0),
}
# Pair terms: (Z_k, Z_kp, r_bar [A], dr [A], power, c_water, c_n, c_alpha, c_beta)
_SMD_PAIR_TERMS = (
    (1, 6, 1.55, 0.30, 1, -60.77, -36.37, 0.0, 0.0),
    (1, 8, 1.55, 0.30, 1, 0.0, -19.39, 0.0, 0.0),
    (6, 6, 1.84, 0.30, 1, -72.95, -62.05, 0.0, 0.0),
    (6, 7, 1.84, 0.30, 2, 0.0, -99.76, 152.20, 0.0),
    (7, 6, 1.225, 0.065, 1, 84.10, 0.0, 0.0, 0.0),
    (8, 6, 1.33, 0.10, 1, 68.69, -15.70, 95.99, 0.0),
    (8, 8, 1.80, 0.30, 1, 0.0, 0.0, 0.0, -128.16),
    (8, 7, 1.50, 0.30, 1, 121.98, 0.0, 0.0, 79.13),
    (8, 15, 2.10, 0.30, 1, 68.85, 0.0, 0.0, 0.0),
)


# Marenich, Cramer, Truhlar 2009 (JPCB 113, 6378, Eq. 11 & Table 5) C-X cutoffs (r_bar [A], dr = 0.30 A)
# for the three-body nitrogen-carbon coordination function T_{N,C}:
#   T_{N,C}(k) = [ sum_{k'=C} t(R_{k,k'}; 1.84, 0.30) * ( sum_{k'' != k, k'} t(R_{k',k''}; rbar_{C,k''}, 0.30) )^2 ]^1.3
_SMD_TNC_CX_RBAR = {
    1: 1.55,
    6: 1.84, 7: 1.84, 8: 1.84, 9: 1.84,
    15: 2.20, 16: 2.20, 17: 2.10, 35: 2.30, 53: 2.60,
}
_SMD_TNC_WATER = -48.22
_SMD_TNC_ALPHA = -41.00


def _swig_sasa_and_grad(coords_ang: np.ndarray, radii_ang: np.ndarray, nleb: int = 590):
    """Smooth SwIG SASA A_k (natm,) [A^2] and exact dA_k/dR_I (natm, natm, 3) [A^2 / A]."""
    from pyscf.dft import gen_grid
    natm = len(radii_ang)
    unit = gen_grid.MakeAngularGrid(nleb)
    uxyz = unit[:, :3]
    uw = unit[:, 3] * (4.0 * np.pi)

    r_sw = radii_ang * np.sqrt(14.0 / nleb)
    ratio = radii_ang / r_sw
    alpha_sw = 0.5 + ratio - np.sqrt(ratio * ratio - 1.0 / 28.0)
    r_in = radii_ang - alpha_sw * r_sw

    areas = np.zeros(natm, dtype=np.float64)
    dA = np.zeros((natm, natm, 3), dtype=np.float64)

    for I in range(natm):
        RI = radii_ang[I]
        pts = coords_ang[I] + RI * uxyz  # (nleb, 3)
        # Distances from all points on sphere I to all atoms J
        diff = pts[:, None, :] - coords_ang[None, :, :]  # (nleb, natm, 3)
        dist = np.linalg.norm(diff, axis=-1)  # (nleb, natm)

        d = (dist - r_in[None, :]) / r_sw[None, :]
        d[:, I] = 1.0
        f = np.ones_like(d)
        df_dr = np.zeros_like(d)
        zero_m = d < 1e-8
        mid_m = (~zero_m) & (d < 1.0)
        f[zero_m] = 0.0
        if np.any(mid_m):
            dm = d[mid_m]
            f[mid_m] = (dm ** 3) * (10.0 - 15.0 * dm + 6.0 * dm * dm)
            df_dr[mid_m] = 30.0 * (dm ** 2) * ((1.0 - dm) ** 2) / np.broadcast_to(r_sw[None, :], d.shape)[mid_m]

        F = np.prod(f, axis=1)  # (nleb,)
        wR2 = uw * (RI * RI)
        areas[I] = float(np.sum(wR2 * F))

        # Exact derivative dA_I / dR_J
        for J in range(natm):
            if J == I:
                continue
            active = df_dr[:, J] != 0.0
            if not np.any(active):
                continue
            # Product of f[:, K] for K != J
            fJ = f[active, J]
            prod_other = np.empty_like(fJ)
            safe = fJ > 1e-6
            prod_other[safe] = F[active][safe] / fJ[safe]
            if np.any(~safe):
                idx_ns = np.where(active)[0][~safe]
                sub = f[idx_ns].copy()
                sub[:, J] = 1.0
                prod_other[~safe] = np.prod(sub, axis=1)
            rJ = np.maximum(dist[active, J], 1e-14)
            coeff = (wR2[active] * prod_other * df_dr[active, J] / rJ)[:, None] * diff[active, J, :]
            g_sum = np.sum(coeff, axis=0)
            dA[I, I] += g_sum
            dA[I, J] -= g_sum
    return areas, dA


def smd_cds_energy_grad(atom_coords_bohr: np.ndarray, atom_charges: Sequence[int],
                        descriptors: tuple[float, float, float, float, float, float, float],
                        is_water: bool, nleb: int = 590) -> tuple[float, np.ndarray]:
    """Exact smooth SMD CDS non-electrostatic energy (Ha) and analytical gradient (natm, 3) (Ha/Bohr).
    Implements Marenich, Cramer, Truhlar 2009 (JPCB 113, 6378, Eqs. 7–15 & Tables 3–5).
    """
    from pyscf.data import radii as pyscf_radii
    n_ref, alpha, beta, gamma, _eps, phi, psi = descriptors
    natm = len(atom_charges)
    zs = np.asarray(atom_charges, dtype=np.int32)
    coords_ang = np.asarray(atom_coords_bohr, dtype=np.float64) * BOHR_TO_ANG

    radii_ang = np.empty(natm, dtype=np.float64)
    for i, z in enumerate(zs):
        zi = int(z)
        if zi in _BONDI_ANG:
            radii_ang[i] = _BONDI_ANG[zi] + 0.4
        elif zi < len(pyscf_radii.VDW):
            radii_ang[i] = float(pyscf_radii.VDW[zi]) * BOHR_TO_ANG + 0.4
        else:
            radii_ang[i] = 2.4

    areas, dA = _swig_sasa_and_grad(coords_ang, radii_ang, nleb=nleb)

    sigma_M = 0.0 if is_water else (0.35 * gamma - 4.19 * (phi ** 2) - 6.68 * (psi ** 2))
    sigma_k = np.full(natm, sigma_M, dtype=np.float64)
    for k in range(natm):
        zk = int(zs[k])
        if is_water:
            sigma_k[k] += _SMD_WATER_Z.get(zk, 0.0)
        elif zk in _SMD_NONAQ_Z:
            cn, ca, cb = _SMD_NONAQ_Z[zk]
            sigma_k[k] += cn * n_ref + ca * alpha + cb * beta

    # Pair coordination sums and exact analytical derivatives d(sigma_k)/dR_I
    diff = coords_ang[:, None, :] - coords_ang[None, :, :]  # (natm, natm, 3)
    dist = np.linalg.norm(diff, axis=-1)
    g_ang = np.einsum("k,kix->ix", sigma_k, dA)

    for zk_t, zkp_t, rbar, dr, pwr, cw, cn, ca, cb in _SMD_PAIR_TERMS:
        coeff = cw if is_water else (cn * n_ref + ca * alpha + cb * beta)
        if coeff == 0.0:
            continue
        rcut = rbar + dr
        for k in range(natm):
            if int(zs[k]) != zk_t:
                continue
            sum_t = 0.0
            dt_list = []
            for kp in range(natm):
                if kp == k or int(zs[kp]) != zkp_t:
                    continue
                r = dist[k, kp]
                if r >= rcut or r < 1e-14:
                    continue
                denom = r - rcut
                tv = math.exp(dr / denom)
                dt_dr = -dr / (denom * denom) * tv
                sum_t += tv
                dt_list.append((kp, dt_dr / r))
            if sum_t == 0.0:
                continue
            if pwr == 1:
                sigma_k[k] += coeff * sum_t
                pref = coeff * areas[k]
            else:
                sigma_k[k] += coeff * (sum_t * sum_t)
                pref = 2.0 * coeff * sum_t * areas[k]
            # Update area-derivative contribution for the added pair sigma_k[k]
            g_ang += (coeff * (sum_t if pwr == 1 else sum_t * sum_t)) * dA[k]
            for kp, dtr in dt_list:
                gv = (pref * dtr) * diff[k, kp]
                g_ang[k] += gv
                g_ang[kp] -= gv

    # Three-body N-C coordination term T_{N,C} (Marenich, Cramer, Truhlar 2009 Eq. 11, Tables 3-5)
    c_tnc = _SMD_TNC_WATER if is_water else (_SMD_TNC_ALPHA * alpha)
    if c_tnc != 0.0:
        rbar_nc, dr_nc = 1.84, 0.30
        rcut_nc = rbar_nc + dr_nc
        for k in range(natm):
            if int(zs[k]) != 7:
                continue
            u_k = 0.0
            c_terms = []
            for kp in range(natm):
                if kp == k or int(zs[kp]) != 6:
                    continue
                r_nc = dist[k, kp]
                if r_nc >= rcut_nc or r_nc < 1e-14:
                    continue
                den_nc = r_nc - rcut_nc
                t_nc = math.exp(dr_nc / den_nc)
                dt_nc_r = (-dr_nc / (den_nc * den_nc) * t_nc) / r_nc

                b_kkp = 0.0
                cx_list = []
                for kpp in range(natm):
                    if kpp == k or kpp == kp:
                        continue
                    rbar_cx = _SMD_TNC_CX_RBAR.get(int(zs[kpp]))
                    if rbar_cx is None:
                        continue
                    rcut_cx = rbar_cx + 0.30
                    r_cx = dist[kp, kpp]
                    if r_cx >= rcut_cx or r_cx < 1e-14:
                        continue
                    den_cx = r_cx - rcut_cx
                    t_cx = math.exp(0.30 / den_cx)
                    dt_cx_r = (-0.30 / (den_cx * den_cx) * t_cx) / r_cx
                    b_kkp += t_cx
                    cx_list.append((kpp, dt_cx_r))
                if b_kkp == 0.0:
                    continue
                u_k += t_nc * (b_kkp * b_kkp)
                c_terms.append((kp, t_nc, dt_nc_r, b_kkp, cx_list))
            if u_k <= 0.0:
                continue
            t_val = u_k ** 1.3
            sigma_k[k] += c_tnc * t_val
            g_ang += (c_tnc * t_val) * dA[k]
            w_k = areas[k] * c_tnc * 1.3 * (u_k ** 0.3)
            for kp, t_nc, dt_nc_r, b_kkp, cx_list in c_terms:
                gv_nc = (w_k * (b_kkp * b_kkp) * dt_nc_r) * diff[k, kp]
                g_ang[k] += gv_nc
                g_ang[kp] -= gv_nc
                w_cx = w_k * t_nc * (2.0 * b_kkp)
                for kpp, dt_cx_r in cx_list:
                    gv_cx = (w_cx * dt_cx_r) * diff[kp, kpp]
                    g_ang[kp] += gv_cx
                    g_ang[kpp] -= gv_cx

    e_cds_ha = float(np.dot(sigma_k, areas)) / HA_TO_CAL
    # Convert dE/dR [cal/mol/A] -> [Ha/Bohr]: divide by HA_TO_CAL, multiply by BOHR_TO_ANG
    g_cds_ha_bohr = g_ang * (BOHR_TO_ANG / HA_TO_CAL)
    return e_cds_ha, g_cds_ha_bohr


# ========================================================================================================
# ImplicitSolvent: SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE / SMD & O(N) ddCOSMO / ddPCM
# ========================================================================================================

class ImplicitSolvent:
    """GPU implicit continuum solvation model implementing the LoupDFT duck-typed solvation protocol.

    Supported methods:
      - ``"cpcm"`` / ``"c-pcm"``: SwIG conductor-like PCM (York & Karplus 1999; Lange & Herbert 2010)
      - ``"cosmo"``: SwIG COSMO (f_eps = (eps - 1) / (eps + 0.5))
      - ``"iefpcm"`` / ``"ief-pcm"``: SwIG integral-equation formalism PCM (GMRES + adjoint)
      - ``"ssvpe"`` / ``"ss(v)pe"``: SwIG symmetric SS(V)PE
      - ``"smd"``: SwIG IEF-PCM with SMD intrinsic Coulomb radii + smooth analytical CDS SASA
      - ``"ddcosmo"``: O(N) domain-decomposition COSMO (Cances et al. 2013; Lipparini et al. 2014)
      - ``"ddpcm"``: O(N) domain-decomposition PCM (Stamm et al. 2016)
    """

    _PCM_METHODS = {"cpcm": 0, "cosmo": 1, "iefpcm": 2, "ssvpe": 3}

    def __init__(self, method: str = "cpcm", solvent: str = "water", eps: Optional[float] = None,
                 radii=None, vdw_scale: Optional[float] = None, r_probe: float = 0.0,
                 lebedev_order: Optional[int] = None, lmax: int = 6, eta: float = 0.1,
                 swig_mode: str = "swig", tol: float = 1e-12, max_iter: int = 200,
                 solvent_descriptors: Optional[Sequence[float]] = None, grid_level: Optional[int] = None,
                 adaptive_tol: bool = False, tol_loose: float = 1e-6, tol_ratio: float = 1e-3,
                 cavity=None, embedding=None):
        """cavity: (centers (n, 3), radii (n,)) in Bohr instead of the solute's own atomic spheres, for a solute
        inside a droplet of embedded solvent: the continuum then starts at the droplet's edge rather than on top of
        the embedded molecules. embedding: the Embedding of that droplet; its current multipoles polarize the
        continuum too. Both for the SwIG PCM methods (not SMD, ddCOSMO, ddPCM), without nuclear gradients. The
        continuum's field does not act back on a polarizer (its molecules see the solute and each other only)."""
        mkey = re.sub(r"[^a-z]", "", method.strip().lower())
        if mkey not in ("cpcm", "cosmo", "iefpcm", "ssvpe", "smd", "ddcosmo", "ddpcm"):
            raise ValueError(f"Unknown implicit solvent method {method!r}")
        self.method = mkey
        if (cavity is not None or embedding is not None) and mkey not in self._PCM_METHODS:
            raise NotImplementedError(f"cavity / embedding are not available for {mkey}")
        self.cavity = None if cavity is None else (np.array(cavity[0], dtype=np.float64).reshape(-1, 3),
                                                   np.array(cavity[1], dtype=np.float64).ravel())
        if self.cavity is not None:
            centers, radii = self.cavity
            _check_shape("cavity radii", radii, (len(centers),))
            if not len(radii) or not np.isfinite(radii).all() or np.any(radii <= 0):
                raise ValueError("cavity radii must be nonempty, finite and positive")
        self.embedding = embedding
        if embedding is not None and embedding.polarizer is not None:
            embedding._coupled_pcm = True
        self.solvent_name, desc = resolve_solvent(solvent) if solvent else ("water", SOLVENT_DB["water"])
        if solvent_descriptors is not None:
            if len(solvent_descriptors) == 8:
                n, _, a, b, g, ep, ph, ps = solvent_descriptors
                desc = (float(n), float(a), float(b), float(g), float(ep), float(ph), float(ps))
            elif len(solvent_descriptors) == 7:
                desc = tuple(float(x) for x in solvent_descriptors)
            else:
                raise ValueError("solvent_descriptors must have 7 or 8 entries")
        self.descriptors = desc
        self.eps = float(desc[4]) if eps is None else float(eps)
        self.radii = radii
        self.vdw_scale = vdw_scale
        self.r_probe = float(r_probe)  # in Angstrom
        self.lebedev_order = lebedev_order
        self.lmax = int(lmax)
        self.eta = float(eta)
        self.swig_mode = 0 if swig_mode.lower() == "swig" else 1
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.grid_level = grid_level
        # Adaptive linear-solver tolerance (off by default): while the SCF runs, solve to
        # clip(tol_ratio * max|D - D_prev|, tol, tol_loose) instead of tol. The first is_final=True call after bind()
        # (end of an SCF, or the reference solve that property/gradient code does before its finite-difference
        # response) switches back to the tight tol for every later call until the next bind().
        self.adaptive_tol = bool(adaptive_tol)
        self.tol_loose = float(tol_loose)
        self.tol_ratio = float(tol_ratio)
        self._adaptive_live = False
        self._dm_prev: Optional[np.ndarray] = None
        self.last_tol = self.tol

        self._mf_ref = None
        self._engine: Optional[SolvEngine] = None
        self._npts = 0
        self.e_cds = 0.0
        self.g_cds: Optional[np.ndarray] = None
        self.e_elec = 0.0
        self.e_tot = 0.0
        self.v: Optional[np.ndarray] = None
        self.last_iters = 0
        self.last_res = 0.0
        self.total_iters = 0  # linear-solver iterations summed since bind()

    def _resolve_radii_bohr(self, mol) -> np.ndarray:
        from pyscf.data import radii as pyscf_radii
        zs = [int(mol.atom_charge(i)) for i in range(mol.natm)]
        # Also allow nuclear Z from element symbol when ECP reduces atom_charge
        from pyscf.data.elements import charge as elem_charge
        z_elem = [int(elem_charge(mol.atom_symbol(i))) for i in range(mol.natm)]

        if isinstance(self.radii, np.ndarray) and self.radii.shape == (mol.natm,):
            return np.asarray(self.radii, dtype=np.float64)
        if isinstance(self.radii, dict):
            out = np.empty(mol.natm, dtype=np.float64)
            for i in range(mol.natm):
                sym = mol.atom_symbol(i)
                if sym in self.radii:
                    out[i] = float(self.radii[sym])
                elif z_elem[i] in self.radii:
                    out[i] = float(self.radii[z_elem[i]])
                else:
                    out[i] = float(pyscf_radii.VDW[z_elem[i]])
            scale = 1.0 if self.vdw_scale is None else float(self.vdw_scale)
            return scale * out + self.r_probe * ANG_TO_BOHR

        if self.method == "smd":
            r = smd_coulomb_radii_bohr(z_elem, alpha=self.descriptors[1])
            scale = 1.0 if self.vdw_scale is None else float(self.vdw_scale)
            return scale * r + self.r_probe * ANG_TO_BOHR

        if self.method in ("ddcosmo", "ddpcm"):
            # Match PySCF ddCOSMO default (1.1 * UFF radii) unless Bondi explicitly requested
            if isinstance(self.radii, str) and self.radii.lower() == "bondi":
                table = pyscf_radii.VDW
                scale = 1.2 if self.vdw_scale is None else float(self.vdw_scale)
            else:
                table = pyscf_radii.UFF
                scale = 1.1 if self.vdw_scale is None else float(self.vdw_scale)
            r = np.asarray([float(table[z]) for z in z_elem], dtype=np.float64)
            return scale * r + self.r_probe * ANG_TO_BOHR

        # Standard SwIG PCM: modified Bondi (H = 1.1 A), default vdw_scale = 1.2
        if isinstance(self.radii, str) and self.radii.lower() == "uff":
            table = pyscf_radii.UFF
            scale = 1.1 if self.vdw_scale is None else float(self.vdw_scale)
        else:
            table = pyscf_radii.VDW.copy()
            table[1] = 1.1 * ANG_TO_BOHR
            scale = 1.2 if self.vdw_scale is None else float(self.vdw_scale)
        r = np.asarray([float(table[z]) for z in z_elem], dtype=np.float64)
        return scale * r + self.r_probe * ANG_TO_BOHR

    @property
    def _mf(self):
        return None if self._mf_ref is None else self._mf_ref()

    def bind(self, mf) -> "ImplicitSolvent":
        from pyscf.dft import gen_grid
        from pyscf.data.elements import charge as elem_charge
        from .gto_grad import becke_radii_table

        self.close()
        self._adaptive_live = self.adaptive_tol
        self._dm_prev = None
        self.total_iters = 0
        try:
            self._mf_ref = weakref.ref(mf)
        except TypeError:
            self._mf_ref = lambda _mf=mf: _mf
        mol = mf.mol
        self._engine = SolvEngine(mol)

        atom_coords = mol.atom_coords()
        atom_charges = np.asarray(mol.atom_charges(), dtype=np.float64)
        atom_radii = self._resolve_radii_bohr(mol) if self.cavity is None else None

        if self.method in ("ddcosmo", "ddpcm"):
            order = 17 if self.lebedev_order is None else int(self.lebedev_order)
            nleb = gen_grid.LEBEDEV_ORDER[order]
            leb = gen_grid.MakeAngularGrid(nleb)
            leb_xyz = np.ascontiguousarray(leb[:, :3], dtype=np.float64)
            leb_w = np.ascontiguousarray(leb[:, 3] * (4.0 * np.pi), dtype=np.float64)
            self._npts = self._engine.ddcosmo_setup(
                atom_coords, atom_charges, atom_radii, leb_xyz, leb_w,
                self.lmax, self.eta, self.eps, is_ddpcm=(self.method == "ddpcm"),
            )
            # Volume integration grid (reuse mf.grids if available and grid_level matches, else build fresh)
            grids = getattr(mf, "grids", None)
            if grids is None or self.grid_level is not None or not hasattr(grids, "atm_idx"):
                grids = gen_grid.Grids(mol)
                grids.level = 3 if self.grid_level is None else int(self.grid_level)
                grids.build(with_non0tab=False)
            # Build owner indices & raw atomic weights if needed (for exact Becke weight gradients)
            if hasattr(grids, "atm_idx") and hasattr(grids, "quadrature_weights"):
                owner = np.asarray(grids.atm_idx, dtype=np.int32)
                vol = np.asarray(grids.quadrature_weights, dtype=np.float64)
                radii_a = becke_radii_table(grids)
            else:
                owner = self._build_atomic_owners(mol, grids)
                vol = None
                radii_a = None
            self._engine.ddcosmo_set_grid(grids.coords, grids.weights, owner, vol=vol, becke_radii_a=radii_a)
            self.e_cds = 0.0
            self.g_cds = None
        else:
            default_order = 41 if self.method == "smd" else 29
            order = default_order if self.lebedev_order is None else int(self.lebedev_order)
            nleb = gen_grid.LEBEDEV_ORDER[order]
            leb = gen_grid.MakeAngularGrid(nleb)
            leb_xyz = np.ascontiguousarray(leb[:, :3], dtype=np.float64)
            leb_w = np.ascontiguousarray(leb[:, 3] * (4.0 * np.pi), dtype=np.float64)
            xi_leb = _SWIG_XI[nleb]
            pcm_id = 2 if self.method == "smd" else self._PCM_METHODS[self.method]
            if self.cavity is not None:   # the nuclei come in through _update_sites
                atom_coords, atom_radii = self.cavity
                atom_charges = np.zeros(len(atom_radii))
            self._npts = self._engine.pcm_setup(
                atom_coords, atom_charges, atom_radii, leb_xyz, leb_w, xi_leb,
                pcm_id, self.eps, self.swig_mode,
            )
            if self.method == "smd":
                z_elem = [int(elem_charge(mol.atom_symbol(i))) for i in range(mol.natm)]
                self.e_cds, self.g_cds = smd_cds_energy_grad(
                    atom_coords, z_elem, self.descriptors,
                    is_water=(self.solvent_name == "water"), nleb=nleb,
                )
            else:
                self.e_cds = 0.0
                self.g_cds = None
        return self

    @staticmethod
    def _build_atomic_owners(mol, grids) -> np.ndarray:
        """Reconstruct per-grid-point owning atom index matching PySCF's atomic grid ordering."""
        atom_grids = grids.gen_atomic_grids(mol)
        owners = []
        for ia in range(mol.natm):
            coords_a, _ = atom_grids[mol.atom_symbol(ia)]
            owners.append(np.full(len(coords_a), ia, dtype=np.int32))
        out = np.concatenate(owners)
        if len(out) == len(grids.weights):
            return out
        # Fallback if pruned/reordered: nearest atom
        d = grids.coords[:, None, :] - mol.atom_coords()[None, :, :]
        return np.argmin(np.sum(d * d, axis=-1), axis=1).astype(np.int32)

    def _solve_tol(self, dm: np.ndarray, is_final: bool) -> float:
        if is_final:
            self._adaptive_live = False
        if not self._adaptive_live:
            return self.tol
        prev = self._dm_prev
        self._dm_prev = dm.copy()
        if prev is None or prev.shape != dm.shape:
            return max(self.tol, self.tol_loose)
        delta = float(np.max(np.abs(dm - prev)))
        if delta == 0.0:  # same density again (e.g. an energy re-evaluation): the last solve's accuracy suffices
            return self.last_tol
        return float(min(max(self.tol_ratio * delta, self.tol), max(self.tol, self.tol_loose)))

    def energy_vmat(self, dm_tot: np.ndarray, is_final: bool = False) -> tuple[float, np.ndarray]:
        if self._engine is None:
            raise RuntimeError("ImplicitSolvent must be bound via bind(mf) before energy_vmat()")
        dm = np.ascontiguousarray(dm_tot, dtype=np.float64)
        tol = self._solve_tol(dm, is_final)
        self.last_tol = tol
        if self.embedding is not None and self.embedding.polarizer is not None:
            self.embedding._ensure_polarizer(dm, is_final)
        self._update_sites()
        if self.method in ("ddcosmo", "ddpcm"):
            e_el, v, it, res = self._engine.ddcosmo_solve(dm, tol=tol, max_iter=self.max_iter)
        else:
            e_el, v, it, res = self._engine.pcm_solve(dm, tol=tol, max_iter=self.max_iter)
        self.e_elec = e_el
        self.e_tot = e_el + self.e_cds
        self.v = v
        self.last_iters = it
        self.last_res = res
        self.total_iters += int(it)
        return self.e_tot, v

    def _update_sites(self) -> None:
        """Hand the potential sources that are not in the density to the engine: the nuclei when the cavity is not
        made of them, and the embedded solvent's current multipoles."""
        parts = []
        if self.cavity is not None:
            mol = self._engine.mol
            parts.append((mol.atom_coords(), np.asarray(mol.atom_charges(), dtype=np.float64), None, None))
        if self.embedding is not None:
            parts += self.embedding.current_sites()
        if not parts:
            return
        n = [len(p[0]) for p in parts]
        cols = [np.concatenate([np.zeros(shape(k)) if p[j] is None else p[j] for k, p in zip(n, parts)])
                for j, shape in ((1, lambda k: k), (2, lambda k: (k, 3)), (3, lambda k: k))]
        self._engine.pcm_set_sites(np.concatenate([p[0] for p in parts]), *cols)

    def giao_h1(self, dm_tot: np.ndarray) -> np.ndarray:
        if self._engine is None:
            raise RuntimeError("ImplicitSolvent must be bound via bind(mf) before giao_h1()")
        # Ensure converged charges match dm_tot
        self.energy_vmat(dm_tot, is_final=True)
        if self.method in ("ddcosmo", "ddpcm"):
            return self._engine.ddcosmo_giao_h1()
        return self._engine.pcm_giao_h1()

    def far_field_cfit(self, dm_tot: np.ndarray) -> Optional[np.ndarray]:
        return None

    def grad(self, mf, dm: Optional[np.ndarray] = None) -> tuple[np.ndarray, None]:
        if self.cavity is not None or self.embedding is not None:
            raise NotImplementedError("nuclear gradients with a droplet cavity")
        if self._engine is None:
            self.bind(mf)
        dm = _dm_total(mf) if dm is None else np.ascontiguousarray(dm, dtype=np.float64)
        self.energy_vmat(dm, is_final=True)
        if self.method in ("ddcosmo", "ddpcm"):
            g = self._engine.ddcosmo_grad(dm)
        else:
            g = self._engine.pcm_grad(dm)
        if self.g_cds is not None:
            g = g + self.g_cds
        return g, None

    def close(self) -> None:
        eng = getattr(self, "_engine", None)
        if eng is not None:
            eng.close()
            self._engine = None

    def __del__(self):
        self.close()


# ========================================================================================================
# Embedding: Static Charges/Dipoles, Gaussian Smearing, Pauli Wall, Lagrange RI Far-Field,
#            Track 3B Variational Thole PE, and Track 3A External Polarizer (MACE-POLAR-1-M)
# ========================================================================================================

class Embedding:
    """GPU explicit & polarizable embedding model implementing the LoupDFT duck-typed protocol.

    All coordinates and parameters are in atomic units (Bohr, e, e*Bohr, Bohr^-1, Bohr^3, Ha):
      - ``coords``: (N, 3) site coordinates in Bohr.
      - ``charges``: (N,) static/initial partial charges in e (optional if polarizer supplies them).
      - ``dipoles``: optional (N, 3) permanent dipoles in e*Bohr.
      - ``alphas``: optional (N,) or scalar Gaussian smearing exponent zeta_a in Bohr^-1 for
        erf(zeta_a r)/r (0 = bare 1/r).
      - ``smearing_sigma``: optional (N,) or scalar Gaussian density width sigma_a in Bohr
        (converted via zeta_a = 1 / (sqrt(2) * sigma_a) when ``alphas`` is None).
      - ``polarizabilities``: optional (N,) isotropic or (N, 3, 3)/(N, 6) symmetric polarizability
        tensors in Bohr^3 enabling Track 3B variational Thole-damped PE on GPU.
      - ``thole_a``: exponential Thole damping parameter (default 2.1304, Olsen/Aidas/Kongsted 2010).
      - ``polarizer``: optional Track 3A callback
        ``polarizer(phi_qm_2s, grad_phi_qm_2s, dm_tot, is_final) -> (charges, dipoles, e_pol, fock_dphi_2s, fock_dgrad_2s)``.
      - ``r_cut``: optional near/far RI split cutoff in Bohr (auto-enabled at 7.0 A ~ 13.23 Bohr
        when N > 2000 for static embedding).
      - ``pauli_wall``: optional dict ``{"amplitudes": A, "exponents": beta}`` (or tuple ``(A, beta)``)
        in (Ha, Bohr^-2) for a strictly local Gaussian repulsive wall V_pauli(r) = sum_a A_a exp(-beta_a r_a^2).
      - ``site_zval``: per-site valence charge for "nucleus + electron cloud" sites (see ``nucleus_cloud_params``):
        bare +Z_val point plus Gaussian cloud ``charges - Z_val`` with the dipole and wall. Static embedding only.
      - ``fuse_pauli``: evaluate the wall in the same GPU pass as the electrostatic V_ext, GIAO h1 and QM
        gradient wherever those cover all sites (default True; False keeps the separate pauli_* passes).
      - ``split``: optional ``(z_val, cloud_sigma)`` ((N,) e, (N,) Bohr) or dict with those keys, for a physical-mode
        polarizer (Track 3A, no Fock adjoints): each site's returned (q_a, p_a) enters the Fock matrix as a point
        nucleus +z_val (bare 1/r) plus a Gaussian electron cloud -(z_val - q_a) of width cloud_sigma carrying p_a
        (charge penetration). The probe fields fed to the polarizer keep its own widths. See ``split_sites``.
      - ``projector``: optional ``projector.FrozenOrbitalProjector`` (or the ``(projector, atom_index)`` pair of
        ``projector.water_projector``): exchange repulsion from the sites' frozen occupied orbitals, added to
        V_ext, the GIAO h1 and the gradients of every path. Use it instead of ``pauli_wall``.
      - ``images``: optional ``periodic_images.PeriodicImages``: the sites are one copy of a neutral periodic cell and
        the solute feels, and polarizes, the whole lattice. Static sites or a physical-mode polarizer; no gradients.
      - ``freeze_polarizer``: physical-mode polarizers only. When the SCF reaches the polarizer's energy noise floor
        (``recommended_conv_tol_ha``, single precision for MACE), keep its last (q, p) for the remaining cycles: V_ext
        is then constant and the SCF goes on to its own conv_tol.
    """

    def __init__(self, coords, charges=None, dipoles=None, alphas=None,
                 polarizabilities=None, thole_a: float = 2.1304, polarizer: Optional[Callable] = None,
                 r_cut: Optional[float] = None, smearing_sigma=None, pauli_wall=None,
                 mol_ids=None, damp_perm: bool = True, tol: float = 1e-12, max_iter: int = 200,
                 fuse_pauli: bool = True, site_zval=None, split=None,
                 projector=None, freeze_polarizer: bool = False, images=None):
        self.coords = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
        n = len(self.coords)
        self.charges = None if charges is None else np.ascontiguousarray(charges, dtype=np.float64).reshape(n)
        self.dipoles = None if dipoles is None else np.ascontiguousarray(dipoles, dtype=np.float64).reshape(n, 3)

        if alphas is not None:
            self.zetas = np.ascontiguousarray(np.broadcast_to(np.asarray(alphas, float), (n,)), dtype=np.float64)
        elif smearing_sigma is not None:
            sig = np.broadcast_to(np.asarray(smearing_sigma, float), (n,))
            self.zetas = np.where(sig > 0.0, 1.0 / (math.sqrt(2.0) * sig), 0.0).astype(np.float64)
        else:
            self.zetas = None

        self.polarizabilities = polarizabilities
        self.thole_a = float(thole_a)
        self.polarizer = polarizer
        self.r_cut = r_cut
        self.mol_ids = None if mol_ids is None else np.ascontiguousarray(mol_ids, dtype=np.int32).reshape(n)
        self.damp_perm = bool(damp_perm)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        # Compute the Pauli wall inside the electrostatic V_ext / GIAO h1 / QM-gradient kernels (one pass over
        # shell pairs) wherever those run over all sites; False keeps the separate pauli_* passes.
        self.fuse_pauli = bool(fuse_pauli)
        # Nucleus + electron cloud sites: a bare point nucleus +site_zval and a Gaussian cloud charges - site_zval
        # (exponents from alphas / smearing_sigma) carrying the dipole and the Pauli wall; charges = total charge.
        if site_zval is not None:
            self.site_zval = np.ascontiguousarray(np.broadcast_to(np.asarray(site_zval, float), (n,)),
                                                  dtype=np.float64)
            if self.charges is None:
                self.charges = np.zeros(n, dtype=np.float64)
        else:
            self.site_zval = None

        if pauli_wall is not None:
            if isinstance(pauli_wall, dict):
                amps = pauli_wall["amplitudes"] if "amplitudes" in pauli_wall else pauli_wall["heights"]
                betas = pauli_wall["exponents"]
            else:
                amps, betas = pauli_wall
            self.pauli_amps = np.ascontiguousarray(np.broadcast_to(np.asarray(amps, float), (n,)), dtype=np.float64)
            self.pauli_betas = np.ascontiguousarray(np.broadcast_to(np.asarray(betas, float), (n,)), dtype=np.float64)
        else:
            self.pauli_amps = None
            self.pauli_betas = None

        self.projector, self._proj_index = projector if isinstance(projector, tuple) else (projector, None)

        self.images = images
        if images is not None and polarizabilities is not None:
            raise NotImplementedError("periodic images with induced-dipole embedding")
        self.freeze_polarizer = bool(freeze_polarizer)
        self._coupled_pcm = False
        self._last_final = False
        self.responsive = None    # responsive_water.ResponsiveWaters, see attach_responsive
        self._last_v_sites: Optional[np.ndarray] = None    # last polarizer V_ext, density and energy
        self._last_dm: Optional[np.ndarray] = None
        self._last_e_sites = 0.0
        self._frozen = False

        # Bound state
        self._mf_ref = None
        self._engine: Optional[SolvEngine] = None
        self._use_ri = False
        self._near_idx: Optional[np.ndarray] = None
        self._far_idx: Optional[np.ndarray] = None
        self._M_cho = None
        self._Minv: Optional[np.ndarray] = None
        self._s_aux: Optional[np.ndarray] = None
        self._c_ext_far: Optional[np.ndarray] = None
        self._lambda_far: float = 0.0
        self._v_aux_far: Optional[np.ndarray] = None
        self._v_static: Optional[np.ndarray] = None
        self._e_nuc_static: float = 0.0
        self._v_pauli: Optional[np.ndarray] = None
        self._pauli_in_static = False

        # Polarizable state (Track 3A / Track 3B)
        self._phi_nuc: Optional[np.ndarray] = None
        self._e_nuc: Optional[np.ndarray] = None
        self._hess_nuc: Optional[np.ndarray] = None
        self._mu_ind: Optional[np.ndarray] = None
        self._last_charges: Optional[np.ndarray] = None
        self._last_dipoles: Optional[np.ndarray] = None
        self._last_fock_dphi: Optional[np.ndarray] = None
        self._last_fock_dgrad: Optional[np.ndarray] = None
        self._last_sigmas: Optional[Tuple[float, ...]] = None
        self._last_e_pol: Optional[float] = None
        self.e_tot: float = 0.0

        # Nucleus + electron-cloud split of the polarizer multipoles (Track 3A physical mode only)
        if split is not None:
            if polarizer is None:
                raise ValueError("split applies to a polarizer's (q, p); for static charges expand the sites with "
                                 "split_sites() and pass them as coords/charges/dipoles/alphas")
            zv, cs = (split["z_val"], split["cloud_sigma"]) if isinstance(split, dict) else split
            self.split_zval = np.ascontiguousarray(np.broadcast_to(np.asarray(zv, float), (n,)), dtype=np.float64)
            cs = np.broadcast_to(np.asarray(cs, float), (n,))
            if not np.isfinite(cs).all() or np.any(cs <= 0.0):
                raise ValueError("split cloud_sigma must be finite and > 0 (Bohr)")
            if getattr(polarizer, "mode", "physical") != "physical":
                raise ValueError("split needs a physical-mode polarizer; a variational one feeds Fock adjoints, "
                                 "not multipoles")
            self.split_zeta = np.ascontiguousarray(1.0 / (math.sqrt(2.0) * cs), dtype=np.float64)
        else:
            self.split_zval = None
            self.split_zeta = None

    def _pack_polarizabilities(self):
        p = np.asarray(self.polarizabilities, dtype=np.float64)
        n = len(self.coords)
        if p.ndim == 0 or p.shape == (n,):
            return np.ascontiguousarray(np.broadcast_to(p, (n,)), dtype=np.float64), False
        if p.shape == (n, 6):
            return np.ascontiguousarray(p, dtype=np.float64), True
        if p.shape == (n, 3, 3):
            s6 = np.empty((n, 6), dtype=np.float64)
            s6[:, 0] = p[:, 0, 0]
            s6[:, 1] = 0.5 * (p[:, 0, 1] + p[:, 1, 0])
            s6[:, 2] = 0.5 * (p[:, 0, 2] + p[:, 2, 0])
            s6[:, 3] = p[:, 1, 1]
            s6[:, 4] = 0.5 * (p[:, 1, 2] + p[:, 2, 1])
            s6[:, 5] = p[:, 2, 2]
            return s6, True
        raise ValueError(f"Unsupported polarizabilities shape {p.shape}")

    def _aux_j_from_coeffs(self, c_raw: np.ndarray) -> np.ndarray:
        """Compute symmetric sum_P (mn | P) c_raw[P] using mf.fit if exposed, else direct 3c contraction."""
        fit = getattr(self._mf, "fit", None)
        if fit is not None and hasattr(fit, "aux_j_from_coeffs"):
            return np.asarray(fit.aux_j_from_coeffs(c_raw), dtype=np.float64)
        # Standalone fallback before DensityFit.aux_j_from_coeffs is present
        from pyscf import df
        mol, auxmol = self._mf.mol, self._mf.auxmol
        int3c = mol._add_suffix("int3c2e")
        eri3 = df.incore.aux_e2(mol, auxmol, intor=int3c, aosym="s1")
        return np.einsum("ijP,P->ij", eri3, c_raw)

    def _solve_metric(self, rhs: np.ndarray) -> np.ndarray:
        """Solve M x = rhs using Cholesky factorization (machine-precision backward stability),
        falling back to truncated eigendecomposition pseudoinverse only if M is numerically singular."""
        if self._M_cho is not None:
            from scipy.linalg import cho_solve
            return cho_solve(self._M_cho, rhs)
        return self._Minv @ rhs

    def _fit_coeffs(self, dm_tot: np.ndarray) -> np.ndarray:
        """Compute raw-aux Coulomb density-fit coefficients M^-1 (P|D)."""
        fit = getattr(self._mf, "fit", None)
        if fit is not None and hasattr(fit, "fit_coeffs"):
            return np.asarray(fit.fit_coeffs(dm_tot), dtype=np.float64)
        from pyscf import df
        mol, auxmol = self._mf.mol, self._mf.auxmol
        int3c = mol._add_suffix("int3c2e")
        eri3 = df.incore.aux_e2(mol, auxmol, intor=int3c, aosym="s1")
        b = np.einsum("ijP,ij->P", eri3, dm_tot)
        return self._solve_metric(b)

    @property
    def _mf(self):
        return None if self._mf_ref is None else self._mf_ref()

    def _multipoles(self):
        """Site data for the fused operator, independent of how the multipoles were obtained."""
        if self.polarizer is not None:
            return self._last_charges, self._last_dipoles, self._phys_zeta, self.split_zval
        return self.charges, self.dipoles, self.zetas, self.site_zval

    def _site_parts(self):
        """Cloud and bare nucleus move together. Only the cloud carries the dipole."""
        q, p, zeta, zv = self._multipoles()
        if zv is None:
            return [(q, p, zeta)]
        return [(q - zv, p, zeta), (zv, None, None)]

    def _pauli_kw(self) -> dict:
        """Keyword arguments that make one all-sites ext_* call also carry the Pauli wall (empty if unfused)."""
        if self.fuse_pauli and self.pauli_amps is not None and len(self.coords) > 0:
            return {"pauli_amps": self.pauli_amps, "pauli_betas": self.pauli_betas}
        return {}

    def attach_responsive(self, waters) -> "Embedding":
        """Let the waters near the solute respond to it (responsive_water.py). They replace their own multipoles and
        projector in V_ext; MACE-POLAR still sees and polarizes the whole solvent."""
        if self.polarizer is None or self.split_zval is None or self.projector is None or self.pauli_amps is not None:
            raise ValueError("responsive waters need a polarizer with split charges and the projector")
        self.responsive = waters
        # The resident SCF (gto_scf) hands over its orbitals and energy-weighted density and calls the hook every cycle;
        # full_refresh tells whether MACE-POLAR is due as well
        self.set_energy_weighted, self.set_occupied = waters.set_energy_weighted, waters.set_occupied
        self.follow_each_cycle = self.full_refresh = True
        return self

    def bind(self, mf) -> "Embedding":
        self._frozen, self._last_v_sites, self._last_dm = False, None, None
        self._last_charges = self._last_dipoles = None
        self._last_e_pol = self._last_fock_dphi = self._last_fock_dgrad = None
        if self.images is not None and self.polarizer is None:
            from .periodic_images import _require_neutral
            _require_neutral(mf.mol.charge, self.charges)
        self._last_solvent, self._fixed_sites = None, slice(None)
        self._bind_sites(mf)
        if self.images is not None:
            self.images.bind(mf.mol.atom_coords(), self.coords)
        if self.projector is not None:
            if self.responsive is not None:   # waters are the first part of a mixture
                getattr(self.projector, "parts", [self.projector])[0].skip = self.responsive.select(mf.mol)
            self.projector.bind(mf.mol, self._engine)
        if self.responsive is not None:
            fixed = np.ones(len(self.coords), dtype=bool)
            fixed[self.responsive.rows[self.responsive.near]] = False
            self._fixed_sites = fixed
            self.responsive.bind(self, mf)
        return self

    def _bind_sites(self, mf) -> "Embedding":
        self.close()
        try:
            self._mf_ref = weakref.ref(mf)
        except TypeError:
            self._mf_ref = lambda _mf=mf: _mf
        mol = mf.mol
        auxmol = getattr(mf, "auxmol", None)
        self._engine = SolvEngine(mol, auxmol=auxmol)

        n = len(self.coords)
        atom_coords = mol.atom_coords()
        atom_charges = np.asarray(mol.atom_charges(), dtype=np.float64)
        self._pauli_in_static = False
        if self.site_zval is not None and (self.polarizer is not None or self.polarizabilities is not None):
            raise NotImplementedError("nucleus + cloud sites (site_zval) support static embedding only so far")

        # Precompute Pauli repulsive wall V_pauli (static across SCF iterations). The plain static path below folds
        # it into _v_static instead (fused kernel) and drops this copy; computing it first keeps the code simple
        # for the polarizer, PE and RI paths, which add it to a V_ext that changes every cycle.
        will_fuse = (self.fuse_pauli and self.polarizer is None and self.polarizabilities is None
                     and (self.charges is not None or self.dipoles is not None))
        if self.pauli_amps is not None and n > 0 and not will_fuse:
            self._v_pauli, _ = self._engine.pauli_vmat_giao(
                self.coords, self.pauli_amps, self.pauli_betas, need_v=True, need_h1=False,
            )
        else:
            self._v_pauli = None

        # Decide near/far Lagrange RI split (only for static embedding with auxmol present)
        r_cut = self.r_cut
        if r_cut is None and n > 2000 and self.polarizer is None and self.polarizabilities is None:
            r_cut = 7.0 * ANG_TO_BOHR
        self._use_ri = (r_cut is not None and r_cut > 0.0 and auxmol is not None and self.site_zval is None
                        and self.polarizer is None and self.polarizabilities is None and n > 0)

        self._c_ext_far = None
        self._lambda_far = 0.0
        self._v_aux_far = None
        self._v_static = None
        self._e_nuc_static = 0.0

        if self.polarizer is not None:
            # Track 3A: external polarizer callback (e.g. MACE-POLAR-1-M)
            self._last_sigmas = tuple(
                float(s) for s in getattr(self.polarizer, "sigmas_bohr", (1.5 * ANG_TO_BOHR, 3.0 * ANG_TO_BOHR))
            )
            if not self._last_sigmas:
                raise ValueError("polarizer sigmas_bohr must contain at least one probe width")
            self._phys_zeta = self.split_zeta if self.split_zval is not None else self.zetas
            if self._phys_zeta is None and self._last_sigmas[0] > 0:
                self._phys_zeta = np.full(n, 1.0 / (math.sqrt(2.0) * self._last_sigmas[0]))
            self._phi_nuc = None
            return self

        if self.polarizabilities is not None:
            # Track 3B: GPU variational Thole PE
            a_pack, aniso = self._pack_polarizabilities()
            self._engine.pe_setup(
                self.coords, self.charges, self.dipoles, a_pack, aniso,
                thole_a=self.thole_a, mol_ids=self.mol_ids, damp_perm=self.damp_perm,
            )
            self._phi_nuc, self._e_nuc, self._hess_nuc = _nuclear_fields_at_sites(
                atom_coords, atom_charges, self.coords, self.zetas, need_hess=True,
            )
            return self

        # Static electrostatic embedding (exact 1e near-field + optional Lagrange charge-constrained RI far-field)
        if n == 0 or (self.charges is None and self.dipoles is None):
            self._v_static = np.zeros((mol.nao, mol.nao), dtype=np.float64)
            return self

        e_nuc = 0.0
        for q_s, p_s, z_s in self._site_parts():
            phi_n, e_n, _ = _nuclear_fields_at_sites(atom_coords, atom_charges, self.coords, z_s, need_hess=False)
            if q_s is not None:
                e_nuc += float(np.dot(q_s, phi_n))
            if p_s is not None:
                e_nuc -= float(np.sum(p_s * e_n))
        self._e_nuc_static = e_nuc

        if self._use_ri:
            d_min = np.min(np.linalg.norm(self.coords[:, None, :] - atom_coords[None, :, :], axis=-1), axis=1)
            self._near_idx = np.where(d_min < r_cut)[0]
            self._far_idx = np.where(d_min >= r_cut)[0]

            # Near-field exact 1e V_ext
            if len(self._near_idx) > 0:
                ni = self._near_idx
                v_near = self._engine.ext_vmat(
                    self.coords[ni],
                    self.charges[ni] if self.charges is not None else None,
                    self.dipoles[ni] if self.dipoles is not None else None,
                    self.zetas[ni] if self.zetas is not None else None,
                )
            else:
                v_near = np.zeros((mol.nao, mol.nao), dtype=np.float64)

            # Far-field Lagrange charge-constrained RI:
            #   V_far = -sum_P (mn|P) c_ext_far[P] - lambda_far * S_mn
            if len(self._far_idx) > 0:
                from scipy.linalg import LinAlgError, cho_factor
                fi = self._far_idx
                M = auxmol.intor_symmetric("int2c2e")
                try:
                    self._M_cho = cho_factor(M, lower=True, check_finite=False)
                    self._Minv = None
                except LinAlgError:
                    self._M_cho = None
                    w, u = np.linalg.eigh(M)
                    keep = w > 1e-10 * max(1.0, float(w.max()))
                    self._Minv = (u[:, keep] / w[keep]) @ u[:, keep].T
                self._s_aux = _aux_monopole_integrals(auxmol)
                self._v_aux_far = self._engine.aux_v_from_sites(
                    self.coords[fi],
                    self.charges[fi] if self.charges is not None else None,
                    self.dipoles[fi] if self.dipoles is not None else None,
                    self.zetas[fi] if self.zetas is not None else None,
                )
                Minv_s = self._solve_metric(self._s_aux)
                denom = float(np.dot(self._s_aux, Minv_s))
                Minv_v = self._solve_metric(self._v_aux_far)
                self._lambda_far = float(np.dot(self._s_aux, Minv_v)) / denom
                self._c_ext_far = Minv_v - self._lambda_far * Minv_s
                S_ovlp = getattr(mf, "s", None)
                if S_ovlp is None:
                    S_ovlp = mol.intor_symmetric("int1e_ovlp")
                v_far = -self._aux_j_from_coeffs(self._c_ext_far) - self._lambda_far * S_ovlp
            else:
                v_far = np.zeros((mol.nao, mol.nao), dtype=np.float64)
            self._v_static = v_near + v_far
            if self.pauli_amps is not None and self._v_pauli is None:
                # The RI path splits sites near/far, so the wall stays a separate all-sites pass.
                self._v_pauli, _ = self._engine.pauli_vmat_giao(
                    self.coords, self.pauli_amps, self.pauli_betas, need_v=True, need_h1=False,
                )
        else:
            self._near_idx = np.arange(n)
            self._far_idx = np.empty(0, dtype=np.int64)
            pk = self._pauli_kw()
            self._v_static = self._engine.ext_vmat(self.coords, self.charges, self.dipoles, self.zetas, **pk,
                                                   zval=self.site_zval)
            if pk:
                # The wall now lives in _v_static (Tr[D V_static] includes E_pauli); drop the separate copy.
                self._v_pauli = None
                self._pauli_in_static = True
        return self

    def current_sites(self) -> list:
        """[(coords, charges, dipoles, zetas)] of the multipoles as last used in V_ext; empty before the first use."""
        if self.polarizer is not None:
            if not self._physical_mode():
                raise NotImplementedError("a droplet cavity with a variational polarizer")
            if self._last_charges is None and self._last_dipoles is None:
                return []
            if self.split_zval is not None:
                # The public expanded representation is nuclei first, then clouds.
                return [split_sites(self.coords, self._last_charges, self._last_dipoles,
                                    self.split_zval, zetas=self.split_zeta)]
        if self.polarizabilities is not None:
            raise NotImplementedError("a droplet cavity with induced-dipole embedding")
        return [(self.coords, q, p, z) for q, p, z in self._site_parts() if q is not None or p is not None]

    def _physical_mode(self):
        return self._last_e_pol is None and self._last_fock_dphi is None and self._last_fock_dgrad is None

    def _ensure_polarizer(self, dm, is_final):
        """Refresh coupled PCM even if called first, but reuse the same SCF or frozen snapshot."""
        if not self._frozen and (self._last_dm is None or (is_final and not self._last_final)
                                 or not np.array_equal(self._last_dm, dm)):
            self.energy_vmat(dm, is_final=is_final)

    def _external_multipoles(self):
        """(coords, charges, dipoles, zetas, zval) of the sites in V_ext: all but the responsive waters."""
        sites = (self.coords,) + tuple(self._multipoles())
        if self.responsive is None:
            return sites
        return tuple(None if a is None else np.ascontiguousarray(np.asarray(a)[self._fixed_sites]) for a in sites)

    def external_sites(self):
        """(coords, charges, dipoles, zetas) of the same with nucleus and cloud as sites of their own; zeta 0: point."""
        x, q, p, z, zv = self._external_multipoles()
        q = np.zeros(len(x)) if q is None else q
        p = np.zeros_like(x) if p is None else p
        z = np.zeros(len(x)) if z is None else z
        if zv is None:
            return x, q, p, z
        return (np.concatenate([x, x]), np.concatenate([zv, q - zv]), np.concatenate([np.zeros_like(p), p]),
                np.concatenate([np.zeros_like(z), z]))

    def eval_qm_fields(self, dm_tot: np.ndarray, sites_bohr: np.ndarray,
                       sigmas_bohr: Sequence[float] = (1.5 * ANG_TO_BOHR, 3.0 * ANG_TO_BOHR),
                       need_hess: bool = True):
        """Evaluate total (nuclear + electronic) QM fields at ``sites_bohr`` for Gaussian widths ``sigmas_bohr``.
        Returns ``(phi_2s, grad_phi_2s, hess_phi_2s)`` in atomic units.
        """
        if self._mf is None or self._engine is None:
            raise RuntimeError("Embedding must be bound via bind(mf) before eval_qm_fields()")
        return eval_qm_fields(self._mf.mol, dm_tot, sites_bohr, sigmas_bohr,
                              need_hess=need_hess, engine=self._engine)

    def energy_vmat(self, dm_tot: np.ndarray, is_final: bool = False) -> tuple[float, np.ndarray]:
        if self.responsive is None:
            return self._energy_vmat_solvent(dm_tot, is_final)
        renewed = self._last_solvent is None or is_final or self.full_refresh
        if renewed:
            e, v = self._energy_vmat_solvent(dm_tot, is_final)
            self._last_solvent = e, v, np.array(dm_tot)
        else:   # E is linear in the density with V_ext fixed
            e, v, dm = self._last_solvent
            e = e + float(np.einsum("ij,ij->", dm_tot - dm, v))
        # Once the multipoles are held, the waters may settle for good
        e_w, v_w = self.responsive.energy_vmat(np.asarray(dm_tot, dtype=np.float64), renewed and not self._frozen)
        self.e_tot = e + e_w
        return self.e_tot, v + v_w

    def _energy_vmat_solvent(self, dm_tot: np.ndarray, is_final: bool = False) -> tuple[float, np.ndarray]:
        if self._frozen:   # E is linear in the density with V_ext fixed
            v = self._last_v_sites
            e = self.e_tot = self._last_e_sites + float(np.einsum("ij,ij->", dm_tot - self._last_dm, v))
        else:
            e, v = self._energy_vmat_sites(dm_tot, is_final)
            if self.polarizer is not None and (self.freeze_polarizer or self._coupled_pcm):
                if self._last_dm is None:
                    self._last_dm = np.array(dm_tot, dtype=np.float64)
                else:
                    np.copyto(self._last_dm, dm_tot)
                self._last_final = is_final
                if self.freeze_polarizer:
                    self._last_e_sites, self._last_v_sites = e, v
        if self.images is not None:   # the solute's own images (quadratic in the density, never frozen)
            phi = self._phi_src(dm_tot)
            c = self.images.w @ phi
            e_img = 0.5 * float(c @ phi)
            if self.polarizer is None:
                c_mm = self._image_charges()
                c, e_img = c + c_mm, e_img + float(c_mm @ phi)
            v = v + self._engine.ext_vmat(self.images.src, c)
            self.e_tot = e = e + e_img
        if self.projector is not None:
            v = v + self.projector.v
            self.e_tot = e = e + float(np.einsum("ij,ij->", dm_tot, self.projector.v))
        return e, v

    def _phi_src(self, dm) -> np.ndarray:
        """The solute's potential at the image charges' positions."""
        return self.eval_qm_fields(np.ascontiguousarray(dm, dtype=np.float64), self.images.src, (0.0,),
                                   need_hess=False)[0][:, 0]

    def _image_charges(self) -> np.ndarray:
        """Charges that stand for the periodic images of the sites' current multipoles."""
        q, p = (self._last_charges, self._last_dipoles) if self.polarizer is not None else (self.charges, self.dipoles)
        return self.images.solvent_charges(q, p)

    def freeze(self) -> bool:
        """Hold the polarizer's last (q, p) from now on (until the next bind). True if this changed anything."""
        if not self.freeze_polarizer or self._frozen or self._last_v_sites is None or not self._physical_mode():
            return False
        self._frozen = True
        return True

    def _energy_vmat_sites(self, dm_tot: np.ndarray, is_final: bool = False) -> tuple[float, np.ndarray]:
        if self._engine is None:
            raise RuntimeError("Embedding must be bound via bind(mf) before energy_vmat()")
        dm = np.ascontiguousarray(dm_tot, dtype=np.float64)
        e_pauli = float(np.einsum("ij,ij->", dm, self._v_pauli)) if self._v_pauli is not None else 0.0

        # Track 3A: External polarizer callback (MACE-POLAR-1-M, locked contract #15 / #19)
        if self.polarizer is not None:
            sigmas = self._last_sigmas
            need_hess = bool(getattr(self.polarizer, "needs_hessian", False))
            phi_2s, grad_phi_2s, hess_2s = self.eval_qm_fields(dm, self.coords, sigmas, need_hess=need_hess)
            if hess_2s is not None and hasattr(self.polarizer, "set_last_hess"):
                self.polarizer.set_last_hess(hess_2s)
            phi_in, grad_in, phi_src = phi_2s, grad_phi_2s, None
            if self.images is not None:   # smooth over the probe widths: the same for every width
                phi_src = self._phi_src(dm)
                phi_i, grad_i = self.images.field_at_sites(phi_src)
                phi_in, grad_in = phi_2s + phi_i[:, None], grad_phi_2s + grad_i[:, None, :]
            charges_p, dipoles_p, e_pol, fock_dphi_2s, fock_dgrad_2s = self.polarizer(
                phi_in, grad_in, dm, is_final,
            )
            n, ns = len(self.coords), len(sigmas)
            _check_shape("polarizer charges", charges_p, (n,))
            _check_shape("polarizer dipoles", dipoles_p, (n, 3))
            _check_shape("polarizer dphi", fock_dphi_2s, (n, ns))
            _check_shape("polarizer dgrad", fock_dgrad_2s, (n, ns, 3))
            if self.images is not None or self.split_zval is not None:
                if e_pol is not None or fock_dphi_2s is not None or fock_dgrad_2s is not None:
                    raise ValueError("periodic images and split require physical-mode multipoles, not Fock adjoints")
                if self.images is not None:
                    from .periodic_images import _require_neutral
                    _require_neutral(self._engine.mol.charge, charges_p)
                if self.split_zval is not None and charges_p is None:
                    charges_p = np.zeros(n)
            self._last_charges = None if charges_p is None else np.ascontiguousarray(charges_p, dtype=np.float64)
            self._last_dipoles = None if dipoles_p is None else np.ascontiguousarray(dipoles_p, dtype=np.float64)
            self._last_fock_dphi = None if fock_dphi_2s is None else np.ascontiguousarray(fock_dphi_2s, dtype=np.float64)
            self._last_fock_dgrad = None if fock_dgrad_2s is None else np.ascontiguousarray(fock_dgrad_2s, dtype=np.float64)
            self._last_e_pol = None if e_pol is None else float(e_pol)

            if self._last_fock_dphi is not None or self._last_fock_dgrad is not None:
                v_emb = np.zeros((self._engine.nao, self._engine.nao), dtype=np.float64)
                for s_idx in range(ns):
                    sig = sigmas[s_idx]
                    zs = None if sig <= 0.0 else np.full(len(self.coords), 1.0 / (math.sqrt(2.0) * sig))
                    qs = self._last_fock_dphi[:, s_idx] if self._last_fock_dphi is not None else None
                    ps = self._last_fock_dgrad[:, s_idx, :] if self._last_fock_dgrad is not None else None
                    v_emb += self._engine.ext_vmat(self.coords, qs, ps, zs)
            else:
                x, q, p, zeta, zv = self._external_multipoles()
                v_emb = self._engine.ext_vmat(x, q, p, zeta, zval=zv)

            if self._physical_mode() and (self.split_zval is not None or self.zetas is not None):
                # The polarizer probes and the operator can have different widths. Cache the
                # geometry-only nuclear terms: q*phi_cloud + Z*(phi_bare - phi_cloud) - p.E_cloud.
                if self._phi_nuc is None:
                    mol = self._engine.mol
                    r, z = mol.atom_coords(), np.asarray(mol.atom_charges(), float)
                    self._phi_nuc, self._e_nuc, _ = _nuclear_fields_at_sites(r, z, x, zeta, need_hess=False)
                    if zv is not None:
                        bare, _, _ = _nuclear_fields_at_sites(r, z, x, None, need_hess=False)
                        self._e_nuc_static = float(zv @ (bare - self._phi_nuc))
                e_dir = float(np.einsum("ij,ij->", dm, v_emb)) + self._e_nuc_static
                if q is not None:
                    e_dir += float(q @ self._phi_nuc)
                if p is not None:
                    e_dir -= float(np.sum(p * self._e_nuc))
                self.e_tot = e_dir + e_pauli
            elif e_pol is None:
                e_dir = 0.0
                if self._last_charges is not None:
                    e_dir += float(np.dot(self._last_charges, phi_2s[:, 0]))
                if self._last_dipoles is not None:
                    e_dir += float(np.sum(self._last_dipoles * grad_phi_2s[:, 0, :]))
                self.e_tot = e_dir + e_pauli
            else:
                self.e_tot = float(e_pol) + e_pauli
            if self._v_pauli is not None:
                v_emb += self._v_pauli
            if self.images is not None:
                c_mm = self._image_charges()
                self.e_tot += float(c_mm @ phi_src)
                v_emb = v_emb + self._engine.ext_vmat(self.images.src, c_mm)
            return self.e_tot, v_emb

        # Track 3B: GPU variational Thole-damped PE
        if self.polarizabilities is not None:
            phi_e, e_e, _ = self._engine.ext_phi_field(dm, self.coords, zetas=self.zetas, need_phi=True, need_field=True)
            phi_qm = self._phi_nuc + phi_e
            e_qm = self._e_nuc + e_e
            e_ind, mu_ind, _it, _res = self._engine.pe_solve(e_qm, tol=self.tol, max_iter=self.max_iter)
            self._mu_ind = mu_ind
            p_tot = mu_ind if self.dipoles is None else (self.dipoles + mu_ind)
            v_emb = self._engine.ext_vmat(self.coords, self.charges, p_tot, self.zetas)
            if self._v_pauli is not None:
                v_emb += self._v_pauli
            e_perm = 0.0
            if self.charges is not None:
                e_perm += float(np.dot(self.charges, phi_qm))
            if self.dipoles is not None:
                e_perm -= float(np.sum(self.dipoles * e_qm))
            self.e_tot = e_perm + e_ind + e_pauli
            return self.e_tot, v_emb

        # Static electrostatic embedding (exact 1e or Lagrange RI near/far)
        v_emb = self._v_static.copy()
        if self._v_pauli is not None:
            v_emb += self._v_pauli
        self.e_tot = self._e_nuc_static + float(np.einsum("ij,ij->", dm, self._v_static)) + e_pauli
        return self.e_tot, v_emb

    def far_field_cfit(self, dm_tot: np.ndarray) -> Optional[np.ndarray]:
        """Raw-aux c_ext_far (positive for q_a > 0) for zero-cost gauge-invariant GIAO injection in GtoDf::giao_jk."""
        if self.responsive is not None and self.responsive.n:
            return self.responsive.far_field_cfit()
        if self._use_ri and self._c_ext_far is not None:
            return self._c_ext_far.copy()
        return None

    def giao_h1(self, dm_tot: np.ndarray) -> np.ndarray:
        h1 = self._giao_h1_sites(dm_tot)
        if self.images is not None:
            c = self._image_charges() + self.images.w @ self._phi_src(dm_tot)
            h1 = h1 + self._engine.ext_giao_h1(self.images.src, c)
        if self.responsive is not None and self.responsive.n:
            h1 = h1 + self.responsive.giao_h1()
        return h1 if self.projector is None else h1 + self.projector.giao_h1()

    def _giao_h1_sites(self, dm_tot: np.ndarray) -> np.ndarray:
        if self._engine is None:
            raise RuntimeError("Embedding must be bound via bind(mf) before giao_h1()")
        h1 = np.zeros((3, self._engine.nao, self._engine.nao), dtype=np.float64)
        pk = self._pauli_kw()  # handed to exactly one all-sites ext_giao_h1 call below
        pauli_done = False

        if self.polarizer is not None:
            if self._coupled_pcm:
                self._ensure_polarizer(dm_tot, is_final=True)
            elif self._last_charges is None and self._last_dipoles is None and self._last_fock_dphi is None:
                self.energy_vmat(dm_tot, is_final=True)
            sigmas = self._last_sigmas
            if self._last_fock_dphi is not None or self._last_fock_dgrad is not None:
                for s_idx, sig in enumerate(sigmas):
                    zs = None if sig <= 0.0 else np.full(len(self.coords), 1.0 / (math.sqrt(2.0) * sig))
                    qs = self._last_fock_dphi[:, s_idx] if self._last_fock_dphi is not None else None
                    ps = self._last_fock_dgrad[:, s_idx, :] if self._last_fock_dgrad is not None else None
                    kw = pk if s_idx == 0 else {}
                    h1 += self._engine.ext_giao_h1(self.coords, qs, ps, zs, **kw)
                    pauli_done = pauli_done or bool(kw)
            else:
                x, q, p, zeta, zv = self._external_multipoles()
                h1 += self._engine.ext_giao_h1(x, q, p, zeta, zval=zv, **pk)
                pauli_done = bool(pk)
        elif self.polarizabilities is not None:
            if self._mu_ind is None:
                self.energy_vmat(dm_tot, is_final=True)
            p_tot = self._mu_ind if self.dipoles is None else (self.dipoles + self._mu_ind)
            h1 += self._engine.ext_giao_h1(self.coords, self.charges, p_tot, self.zetas, **pk)
            pauli_done = bool(pk)
        elif self._use_ri:
            if len(self._near_idx) > 0:
                ni = self._near_idx
                h1 += self._engine.ext_giao_h1(
                    self.coords[ni],
                    self.charges[ni] if self.charges is not None else None,
                    self.dipoles[ni] if self.dipoles is not None else None,
                    self.zetas[ni] if self.zetas is not None else None,
                )
            if self._lambda_far != 0.0:
                # Exact GIAO derivative of the Lagrange monopole constraint term -lambda_far * S_mn
                s1 = -self._mf.mol.intor("int1e_igovlp", 3)
                h1 += -self._lambda_far * s1
        else:
            if len(self.coords) > 0 and (self.charges is not None or self.dipoles is not None):
                h1 += self._engine.ext_giao_h1(self.coords, self.charges, self.dipoles, self.zetas, **pk,
                                               zval=self.site_zval)
                pauli_done = bool(pk)

        if self.pauli_amps is not None and len(self.coords) > 0 and not pauli_done:
            _, h1_p = self._engine.pauli_vmat_giao(
                self.coords, self.pauli_amps, self.pauli_betas, need_v=False, need_h1=True,
            )
            h1 += h1_p
        return h1

    def grad(self, mf, dm: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
        """Nuclear gradients ``(g_qm (natm, 3), g_mm (N, 3))`` in Hartree / Bohr, projector included.

        Physical polarizers: explicit interaction derivative at fixed returned multipoles, not
        an ML energy or a relaxed-polarization force. Variational callbacks supply energy adjoints.
        """
        if self.images is not None:
            raise NotImplementedError("nuclear gradients with periodic images")
        if self.responsive is not None:
            raise NotImplementedError("nuclear gradients with responsive waters")
        g_qm, g_mm = self._grad_sites(mf, dm)
        if self.projector is not None:
            gq, gm = self.projector.grad(_dm_total(mf) if dm is None else np.asarray(dm, dtype=np.float64))
            g_qm = g_qm + gq
            index = np.arange(len(gm)) if self._proj_index is None else self._proj_index
            np.add.at(g_mm, index, gm)
        return g_qm, g_mm

    def _grad_sites(self, mf, dm: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical nuclear gradients ``(g_qm (natm, 3), g_mm (N, 3))`` in Hartree / Bohr."""
        if self._engine is None:
            self.bind(mf)
        mol = mf.mol
        dm = _dm_total(mf) if dm is None else np.ascontiguousarray(dm, dtype=np.float64)
        natm = mol.natm
        n = len(self.coords)
        atom_coords = mol.atom_coords()
        atom_charges = np.asarray(mol.atom_charges(), dtype=np.float64)

        g_qm = np.zeros((natm, 3), dtype=np.float64)
        g_mm = np.zeros((n, 3), dtype=np.float64)

        # Fused Pauli wall: its QM gradient rides along in one all-sites ext_grad_qm call below (pk), and only the
        # MM-site part needs the separate kernel. Paths without such a call compute the QM part here.
        pk = self._pauli_kw()
        fused_grad = bool(pk) and (
            (self.polarizer is not None and len(self._last_sigmas or ()) > 0) or self.polarizabilities is not None
            or (not self._use_ri and (self.charges is not None or self.dipoles is not None))
        )
        if not fused_grad:
            pk = {}
        if self.pauli_amps is not None and n > 0:
            gq_p, gm_p = self._engine.pauli_grad(dm, self.coords, self.pauli_amps, self.pauli_betas,
                                                 need_qm=not fused_grad)
            if gq_p is not None:
                g_qm += gq_p
            g_mm += gm_p

        if n == 0:
            return g_qm, g_mm

        if self.polarizer is not None:
            if self._coupled_pcm or self.freeze_polarizer:
                self._ensure_polarizer(dm, is_final=True)
            else:
                self.energy_vmat(dm, is_final=True)

        # Both sub-sites have the same displacement. Differentiate the actual bare and
        # smeared interactions at fixed (q,p), not the neural model's probe energy.
        if self.site_zval is not None or (self.polarizer is not None and self._physical_mode()):
            q, p, zeta, zv = self._multipoles()
            g_qm += self._engine.ext_grad_qm(dm, self.coords, q, p, zeta, zval=zv, **pk)
            for q_s, p_s, z_s in self._site_parts():
                g_qm += _nuclear_multipole_grad_qm(atom_coords, atom_charges, self.coords, q_s, p_s, z_s)
                _, e_n, h_n = _nuclear_fields_at_sites(atom_coords, atom_charges, self.coords, z_s,
                                                       need_hess=(p_s is not None))
                _, e_e, h_e = self._engine.ext_phi_field(dm, self.coords, zetas=z_s, need_phi=False,
                                                         need_field=(q_s is not None), need_hess=(p_s is not None))
                if q_s is not None:
                    g_mm -= q_s[:, None] * (e_n + e_e)
                if p_s is not None:
                    g_mm += _apply_sym6(h_n + h_e, p_s)
            return g_qm, g_mm

        # Track 3A: variational energy and model derivative
        if self.polarizer is not None:
            sigmas = self._last_sigmas
            if self._last_fock_dphi is not None or self._last_fock_dgrad is not None:
                for s_idx, sig in enumerate(sigmas):
                    zs = None if sig <= 0.0 else np.full(n, 1.0 / (math.sqrt(2.0) * sig))
                    qs = self._last_fock_dphi[:, s_idx] if self._last_fock_dphi is not None else None
                    ps = self._last_fock_dgrad[:, s_idx, :] if self._last_fock_dgrad is not None else None
                    g_qm += self._engine.ext_grad_qm(dm, self.coords, qs, ps, zs, **(pk if s_idx == 0 else {}))
                    g_qm += _nuclear_multipole_grad_qm(atom_coords, atom_charges, self.coords, qs, ps, zs)
            else:
                q, p, zeta, _ = self._multipoles()
                g_qm += self._engine.ext_grad_qm(dm, self.coords, q, p, zeta, **pk)
                g_qm += _nuclear_multipole_grad_qm(atom_coords, atom_charges, self.coords, q, p, zeta)

            if hasattr(self.polarizer, "last_mm_forces_au"):
                f_mm = self.polarizer.last_mm_forces_au()
                if f_mm is not None:
                    g_mm += -np.asarray(f_mm, dtype=np.float64)
                    return g_qm, g_mm

            # Direct electrostatic MM gradient fallback
            _, grad_2s, hess_2s = self.eval_qm_fields(dm, self.coords, sigmas, need_hess=True)
            if self._last_fock_dphi is not None or self._last_fock_dgrad is not None:
                for s_idx in range(len(sigmas)):
                    if self._last_fock_dphi is not None:
                        g_mm += self._last_fock_dphi[:, s_idx, None] * grad_2s[:, s_idx, :]
                    if self._last_fock_dgrad is not None:
                        g_mm += _apply_sym6(hess_2s[:, s_idx, :], self._last_fock_dgrad[:, s_idx, :])
            else:
                if self._last_charges is not None:
                    g_mm += self._last_charges[:, None] * grad_2s[:, 0, :]
                if self._last_dipoles is not None:
                    g_mm += _apply_sym6(hess_2s[:, 0, :], self._last_dipoles)
            return g_qm, g_mm

        # Track 3B: Variational Thole PE
        if self.polarizabilities is not None:
            self.energy_vmat(dm, is_final=True)
            p_tot = self._mu_ind if self.dipoles is None else (self.dipoles + self._mu_ind)
            g_qm += self._engine.ext_grad_qm(dm, self.coords, self.charges, p_tot, self.zetas, **pk)
            g_qm += _nuclear_multipole_grad_qm(atom_coords, atom_charges, self.coords,
                                               self.charges, p_tot, self.zetas)
            _, e_e, h_e = self._engine.ext_phi_field(dm, self.coords, zetas=self.zetas,
                                                     need_phi=False, need_field=True, need_hess=True)
            e_qm = self._e_nuc + e_e
            hess_qm = self._hess_nuc + h_e
            g_mm += self._engine.pe_grad(e_qm, hess_qm)
            return g_qm, g_mm

        # Static embedding (near + optional RI far)
        if self.charges is None and self.dipoles is None:
            return g_qm, g_mm

        # Nuclear QM + MM gradient for all sites
        g_qm += _nuclear_multipole_grad_qm(atom_coords, atom_charges, self.coords,
                                           self.charges, self.dipoles, self.zetas)
        _, e_n, h_n = _nuclear_fields_at_sites(atom_coords, atom_charges, self.coords, self.zetas,
                                               need_hess=(self.dipoles is not None))
        if self.charges is not None:
            g_mm -= self.charges[:, None] * e_n
        if self.dipoles is not None:
            g_mm += _apply_sym6(h_n, self.dipoles)

        # Near-field electronic QM + MM gradient
        ni = self._near_idx if self._near_idx is not None else np.arange(n)
        if len(ni) > 0:
            qn = self.charges[ni] if self.charges is not None else None
            pn = self.dipoles[ni] if self.dipoles is not None else None
            zn = self.zetas[ni] if self.zetas is not None else None
            # Without RI, ni covers all sites, so the fused wall (pk) is exact here.
            g_qm += self._engine.ext_grad_qm(dm, self.coords[ni], qn, pn, zn, **pk)
            _, e_e, h_e = self._engine.ext_phi_field(dm, self.coords[ni], zetas=zn,
                                                     need_phi=False, need_field=True,
                                                     need_hess=(pn is not None))
            if qn is not None:
                g_mm[ni] -= qn[:, None] * e_e
            if pn is not None:
                g_mm[ni] += _apply_sym6(h_e, pn)

        # Far-field RI electronic QM + MM gradient (using Lagrange-constrained fitted density c_tilde)
        if self._use_ri and self._far_idx is not None and len(self._far_idx) > 0:
            fi = self._far_idx
            qf = self.charges[fi] if self.charges is not None else None
            pf = self.dipoles[fi] if self.dipoles is not None else None
            zf = self.zetas[fi] if self.zetas is not None else None

            S_ovlp = getattr(mf, "s", None)
            if S_ovlp is None:
                S_ovlp = mol.intor_symmetric("int1e_ovlp")
            nelec = float(np.einsum("ij,ij->", dm, S_ovlp))
            c_unc = self._fit_coeffs(dm)
            Minv_s = self._solve_metric(self._s_aux)
            lam_d = (nelec - float(np.dot(self._s_aux, c_unc))) / float(np.dot(self._s_aux, Minv_s))
            c_tilde = c_unc + lam_d * Minv_s

            # MM gradient from fitted density c_tilde
            _, e_ef, h_ef = self._engine.aux_phi_field(c_tilde, self.coords[fi], zetas=zf,
                                                       need_phi=False, need_field=True,
                                                       need_hess=(pf is not None))
            if qf is not None:
                g_mm[fi] -= qf[:, None] * e_ef
            if pf is not None:
                g_mm[fi] += _apply_sym6(h_ef, pf)

            # QM gradient of E_el_far = -c_tilde^T v_aux_far:
            #   1. Aux center derivative of v_aux_far: aux_grad_qm(c_tilde)
            #   2. Overlap derivative of -lambda_far * Tr[D S]
            #   3. 3c & 2c metric derivatives of -c_ext_far^T (P|D) + c_ext_far^T M c_tilde
            g_qm += self._engine.aux_grad_qm(c_tilde, self.coords[fi], qf, pf, zf)
            s1_grad = -mol.intor("int1e_ipovlp", 3)
            for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
                g_qm[ia] += -self._lambda_far * 2.0 * np.einsum("xij,ij->x", s1_grad[:, p0:p1], dm[p0:p1])
            # 3c orbital + aux derivative and 2c metric derivative via libcint
            from pyscf import df as pyscf_df
            auxmol = mf.auxmol
            int3c_ip1 = mol._add_suffix("int3c2e_ip1")
            int3c_ip2 = mol._add_suffix("int3c2e_ip2")
            int2c_ip1 = auxmol._add_suffix("int2c2e_ip1")
            # d/dR_ao (-c_ext_far^T (P|D)): int3c2e_ip1 has <nabla_1 mu nu | P> = -d/dR_mu <mu nu | P>
            eri_ip1 = pyscf_df.incore.aux_e2(mol, auxmol, intor=int3c_ip1, aosym="s1", comp=3)
            v_ip1 = np.einsum("xijP,P->xij", eri_ip1, self._c_ext_far)
            for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
                # -(-2 * einsum(ip1, dm)) = +2 * einsum(ip1, dm)
                g_qm[ia] += 2.0 * np.einsum("xij,ij->x", v_ip1[:, p0:p1], dm[p0:p1])
            # d/dR_aux (-c_ext_far^T (P|D) + c_ext_far^T M c_tilde)
            eri_ip2 = pyscf_df.incore.aux_e2(mol, auxmol, intor=int3c_ip2, aosym="s1", comp=3)
            b_ip2 = np.einsum("xijP,ij->xP", eri_ip2, dm)
            m_ip1 = auxmol.intor(int2c_ip1, comp=3)
            # int2c2e_ip1[x, P, Q] = <nabla_P P | Q> = -d/dR_P M_{PQ}
            # d/dR_P (c_ext_far^T M c_tilde) = -c_ext_far[P] (m_ip1 @ c_tilde)[P] - c_tilde[P] (m_ip1 @ c_ext_far)[P]
            mc1 = np.einsum("xPQ,Q->xP", m_ip1, c_tilde)
            mc2 = np.einsum("xPQ,Q->xP", m_ip1, self._c_ext_far)
            for ia, (_, _, p0, p1) in enumerate(auxmol.aoslice_by_atom()):
                g_qm[ia] += np.einsum("xP,P->x", b_ip2[:, p0:p1], self._c_ext_far[p0:p1])
                g_qm[ia] -= np.einsum("xP,P->x", mc1[:, p0:p1], self._c_ext_far[p0:p1])
                g_qm[ia] -= np.einsum("xP,P->x", mc2[:, p0:p1], c_tilde[p0:p1])

        return g_qm, g_mm

    def close(self) -> None:
        eng = getattr(self, "_engine", None)
        if eng is not None:
            eng.close()
            self._engine = None

    def __del__(self):
        self.close()


def split_sites(coords, charges, dipoles, z_val, cloud_sigma=None, zetas=None):
    """Nucleus + electron-cloud split of atomic multipoles (charge penetration).

    Each site a becomes two sites at the same position: a point nucleus +z_val[a] (zeta 0, bare 1/r) and a Gaussian
    electron cloud -(z_val[a] - q[a]) of width cloud_sigma[a] (Bohr; or give its zetas = 1/(sqrt(2) sigma)) that also
    carries the dipole p[a]. Total charge and dipole are unchanged and the far field equals that of (q, p).
    Returns (coords (2N, 3), charges (2N,), dipoles (2N, 3) or None, zetas (2N,)), nuclei first.
    """
    c = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
    n = len(c)
    q = np.broadcast_to(np.asarray(charges, float), (n,))
    zv = np.broadcast_to(np.asarray(z_val, float), (n,))
    if zetas is None:
        if cloud_sigma is None:
            raise ValueError("give cloud_sigma or zetas")
        sigma = np.broadcast_to(np.asarray(cloud_sigma, float), (n,))
        if not np.isfinite(sigma).all() or np.any(sigma <= 0.0):
            raise ValueError("cloud_sigma must be finite and positive")
        zc = 1.0 / (math.sqrt(2.0) * sigma)
    else:
        zc = np.broadcast_to(np.asarray(zetas, float), (n,))
        if not np.isfinite(zc).all() or np.any(zc <= 0.0):
            raise ValueError("cloud zetas must be finite and positive")
    c2 = np.ascontiguousarray(np.vstack([c, c]))
    q2 = np.ascontiguousarray(np.concatenate([zv, q - zv]))
    z2 = np.ascontiguousarray(np.concatenate([np.zeros(n), zc]))
    p2 = None
    if dipoles is not None:
        p2 = np.ascontiguousarray(np.vstack([np.zeros((n, 3)), np.asarray(dipoles, float).reshape(n, 3)]))
    return c2, q2, p2, z2


def _apply_sym6(h6: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Multiply symmetric 3x3 tensor stored as (..., 6) (xx,xy,xz,yy,yz,zz) by vector (..., 3)."""
    out = np.empty_like(v)
    out[..., 0] = h6[..., 0] * v[..., 0] + h6[..., 1] * v[..., 1] + h6[..., 2] * v[..., 2]
    out[..., 1] = h6[..., 1] * v[..., 0] + h6[..., 3] * v[..., 1] + h6[..., 4] * v[..., 2]
    out[..., 2] = h6[..., 2] * v[..., 0] + h6[..., 4] * v[..., 1] + h6[..., 5] * v[..., 2]
    return out
