"""GIAO NMR shielding of restricted and collinear unrestricted molecules (LDA/GGA and global hybrids)
on a converged native, PySCF or GPU4PySCF mean field. PLAN.md section 12, stage 8.

    from loupdft.molecular_nmr import giao_shielding
    sigma = giao_shielding(mf)          # (natm, 3, 3) ppm, sigma[atom][B][mu] as PySCF prints it

Theory: London (gauge-including) atomic orbitals, chi_mu(B) = exp(-i/2 (B x R_mu).r) chi_mu. The first-order
Hamiltonian and overlap are purely imaginary and antisymmetric; their imaginary parts in libcint's conventions are
(int1e_ig* = < mu | (i/2)(R_mu - R_nu) x r ... >):
    h1 = -1/2 <r x p>_giao - <T>_ig - <V_nuc>_ig + V_xc^(1) + J^(1)[D] - a_x/2 K^(1)[D],   S1 = -<1>_ig,
where V_xc^(1) differentiates only the London phases of the basis functions (the density does not change to
first order in B), and J^(1), K^(1) contract the B-derivative two-electron integrals with the ground-state density.
First-order orbitals C1 = C U with U_ij = -1/2 S1_ij (occupied block) and the virtual-occupied block from the
coupled-perturbed equations. For an imaginary antisymmetric density response the Coulomb and XC-kernel terms
vanish: only the exact-exchange fraction a_x couples the three field directions' equations,
    (e_a - e_i) U_ai - a_x/2 [C_v^T K[D1(U)] C_o]_ai = -(h1_ai - e_i S1_ai) + a_x/2 [C_v^T K[D1_oo] C_o]_ai,
a Hermitian positive-definite system solved by preconditioned conjugate gradients.
Shielding: sigma_N = sigma_dia + sigma_para, sigma_dia = Tr D h11_N (GIAO diamagnetic integrals),
sigma_para = Tr D1 h01_N (paramagnetic nuclear-spin integrals), times alpha^2 1e6.

The GIAO two-electron derivative terms are density fitted with the mean field's auxiliary basis on its device
(three-centre integrals of a raised Cartesian basis, single-precision transforms; 0.02 ppm from the exact terms on
alanine/pcSseg-2), or exact (libcint four-centre integrals on the CPU, as GPU4PySCF does). Everything else runs on the
device of the mean field. Linearly dependent bases (fewer orbitals than basis functions) are handled.
"""
from __future__ import annotations

import os
import time

import numpy as np

ALPHA = 7.2973525693e-3  # fine-structure constant (CODATA 2018, PySCF's nist.ALPHA)
G_ELECTRON = 2.00231930436256  # free-electron g-factor (CODATA 2018)
MP_ME_RATIO = 1836.15267343  # proton-to-electron mass ratio (CODATA 2018)
HARTREE_TO_MHZ = 6.579683920502e9  # E_h / h in MHz (CODATA 2018)
KB_HA_PER_K = 3.1668115634556e-6  # Boltzmann constant in Hartree / K (CODATA 2018)
LEVI = np.zeros((3, 3, 3))
LEVI[0, 1, 2] = LEVI[1, 2, 0] = LEVI[2, 0, 1] = 1.0
LEVI[0, 2, 1] = LEVI[2, 1, 0] = LEVI[1, 0, 2] = -1.0

# Standard NMR nuclear g-factors g_N = mu_N_moment / (mu_N * I) (IUPAC / CODATA).
# Default per-element table uses the primary NMR-active isotope; explicit isotope names are also supported.
NUCLEAR_G_ISOTOPES = {
    "1H": 5.5856946893,
    "2H": 0.8574382338,
    "6Li": 0.8220473,
    "7Li": 2.170951,
    "10B": 0.60021493,
    "11B": 1.7924326,
    "13C": 1.4048236,
    "14N": 0.40376100,
    "15N": -0.5663784,
    "17O": -0.757516,
    "19F": 5.257736,
    "23Na": 1.478347,
    "27Al": 1.4566028,
    "29Si": -1.11058,
    "31P": 2.26320,
    "33S": 0.429214,
    "35Cl": 0.5479162,
    "37Cl": 0.4560820,
    "51V": 1.47106,
    "55Mn": 1.38748,
    "57Fe": 0.181246,
    "59Co": 1.322,
    "63Cu": 1.4822,
    "77Se": 1.07008,
    "79Br": 1.40427,
    "119Sn": -2.09456,
    "195Pt": 1.2190,
}

NUCLEAR_G_FACTORS = {
    "H": NUCLEAR_G_ISOTOPES["1H"],
    "D": NUCLEAR_G_ISOTOPES["2H"],
    "Li": NUCLEAR_G_ISOTOPES["7Li"],
    "B": NUCLEAR_G_ISOTOPES["11B"],
    "C": NUCLEAR_G_ISOTOPES["13C"],
    "N": NUCLEAR_G_ISOTOPES["14N"],
    "O": NUCLEAR_G_ISOTOPES["17O"],
    "F": NUCLEAR_G_ISOTOPES["19F"],
    "Na": NUCLEAR_G_ISOTOPES["23Na"],
    "Al": NUCLEAR_G_ISOTOPES["27Al"],
    "Si": NUCLEAR_G_ISOTOPES["29Si"],
    "P": NUCLEAR_G_ISOTOPES["31P"],
    "S": NUCLEAR_G_ISOTOPES["33S"],
    "Cl": NUCLEAR_G_ISOTOPES["35Cl"],
    "V": NUCLEAR_G_ISOTOPES["51V"],
    "Mn": NUCLEAR_G_ISOTOPES["55Mn"],
    "Fe": NUCLEAR_G_ISOTOPES["57Fe"],
    "Co": NUCLEAR_G_ISOTOPES["59Co"],
    "Cu": NUCLEAR_G_ISOTOPES["63Cu"],
    "Se": NUCLEAR_G_ISOTOPES["77Se"],
    "Br": NUCLEAR_G_ISOTOPES["79Br"],
    "Sn": NUCLEAR_G_ISOTOPES["119Sn"],
    "Pt": NUCLEAR_G_ISOTOPES["195Pt"],
}


def _xp(a):
    try:
        import cupy
        if isinstance(a, cupy.ndarray):
            return cupy
    except ImportError:
        pass
    return np


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _ao_evaluator(mol, xp):
    """f(coords) -> AO values and gradients (4, ngrid, nao) in the molecule's AO order."""
    if xp is np:
        from pyscf.dft import numint
        return lambda coords: numint.eval_ao(mol, coords, deriv=1)
    from gpu4pyscf.dft import numint
    opt = numint._GDFTOpt.from_mol(mol)
    return lambda coords: numint.eval_ao(mol, coords, deriv=1, gdftopt=opt)


def vxc_giao(mf, dm, block=16384, timings=None, single=None):
    """Imaginary part of the London-orbital derivative of the XC matrix, (3, nao, nao), antisymmetric.

    single (default: on a GPU): the elementwise work and the per-block products in single precision,
    accumulated in double (7e-7 of 0.95 on alanine/pcSseg-2)."""
    t0 = time.perf_counter()
    mol, ni, grids = mf.mol, mf._numint, mf.grids
    xp = _xp(dm)
    if single is None:
        single = xp is not np
    xctype = ni._xc_type(mf.xc)
    if xctype == "HF":
        if timings is not None:
            timings["vxc_giao"] = time.perf_counter() - t0
        return xp.zeros((3, mol.nao, mol.nao))
    if xctype not in ("LDA", "GGA"):
        raise NotImplementedError(f"GIAO XC term for {xctype} functionals")
    aoc = xp.asarray(mol.atom_coords()[[int(s.split()[0]) for s in mol.ao_labels()]])  # R_mu (nao, 3)
    coords_all, weights_all = xp.asarray(grids.coords), xp.asarray(grids.weights)
    nao = mol.nao
    vmat = xp.zeros((3, nao, nao))
    eval_ao = _ao_evaluator(mol, xp)
    for p0 in range(0, len(weights_all), block):
        coords, w = coords_all[p0:p0 + block], weights_all[p0:p0 + block]
        ao = eval_ao(coords)                                 # (4, ng, nao)
        phi, dphi = ao[0], ao[1:4]
        dphi_d = phi @ dm                                    # (ng, nao)
        rho0 = xp.einsum("pi,pi->p", dphi_d, phi)
        if xctype == "LDA":
            rho = rho0
        else:
            grad = 2.0 * xp.einsum("xpi,pi->xp", dphi, dphi_d)
            rho = xp.vstack([rho0[None], grad])
        vxc = ni.eval_xc_eff(mf.xc, rho, deriv=1, xctype=xctype)[1]
        vxc = xp.asarray(vxc).reshape(-1, len(w)) * w        # (1 or 4, ng)
        # g_x,mu(r) = 1/2 (R_mu x r)_x phi_mu(r); d_a g_x,mu = 1/2 [(R_mu x r)_x d_a phi_mu + (R_mu x e_a)_x phi_mu]
        dt = xp.float32 if single else xp.float64
        af = aoc.astype(dt)
        phi_, dphi_, vxc_ = phi.astype(dt), dphi.astype(dt), vxc.astype(dt)
        # (R_mu x r)_x / 2 in float64 before narrowing so large |R_mu| does not cancel R_mu x R_mu in float32
        rxr = xp.stack([0.5 * (aoc[None, :, (x + 1) % 3] * coords[:, (x + 2) % 3, None]
                               - aoc[None, :, (x + 2) % 3] * coords[:, (x + 1) % 3, None]) for x in range(3)]).astype(dt)
        g = rxr * phi_[None]
        # bra side: sum_p w [v0 g_mu + v_a d_a g_mu] phi_nu + w v_a g_mu d_a phi_nu, with
        # d_a (R_mu x r)_x / 2 = (R_mu x e_a)_x / 2 = eps_x y a R_mu,y / 2
        left = g * vxc_[0][None, :, None]
        if xctype == "GGA":
            for a in range(3):
                left += rxr * (dphi_[a] * vxc_[1 + a][:, None])[None]
                for x in range(3):
                    for y in range(3):
                        if LEVI[x, y, a]:
                            left[x] += (0.5 * LEVI[x, y, a]) * af[None, :, y] * (phi_ * vxc_[1 + a][:, None])
        # one product per field direction: [left | g v_1 | g v_2 | g v_3]^T [phi; d_1 phi; d_2 phi; d_3 phi]
        # (single precision per block when asked, accumulated in double)
        rhs = (ao if xctype == "GGA" else ao[:1]).reshape(-1, nao).astype(dt)
        for x in range(3):
            if xctype == "GGA":
                lhs = xp.concatenate([left[x]] + [g[x] * vxc_[1 + a][:, None] for a in range(3)], axis=0)
            else:
                lhs = left[x]
            vmat[x] += (lhs.astype(dt).T @ rhs).astype(xp.float64)
    if timings is not None:
        timings["vxc_giao"] = time.perf_counter() - t0
    return vmat - vmat.transpose(0, 2, 1)


def vxc_giao_uks(mf, dm, block=16384, timings=None, single=None):
    """Spin-polarized GIAO XC terms (v_a, v_b), each (3, nao, nao) antisymmetric (PySCF / CuPy fallback)."""
    t0 = time.perf_counter()
    mol, ni, grids = mf.mol, mf._numint, mf.grids
    dm_a, dm_b = dm[0], dm[1]
    xp = _xp(dm_a)
    if single is None:
        single = xp is not np
    xctype = ni._xc_type(mf.xc)
    if xctype == "HF":
        if timings is not None:
            timings["vxc_giao"] = time.perf_counter() - t0
        z = xp.zeros((3, mol.nao, mol.nao))
        return z, z.copy()
    if xctype not in ("LDA", "GGA"):
        raise NotImplementedError(f"GIAO XC term for {xctype} functionals")
    aoc = xp.asarray(mol.atom_coords()[[int(s.split()[0]) for s in mol.ao_labels()]])
    coords_all, weights_all = xp.asarray(grids.coords), xp.asarray(grids.weights)
    nao = mol.nao
    vmat = [xp.zeros((3, nao, nao)), xp.zeros((3, nao, nao))]
    eval_ao = _ao_evaluator(mol, xp)
    for p0 in range(0, len(weights_all), block):
        coords, w = coords_all[p0:p0 + block], weights_all[p0:p0 + block]
        ao = eval_ao(coords)
        phi, dphi = ao[0], ao[1:4]
        rhos = []
        for dm_s in (dm_a, dm_b):
            dphi_d = phi @ dm_s
            rho0 = xp.einsum("pi,pi->p", dphi_d, phi)
            if xctype == "LDA":
                rhos.append(rho0)
            else:
                grad = 2.0 * xp.einsum("xpi,pi->xp", dphi, dphi_d)
                rhos.append(xp.vstack([rho0[None], grad]))
        vxc_both = ni.eval_xc_eff(mf.xc, xp.stack(rhos), deriv=1, xctype=xctype)[1]
        vxc_both = xp.asarray(vxc_both).reshape(2, -1, len(w)) * w
        dt = xp.float32 if single else xp.float64
        af = aoc.astype(dt)
        phi_, dphi_ = phi.astype(dt), dphi.astype(dt)
        rxr = xp.stack([0.5 * (aoc[None, :, (x + 1) % 3] * coords[:, (x + 2) % 3, None]
                               - aoc[None, :, (x + 2) % 3] * coords[:, (x + 1) % 3, None]) for x in range(3)]).astype(dt)
        g = rxr * phi_[None]
        rhs = (ao if xctype == "GGA" else ao[:1]).reshape(-1, nao).astype(dt)
        for s in range(2):
            vxc_ = vxc_both[s].astype(dt)
            left = g * vxc_[0][None, :, None]
            if xctype == "GGA":
                for a in range(3):
                    left += rxr * (dphi_[a] * vxc_[1 + a][:, None])[None]
                    for x in range(3):
                        for y in range(3):
                            if LEVI[x, y, a]:
                                left[x] += (0.5 * LEVI[x, y, a]) * af[None, :, y] * (phi_ * vxc_[1 + a][:, None])
            for x in range(3):
                if xctype == "GGA":
                    lhs = xp.concatenate([left[x]] + [g[x] * vxc_[1 + a][:, None] for a in range(3)], axis=0)
                else:
                    lhs = left[x]
                vmat[s][x] += (lhs.astype(dt).T @ rhs).astype(xp.float64)
    if timings is not None:
        timings["vxc_giao"] = time.perf_counter() - t0
    return vmat[0] - vmat[0].transpose(0, 2, 1), vmat[1] - vmat[1].transpose(0, 2, 1)


def jk_giao(mol, dm, timings=None):
    """Imaginary parts of the London-orbital derivatives of J[D] and K[D], each (3, nao, nao) (libcint, CPU)."""
    from pyscf.scf import _vhf
    t0 = time.perf_counter()
    vj, vk = _vhf.direct_mapdm(mol._add_suffix("int2e_ig1"), "a4ij", ("lk->s1ij", "jk->s1il"), _host(dm), 3,
                               mol._atm, mol._bas, mol._env)
    vk = vk - vk.transpose(0, 2, 1)
    if timings is not None:
        timings["jk_giao"] = time.perf_counter() - t0
    return -vj, -vk


def _cart_common_fac(l):
    """libcint's CINTcommon_fac_sp(l) for Cartesian GTOs: 1/sqrt(4pi) for s, sqrt(3/(4pi)) for p, 1 for l >= 2."""
    if l == 0:
        return 1.0 / np.sqrt(4.0 * np.pi)
    if l == 1:
        return np.sqrt(3.0 / (4.0 * np.pi))
    return 1.0


def _raised_basis(mol):
    """The Cartesian copy of mol's basis, the same shells with l + 1 ("up", same radial coefficients), and
    gather indices/scales mrow (3, nao_cart), mval (3, nao_cart) with (r - R_nu)_d chi_nu = mval[d, nu] up_{mrow[d, nu]}."""
    from pyscf import gto
    molc = mol.copy()
    molc.cart = True
    molc.build()
    up = molc.copy()
    up._bas = molc._bas.copy()
    up._bas[:, gto.ANG_OF] += 1

    def powers(l):
        return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]

    nc = molc.nao
    mrow = np.empty((3, nc), dtype=np.int64)
    mval = np.empty((3, nc), dtype=np.float64)
    lc, lu = molc.ao_loc_nr(), up.ao_loc_nr()
    for sh in range(molc.nbas):
        l = molc.bas_angular(sh)
        pw, pu = powers(l), powers(l + 1)
        ratio = _cart_common_fac(l) / _cart_common_fac(l + 1)
        for c in range(molc.bas_nctr(sh)):
            for i, pp in enumerate(pw):
                col = lc[sh] + c * len(pw) + i
                for d in range(3):
                    q = list(pp)
                    q[d] += 1
                    mrow[d, col] = lu[sh] + c * len(pu) + pu.index(tuple(q))
                    mval[d, col] = ratio
    return molc, up, mrow, mval


def _int3c(molA, aux, xp):
    """(mu nu | P) over all of molA's functions, (naoA, naoA, naux) on the device of xp."""
    if xp is np:
        from pyscf import df
        return df.incore.aux_e2(molA, aux, "int3c2e", aosym="s1").reshape(molA.nao, molA.nao, -1)
    from gpu4pyscf.df import int3c2e
    return int3c2e.get_int3c2e(molA, aux, aosym=False)


def _int3c_cross(molc, up, allm, aux, xp):
    """(mu_c up | P_c) cross-block, (molc.nao, up.nao, aux.nao) on the device of xp."""
    if xp is np:
        from pyscf import gto
        atm, bas, env = gto.mole.conc_env(allm._atm, allm._bas, allm._env, aux._atm, aux._bas, aux._env)
        shls_slice = (0, molc.nbas, molc.nbas, allm.nbas, allm.nbas, allm.nbas + aux.nbas)
        return gto.getints("int3c2e_cart", atm, bas, env, shls_slice=shls_slice)
    from gpu4pyscf.df import int3c2e
    return int3c2e.get_int3c2e(allm, aux, aosym=False)[:molc.nao, molc.nao:, :]


def jk_giao_df(mol, auxmol, dm, mocc, aux_block=None, timings=None, c_ext_far=None):
    """Density-fitted J^(1), K^(1) (as jk_giao): (g_x mu nu | kl) ~ sum_PQ (g_x mu nu | P) (P|Q)^-1 (Q | kl) with
    (g_x mu nu | P) = -1/2 [(R_mu - R_nu) x (mu r nu | P)]_x, (mu r nu|P) from ordinary three-centre integrals over
    the raised basis (_raised_basis). dm = 2 mocc mocc^T (or general dm for J, K of 2 mocc mocc^T). On the device
    of dm. Optional raw-aux c_ext_far is subtracted from cfit for exact far-field RI embedding GIAO."""
    t0 = time.perf_counter()
    xp = _xp(dm)
    nao, naux = mol.nao, auxmol.nao
    molc, up, mrow_h, mval_h = _raised_basis(mol)
    allm = molc + up
    nc = molc.nao
    T = xp.asarray(mol.cart2sph_coeff())                         # (nc, nao)
    auxc = auxmol.copy()
    auxc.cart = True
    auxc.build()
    Ta = auxmol.cart2sph_coeff()                                 # (nauxc, naux), block diagonal per shell
    Rn = xp.asarray(mol.atom_coords()[[int(s.split()[0]) for s in mol.ao_labels()]])
    dR = Rn[:, None, :] - Rn[None, :, :]                         # R_mu - R_nu
    ints = _int3c(mol, auxmol, xp)                               # (nao, nao, naux)
    j2c = xp.asarray(auxmol.intor("int2c2e"))
    rho = xp.einsum("ijP,ji->P", ints, dm)
    # (P|Q)^-1 as a pseudo-inverse over eigenvalues above 1e-9 (PySCF's linear-dependence threshold): auxiliary
    # sets of compressed or crowded geometries have a singular metric, and a plain solve amplifies its null space
    wj, vj2 = xp.linalg.eigh(j2c)
    keep = wj > 1e-9
    xh = vj2[:, keep] / xp.sqrt(wj[keep])[None, :]               # (naux, nkeep)
    cfit = xh @ (xh.T @ rho)
    if c_ext_far is not None:
        cfit = cfit - xp.asarray(c_ext_far)
    nocc = mocc.shape[1]
    if nocc > 0:
        bprime = (xh @ (xh.T @ ints.reshape(nao * nao, naux).T)).reshape(naux, nao, nao)  # (P|Q)^-1 (Q|kl)
        bc = xp.einsum("Pkl,ko->Pol", bprime, mocc)                  # (naux, nocc, nao)
        del bprime
    else:
        bc = None
    vj = xp.zeros((3, nao, nao))
    vk = xp.zeros((3, nao, nao))
    aloc_c, aloc = auxc.ao_loc_nr(), auxmol.ao_loc_nr()
    step = aux_block or max(1, auxc.nbas // 8)
    mrow = [xp.asarray(mrow_h[d]) for d in range(3)]
    mval = [xp.asarray(mval_h[d], dtype=xp.float32) for d in range(3)]
    Tf = T.astype(xp.float32)
    tt = {"int3c": 0.0, "transform": 0.0, "contract": 0.0, "setup": time.perf_counter() - t0}

    def tick(key, t):
        if xp is not np:
            xp.cuda.Device().synchronize()
        now = time.perf_counter()
        tt[key] += now - t
        return now

    for s0 in range(0, auxc.nbas, step):
        s1_ = min(auxc.nbas, s0 + step)
        sub = auxc.copy()
        sub._bas = auxc._bas[s0:s1_]
        pc0, pc1, p0, p1 = aloc_c[s0], aloc_c[s1_], aloc[s0], aloc[s1_]
        nP = p1 - p0
        t = time.perf_counter()
        w = _int3c_cross(molc, up, allm, sub, xp)                    # (nc, nup, nPc): (mu_c | up | P_c)
        t = tick("int3c", t)
        # single precision from here (rounding 1e-7, far below the fitting error); M is a scaled gather
        w = (w.reshape(nc * up.nao, pc1 - pc0) @ xp.asarray(Ta[pc0:pc1, p0:p1])).astype(xp.float32)
        w = xp.ascontiguousarray(w.reshape(nc, up.nao, nP).transpose(2, 0, 1))   # (nP, nc, nup)
        w = Tf.T @ w                                                 # (nP, nao, nup)
        blk = ints[:, :, p0:p1].transpose(2, 0, 1)                  # (nP, nao, nao)
        r = []
        for d in range(3):
            x = w[:, :, mrow[d]] * mval[d]                           # (nP, nao, nc): (mu (r - R_nu)_d nu_c | P)
            x = (x @ Tf).astype(xp.float64)                          # (nP, nao, nao)
            r.append(x + Rn[None, None, :, d] * blk)                 # (mu r_d nu | P)
        del w, x
        t = tick("transform", t)
        for xx in range(3):
            y, z = (xx + 1) % 3, (xx + 2) % 3
            # g_x = -1/2 [(R_mu - R_nu)_y r_z - (R_mu - R_nu)_z r_y]
            g = -0.5 * (dR[None, :, :, y] * r[z] - dR[None, :, :, z] * r[y])    # (nP, nao, nao)
            vj[xx] += xp.tensordot(cfit[p0:p1], g, axes=(0, 0))
            if nocc > 0:
                gc = (g @ mocc).transpose(1, 0, 2).reshape(nao, nP * nocc)        # (nao, nP nocc)
                vk[xx] += 2.0 * gc @ bc[p0:p1].reshape(nP * nocc, nao)
        del r, g
        if nocc > 0:
            del gc
        t = tick("contract", t)
    vk = vk - vk.transpose(0, 2, 1)
    if timings is not None:
        timings["jk_giao"] = time.perf_counter() - t0
        timings.update({"jk_giao_" + k: v for k, v in tt.items()})
    return -vj, -vk


def _get_k(mf, dms, xp):
    """K[D] for antisymmetric densities (n, nao, nao)."""
    vk = mf.get_k(mf.mol, dms, hermi=2)
    return xp.asarray(vk)


def _auxmol(mf):
    wdf = getattr(mf, "with_df", None)
    if wdf is None:
        raise ValueError("giao_2e='df' needs a density-fitted mean field (mf.density_fit())")
    if getattr(wdf, "auxmol", None) is None:
        wdf.build()
    return wdf.auxmol


def _pcg(apply_a, b, de, tol, max_cycle, verbose=False):
    """Preconditioned CG from zero for the three directions of A u = b (NumPy); (u, iterations, residual)."""
    u = np.zeros_like(b)
    bn = np.sqrt(np.einsum("xai,xai->x", b, b))
    nz = bn > 0
    r = b.copy()
    z = r / de[None]
    p = z.copy()
    rz = np.einsum("xai,xai->x", r, z)
    it = 0
    for it in range(1, max_cycle + 1):
        ap = apply_a(p)
        pap = np.einsum("xai,xai->x", p, ap)
        active = (rz > 0) & (pap > 0)
        if not active.any():
            break
        alpha = np.where(active, rz / np.where(active, pap, 1.0), 0.0)
        u = u + alpha[:, None, None] * p
        r = r - alpha[:, None, None] * ap
        rel = np.where(nz, np.sqrt(np.einsum("xai,xai->x", r, r)) / np.where(nz, bn, 1.0), 0.0)
        if verbose:
            print(f"  CG {it} residual {rel.max():.2e}", flush=True)
        if rel.max() < tol:
            break
        z = r / de[None]
        rzn = np.einsum("xai,xai->x", r, z)
        beta = np.where(active, rzn / np.where(active, rz, 1.0), 0.0)
        p = np.where(active[:, None, None], z + beta[:, None, None] * p, 0.0)
        rz = np.where(active, rzn, 0.0)
    return u, it, r


def _cphf_refined(apply_a, rhs, de, tol, max_cycle, fit, verbose=False, all_single=False, *, inner_apply=None):
    """A u = rhs with single-precision K in the CG steps: the first solution's A u in double precision, the
    corrections' A du from their CG residuals (single precision, errors ~1e-7 |du|). all_single: the first
    A u in single precision too (K errors ~1e-7 |K u|). fit may be a single DensityFit or a sequence of them.

    With a distinct inner_apply, its recursive residual says nothing about A.
    Check every correction with the original FP64 operator; restart exact PCG
    from zero on stagnation, nonfinite corrections or exhaustion of the outer loop.
    """
    fits = list(fit) if isinstance(fit, (list, tuple)) else [fit]
    bn = np.sqrt(np.einsum("xai,xai->x", rhs, rhs))
    nz = bn > 0
    u = np.zeros_like(rhs)
    r = rhs
    res, its = 1.0, 0
    for outer in range(6):
        inner = max(1e-5, 0.3 * tol / res) if outer else 1e-5
        for fk in fits:
            fk.set_k_single(True)
        try:
            du, n, r_in = _pcg(apply_a if inner_apply is None else inner_apply, r, de,
                               min(inner, 0.1), max_cycle, verbose)
        finally:
            for fk in fits:
                fk.set_k_single(False)
        if inner_apply is not None and not np.isfinite(du).all():
            break
        u, its = u + du, its + n
        previous = res
        if inner_apply is not None:
            r = rhs - apply_a(u)
        elif outer == 0 or (not all_single and tol < 1e-9):
            for fk in fits:
                fk.set_k_single(all_single)
            try:
                r = rhs - apply_a(u)
            finally:
                for fk in fits:
                    fk.set_k_single(False)
        else:
            r = r_in
        res = float(np.where(nz, np.sqrt(np.einsum("xai,xai->x", r, r)) / np.where(nz, bn, 1.0), 0.0).max())
        if verbose:
            print(f"CPHF refinement {outer} residual {res:.2e}", flush=True)
        if res < tol:
            return u, its
        if inner_apply is not None and (not np.isfinite(res) or res >= 0.9 * previous):
            break
    if inner_apply is not None:
        return _pcg(apply_a, rhs, de, tol, max_cycle, verbose)[:2]
    import warnings
    warnings.warn(f"CPHF refinement not converged (residual {res:.1e}, tol {tol:.0e})")
    return u, its


def _atom_terms(mol, dmh, keep_h01=True, symmetry=False):
    """Diamagnetic shielding (natm, 3, 3) of the density dmh and the paramagnetic operators <prinvxp> (natm, 3,
    nao, nao) at each nucleus, or None without keep_h01 (mol is a private copy: with_rinv_origin changes its
    environment)."""
    natm, nao = mol.natm, mol.nao
    dia = np.zeros((natm, 3, 3))
    h01 = np.empty((natm, 3, nao, nao)) if keep_h01 else None
    for a in range(natm):
        with mol.with_rinv_origin(mol.atom_coord(a)):
            if keep_h01:
                h01[a] = mol.intor("int1e_prinvxp", 3, hermi=2 if symmetry else 0)
            # Only the *sum* is the real, symmetric mixed field/moment
            # derivative. Take the same triangle of both terms before combining.
            h01g = mol.intor("int1e_a01gp", 9, hermi=int(symmetry)).reshape(3, 3, nao, nao)
            h11 = mol.intor("int1e_giao_a11part", 9, hermi=int(symmetry)).reshape(3, 3, nao, nao)
        if symmetry:
            # Trace after contraction avoids a third 9 x nao x nao tensor.
            b = np.einsum("xyuv,vu->xy", h11, dmh)
            b.flat[::4] -= np.trace(b)
            dia[a] = b + np.einsum("xyuv,vu->xy", h01g, dmh)
        else:
            tr = h11[0, 0] + h11[1, 1] + h11[2, 2]
            for x in range(3):
                h11[x, x] -= tr
            dia[a] = np.einsum("xyuv,vu->xy", h11 + h01g, dmh)
    return dia, h01


_MGGA_KINDS = frozenset((
    "r2scan", "sr_r2scan_drpa", "sr_r2scan", "sr_r2scan_ityh_drpa", "sr_r2scan_ityh",
    "sr_r2scan_ityh_sosex", "sr_r2scan_ityh_axk", "sr_r2scan_ityh_drpa_damp",
))


def _field_integrals(mol):
    """First-order one-electron Hamiltonian and overlap, independent of the DF and XC derivatives."""
    h1 = -0.5 * mol.intor("int1e_giao_irjxp", 3)
    h1 -= mol.intor("int1e_igkin", 3)
    h1 -= mol.intor("int1e_ignuc", 3)
    if mol.has_ecp():
        h1 -= mol.intor_asymmetric("ECPscalar_ignuc", 3)
    return h1, -mol.intor("int1e_igovlp", 3)


def _occupied_exchange(fit, co, left, cosx, single, cached, project=False):
    """K[D1_oo] with left = -Co S1_oo. COSX takes the antisymmetric product explicitly."""
    if cosx:
        fit.set_k_snk_right(co)
    elif not cached:
        fit.set_k_right(co)
    fit.set_k_single(single)
    try:
        return fit._exchange_right(left if cosx else 2.0 * left, anti=cosx, cosx=cosx, project=co if project else None)
    finally:
        fit.set_k_single(False)


def _native_df_rhs(mf, dm, co, cv, eo, cosx, single, timings, extra_h1=None, c_ext_far=None):
    """Overlap one-electron terms with the device derivatives; transfer only occupied columns for in-core hybrids."""
    from concurrent.futures import ThreadPoolExecutor

    fit, hyb = mf.fit, mf.hyb
    cached = bool(hyb) and not cosx and fit._in_core_df
    project = cached and 0 < co.shape[1] <= fit.nao
    if c_ext_far is not None and not project:   # the projected pass takes the RI potential along; otherwise one J pass
        j_far = fit.giao_jk(None, c_ext_far=c_ext_far, need_k=False)[0]
        extra_h1 = j_far if extra_h1 is None else extra_h1 + j_far

    def fields():
        if prepared is None:
            h1, s1 = _field_integrals(mf.mol.copy())
        else:
            h1, s1 = prepared
        if extra_h1 is not None:
            h1 += extra_h1
        so = s1 @ co
        rotation = -(co.T @ so)
        left = co @ rotation
        so *= eo
        so -= h1 @ co
        return so, left, rotation

    def magnetic_jk(minus_j, minus_k):
        # The C API already supplies the sign for the *negative* field Hamiltonian.
        if hyb:
            minus_k *= 0.5 * hyb
            minus_j -= minus_k
        return minus_j @ co

    start = time.perf_counter()
    with ThreadPoolExecutor(1) as pool:
        prepared = getattr(mf, "_prepared_fields", None)
        if prepared is not None:
            mf._prepared_fields = None
        field = pool.submit(fields)
        timings["core_giao_gpu"] = prepared is not None
        t = time.perf_counter()
        timings["int1e"] = t - start
        if mf.kind is not None:
            if project:
                xc_o = fit._vxc_giao_project(co, mf.kind, mf.x_scale, mf.c_scale)
            else:
                vxc = fit.vxc_giao(None, mf.kind, mf.x_scale, mf.c_scale, factors=np.sqrt(2.0) * co)
                xc = pool.submit(np.matmul, vxc, co)
                del vxc
        timings["vxc_giao"] = time.perf_counter() - t if mf.kind is not None else 0.0
        t = time.perf_counter()
        if project:
            jk_o = fit._giao_jk_project(co, dm, hyb, c_ext_far)
        else:
            minus_j, minus_k = fit._giao_jk_raw(co, dm, cached)
        timings["jk_giao"] = time.perf_counter() - t

        # Only exposed worker time counts. Project J/K alongside the occupied exchange.
        t = time.perf_counter()
        rhs_o, left, rotation = field.result()
        timings["int1e"] += time.perf_counter() - t
        if mf.kind is not None:
            t = time.perf_counter()
            rhs_o -= xc_o if project else xc.result()
            timings["vxc_giao"] += time.perf_counter() - t
        t = time.perf_counter()
        if hyb:
            if not project:
                jk = pool.submit(magnetic_jk, minus_j, minus_k)
            if project and 3 * co.shape[1] <= fit.nao:
                k1 = fit._giao_occupied(co, rotation)
            else:
                k1 = _occupied_exchange(fit, co, left, cosx, single, cached, project)
            rhs_o += 0.5 * hyb * (k1 if project else k1 @ co)
            rhs_o += jk_o if project else jk.result()
        else:
            rhs_o += minus_j @ co
    rhs = cv.T @ rhs_o
    timings["cphf"] = time.perf_counter() - t
    return rhs, left


def _spin_rhs(mf, Co, Cv, eo, h1, s1, hyb, occ_factor, native, use_cosx, single, xp, *, k_fits=None):
    """Unprojected field operators to virtual-occupied RHS and occupied response factor."""
    so = s1 @ Co
    rotation = Co.T @ so
    rotation *= -0.5 * occ_factor
    left = Co @ rotation
    so *= eo
    so -= h1 @ Co
    if native:
        if k_fits is None:
            k_fits = [(mf.fit, hyb)] if hyb else []
        else:
            k_fits = [(fk, wk) for fk, wk in k_fits if wk != 0.0]
        if Co.shape[1]:
            for fk, wk in k_fits:
                # Single RHS K[D1_oo] call in FP64 (matches _giao_occupied) so UKS == RKS within 1e-6 ppm.
                k1 = _occupied_exchange(fk, Co, left, use_cosx, False, cached=False)
                so += (wk / occ_factor) * (k1 @ Co)
    elif hyb and Co.shape[1]:
        k1 = _get_k(mf, 2.0 * (left @ Co.T), xp)
        so += (hyb / occ_factor) * (k1 @ Co)
    return Cv.T @ so, left


def _solve_cphf_spin(mf, Co, Cv, eo, ev, rhs, left, hyb, occ_factor, native, use_cosx, cphf_single, tol,
                     max_cycle, verbose, xp, timings, *, k_fits=None, cur_fit=None, cur_spin=None):
    """Host CG for one spin channel; D = occ_factor Co Co^T, F1[D1] = -hyb/occ_factor K[D1].
    Supports range-separated hybrids (k_fits = [(fit, weight), ...]) and Dobson c-mGGA current response."""
    if native:
        if k_fits is None:
            k_fits = [(mf.fit, hyb)] if hyb else []
        else:
            k_fits = [(fk, wk) for fk, wk in k_fits if wk != 0.0]
    else:
        k_fits = []
    has_current = native and (cur_fit is not None and cur_spin is not None)
    de = ev[:, None] - eo[None, :]

    def apply_a(u):
        out = de[None] * u
        factors = Cv @ (u if occ_factor == 1.0 else occ_factor * u)
        if native:
            for fk, wk in k_fits:
                # K[A Co^T - Co A^T] with B Co already cached by the RHS.
                k = fk._exchange_right(factors, anti=True, cosx=use_cosx)
                out = out - (wk / occ_factor) * (Cv.T @ (k @ Co))
            if has_current:
                vc = cur_fit.vxc_current_kernel(cur_spin, Co, [factors[x] for x in range(3)])
                out = out - (Cv.T @ (vc @ Co))
        elif hyb:
            t = factors @ Co.T
            k = _get_k(mf, t - t.transpose(0, 2, 1), xp)
            out = out - (hyb / occ_factor) * (Cv.T @ (k @ Co))
        return out

    it = 0
    if native and k_fits and rhs.size:
        u, it = _cphf_refined(apply_a, rhs, de, tol, max_cycle, [fk for fk, _ in k_fits], verbose,
                              all_single=cphf_single)
    elif native and has_current and rhs.size:
        u, it, _ = _pcg(apply_a, rhs, de, tol, max_cycle, verbose)
    else:
        u = rhs / de[None]
    if not native and hyb and u.size:
        r = rhs - apply_a(u)
        bn = xp.sqrt(xp.einsum("xai,xai->x", rhs, rhs))

        def rel_res(rv):
            rn = xp.sqrt(xp.einsum("xai,xai->x", rv, rv))
            nz = bn > 0
            return xp.where(nz, rn / xp.where(nz, bn, 1.0), 0.0)

        res = float(_host(xp.max(rel_res(r))))
        if res >= tol:
            z = r / de[None]
            p = z.copy()
            rz = xp.einsum("xai,xai->x", r, z)
            for it in range(1, max_cycle + 1):
                ap = apply_a(p)
                pap = xp.einsum("xai,xai->x", p, ap)
                active = (rz > 0) & (pap > 0)
                if not bool(_host(xp.any(active))):
                    break
                alpha = xp.where(active, rz / xp.where(active, pap, 1.0), 0.0)
                u = u + alpha[:, None, None] * p
                r = r - alpha[:, None, None] * ap
                res = float(_host(xp.max(rel_res(r))))
                if verbose:
                    print(f"CPHF {it} residual {res:.2e}", flush=True)
                if res < tol:
                    break
                z = r / de[None]
                rzn = xp.einsum("xai,xai->x", r, z)
                beta = xp.where(active, rzn / xp.where(active, rz, 1.0), 0.0)
                p = xp.where(active[:, None, None], z + beta[:, None, None] * p, 0.0)
                rz = xp.where(active, rzn, 0.0)
            else:
                import warnings
                warnings.warn(f"CPHF not converged in {max_cycle} iterations (residual {res:.1e}, tol {tol:.0e})")
    t0 = time.perf_counter()
    # U_oo = -S1_oo/2. Antisymmetrise both blocks together, with only one AO expansion.
    a = Cv @ u
    if occ_factor != 1.0:
        a *= occ_factor
    a += left
    t = a @ Co.T
    d1 = t - t.transpose(0, 2, 1)
    timings["response_density"] += time.perf_counter() - t0
    return d1, it


def giao_shielding(mf, tol=None, max_cycle=50, verbose=False, return_parts=False, giao_2e=None,
                   current_response=None, *, probes=None, magnetic=None, loop=None):
    """GIAO orbital NMR shielding tensors (natm, 3, 3) ppm of a converged closed-shell (RKS/RHF/NativeRKS/TenXC)
    or open-shell collinear unrestricted (UKS/UHF/NativeUKS/TenXC) mean field, with full meta-GGA, Dobson
    current-density (c-mGGA), range-separated hybrid (RSH), implicit-solvent, and embedding support.

    giao_2e: "exact" (libcint four-centre derivative integrals on the CPU) or "df" (density fitting with the
    mean field's auxiliary basis, on its device); default "df" for density-fitted mean fields.
    current_response: bool or None (None follows mf.current_response, True for c-r2SCAN/c-r2SCAN0/TenXC).
    probes: native MagneticProbes in bohr, replacing the default nuclear observation sites.
    magnetic: optional MagneticModel on a closed-shell native response. With return_parts=True,
    parts['magnetic'] contains the separate correction, base, features and linear design in ppm;
    dia and para remain the uncorrected tensors. No additional response solves.
    loop: optional LoopConfig to modify the native closed-shell device CPHF source and Hessian."""
    t_all = time.perf_counter()
    timings = {}
    tol = float(os.environ.get("LOUPDFT_NMR_TOL", 1e-7)) if tol is None else tol
    mol = mf.mol
    mc_arr = mf.mo_coeff
    is_tenxc = hasattr(mf, "sr_kind") and hasattr(mf, "a_lr_scf") and hasattr(mf, "omega")
    if is_tenxc:
        if getattr(mf, "restricted_open", False):
            raise NotImplementedError("GIAO shielding for TenXC requires closed-shell or unrestricted (UKS) orbitals")
        mf._ensure_scf_fits()
    is_uks = (getattr(mc_arr, "ndim", 2) == 3) or (isinstance(mc_arr, (tuple, list)) and len(mc_arr) == 2)
    if mol.spin != 0 and not is_uks:
        raise NotImplementedError("GIAO shielding requires restricted (spin=0) or unrestricted (NativeUKS/UKS) mean fields")
    native = is_tenxc or (getattr(mf, "fit", None) is not None and hasattr(mf, "x_scale"))
    if probes is not None and not native:
        raise ValueError("MagneticProbes require native GIAO contraction")
    if (magnetic is not None or loop is not None) and (not native or is_tenxc or is_uks):
        raise ValueError("magnetic and loop require a closed-shell NativeRKS response")
    if magnetic is not None:
        from .tenxc_v9_magnetic import MagneticProbes
        targets = MagneticProbes.nuclei(mol) if probes is None else probes
        probes, source_index = magnetic._probes(mol.atom_coords(), targets, return_parts)
    use_cosx = (not is_tenxc) and native and getattr(mf, "k_method", None) == "cosx"
    if use_cosx and mf.fit.auto_reason and mf._purpose != "nmr":
        raise ValueError("Automatic SCF memory rescue was not budgeted for GIAO; use shielding(device='native')")
    if giao_2e is None:
        giao_2e = "df" if (native or getattr(mf, "with_df", None) is not None) else "exact"
    xp = np if native else _xp(mc_arr[0] if is_uks else mc_arr)
    ni = getattr(mf, "_numint", None)
    fit_j = mf.fit_j if is_tenxc else getattr(mf, "fit", None)
    fit_lr = mf.fit_lr if is_tenxc else None
    a_lr_sl = 0.0
    if is_tenxc:
        omega = float(mf.omega)
        a_sr = float(mf.a_sr_scf)
        w_klr = (float(mf.a_lr_scf) - a_sr) if a_sr != 0.0 else float(mf.a_lr_scf)
        a_lr_sl = 1.0 - float(mf.a_lr_scf)
        xc_kind = mf.sr_kind
        x_scale = 1.0 - a_sr
        c_scale = float(mf.c_sr_scale)
        hyb = a_sr + w_klr
        hf_like = (a_sr != 0.0 or w_klr != 0.0)
        xctype = "MGGA" if xc_kind in _MGGA_KINDS else "GGA"
        use_current = (True if current_response is None else bool(current_response)) and (xc_kind in _MGGA_KINDS)
        if use_current and a_lr_sl != 0.0:
            raise NotImplementedError("Dobson c-mGGA current response for TenXC requires a_lr_scf == 1.0")
    elif native:
        omega, hyb, a_sr, w_klr, hf_like = 0.0, mf.hyb, mf.hyb, 0.0, mf.hyb != 0
        xc_kind, x_scale, c_scale = mf.kind, mf.x_scale, mf.c_scale
        if xc_kind is None:
            xctype = "HF"
        elif xc_kind == "lda":
            xctype = "LDA"
        elif xc_kind in _MGGA_KINDS:
            xctype = "MGGA"
        else:
            xctype = "GGA"
        use_current = (bool(getattr(mf, "current_response", False)) if current_response is None
                       else bool(current_response)) and (xc_kind in _MGGA_KINDS)
    elif ni is None:
        omega, hyb, a_sr, w_klr, xctype, hf_like, use_current = 0.0, 1.0, 1.0, 0.0, "HF", True, False
    else:
        omega, _, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=1 if is_uks else mol.spin)
        if omega != 0:
            raise NotImplementedError("range-separated hybrids")
        a_sr, w_klr, use_current = hyb, 0.0, False
        xctype = ni._xc_type(mf.xc)
        hf_like = ni.libxc.is_hybrid_xc(mf.xc) if hasattr(ni, "libxc") else hyb != 0

    solvent = getattr(mf, "solvent", None)
    embedding = getattr(mf, "embedding", None)
    # Residual refinement cannot repair rounding in the occupied RHS.
    # Use double for it and the first residual on tight solves unless overridden.
    cphf_single = os.environ.get("LOUPDFT_CPHF_F32", "1" if tol >= 1e-9 else "0") != "0"
    device_cg = False
    if is_uks:
        C_s = [xp.asarray(mc_arr[0]), xp.asarray(mc_arr[1])]
        occ_s = [xp.asarray(mf.mo_occ[0]), xp.asarray(mf.mo_occ[1])]
        e_s = [xp.asarray(mf.mo_energy[0]), xp.asarray(mf.mo_energy[1])]
        Co_s = [C_s[s][:, occ_s[s] > 0] for s in range(2)]
        Cv_s = [C_s[s][:, occ_s[s] == 0] for s in range(2)]
        eo_s = [e_s[s][occ_s[s] > 0] for s in range(2)]
        ev_s = [e_s[s][occ_s[s] == 0] for s in range(2)]
        dm_pair = mf.make_rdm1()
        dm_a, dm_b = xp.asarray(dm_pair[0]), xp.asarray(dm_pair[1])
        dm_tot = dm_a + dm_b
    else:
        C = xp.asarray(mc_arr)
        occ = xp.asarray(mf.mo_occ)
        e = xp.asarray(mf.mo_energy)
        ordered = False
        if native:
            no = np.count_nonzero(occ > 0)
            ordered = np.all(occ[:no] > 0) and np.all(occ[no:] == 0)
        if ordered:
            Co, Cv = C[:, :no], C[:, no:]
            eo, ev = e[:no], e[no:]
        else:
            Co, Cv = C[:, occ > 0], C[:, occ == 0]
            eo, ev = e[occ > 0], e[occ == 0]
        # Device CPHF + nuclear contraction forms D = 2 Co Co^T and requires a complete,
        # occupied-first orbital basis. Host CG also covers truncated spaces and verbose diagnostics.
        if loop is not None:
            timings["loop_triangles"] = 0
            if not loop.strength or no <= 1:
                loop = None
            else:
                cphf_single = False
        if (native and not is_tenxc and not use_current and (hf_like or loop is not None)
                and (not verbose or loop is not None) and mf.fit._in_core_df and ordered):
            default = "1" if len(mf.fit.gpus) > 1 or getattr(mf, "resident_scf", False) else "0"
            device_cg = ((loop is not None or os.environ.get("LOUPDFT_GTO_GPU_CPHF", default) != "0")
                         and C.shape == (mol.nao, mol.nao) and 0 < no < mol.nao and np.all(occ[:no] == 2))
        if loop is not None and not device_cg:
            raise ValueError("loop requires in-core device CPHF with complete, occupied-first orbitals")
        form_on_device = (device_cg and not use_cosx and giao_2e == "df"
                          and solvent is None and embedding is None)
        dm_tot = None if form_on_device else xp.asarray(mf.make_rdm1())
    responsive = getattr(embedding, "responsive", None)
    if responsive is not None and (probes is not None or magnetic is not None or loop is not None):
        raise ValueError("probes, magnetic and loop are not available together with responding waters")
    if responsive is not None:    # their part of the shielding needs the first-order density on the host
        device_cg = False
    timings["cphf_gpu"] = bool(device_cg)

    if not native:
        # Overlap libcint with the response. The native engine contracts both densities after CPHF.
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(1)
        keep_h01 = mol.natm * 3 * mol.nao ** 2 * 8 <= 2 ** 31
        atom_terms = pool.submit(_atom_terms, mol.copy(), _host(dm_tot), keep_h01, symmetry=True)
        pool.shutdown(wait=False)

    t0 = time.perf_counter()
    timings["prepare"] = t0 - t_all
    # Evaluate external engines on the owning thread, once, on the full spin-summed density.
    extra_h1 = c_ext_far = None
    if solvent is not None or embedding is not None:
        dm_host = _host(dm_tot)
        if solvent is not None:
            extra_h1 = solvent.giao_h1(dm_host)
        if embedding is not None:
            c_ext_far = embedding.far_field_cfit(dm_host)
            emb_h1 = embedding.giao_h1(dm_host)
            extra_h1 = emb_h1 if extra_h1 is None else extra_h1 + emb_h1
            if c_ext_far is not None and giao_2e != "df":
                # Exact electronic J has no fitted coefficients to shift. Contract just the RI potential.
                if native:
                    j_far, _ = fit_j.giao_jk(None, c_ext_far=c_ext_far, need_k=False)
                else:
                    empty = xp.empty((mol.nao, 0))
                    j_far, _ = jk_giao_df(mol, _auxmol(mf), xp.zeros_like(dm_tot), empty, c_ext_far=c_ext_far)
                extra_h1 = extra_h1 + _host(j_far)

    k_fits_native = []
    if native:
        if a_sr != 0.0:
            k_fits_native.append((fit_j, a_sr))
        if w_klr != 0.0 and fit_lr is not None:
            k_fits_native.append((fit_lr, w_klr))
    # The projected DF interface uses a closed-shell single-fit density without current response.
    native_rhs = native and not is_uks and not is_tenxc and not use_current and giao_2e == "df"
    if native_rhs:
        external_time = time.perf_counter() - t0
        rhs, left = _native_df_rhs(mf, dm_tot, Co, Cv, eo, use_cosx, cphf_single, timings, extra_h1, c_ext_far)
        timings["int1e"] += external_time
    else:
        prepared = getattr(mf, "_prepared_fields", None) if native else None
        timings["core_giao_gpu"] = prepared is not None
        if prepared is None:
            h1_1e, s1 = map(xp.asarray, _field_integrals(mol))
        else:
            h1_1e, s1 = prepared
            mf._prepared_fields = None
        if extra_h1 is not None:
            h1_1e += xp.asarray(extra_h1)
        timings["int1e"] = time.perf_counter() - t0

    timings["response_density"] = 0.0
    if is_uks:
        if xctype != "HF":
            if native:
                t1 = time.perf_counter()
                vxc1_a, vxc1_b = fit_j.vxc_giao_uks(Co_s[0], Co_s[1], xc_kind, x_scale, c_scale, omega=omega)
                if is_tenxc and a_lr_sl != 0.0:
                    full_kind = "r2scan" if mf.sr_x in ("r2scan", "r2scan_ityh") else "pbe"
                    fa1, fb1 = fit_j.vxc_giao_uks(Co_s[0], Co_s[1], full_kind, 1.0, 0.0, omega=0.0)
                    sa1, sb1 = fit_j.vxc_giao_uks(Co_s[0], Co_s[1], xc_kind, 1.0, 0.0, omega=omega)
                    vxc1_a = vxc1_a + a_lr_sl * (fa1 - sa1)
                    vxc1_b = vxc1_b + a_lr_sl * (fb1 - sb1)
                if use_current:
                    s1oo_a = Co_s[0].T @ s1 @ Co_s[0] if Co_s[0].shape[1] > 0 else None
                    s1oo_b = Co_s[1].T @ s1 @ Co_s[1] if Co_s[1].shape[1] > 0 else None
                    la = [-0.5 * Co_s[0] @ s1oo_a[x] for x in range(3)] if s1oo_a is not None else None
                    lb = [-0.5 * Co_s[1] @ s1oo_b[x] for x in range(3)] if s1oo_b is not None else None
                    vca, vcb = fit_j.vxc_giao_current_rhs_uks(
                        Co_s[0], Co_s[1], xc_kind, x_scale, c_scale, omega=omega, l_oo_a=la, l_oo_b=lb,
                    )
                    vxc1_a = vxc1_a + vca
                    vxc1_b = vxc1_b + vcb
                timings["vxc_giao"] = time.perf_counter() - t1
            else:
                vxc1_a, vxc1_b = vxc_giao_uks(mf, (dm_a, dm_b), timings=timings)
        else:
            vxc1_a = vxc1_b = 0.0
            timings["vxc_giao"] = 0.0
        if native and giao_2e == "df":
            t1 = time.perf_counter()
            need_ka_j = (a_sr != 0.0) and Co_s[0].shape[1] > 0
            vj_tot, vk_j_a2 = fit_j.giao_jk(Co_s[0], dm=dm_tot, c_ext_far=c_ext_far, need_j=True, need_k=need_ka_j)
            vk_a = (a_sr * 0.5 * vk_j_a2) if vk_j_a2 is not None else 0.0
            if a_sr != 0.0 and Co_s[1].shape[1] > 0:
                _, vk_j_b2 = fit_j.giao_jk(Co_s[1], dm=None, need_j=False, need_k=True)
                vk_b = a_sr * 0.5 * vk_j_b2
            else:
                vk_b = 0.0
            if w_klr != 0.0 and fit_lr is not None:
                if Co_s[0].shape[1] > 0:
                    _, vk_lr_a2 = fit_lr.giao_jk(Co_s[0], dm=None, need_j=False, need_k=True)
                    vk_a = vk_a + w_klr * 0.5 * vk_lr_a2
                if Co_s[1].shape[1] > 0:
                    _, vk_lr_b2 = fit_lr.giao_jk(Co_s[1], dm=None, need_j=False, need_k=True)
                    vk_b = vk_b + w_klr * 0.5 * vk_lr_b2
            timings["jk_giao"] = time.perf_counter() - t1
            h1_s = [
                h1_1e + vxc1_a + xp.asarray(vj_tot) - vk_a,
                h1_1e + vxc1_b + xp.asarray(vj_tot) - vk_b,
            ]
        elif giao_2e == "df":
            vj_tot, vk_a2 = jk_giao_df(mol, _auxmol(mf), dm_tot, Co_s[0], timings=timings, c_ext_far=c_ext_far)
            vk_a = 0.5 * vk_a2 if Co_s[0].shape[1] > 0 else None
            if hyb != 0 and Co_s[1].shape[1] > 0:
                _, vk_b2 = jk_giao_df(mol, _auxmol(mf), dm_b, Co_s[1])
                vk_b = 0.5 * vk_b2
            else:
                vk_b = None
            h1_s = [
                h1_1e + vxc1_a + xp.asarray(vj_tot) - (hyb * xp.asarray(vk_a) if (hyb != 0 and vk_a is not None) else 0.0),
                h1_1e + vxc1_b + xp.asarray(vj_tot) - (hyb * xp.asarray(vk_b) if (hyb != 0 and vk_b is not None) else 0.0),
            ]
        else:
            vj_tot, _ = jk_giao(mol, dm_tot, timings)
            if hyb != 0:
                vk_a = jk_giao(mol, dm_a)[1] if Co_s[0].shape[1] > 0 else None
                vk_b = jk_giao(mol, dm_b)[1] if Co_s[1].shape[1] > 0 else None
            else:
                vk_a = vk_b = None
            h1_s = [
                h1_1e + vxc1_a + xp.asarray(vj_tot) - (hyb * xp.asarray(vk_a) if (hyb != 0 and vk_a is not None) else 0.0),
                h1_1e + vxc1_b + xp.asarray(vj_tot) - (hyb * xp.asarray(vk_b) if (hyb != 0 and vk_b is not None) else 0.0),
            ]
        # Reserve the exchange-right cache for the larger spin before solving the smaller one.
        t0 = time.perf_counter()
        order = (0, 1) if Co_s[0].shape[1] >= Co_s[1].shape[1] else (1, 0)
        d1 = xp.zeros_like(h1_1e) if not Co_s[order[0]].shape[1] else None
        it = 0
        for s in order:
            if not Co_s[s].shape[1]:
                continue
            rhs, left = _spin_rhs(mf, Co_s[s], Cv_s[s], eo_s[s], h1_s[s], s1, hyb, 1.0,
                                  native, use_cosx, cphf_single, xp,
                                  k_fits=k_fits_native if native else None)
            ds, it_s = _solve_cphf_spin(mf, Co_s[s], Cv_s[s], eo_s[s], ev_s[s], rhs, left, hyb, 1.0,
                                        native, use_cosx, cphf_single, tol, max_cycle, verbose, xp, timings,
                                        k_fits=k_fits_native if native else None,
                                        cur_fit=fit_j if use_current else None,
                                        cur_spin=(s + 1) if use_current else None)
            it += it_s
            if d1 is None:
                d1 = ds
            else:
                d1 += ds
    else:
        if not native_rhs:
            h1 = h1_1e
            if xctype == "HF":
                timings["vxc_giao"] = 0.0
            elif native:
                t1 = time.perf_counter()
                X_rks = np.sqrt(2.0) * Co
                vxc1 = fit_j.vxc_giao(None, xc_kind, x_scale, c_scale, factors=X_rks, omega=omega)
                if is_tenxc and a_lr_sl != 0.0:
                    full_kind = "r2scan" if mf.sr_x in ("r2scan", "r2scan_ityh") else "pbe"
                    f1 = fit_j.vxc_giao(None, full_kind, 1.0, 0.0, factors=X_rks, omega=0.0)
                    s1_xc = fit_j.vxc_giao(None, xc_kind, 1.0, 0.0, factors=X_rks, omega=omega)
                    vxc1 = vxc1 + a_lr_sl * (f1 - s1_xc)
                if use_current:
                    s1oo = Co.T @ s1 @ Co
                    l_oo = [-0.5 * X_rks @ s1oo[x] for x in range(3)]
                    vxc1 = vxc1 + fit_j.vxc_giao_current_rhs(
                        X_rks, xc_kind, x_scale, c_scale, omega=omega, l_oo=l_oo,
                    )
                h1 = h1 + vxc1
                timings["vxc_giao"] = time.perf_counter() - t1
            else:
                h1 = h1 + vxc_giao(mf, dm_tot, timings=timings)
            if native and giao_2e == "df":
                # The field derivative uses the chosen dense/local fit, not COSX quadrature.
                t1 = time.perf_counter()
                vj, vk_j = fit_j.giao_jk(Co, dm=dm_tot, c_ext_far=c_ext_far, need_j=True, need_k=(a_sr != 0.0))
                h1 = h1 + xp.asarray(vj)
                if a_sr != 0.0 and vk_j is not None:
                    h1 = h1 - 0.5 * a_sr * xp.asarray(vk_j)
                if w_klr != 0.0 and fit_lr is not None:
                    _, vk_lr = fit_lr.giao_jk(Co, dm=None, need_j=False, need_k=True)
                    h1 = h1 - 0.5 * w_klr * xp.asarray(vk_lr)
                timings["jk_giao"] = time.perf_counter() - t1
            elif giao_2e == "df":
                vj, vk = jk_giao_df(mol, _auxmol(mf), dm_tot, Co, timings=timings, c_ext_far=c_ext_far)
                h1 = h1 + xp.asarray(vj)
                if hyb != 0 and vk is not None:
                    h1 = h1 - 0.5 * hyb * xp.asarray(vk)
            else:
                vj, vk = jk_giao(mol, dm_tot, timings)
                h1 = h1 + xp.asarray(vj)
                if hyb != 0 and vk is not None:
                    h1 = h1 - 0.5 * hyb * xp.asarray(vk)
            t0 = time.perf_counter()
            rhs, left = _spin_rhs(mf, Co, Cv, eo, h1, s1, hyb, 2.0, native, use_cosx, cphf_single, xp,
                                  k_fits=k_fits_native if native else None)
            del h1, h1_1e, s1
        else:
            t0 = time.perf_counter()
        if device_cg:
            (dia, para), it = mf.fit._cphf(C, e, rhs, hyb, tol, max_cycle, cphf_single, use_cosx,
                                           left=left, timings=timings, probes=probes, loop=loop)
        else:
            d1, it = _solve_cphf_spin(mf, Co, Cv, eo, ev, rhs, left, hyb, 2.0, native, use_cosx,
                                      cphf_single, tol, max_cycle, verbose, xp, timings,
                                      k_fits=k_fits_native if native else None,
                                      cur_fit=fit_j if use_current else None,
                                      cur_spin=0 if use_current else None)

    elapsed = time.perf_counter() - t0 - timings["response_density"]
    if device_cg:
        # The same native call also completed the nuclear contraction.
        elapsed -= timings["assemble"]
    timings["cphf"] = timings.get("cphf", 0.0) + elapsed
    timings["cphf_iterations"] = it
    if not device_cg:
        t0 = time.perf_counter()
        if native:
            dia, para = fit_j.giao_nuclei(dm_tot, d1, probes=probes)
        else:
            d1h = _host(d1)
            dia, h01 = atom_terms.result()
            if h01 is not None:
                para = np.einsum("ayuv,xvu->axy", h01, d1h, optimize=True)
            else:
                para = np.zeros((mol.natm, 3, 3))
                for a in range(mol.natm):
                    with mol.with_rinv_origin(mol.atom_coord(a)):
                        h01a = mol.intor("int1e_prinvxp", 3, hermi=2)
                        para[a] = np.einsum("yuv,xvu->xy", h01a, d1h)
        timings["assemble"] = time.perf_counter() - t0
    ppm = ALPHA ** 2 * 1e6
    out = (dia + para) * ppm
    if responsive is not None:
        t0 = time.perf_counter()
        out = out + responsive.joint_shielding(_host(d1))
        timings["responsive"] = time.perf_counter() - t0
    if magnetic is not None:
        t0 = time.perf_counter()
        out, observations = magnetic._apply(mol, targets, source_index, out, return_parts)
        dia, para = dia[:len(out)], para[:len(out)]
        timings["magnetic"] = time.perf_counter() - t0
    timings["total"] = time.perf_counter() - t_all
    if return_parts:
        parts = dict(dia=dia * ppm, para=para * ppm, timings=timings, hybrid=bool(hf_like),
                     d1=None if device_cg else _host(d1))   # first-order density (host CPHF only)
        if magnetic is not None:
            parts["magnetic"] = observations
        return out, parts
    return out


def _resolve_nuclear_g(mol, isotopes=None):
    """Nuclear g-factors g_N (natm,) from standard NMR isotope table with optional per-element or per-atom overrides."""
    iso_map = dict(isotopes) if isotopes is not None else {}
    g_n = np.empty(mol.natm, dtype=float)
    for ia in range(mol.natm):
        sym = mol.atom_pure_symbol(ia)
        if ia in iso_map:
            val = iso_map[ia]
        elif sym in iso_map:
            val = iso_map[sym]
        else:
            val = NUCLEAR_G_FACTORS.get(sym, 1.0)
        if isinstance(val, str):
            if val not in NUCLEAR_G_ISOTOPES:
                raise ValueError(f"unknown isotope {val!r}; provide numeric g_N or one of {sorted(NUCLEAR_G_ISOTOPES)}")
            g_n[ia] = NUCLEAR_G_ISOTOPES[val]
        else:
            g_n[ia] = float(val)
    return g_n


def hyperfine_coupling(mf, isotopes=None):
    """Non-relativistic / scalar-ECP isotropic Fermi-contact (A_FC) and anisotropic spin-dipole (A_SD) hyperfine
    coupling tensors for a converged unrestricted (NativeUKS or PySCF UKS/UHF) mean field.

    Theory (Moon & Patchkovskii 2004; Pennanen & Vaara, J. Chem. Phys. 128, 044115 (2008);
    Kaupp & Kohler, Coord. Chem. Rev. 253, 2376 (2009)):
      D_s = D_alpha - D_beta,  S = (n_alpha - n_beta) / 2,
      rho_s(R_N) = sum_{mu,nu} D_{s,mu,nu} phi_mu(R_N) phi_nu(R_N),
      T_{N,ij} = sum_{mu,nu} D_{s,mu,nu} <phi_mu | (3 r_{N,i} r_{N,j} - r_N^2 delta_{ij}) / r_N^5 | phi_nu>,
      A_N^FC (Ha) = (1 / (2 S)) * (2 pi / 3) * g_e * g_N * (alpha^2 / (m_p/m_e)) * rho_s(R_N),
      A_{N,ij}^SD (Ha) = (1 / (2 S)) * (1 / 4) * g_e * g_N * (alpha^2 / (m_p/m_e)) * T_{N,ij}.

    T_{N,ij} is computed analytically from exact 1e Gaussian integrals (the traceless part of
    d^2/dr_i dr_j (1/r_N) integrated by parts twice via int1e_ipiprinv + int1e_iprinvip, whose trace
    equals -4 pi phi(R_N) phi(R_N)^T identically and cancels upon taking the traceless part).

    Returns dict with keys: rho_spin_at_nuc (natm,), T_sd (natm, 3, 3), a_fc_au (natm,), a_sd_au (natm, 3, 3),
    a_fc_mhz (natm,), a_sd_mhz (natm, 3, 3), a_total_mhz (natm, 3, 3), g_n (natm,), spin (float).
    """
    mol = mf.mol
    natm, nao = mol.natm, mol.nao
    dm = mf.make_rdm1()
    if isinstance(dm, (tuple, list)) or dm.ndim == 3:
        dm_a, dm_b = _host(dm[0]), _host(dm[1])
        dm_s = dm_a - dm_b
        occ = mf.mo_occ
        na = float(np.sum(_host(occ[0])))
        nb = float(np.sum(_host(occ[1])))
        spin_s = 0.5 * (na - nb)
    else:
        dm_s = np.zeros((nao, nao), dtype=float)
        spin_s = 0.0

    coords = mol.atom_coords()  # Bohr
    ao_at_nuc = mol.eval_gto("GTOval_sph", coords)  # (natm, nao)
    rho_s = np.einsum("ai,ij,aj->a", ao_at_nuc, dm_s, ao_at_nuc)

    # Exact spin-dipole 1e tensor via double integration by parts:
    #   H_{ij} = <d_i d_j mu | 1/r | nu> + <mu | 1/r | d_i d_j nu> + <d_i mu | 1/r | d_j nu> + <d_j mu | 1/r | d_i nu>
    #          = <(3 r_i r_j - r^2 delta_ij)/r^5> - (4 pi / 3) delta_ij phi_mu(R_N) phi_nu(R_N)
    # Subtracting (1/3) delta_ij Tr(H) removes the delta-function contact part exactly.
    t_sd = np.zeros((natm, 3, 3), dtype=float)
    if np.abs(dm_s).max() > 0.0:
        mol_c = mol.copy()
        for a in range(natm):
            with mol_c.with_rinv_origin(coords[a]):
                ipip = mol_c.intor("int1e_ipiprinv").reshape(3, 3, nao, nao)
                ip_ip = mol_c.intor("int1e_iprinvip").reshape(3, 3, nao, nao)
            h_mat = ipip + ipip.transpose(0, 1, 3, 2) + ip_ip + ip_ip.transpose(0, 1, 3, 2)
            t_raw = np.einsum("ijuv,vu->ij", h_mat, dm_s)
            t_raw = 0.5 * (t_raw + t_raw.T)
            tr = float(np.trace(t_raw)) / 3.0
            t_raw[0, 0] -= tr
            t_raw[1, 1] -= tr
            t_raw[2, 2] -= tr
            t_sd[a] = t_raw

    g_n = _resolve_nuclear_g(mol, isotopes=isotopes)
    if abs(spin_s) > 1e-12:
        pref = (G_ELECTRON * (ALPHA ** 2) / (4.0 * MP_ME_RATIO * (2.0 * spin_s))) * g_n
        a_fc_au = pref * (8.0 * np.pi / 3.0) * rho_s
        a_sd_au = pref[:, None, None] * t_sd
    else:
        a_fc_au = np.zeros(natm, dtype=float)
        a_sd_au = np.zeros((natm, 3, 3), dtype=float)

    a_fc_mhz = a_fc_au * HARTREE_TO_MHZ
    a_sd_mhz = a_sd_au * HARTREE_TO_MHZ
    a_total_mhz = a_sd_mhz + a_fc_mhz[:, None, None] * np.eye(3)[None, :, :]
    return dict(
        rho_spin_at_nuc=rho_s,
        T_sd=t_sd,
        a_fc_au=a_fc_au,
        a_sd_au=a_sd_au,
        a_fc_mhz=a_fc_mhz,
        a_sd_mhz=a_sd_mhz,
        a_total_mhz=a_total_mhz,
        g_n=g_n,
        spin=float(spin_s),
    )


def pnmr_shielding(mf, temperature=298.15, g_tensor=None, isotopes=None, **giao_kwargs):
    """Total paramagnetic NMR shielding tensors (ppm) in the Kurland-McGarvey / Curie approximation
    (Moon & Patchkovskii 2004; Pennanen & Vaara, J. Chem. Phys. 128, 044115 (2008);
    Kaupp & Kohler, Coord. Chem. Rev. 253, 2376 (2009)):

      sigma_total(T) = sigma_orb + sigma_fc(T) + sigma_sd(T),
      sigma_pNMR(T) = -(mu_B / (g_N mu_N)) * (S (S + 1) / (3 k_B T)) * (g . A_N) * 1e6.

    Note: The default g_tensor = g_e * I_3 uses the non-relativistic / scalar-ECP isotropic free-electron
    g-factor (no 2-component spin-orbit Delta-g or zero-field splitting ZFS yet). Supply a custom 3x3
    g_tensor (e.g. from experiment or a relativistic calculation) to include g-anisotropy and the
    isotropic pseudocontact shift (trace(sigma_sd)/3).

    Returns dict with: sigma_orb, sigma_fc, sigma_sd, sigma_total (all (natm, 3, 3) ppm),
    iso_orb, iso_fc, iso_sd, iso_total ((natm,) ppm), rho_spin_at_nuc, T_sd, a_fc_au, a_sd_au,
    a_fc_mhz, a_sd_mhz, g_n, spin, temperature, g_tensor."""
    T = float(temperature)
    if T <= 0.0:
        raise ValueError(f"temperature must be positive (K), got {temperature}")
    if g_tensor is None:
        g_mat = G_ELECTRON * np.eye(3, dtype=float)
    else:
        g_mat = np.asarray(g_tensor, dtype=float)
        if g_mat.shape == ():
            g_mat = float(g_mat) * np.eye(3, dtype=float)
        elif g_mat.shape != (3, 3):
            raise ValueError(f"g_tensor must be scalar or (3, 3), got {g_mat.shape}")

    sigma_orb = giao_shielding(mf, **giao_kwargs)
    hf = hyperfine_coupling(mf, isotopes=isotopes)
    spin_s = hf["spin"]
    natm = mf.mol.natm
    if abs(spin_s) > 1e-12:
        # Isotope-independent electronic shielding: g_N and (m_p/m_e) cancel identically in (mu_B / (g_N mu_N)) * A_N.
        # sigma_pNMR[B, mu] = -(S(S+1) / (3 k_B T)) * (1 / (2 S)) * (g_e alpha^2 / 4) * (g @ (8pi/3 rho_s I + T_sd)) * 1e6
        curie = -(spin_s * (spin_s + 1.0) / (3.0 * KB_HA_PER_K * T)) * (
            G_ELECTRON * (ALPHA ** 2) / (4.0 * (2.0 * spin_s))
        ) * 1e6
        sigma_fc = (curie * (8.0 * np.pi / 3.0)) * hf["rho_spin_at_nuc"][:, None, None] * g_mat[None, :, :]
        sigma_sd = curie * np.einsum("ik,akj->aij", g_mat, hf["T_sd"])
    else:
        sigma_fc = np.zeros((natm, 3, 3), dtype=float)
        sigma_sd = np.zeros((natm, 3, 3), dtype=float)

    sigma_total = sigma_orb + sigma_fc + sigma_sd
    iso = lambda t: np.trace(t, axis1=1, axis2=2) / 3.0
    return dict(
        sigma_orb=sigma_orb,
        sigma_fc=sigma_fc,
        sigma_sd=sigma_sd,
        sigma_total=sigma_total,
        iso_orb=iso(sigma_orb),
        iso_fc=iso(sigma_fc),
        iso_sd=iso(sigma_sd),
        iso_total=iso(sigma_total),
        rho_spin_at_nuc=hf["rho_spin_at_nuc"],
        T_sd=hf["T_sd"],
        a_fc_au=hf["a_fc_au"],
        a_sd_au=hf["a_sd_au"],
        a_fc_mhz=hf["a_fc_mhz"],
        a_sd_mhz=hf["a_sd_mhz"],
        g_n=hf["g_n"],
        spin=spin_s,
        temperature=T,
        g_tensor=g_mat,
    )


def _shielding_auxbasis(mol, auxbasis, overlap=None):
    """Use an even-tempered fit when the orbital overlap is nearly singular."""
    if not auxbasis or auxbasis == "etb":
        return auxbasis
    from .gto_scf import _overlap_above

    tol = 1e-7
    s = mol.intor_symmetric("int1e_ovlp") if overlap is None else overlap
    if _overlap_above(s, tol):
        return auxbasis
    if np.linalg.eigvalsh(s).min() < tol:
        # Fixed fitting sets miss crowded pair densities (alanine_32: 7 ppm,
        # versus 0.9 ppm from the grid with an even-tempered fit).
        import warnings
        warnings.warn("near-linearly-dependent basis: even-tempered auxiliary basis instead of " + str(auxbasis),
                      stacklevel=2)
        return "etb"
    return auxbasis


_BSE_PCSSEG_CACHE: dict[tuple[str, str], list] = {}


def _v10_pcsseg_basis(basis, labels):
    """Read plain, all-electron Jensen sets (cached per element); defer other inputs to PySCF."""
    if not isinstance(basis, str) or basis.lower() not in ("pcsseg-1", "pcsseg-2", "pcsseg-3"):
        return None
    from copy import deepcopy
    from pyscf import gto
    from pyscf.data.elements import ELEMENTS

    if not labels or os.path.isfile(basis) or any(s == "X" or s not in ELEMENTS for s in labels):
        return None
    key = basis.lower().replace("-", "")
    if any(key in getattr(gto.basis, alias, {}) for alias in
           ("ALIAS", "USER_BASIS_ALIAS", "GTH_ALIAS", "USER_GTH_ALIAS")):
        return None
    bkey = basis.lower()
    elements = sorted(labels)
    missing = [s for s in elements if (bkey, s) not in _BSE_PCSSEG_CACHE]
    if missing:
        try:
            import basis_set_exchange as bse
        except ImportError:
            return None
        try:
            text = bse.get_basis(basis, elements=missing, fmt="nwchem", header=False)
        except KeyError:
            return None  # An element is unavailable: preserve the per-element loader's error.
        if "ECP" in text.upper():
            return None
        for s in missing:
            _BSE_PCSSEG_CACHE[(bkey, s)] = gto.basis.parse(text, s, optimize=False)
    return {s: deepcopy(_BSE_PCSSEG_CACHE[(bkey, s)]) for s in elements}


def shielding(symbols, positions, xc="pbe0", basis="pcSseg-2", auxbasis="def2-universal-jkfit", grid_level=3,
              charge=0, spin=0, device="gpu", conv_tol=1e-10, return_mf=False, scf_options=None,
              solvent=None, embedding=None, temperature=None, dm0=None, *, probes=None, magnetic=None, loop=None,
              fast=False):
    """Isotropic and full GIAO shielding tensors (ppm) of a closed-shell or open-shell molecule, as ORCA's
    "! PBE0 pcSseg-2 NMR": positions in Angstrom; basis by name (PySCF's library, else the Basis Set Exchange), or one
    name per atom for a locally dense basis;
    auxbasis None for exact four-centre exchange, "etb" for an even-tempered set from the orbital basis (chosen
    automatically when the overlap is near-singular); device "native" (LoupDFT's own Gaussian engine on the GPU:
    the SCF's J, K, XC and every NMR term; HF, LDA, PBE, PBE0 with a fitting set), "gpu" (GPU4PySCF) or "cpu"
    (PySCF).
    spin: 2S = n_alpha - n_beta (non-zero automatically dispatches to NativeUKS / UKS).
    scf_options (native only): override SCF defaults, e.g. {"max_cycle": 200, "level_shift": 0.3},
    or select multiple GPUs for NativeRKS with {"gpus": [0, 1]}.
    solvent, embedding: optional implicit solvent / embedding objects (native device).
    temperature: optional Kelvin temperature; when set on an open-shell system, returns total Curie pNMR
    shielding (sigma_orb + sigma_fc + sigma_sd) instead of orbital shielding only.
    dm0 (native NativeRKS / NativeUKS only): initial density for the SCF, or a callable dm0(mol) returning one
    (or None) for the molecule built here, e.g. lambda mol: qmml.reorthonormalize_dm0(prev_mf, mol) to start from
    a previous MD frame's converged density (positions must then be Kabsch-aligned to that frame).
    probes, magnetic, loop: native orbital shielding options as in giao_shielding. Probe coordinates
    are in bohr, independent of the units for positions; custom sites replace natm by nprobe.
    xc="tenxc-v10" (also "tenxc_v10"): native closed-shell all-electron correlated response.
    Uses the requested fit directly (no automatic substitution); "etb" explicitly generates a fit.
    The returned TenXCV7 with return_mf=True is caller-owned: use it as a context manager or close it.
    fast=True (v10 only) relaxes its numerics as in TenXCV7.v10: leave grid_level and conv_tol at their
    defaults; scf_options still override.
    xc="tenxc-v11" (also "tenxc_v11"): v10 model at two levels, mean field with pcSseg-3 on H plus correlation
    with pcSseg-1 on H, pcSseg-2 on other atoms. Basis, grid and tolerances are part of the method; see tenxc_v11.
    Returns (sigma (natm, 3, 3), iso (natm,)), and the mean field with return_mf."""
    from pyscf import gto

    key_xc = xc.lower().replace(" ", "") if isinstance(xc, str) else None
    if fast:
        if key_xc not in ("tenxc-v10", "tenxc_v10"):
            raise ValueError("fast=True applies only to xc='tenxc-v10'")
        if grid_level != 3 or conv_tol != 1e-10:
            raise ValueError("fast=True sets grid_level and conv_tol; override them through scf_options")
    if key_xc in ("tenxc-v11", "tenxc_v11"):
        if device != "native" or auxbasis in (None, "", "etb"):
            raise ValueError("TenXC v11 requires device='native' and a named auxiliary basis")
        if basis != "pcSseg-2" or grid_level != 3 or conv_tol != 1e-10 or scf_options:
            raise ValueError("TenXC v11 fixes its basis, grid and tolerances; use tenxc_v11.two_level_shielding")
        if spin or return_mf or any(x is not None for x in (solvent, embedding, temperature, dm0, magnetic, loop)):
            raise ValueError("TenXC v11 supports only closed-shell gas-phase shieldings, with optional probes")
        from .tenxc_v11 import shielding as two_level

        sigma, _ = two_level(symbols, positions, charge=charge, auxbasis=auxbasis, probes=probes)
        return sigma, np.trace(sigma, axis1=1, axis2=2) / 3
    v10 = key_xc in ("tenxc-v10", "tenxc_v10")
    if v10:
        if device != "native" or not auxbasis:
            raise ValueError("TenXC v10 requires device='native' and an auxiliary basis")
        if spin or temperature is not None:
            raise ValueError("TenXC v10 requires spin=0 and does not support temperature")
        if dm0 is not None or magnetic is not None or loop is not None:
            raise ValueError("TenXC v10 does not support dm0, magnetic or loop")
        if scf_options and "gpus" in scf_options:
            raise ValueError("TenXC v10 uses a single GPU; scf_options['gpus'] is unsupported")
    extended = probes is not None or magnetic is not None or loop is not None
    if extended and (device != "native" or (spin and temperature is not None)):
        raise ValueError("probes, magnetic and loop require native orbital shielding")
    if spin and (magnetic is not None or loop is not None):
        raise ValueError("magnetic and loop require spin=0")

    def load(name, el):
        try:
            return gto.basis.load(name, el)
        except Exception:
            import basis_set_exchange as bse
            return gto.load(bse.get_basis(name, elements=[el], fmt="nwchem"), el)

    def load_ecp(name, el):  # the basis's effective core potential where it has one (def2 past Kr)
        try:
            return gto.basis.load_ecp(name, el)
        except Exception:
            try:
                import basis_set_exchange as bse
                return gto.basis.parse_ecp(bse.get_basis(name, elements=[el], fmt="nwchem"), el)
            except Exception:
                return []

    # A second, third... basis gets numbered atom labels (O1, H1, O2, ...); the first keeps the plain symbols.
    per_atom = [basis] * len(symbols) if isinstance(basis, str) else list(basis)
    if len(per_atom) != len(symbols):
        raise ValueError(f"shielding: {len(per_atom)} basis names for {len(symbols)} atoms")
    names = list(dict.fromkeys(per_atom))
    labels = [s + (str(k) if (k := names.index(b)) else "") for s, b in zip(symbols, per_atom)]
    kinds = {lab: (b, s) for lab, b, s in zip(labels, per_atom, symbols)}
    orbitals = _v10_pcsseg_basis(basis, kinds) if v10 else None
    if orbitals is None:
        ecp = {lab: e for lab in sorted(kinds) if (e := load_ecp(*kinds[lab]))}
        orbitals = {lab: load(*kinds[lab]) for lab in sorted(kinds)}
    else:
        ecp = {}
    mol = gto.M(atom=[(s, tuple(p)) for s, p in zip(labels, np.asarray(positions, float))],
                basis=orbitals, ecp=ecp, charge=charge, spin=spin,
                unit="Angstrom", verbose=0)
    if v10:
        from contextlib import ExitStack
        from .tenxc_v7 import TenXCV7

        # Use the same fit as an explicit v10(mol) calculation. Do not preflight
        # overlap or replace an explicitly selected auxiliary basis.
        if auxbasis == "etb":
            from pyscf import df
            auxbasis = df.aug_etb(mol)
        opts = {} if fast else dict(grid_level=grid_level, conv_tol=conv_tol, conv_tol_grad=1e-7)
        opts.update(scf_options or {})
        with ExitStack() as stack:
            tx = stack.enter_context(TenXCV7.v10(mol, fast=fast, auxbasis=auxbasis,
                                                  solvent=solvent, embedding=embedding, **opts))
            tx.run_scf_only()
            if not tx.converged:
                raise RuntimeError(f"TenXC v10 SCF did not converge in {tx.result.n_iter} cycles")
            sigma = tx.giao_shielding(probes=probes, max_cycle=80)
            iso = np.trace(sigma, axis1=1, axis2=2) / 3
            if return_mf:
                stack.pop_all()
                return sigma, iso, tx
            return sigma, iso
    if dm0 is not None and device != "native":
        raise ValueError("shielding: dm0 requires device='native'")
    if callable(dm0):
        dm0 = dm0(mol)
    if device == "native":
        from .gto_scf import NativeRKS, NativeUKS
        if not auxbasis:
            raise ValueError("device='native' needs an auxiliary basis")
        # The projection and the host core can use the preflight overlap.
        # Limit its lifetime to this solve; a subsequent kernel may use new coordinates.
        shared = not mol.spin and mol.nao >= 200 and auxbasis != "etb"
        s = mol.intor_symmetric("int1e_ovlp") if shared else None
        auxbasis = _shielding_auxbasis(mol, auxbasis, s)
        if key_xc in (
            "tenxc", "tenxc-full", "tenxc_v4", "tenxc-gks", "c-tenxc", "c-tenxc_v4", "tenxc-nocurrent",
            "tenxc_v6", "tenxc-v6", "tenxc-v6-full", "c-tenxc_v6", "c-tenxc-v6", "tenxc-v6-gks",
            "tenxc-v6-nocurrent",
        ):
            del s
            if extended:
                raise ValueError("Use NativeRKS for magnetic or loop, or TenXCV7.giao_shielding for v8 probes")
            if dm0 is not None:
                raise ValueError("shielding: dm0 is supported for NativeRKS / NativeUKS functionals, not TenXC")
            from .tenxc import TenXC
            is_v6 = "v6" in key_xc
            want_corr = (
                key_xc in ("tenxc-full", "tenxc-v6-full")
                or (key_xc in ("tenxc", "tenxc_v4", "tenxc_v6", "tenxc-v6") and mol.spin == 0)
            )
            cur_resp = False if want_corr else (key_xc not in ("tenxc-nocurrent", "tenxc-v6-nocurrent"))
            opts = dict(conv_tol=conv_tol, conv_tol_grad=1e-7)
            opts.update(scf_options or {})
            ctor = TenXC.v6 if is_v6 else TenXC.v4
            mf = ctor(mol, auxbasis=auxbasis, grid_level=grid_level, solvent=solvent,
                      embedding=embedding, **opts)
            mf.kernel()
            if not mf.converged:
                raise RuntimeError(f"TenXC SCF did not converge in {mf.cycles} cycles")
            if mol.spin != 0 and temperature is not None:
                if want_corr:
                    from .tenxc_nmr_uks import pnmr_shielding_correlated
                    sigma = pnmr_shielding_correlated(mf, temperature=temperature)["sigma_total"]
                else:
                    sigma = pnmr_shielding(mf, temperature=temperature, current_response=cur_resp)["sigma_total"]
            else:
                sigma = mf.giao_shielding(correlated=want_corr, current_response=cur_resp)
            iso = np.trace(sigma, axis1=1, axis2=2) / 3
            return (sigma, iso, mf) if return_mf else (sigma, iso)
        # shieldings move by ~2e-3 ppm between SCF gradients of 1e-6 and 1e-7 (alanine pcSseg-2)
        # first cycles on a coarse grid (alanine pcSseg-2: SCF 2.67 -> 2.27 s, the same energy to 1e-12 Eh)
        coarse = max(grid_level - 3, 0) if grid_level > 0 else None
        opts = dict(conv_tol=conv_tol, conv_tol_grad=1e-7, coarse_grid_level=coarse, coarse_switch=1e-2,
                    single_switch=1e-4)
        opts.update(scf_options or {})
        cls = NativeUKS if mol.spin != 0 else NativeRKS
        mf = cls(mol, xc=xc, auxbasis=auxbasis, grid_level=grid_level, solvent=solvent, embedding=embedding, **opts)
        mf._purpose = "nmr"
        if shared:
            mf._run_rks(dm0, s)
            del s
        else:
            mf.kernel(dm0=dm0)
        if not mf.converged:
            raise RuntimeError(f"SCF did not converge in {mf.cycles} cycles (try scf_options: max_cycle, "
                               "level_shift 0.2-0.5, damping 0.5 with damp_cycles, diis_space; verbose True "
                               "prints the cycles)")
        if mol.spin != 0 and temperature is not None:
            sigma = pnmr_shielding(mf, temperature=temperature)["sigma_total"]
        else:
            sigma = giao_shielding(mf, probes=probes, magnetic=magnetic, loop=loop)
        iso = np.trace(sigma, axis1=1, axis2=2) / 3
        return (sigma, iso, mf) if return_mf else (sigma, iso)
    if scf_options and "gpus" in scf_options:
        raise ValueError("scf_options['gpus'] requires device='native'")
    if solvent is not None or embedding is not None:
        raise ValueError("solvent and embedding hooks require device='native'")
    if device == "gpu":
        from gpu4pyscf import dft
    elif device == "cpu":
        from pyscf import dft
    else:
        raise ValueError("device must be native, gpu or cpu")
    mf = dft.UKS(mol, xc=xc) if mol.spin != 0 else dft.RKS(mol, xc=xc)
    auxbasis = _shielding_auxbasis(mol, auxbasis)
    if auxbasis == "etb":
        from pyscf import df
        auxbasis = df.aug_etb(mol)
    if auxbasis:
        mf = mf.density_fit(auxbasis=auxbasis)
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF did not converge")
    if mol.spin != 0 and temperature is not None:
        sigma = pnmr_shielding(mf, temperature=temperature)["sigma_total"]
    else:
        sigma = giao_shielding(mf)
    iso = np.trace(sigma, axis1=1, axis2=2) / 3
    return (sigma, iso, mf) if return_mf else (sigma, iso)
