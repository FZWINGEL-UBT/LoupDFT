"""GIAO NMR shielding tensors of closed-shell molecules (restricted Kohn-Sham, LDA/GGA and global hybrids) on top
of a converged PySCF or GPU4PySCF mean field. PLAN.md section 12, stage 8.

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
LEVI = np.zeros((3, 3, 3))
LEVI[0, 1, 2] = LEVI[1, 2, 0] = LEVI[2, 0, 1] = 1.0
LEVI[0, 2, 1] = LEVI[2, 1, 0] = LEVI[1, 0, 2] = -1.0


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


def jk_giao_df(mol, auxmol, dm, mocc, aux_block=None, timings=None):
    """Density-fitted J^(1), K^(1) (as jk_giao): (g_x mu nu | kl) ~ sum_PQ (g_x mu nu | P) (P|Q)^-1 (Q | kl) with
    (g_x mu nu | P) = -1/2 [(R_mu - R_nu) x (mu r nu | P)]_x, (mu r nu|P) from ordinary three-centre integrals over
    the raised basis (_raised_basis). dm = 2 mocc mocc^T. On the device of dm."""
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
    bprime = (xh @ (xh.T @ ints.reshape(nao * nao, naux).T)).reshape(naux, nao, nao)  # (P|Q)^-1 (Q|kl)
    bc = xp.einsum("Pkl,ko->Pol", bprime, mocc)                  # (naux, nocc, nao)
    del bprime
    vj = xp.zeros((3, nao, nao))
    vk = xp.zeros((3, nao, nao))
    nocc = mocc.shape[1]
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
            gc = (g @ mocc).transpose(1, 0, 2).reshape(nao, nP * nocc)        # (nao, nP nocc)
            vk[xx] += 2.0 * gc @ bc[p0:p1].reshape(nP * nocc, nao)
        del r, g, gc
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


def _cphf_refined(apply_a, rhs, de, tol, max_cycle, fit, verbose=False, all_single=False):
    """A u = rhs with single-precision K in the CG steps: the first solution's A u in double precision, the
    corrections' A du from their CG residuals (single precision, errors ~1e-7 |du|). all_single: the first
    A u in single precision too (K errors ~1e-7 |K u|)."""
    bn = np.sqrt(np.einsum("xai,xai->x", rhs, rhs))
    nz = bn > 0
    u = np.zeros_like(rhs)
    r = rhs
    res, its = 1.0, 0
    for outer in range(6):
        inner = max(1e-5, 0.3 * tol / res) if outer else 1e-5
        fit.set_k_single(True)
        try:
            du, n, r_in = _pcg(apply_a, r, de, min(inner, 0.1), max_cycle, verbose)
        finally:
            fit.set_k_single(False)
        u, its = u + du, its + n
        if outer == 0:
            fit.set_k_single(all_single)
            try:
                r = rhs - apply_a(u)
            finally:
                fit.set_k_single(False)
        else:
            r = r_in
        res = float(np.where(nz, np.sqrt(np.einsum("xai,xai->x", r, r)) / np.where(nz, bn, 1.0), 0.0).max())
        if verbose:
            print(f"CPHF refinement {outer} residual {res:.2e}", flush=True)
        if res < tol:
            break
    else:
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


def _native_df_rhs(mf, dm, co, cv, eo, cosx, single, timings):
    """Overlap one-electron terms with the device derivatives; transfer only occupied columns for in-core hybrids."""
    from concurrent.futures import ThreadPoolExecutor

    fit, hyb = mf.fit, mf.hyb
    cached = bool(hyb) and not cosx and fit._in_core_df
    project = cached and 0 < co.shape[1] <= fit.nao

    def fields():
        if prepared is None:
            h1, s1 = _field_integrals(mf.mol.copy())
        else:
            h1, s1 = prepared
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
            jk_o = fit._giao_jk_project(co, dm, hyb)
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


def giao_shielding(mf, tol=None, max_cycle=50, verbose=False, return_parts=False, giao_2e=None):
    """giao_2e: "exact" (libcint four-centre derivative integrals on the CPU) or "df" (density fitting with the
    mean field's auxiliary basis, on its device); default "df" for density-fitted mean fields.

    mf: a PySCF / GPU4PySCF RKS or RHF, or the native engine's NativeRKS (loupdft.gto_scf; then the GIAO XC
    term, the fitted two-electron terms, every response K and the per-nucleus magnetic integrals
    run in LoupDFT's own GPU code)."""
    t_all = time.perf_counter()
    timings = {}
    tol = float(os.environ.get("LOUPDFT_NMR_TOL", 1e-7)) if tol is None else tol
    mol = mf.mol
    if mol.spin != 0 or getattr(mf.mo_coeff, "ndim", 2) != 2:
        raise NotImplementedError("GIAO shielding of closed-shell (restricted) mean fields only")
    native = getattr(mf, "fit", None) is not None and hasattr(mf, "x_scale")
    use_cosx = native and getattr(mf, "k_method", None) == "cosx"
    if use_cosx and mf.fit.auto_reason and mf._purpose != "nmr":
        raise ValueError("Automatic SCF memory rescue was not budgeted for GIAO; use shielding(device='native')")
    if giao_2e is None:
        giao_2e = "df" if (native or getattr(mf, "with_df", None) is not None) else "exact"
    xp = np if native else _xp(mf.mo_coeff)
    C = xp.asarray(mf.mo_coeff)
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
    ni = getattr(mf, "_numint", None)
    if native:
        omega, hyb, hf_like = 0.0, mf.hyb, mf.hyb != 0
        xctype = "HF" if mf.kind is None else ("LDA" if mf.kind == "lda" else "GGA")
    elif ni is None:
        omega, hyb, xctype, hf_like = 0.0, 1.0, "HF", True
    else:
        omega, _, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
        if omega != 0:
            raise NotImplementedError("range-separated hybrids")
        xctype = ni._xc_type(mf.xc)
        hf_like = ni.libxc.is_hybrid_xc(mf.xc) if hasattr(ni, "libxc") else hyb != 0

    distributed = native and len(mf.fit.gpus) > 1
    if not native:
        dm = xp.asarray(mf.make_rdm1())
        # Overlap libcint with the response. The native engine contracts both
        # densities together after CPHF, without a per-atom AO matrix cache.
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(1)
        keep_h01 = mol.natm * 3 * mol.nao ** 2 * 8 <= 2 ** 31
        atom_terms = pool.submit(_atom_terms, mol.copy(), _host(dm), keep_h01, symmetry=True)
        pool.shutdown(wait=False)

    # LOUPDFT_CPHF_F32=0 requests FP64 for the RHS exchange and first
    # residual. The native TF32 predictor also replaces its residual in
    # FP64 by default on GPUs with fast double precision.
    cphf_single = os.environ.get("LOUPDFT_CPHF_F32", "1") != "0"
    # A truncated or reordered MO basis, or verbose per-step diagnostics,
    # needs the general host solver.
    cg_default = "1" if distributed or getattr(mf, "resident_scf", False) else "0"
    device_cg = (native and hf_like and not verbose and mf.fit._in_core_df
                 and os.environ.get("LOUPDFT_GTO_GPU_CPHF", cg_default) != "0"
                 and C.shape == (mol.nao, mol.nao) and 0 < Co.shape[1] < mol.nao and ordered)
    timings["cphf_gpu"] = bool(device_cg)
    if native:
        # The device nuclear contraction also forms D from Co. No AO density
        # crosses the host boundary for the closed-shell in-core DF path.
        form_on_device = device_cg and not use_cosx and giao_2e == "df" and np.all(occ[:no] == 2)
        dm = None if form_on_device else np.asarray(mf.make_rdm1())

    def vo(a):
        # Always contract occupied first in native host CG, including truncated orbital spaces.
        return Cv.T @ (a @ Co) if native else Cv.T @ a @ Co

    t0 = time.perf_counter()
    timings["prepare"] = t0 - t_all
    if native and giao_2e == "df":
        rhs, left = _native_df_rhs(mf, dm, Co, Cv, eo, use_cosx, cphf_single, timings)
        t0 = time.perf_counter()
    else:
        h1, s1 = map(xp.asarray, _field_integrals(mol))
        timings["int1e"] = time.perf_counter() - t0
        if xctype == "HF":
            timings["vxc_giao"] = 0.0
        elif native:
            t1 = time.perf_counter()
            h1 += mf.fit.vxc_giao(None, mf.kind, mf.x_scale, mf.c_scale, factors=np.sqrt(2.0) * Co)
            timings["vxc_giao"] = time.perf_counter() - t1
        else:
            h1 = h1 + vxc_giao(mf, dm, timings=timings)
        if giao_2e == "df":
            vj, vk = jk_giao_df(mol, _auxmol(mf), dm, Co, timings=timings)
        else:
            vj, vk = jk_giao(mol, dm, timings)
        h1 = h1 + xp.asarray(vj)
        if hyb:
            h1 = h1 - 0.5 * hyb * xp.asarray(vk)

        s1oo = Co.T @ s1 @ Co
        if native:
            left = -(Co @ s1oo)
        else:
            d1oo = -2.0 * (Co @ s1oo @ Co.T)
        t0 = time.perf_counter()
        rhs = vo(h1) - vo(s1) * eo[None, None, :]
        del h1, s1
        if hyb != 0:
            if native:
                k1 = _occupied_exchange(mf.fit, Co, left, use_cosx, cphf_single, cached=False)
            else:
                k1 = _get_k(mf, d1oo, xp)
            rhs = rhs + vo(-0.5 * hyb * k1)
            del k1
        rhs = -rhs
    if not device_cg:
        de = ev[:, None] - eo[None, :]

    def d1_of(u):  # first-order density of the virtual-occupied block, antisymmetric
        t = (Cv @ u @ Co.T) * 2.0
        return t - t.transpose(0, 2, 1)

    def k_of_u(u):
        if not native:
            return _get_k(mf, d1_of(u), xp)
        # d1 = A Co^T - Co A^T, A = 2 Cv u_x: K[d1] = M - M^T, M = sum_P (B_P A)(B_P Co)^T (B Co cached)
        factors = Cv @ (2.0 * u)
        return mf.fit._exchange_right(factors, anti=True, cosx=use_cosx)

    def apply_a(u):
        out = de[None] * u
        if hyb != 0:
            out = out - 0.5 * hyb * vo(k_of_u(u))
        return out

    # preconditioned CG, the three field directions together (A is Hermitian positive definite)
    it = 0
    if device_cg:
        (dia, para), it = mf.fit._cphf(C, e, rhs, hyb, tol, max_cycle, cphf_single, use_cosx,
                                       left=left, timings=timings)
    elif native and hyb != 0 and rhs.size > 0:
        # CG with single-precision K to a relative residual of 1e-5, then iterative refinement: the residual with
        # double-precision K, its correction again in single precision (two or three double applications instead of
        # one per CG step)
        u, it = _cphf_refined(apply_a, rhs, de, tol, max_cycle, mf.fit, verbose, all_single=cphf_single)
    else:
        u = rhs / de[None]
    if not native and hyb != 0 and u.size > 0:
        r = rhs - apply_a(u)
        bn = xp.sqrt(xp.einsum("xai,xai->x", rhs, rhs))

        def rel_res(rv):
            rn = xp.sqrt(xp.einsum("xai,xai->x", rv, rv))
            nz = bn > 0
            return xp.where(nz, rn / xp.where(nz, bn, 1.0), 0.0)

        if float(_host(xp.max(rel_res(r)))) >= tol:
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
    elapsed = time.perf_counter() - t0
    if device_cg:
        # The same native call also completed the two timed nuclear stages.
        elapsed -= timings["response_density"] + timings["assemble"]
    timings["cphf"] = timings.get("cphf", 0.0) + elapsed
    timings["cphf_iterations"] = it
    if not device_cg:
        t0 = time.perf_counter()
        if native:
            # U_oo = -S1_oo/2. Antisymmetrise both blocks together, with only one AO expansion.
            a = Cv @ u
            a *= 2.0
            a += left
            t = a @ Co.T
            d1 = t - t.swapaxes(1, 2)
            del t
        else:
            d1 = d1_of(u) + d1oo
        timings["response_density"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        if native:
            dia, para = mf.fit.giao_nuclei(dm, d1)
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
    timings["total"] = time.perf_counter() - t_all
    ppm = ALPHA ** 2 * 1e6
    out = (dia + para) * ppm
    if return_parts:
        return out, dict(dia=dia * ppm, para=para * ppm, timings=timings, hybrid=bool(hf_like))
    return out


def _shielding_auxbasis(mol, auxbasis):
    """Use an even-tempered fit when the orbital overlap is nearly singular."""
    if not auxbasis or auxbasis == "etb":
        return auxbasis
    from .gto_scf import _overlap_above

    tol = 1e-7
    if _overlap_above(mol.intor_symmetric("int1e_ovlp"), tol):
        return auxbasis
    if np.linalg.eigvalsh(mol.intor("int1e_ovlp")).min() < tol:
        # Fixed fitting sets miss crowded pair densities (alanine_32: 7 ppm,
        # versus 0.9 ppm from the grid with an even-tempered fit).
        import warnings
        warnings.warn("near-linearly-dependent basis: even-tempered auxiliary basis instead of " + str(auxbasis),
                      stacklevel=2)
        return "etb"
    return auxbasis


def shielding(symbols, positions, xc="pbe0", basis="pcSseg-2", auxbasis="def2-universal-jkfit", grid_level=3,
              charge=0, device="gpu", conv_tol=1e-10, return_mf=False, scf_options=None):
    """Isotropic and full GIAO shielding tensors (ppm) of a closed-shell molecule, as ORCA's
    "! PBE0 pcSseg-2 NMR": positions in Angstrom; basis by name (PySCF's library, else the Basis Set Exchange);
    auxbasis None for exact four-centre exchange, "etb" for an even-tempered set from the orbital basis (chosen
    automatically when the overlap is near-singular); device "native" (LoupDFT's own Gaussian engine on the GPU:
    the SCF's J, K, XC and every NMR term; HF, LDA, PBE, PBE0 with a fitting set), "gpu" (GPU4PySCF) or "cpu"
    (PySCF).
    scf_options (native only): NativeRKS settings over the defaults below, e.g. {"max_cycle": 200,
    "level_shift": 0.3, "damping": 0.5, "damp_cycles": 10, "diis_space": 12, "conv_tol_grad": 1e-6,
    "fit_method": "local", "verbose": True}.
    Returns (sigma (natm, 3, 3), iso (natm,)), and the mean field with return_mf."""
    from pyscf import gto

    def load(el):
        try:
            return gto.basis.load(basis, el)
        except Exception:
            import basis_set_exchange as bse
            return gto.load(bse.get_basis(basis, elements=[el], fmt="nwchem"), el)

    def load_ecp(el):  # the basis's effective core potential where it has one (def2 past Kr)
        try:
            return gto.basis.load_ecp(basis, el)
        except Exception:
            try:
                import basis_set_exchange as bse
                return gto.basis.parse_ecp(bse.get_basis(basis, elements=[el], fmt="nwchem"), el)
            except Exception:
                return []

    els = sorted(set(symbols))
    ecp = {el: e for el in els if (e := load_ecp(el))}
    mol = gto.M(atom=[(s, tuple(p)) for s, p in zip(symbols, np.asarray(positions, float))],
                basis={el: load(el) for el in els}, ecp=ecp, charge=charge, unit="Angstrom", verbose=0)
    if device == "native":
        from .gto_scf import NativeRKS
        if not auxbasis:
            raise ValueError("device='native' needs an auxiliary basis")
        auxbasis = _shielding_auxbasis(mol, auxbasis)
        # shieldings move by ~2e-3 ppm between SCF gradients of 1e-6 and 1e-7 (alanine pcSseg-2)
        # first cycles on a coarse grid (alanine pcSseg-2: SCF 2.67 -> 2.27 s, the same energy to 1e-12 Eh)
        coarse = max(grid_level - 3, 0) if grid_level > 0 else None
        # K and the XC product in FP32 until max |[F, D]| < 1e-4, coarse grid until 1e-2 (caffeine: 20 -> 17 cycles,
        # 12.38 -> 12.10 s on leeloo, 1e-4 ppm; FP32 K first: SCF 16.7 -> 13.3 s)
        opts = dict(conv_tol=conv_tol, conv_tol_grad=1e-7, coarse_grid_level=coarse, coarse_switch=1e-2,
                    single_switch=1e-4)
        opts.update(scf_options or {})
        mf = NativeRKS(mol, xc=xc, auxbasis=auxbasis, grid_level=grid_level, **opts)
        mf._purpose = "nmr"
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"SCF did not converge in {mf.cycles} cycles (try scf_options: max_cycle, "
                               "level_shift 0.2-0.5, damping 0.5 with damp_cycles, diis_space; verbose True "
                               "prints the cycles)")
        sigma = giao_shielding(mf)
        iso = np.trace(sigma, axis1=1, axis2=2) / 3
        return (sigma, iso, mf) if return_mf else (sigma, iso)
    if scf_options and "gpus" in scf_options:
        raise ValueError("scf_options['gpus'] requires device='native'")
    if device == "gpu":
        from gpu4pyscf import dft
    elif device == "cpu":
        from pyscf import dft
    else:
        raise ValueError("device must be native, gpu or cpu")
    mf = dft.RKS(mol, xc=xc)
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
    sigma = giao_shielding(mf)
    iso = np.trace(sigma, axis1=1, axis2=2) / 3
    return (sigma, iso, mf) if return_mf else (sigma, iso)
