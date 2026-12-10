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

The GIAO two-electron derivative integrals use libcint on the CPU (as GPU4PySCF does); everything else runs on the
device of the mean field. Linearly dependent bases (fewer orbitals than basis functions) are handled.
"""
from __future__ import annotations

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


def vxc_giao(mf, dm, block=16384, timings=None):
    """Imaginary part of the London-orbital derivative of the XC matrix, (3, nao, nao), antisymmetric."""
    t0 = time.perf_counter()
    mol, ni, grids = mf.mol, mf._numint, mf.grids
    xp = _xp(dm)
    xctype = ni._xc_type(mf.xc)
    if xctype not in ("LDA", "GGA"):
        raise NotImplementedError(f"GIAO XC term for {xctype} functionals")
    aoc = xp.asarray(mol.atom_coords()[[int(s.split()[0]) for s in mol.ao_labels()]])  # R_mu (nao, 3)
    lev = xp.asarray(LEVI)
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
        rxr = 0.5 * xp.einsum("xyz,ny,pz->xpn", lev, aoc, coords)       # (3, ng, nao)
        g = rxr * phi[None]
        # bra side: sum_p w [v0 g_mu + v_a d_a g_mu] phi_nu + w v_a g_mu d_a phi_nu
        left = g * vxc[0][None, :, None]
        if xctype == "GGA":
            dr = 0.5 * xp.einsum("xya,ny->axn", lev, aoc)                  # (3a, 3x, nao)
            for a in range(3):
                dg = rxr * dphi[a][None] + dr[a][:, None, :] * phi[None]
                left += dg * vxc[1 + a][None, :, None]
        for x in range(3):
            vmat[x] += left[x].T @ phi
            if xctype == "GGA":
                gv = g[x] * vxc[1][:, None]
                vmat[x] += gv.T @ dphi[0]
                vmat[x] += (g[x] * vxc[2][:, None]).T @ dphi[1]
                vmat[x] += (g[x] * vxc[3][:, None]).T @ dphi[2]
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


def _get_k(mf, dms, xp):
    """K[D] for antisymmetric densities (n, nao, nao)."""
    vk = mf.get_k(mf.mol, dms, hermi=2)
    return xp.asarray(vk)


def giao_shielding(mf, tol=1e-9, max_cycle=50, verbose=False, return_parts=False):
    t_all = time.perf_counter()
    timings = {}
    mol = mf.mol
    xp = _xp(mf.mo_coeff)
    C = xp.asarray(mf.mo_coeff)
    occ = xp.asarray(mf.mo_occ)
    e = xp.asarray(mf.mo_energy)
    Co, Cv = C[:, occ > 0], C[:, occ == 0]
    eo, ev = e[occ > 0], e[occ == 0]
    dm = xp.asarray(mf.make_rdm1())
    ni = mf._numint
    omega, _, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
    if omega != 0:
        raise NotImplementedError("range-separated hybrids")
    hf_like = ni.libxc.is_hybrid_xc(mf.xc) if hasattr(ni, "libxc") else hyb != 0

    t0 = time.perf_counter()
    h1 = xp.asarray(-0.5 * mol.intor("int1e_giao_irjxp", 3) - mol.intor("int1e_igkin", 3)
                    - mol.intor("int1e_ignuc", 3))
    s1 = xp.asarray(-mol.intor("int1e_igovlp", 3))
    timings["int1e"] = time.perf_counter() - t0
    h1 = h1 + vxc_giao(mf, dm, timings=timings)
    vj, vk = jk_giao(mol, dm, timings)
    h1 = h1 + xp.asarray(vj)
    if hyb != 0:
        h1 = h1 - 0.5 * hyb * xp.asarray(vk)

    # occupied block: U_ij = -1/2 S1_ij, its density D1_oo = 2 (Co U_oo Co^T - h.c.) = -2 Co S1_oo Co^T
    s1oo = xp.einsum("ui,xuv,vj->xij", Co, s1, Co)
    d1oo = -2.0 * xp.einsum("ui,xij,vj->xuv", Co, s1oo, Co)  # 2 (C_o U_oo C_o^T - h.c.), U_oo = -S1_oo / 2
    t0 = time.perf_counter()
    rhs = xp.einsum("ua,xuv,vi->xai", Cv, h1, Co) - xp.einsum("ua,xuv,vi->xai", Cv, s1, Co) * eo[None, None, :]
    if hyb != 0:
        rhs = rhs + xp.einsum("ua,xuv,vi->xai", Cv, -0.5 * hyb * _get_k(mf, d1oo, xp), Co)
    rhs = -rhs
    de = ev[:, None] - eo[None, :]

    def d1_of(u):  # first-order density of the virtual-occupied block, antisymmetric
        t = xp.einsum("ua,xai,vi->xuv", Cv, u, Co) * 2.0
        return t - t.transpose(0, 2, 1)

    def apply_a(u):
        out = de[None] * u
        if hyb != 0:
            out = out - 0.5 * hyb * xp.einsum("ua,xuv,vi->xai", Cv, _get_k(mf, d1_of(u), xp), Co) * 1.0
        return out

    # preconditioned CG, the three field directions together (A is Hermitian positive definite)
    u = rhs / de[None]
    it = 0
    if hyb != 0:
        r = rhs - apply_a(u)
        z = r / de[None]
        p = z.copy()
        rz = xp.einsum("xai,xai->x", r, z)
        bn = xp.sqrt(xp.einsum("xai,xai->x", rhs, rhs))
        for it in range(1, max_cycle + 1):
            ap = apply_a(p)
            alpha = rz / xp.einsum("xai,xai->x", p, ap)
            u = u + alpha[:, None, None] * p
            r = r - alpha[:, None, None] * ap
            res = float(_host(xp.max(xp.sqrt(xp.einsum("xai,xai->x", r, r)) / bn)))
            if verbose:
                print(f"CPHF {it} residual {res:.2e}", flush=True)
            if res < tol:
                break
            z = r / de[None]
            rzn = xp.einsum("xai,xai->x", r, z)
            p = z + (rzn / rz)[:, None, None] * p
            rz = rzn
    timings["cphf"] = time.perf_counter() - t0
    timings["cphf_iterations"] = it
    d1 = d1_of(u) + d1oo

    t0 = time.perf_counter()
    natm = mol.natm
    dia = np.zeros((natm, 3, 3))
    para = np.zeros((natm, 3, 3))
    dmh = _host(dm)
    d1h = _host(d1)
    for a in range(natm):
        mol.set_rinv_origin(mol.atom_coord(a))
        h01 = mol.intor("int1e_prinvxp", 3)
        h01g = mol.intor("int1e_a01gp", 9).reshape(3, 3, mol.nao, mol.nao)
        h11 = mol.intor("int1e_giao_a11part", 9).reshape(3, 3, mol.nao, mol.nao)
        tr = h11[0, 0] + h11[1, 1] + h11[2, 2]
        for x in range(3):
            h11[x, x] -= tr
        dia[a] = np.einsum("xyuv,vu->xy", h11 + h01g, dmh)
        para[a] = np.einsum("yuv,xvu->xy", h01, d1h)
    timings["assemble"] = time.perf_counter() - t0
    timings["total"] = time.perf_counter() - t_all
    ppm = ALPHA ** 2 * 1e6
    out = (dia + para) * ppm
    if return_parts:
        return out, dict(dia=dia * ppm, para=para * ppm, timings=timings, hybrid=bool(hf_like))
    return out
