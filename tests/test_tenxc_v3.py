"""Verification tests for TenXC v3 native GPU core:
- Range-separated Coulomb 2c/3c integrals (erf(omega r)/r) vs PySCF mol.with_range_coulomb
- Short-range ITYH-PBE exchange & sr-dRPA-PBE correlation derivatives, limits, and LibXC match
- GPU Sylvester RI-lr-dRPA, AC-SOSEX, and AXK vs exact NumPy/PySCF reference
- Exact all-order 1-electron self-correlation cancellation of lr-dRPA + lr-AC-SOSEX on stretched H2+
- TenXC RSH-SCF (a_lr_scf=1 and a_lr_scf=0), semi-canonical lr-rSE, coarse+FP32 SCF, and neural hook.
"""

import ctypes
import numpy as np
import pytest

from loupdft._lib import check, lib
from loupdft.gto import DensityFit, shells_from_mol
from loupdft.tenxc import TenXC, imaginary_freq_quadrature

pyscf = pytest.importorskip("pyscf")


def _dp(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ip(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


@pytest.mark.parametrize("basis,aux", [("cc-pvdz", "cc-pvdz-jkfit"), ("cc-pvtz", "def2-universal-jkfit")])
def test_coulomb_3c_omega_matches_pyscf(basis, aux):
    from pyscf import df, gto

    omega = 0.42
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586", basis=basis, verbose=0)
    auxmol = df.addons.make_auxmol(mol, aux)

    si, sd, e, c = shells_from_mol(mol)
    ai, ad, ae, ac = shells_from_mol(auxmol, prim_offset=len(e))
    sh_i = np.ascontiguousarray(np.vstack([si, ai]), np.int32)
    sh_d = np.ascontiguousarray(np.vstack([sd, ad]), float)
    exps = np.ascontiguousarray(np.concatenate([e, ae]), float)
    coefs = np.ascontiguousarray(np.concatenate([c, ac]), float)

    nc_orb = mol.nao_cart()
    nc_aux = auxmol.nao_cart()
    got = np.zeros((nc_orb, nc_orb, nc_aux), float)
    check(lib().ldft_test_gto_3c_rs(len(si), len(ai), _ip(sh_i), _dp(sh_d), len(exps),
                                    _dp(exps), _dp(coefs), ctypes.c_double(omega), _dp(got)))

    with mol.with_range_coulomb(omega), auxmol.with_range_coulomb(omega):
        ref = df.incore.aux_e2(mol, auxmol, intor="int3c2e_cart")

    err = np.abs(got - ref).max()
    assert err < 1e-11 * np.abs(ref).max(), f"3c omega={omega} max err {err:.3e}"


@pytest.mark.parametrize("basis,aux", [("cc-pvdz", "cc-pvdz-jkfit"), ("cc-pvtz", "def2-universal-jkfit")])
def test_df_metric_and_jk_omega_matches_pyscf(basis, aux):
    from pyscf import df, gto

    omega = 0.42
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586", basis=basis, verbose=0)
    auxmol = df.addons.make_auxmol(mol, aux)
    fit = DensityFit(mol, auxmol, omega=omega, lindep=1e-10)

    with mol.with_range_coulomb(omega), auxmol.with_range_coulomb(omega):
        m_ref = auxmol.intor("int2c2e")
        eri3c = df.incore.aux_e2(mol, auxmol, intor="int3c2e")

    m_err = np.abs(fit.metric - m_ref).max()
    assert m_err < 1e-11 * np.abs(m_ref).max(), f"2c metric omega={omega} err {m_err:.3e}"

    w, v = np.linalg.eigh(m_ref)
    keep = w > 1e-10
    winv = (v[:, keep] / np.sqrt(w[keep])) @ v[:, keep].T
    b_ref = np.einsum("pq,ijq->pij", winv, eri3c)

    rng = np.random.default_rng(7)
    x = rng.standard_normal((mol.nao, 5))
    y = rng.standard_normal((mol.nao, 5))
    dm = x @ x.T
    j_ref = np.einsum("pij,pkl,kl->ij", b_ref, b_ref, dm)
    k_ref = np.einsum("pik,pjl,ka,la->ij", b_ref, b_ref, x, y)

    np.testing.assert_allclose(fit.get_j(dm), j_ref, atol=1e-10 * np.abs(j_ref).max())
    np.testing.assert_allclose(fit.get_k_factors(x, y), k_ref, atol=1e-10 * np.abs(k_ref).max())


def test_xc_sr_derivatives_and_libxc_match():
    from pyscf.dft import libxc

    omega = 0.42
    rho = np.ascontiguousarray([1e-4, 1e-2, 0.1, 0.5, 2.0, 10.0], float)
    gx = np.array([1e-5, 3e-3, 0.05, 0.4, 1.5, 8.0], float)
    sigma = np.ascontiguousarray(gx * gx, float)
    n = len(rho)

    def eval_sr(kind, r, s, om=omega):
        e = np.zeros(len(r))
        vr = np.zeros(len(r))
        vs = np.zeros(len(r))
        check(lib().ldft_test_xc_sr(kind, ctypes.c_double(om), len(r), _dp(r), _dp(s), _dp(e), _dp(vr), _dp(vs)))
        return e, vr, vs

    # 1. ITYH-PBE short-range exchange matches LibXC gga_x_ityh_pbe to < 1e-12
    rho_4 = np.vstack([rho, gx, np.zeros_like(rho), np.zeros_like(rho)])
    exc_ref, vxc_ref, _, _ = libxc.eval_xc("gga_x_ityh_pbe", rho_4, spin=0, omega=omega)
    e, vr, vs = eval_sr(1, rho, sigma, omega)
    np.testing.assert_allclose(e / rho, exc_ref, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(vr, vxc_ref[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(vs, vxc_ref[1], rtol=1e-10, atol=1e-12)

    # 2. Exact mu = 0 limit recovers PBE exchange and PBE correlation
    exc_px, _, _, _ = libxc.eval_xc("gga_x_pbe,", rho_4, spin=0)
    exc_pc, _, _, _ = libxc.eval_xc(",gga_c_pbe", rho_4, spin=0)
    ex0, _, _ = eval_sr(1, rho, sigma, 0.0)
    ec0, _, _ = eval_sr(2, rho, sigma, 0.0)
    np.testing.assert_allclose(ex0 / rho, exc_px, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(ec0 / rho, exc_pc, rtol=1e-5, atol=1e-7)  # PW92 table rounding vs LibXC

    # 3. Exact analytical derivatives vs centered finite differences for all 5 kernels
    for kind in [0, 1, 2, 3, 4, 5]:
        e0, vr0, vs0 = eval_sr(kind, rho, sigma, omega)
        h_r = 1e-6 * rho
        ep, _, _ = eval_sr(kind, rho + h_r, sigma, omega)
        em, _, _ = eval_sr(kind, rho - h_r, sigma, omega)
        fd_r = (ep - em) / (2.0 * h_r)
        np.testing.assert_allclose(vr0, fd_r, rtol=1e-7, atol=1e-10)
        if kind in (1, 2, 3, 5):
            h_s = 1e-5 * sigma
            ep, _, _ = eval_sr(kind, rho, sigma + h_s, omega)
            em, _, _ = eval_sr(kind, rho, sigma - h_s, omega)
            fd_s = (ep - em) / (2.0 * h_s)
            np.testing.assert_allclose(vs0, fd_s, rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("omega", [0.42, 0.0])
def test_gpu_ri_drpa_and_xring_match_canonical_reference(omega):
    from pyscf import df, dft, gto

    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586", basis="cc-pvdz", verbose=0)
    auxmol = df.addons.make_auxmol(mol, "cc-pvdz-jkfit")
    mf = dft.RKS(mol, xc="pbe").density_fit(auxbasis="cc-pvdz-jkfit").run()

    nocc = mol.nelectron // 2
    co = mf.mo_coeff[:, :nocc]
    cv = mf.mo_coeff[:, nocc:]
    eo = mf.mo_energy[:nocc]
    ev = mf.mo_energy[nocc:]
    omegas, weights = imaginary_freq_quadrature(16, delta_min=float(ev[0] - eo[-1]), delta_max=float(ev[-1] - eo[0]))

    fit = DensityFit(mol, auxmol, omega=omega, lindep=1e-10)
    ec_drpa, _, _ = fit.ri_drpa(co, cv, eo, ev, omegas, weights, spin_factor=2.0, xring_mode=0)
    ec_drpa_s, ec_sosex, _ = fit.ri_drpa(co, cv, eo, ev, omegas, weights, spin_factor=2.0, xring_mode=1)
    ec_drpa_a, ec_axk, _ = fit.ri_drpa(co, cv, eo, ev, omegas, weights, spin_factor=2.0, xring_mode=2)

    # Independent PySCF/NumPy reference
    ctx_m = mol.with_range_coulomb(omega) if omega > 0 else _null_ctx()
    ctx_a = auxmol.with_range_coulomb(omega) if omega > 0 else _null_ctx()
    with ctx_m, ctx_a:
        m2c = auxmol.intor("int2c2e")
        eri3c = df.incore.aux_e2(mol, auxmol, intor="int3c2e")
    w, v = np.linalg.eigh(m2c)
    keep = w > 1e-10
    winv = (v[:, keep] / np.sqrt(w[keep])) @ v[:, keep].T
    b_ao = np.einsum("pq,ijq->pij", winv, eri3c)
    b_ia = np.einsum("pij,io,jv->pov", b_ao, co, cv)  # (naux, nocc, nvirt)
    naux = b_ia.shape[0]
    nvirt = cv.shape[1]
    b_flat = b_ia.reshape(naux, nocc * nvirt)
    delta = (ev[None, :] - eo[:, None]).reshape(-1)

    ref_drpa, ref_sosex, ref_axk = 0.0, 0.0, 0.0
    # Exchange integrals (ib | ja)
    eri_ovov = np.einsum("pia,pjb->iajb", b_ia, b_ia)
    for wm, wt in zip(omegas, weights):
        d = 2.0 * delta / (delta * delta + wm * wm)
        pi = 2.0 * (b_flat * d[None, :]) @ b_flat.T
        q, u = np.linalg.eigh(pi)
        q = np.maximum(q, 0.0)
        ref_drpa += (wt / (2.0 * np.pi)) * np.sum(np.log1p(q) - q)

        qs = np.where(q < 1e-4, 1.0, q)
        m_s = np.where(q < 1e-4, 0.5 - q / 3.0 + q * q / 4.0 - q ** 3 / 5.0, (qs - np.log1p(qs)) / (qs * qs))
        m_a = np.where(q < 1e-4, 0.5 - 2 * q / 3.0 + 0.75 * q * q - 0.8 * q ** 3, (np.log1p(qs) - qs / (1 + qs)) / (qs * qs))
        M_s = (u * m_s[None, :]) @ u.T
        M_a = (u * m_a[None, :]) @ u.T
        W_s = np.einsum("pia,pq,qjb->iajb", b_ia, M_s, b_ia)
        W_a = np.einsum("pia,pq,qjb->iajb", b_ia, M_a, b_ia)
        d2 = d.reshape(nocc, nvirt)
        ref_sosex += (2.0 * wt / (2.0 * np.pi)) * np.einsum("ia,jb,ibja,iajb->", d2, d2, eri_ovov, W_s)
        ref_axk += (2.0 * wt / (2.0 * np.pi)) * np.einsum("ia,jb,ibja,iajb->", d2, d2, eri_ovov, W_a)

    assert abs(ec_drpa - ref_drpa) < 1e-9, f"dRPA diff {ec_drpa - ref_drpa:.3e}"
    assert abs(ec_drpa_s - ref_drpa) < 1e-9
    assert abs(ec_drpa_a - ref_drpa) < 1e-9
    assert abs(ec_sosex - ref_sosex) < 1e-9, f"AC-SOSEX diff {ec_sosex - ref_sosex:.3e}"
    assert abs(ec_axk - ref_axk) < 1e-9, f"AXK diff {ec_axk - ref_axk:.3e}"


def test_one_electron_h2plus_exact_ac_sosex_cancellation():
    """On stretched 1-electron H2+, lr-dRPA alone has non-zero self-correlation error,
    while lr-dRPA + lr-AC-SOSEX cancels 1-electron self-correlation to machine precision (<1e-11 Eh)."""
    from pyscf import gto

    mol = gto.M(atom="H 0 0 0; H 0 0 2.5", basis="cc-pvtz", charge=1, spin=1, verbose=0)
    tx_sosex = TenXC(mol, omega=0.42, a_lr_scf=1.0, sr_corr="sr_pbe", auxbasis="def2-universal-jkfit",
                     nomega=20, xring="sosex")
    tx_sosex.kernel()
    assert tx_sosex.converged
    assert tx_sosex.e_c_drpa < -1e-4, f"Expected non-zero 1e lr-dRPA self-correlation, got {tx_sosex.e_c_drpa}"
    assert abs(tx_sosex.e_c_drpa + tx_sosex.e_c_xring) < 1e-11, (
        f"1e lr-dRPA + lr-AC-SOSEX failed to cancel: {tx_sosex.e_c_drpa + tx_sosex.e_c_xring:.3e}"
    )


def test_tenxc_rsh_scf_rse_and_coarse_single():
    """Verify TenXC RSH-SCF (a_lr=1 -> rSE=0, a_lr=0 -> rSE<0), neural hook, and coarse+FP32 equivalence."""
    from pyscf import gto

    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586", basis="cc-pvdz", verbose=0)
    tx1 = TenXC(mol, omega=0.42, a_lr_scf=1.0, sr_corr="drpa", auxbasis="cc-pvdz-jkfit", nomega=20)
    e1 = tx1.kernel()
    assert tx1.converged
    assert abs(tx1.e_c_rse) < 1e-8, f"Brillouin violation at a_lr_scf=1: rSE={tx1.e_c_rse:.3e}"

    # Coarse grid + FP32 early SCF + polar-aligned incremental FP32 updates must match full FP64 fine-grid
    tx1_fast = TenXC(mol, omega=0.42, a_lr_scf=1.0, sr_corr="drpa", auxbasis="cc-pvdz-jkfit",
                     coarse_grid_level=0, single_switch=1e-4, nomega=20)
    e1_fast = tx1_fast.kernel()
    assert tx1_fast.converged
    assert abs(e1_fast - e1) < 1e-7, f"Fast SCF diverged from exact FP64: {e1_fast - e1:.3e}"

    # Zero-residual neural hook must not perturb SCF
    called = []
    def zero_hook(dm, grid):
        called.append(len(grid.weights))
        return 0.0, np.zeros_like(dm)

    tx1_h = TenXC(mol, omega=0.42, a_lr_scf=1.0, sr_corr="drpa", auxbasis="cc-pvdz-jkfit",
                  nomega=20, neural_xc_hook=zero_hook)
    assert abs(tx1_h.kernel() - e1) < 1e-11
    assert len(called) > 0

    # Semilocal SCF (a_lr_scf=0) has negative lr-rSE bringing it toward RSH
    tx0 = TenXC(mol, omega=0.42, a_lr_scf=0.0, sr_corr="drpa", auxbasis="cc-pvdz-jkfit", nomega=20)
    e0 = tx0.kernel()
    assert tx0.converged
    assert tx0.e_c_rse < -1e-4, f"Expected negative lr-rSE for a_lr_scf=0, got {tx0.e_c_rse}"
    assert abs(e0 - e1) < 1e-2


class _null_ctx:
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
