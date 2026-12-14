"""Verification tests for TenXC v3 native GPU core:
- Range-separated Coulomb 2c/3c integrals (erf(omega r)/r) vs PySCF mol.with_range_coulomb
- Short-range ITYH-PBE exchange & sr-dRPA-PBE correlation derivatives, limits, and LibXC match
- GPU Sylvester RI-lr-dRPA, AC-SOSEX, and AXK vs exact NumPy/PySCF reference
- Exact all-order 1-electron self-correlation cancellation of lr-dRPA + lr-AC-SOSEX on stretched H2+
- TenXC RSH-SCF (a_lr_scf=1 and a_lr_scf=0), semi-canonical lr-rSE, coarse+FP32 SCF, and neural hook.
"""

import ctypes
import os
import numpy as np
import pytest

from loupdft._lib import LoupDFTError, check, lib
from loupdft.gto import DensityFit, shells_from_mol
from loupdft.tenxc import TenXC, imaginary_freq_quadrature

pyscf = pytest.importorskip("pyscf")


def _dp(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ip(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

@pytest.mark.parametrize("omega", [0.42, -0.42])
@pytest.mark.parametrize("basis,aux", [("cc-pvdz", "cc-pvdz-jkfit"), ("cc-pvtz", "def2-universal-jkfit")])
def test_coulomb_3c_omega_matches_pyscf(basis, aux, omega):
    from pyscf import df, gto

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


@pytest.mark.parametrize("omega", [0.42, -0.42])
@pytest.mark.parametrize("basis,aux", [("cc-pvdz", "cc-pvdz-jkfit"), ("cc-pvtz", "def2-universal-jkfit")])
def test_df_metric_and_jk_omega_matches_pyscf(basis, aux, omega):
    from pyscf import df, gto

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

    # 2b. HJS wPBE short-range exchange matches LibXC gga_x_hjs_pbe to < 1e-12 energy, < 1e-10 potential
    exc_hjs, vxc_hjs, _, _ = libxc.eval_xc("gga_x_hjs_pbe", rho_4, spin=0, omega=omega)
    eh, vrh, vsh = eval_sr(6, rho, sigma, omega)
    np.testing.assert_allclose(eh / rho, exc_hjs, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(vrh, vxc_hjs[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(vsh, vxc_hjs[1], rtol=1e-10, atol=1e-12)

    # 3. Exact analytical derivatives vs centered finite differences for all 7 kernels
    for kind in [0, 1, 2, 3, 4, 5, 6]:
        e0, vr0, vs0 = eval_sr(kind, rho, sigma, omega)
        h_r = 1e-6 * rho
        ep, _, _ = eval_sr(kind, rho + h_r, sigma, omega)
        em, _, _ = eval_sr(kind, rho - h_r, sigma, omega)
        fd_r = (ep - em) / (2.0 * h_r)
        np.testing.assert_allclose(vr0, fd_r, rtol=1e-7, atol=1e-10)
        if kind in (1, 2, 3, 5, 6):
            h_s = 1e-5 * sigma
            ep, _, _ = eval_sr(kind, rho, sigma + h_s, omega)
            em, _, _ = eval_sr(kind, rho, sigma - h_s, omega)
            fd_s = (ep - em) / (2.0 * h_s)
            np.testing.assert_allclose(vs0, fd_s, rtol=1e-6, atol=1e-10)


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


def test_rpa_storage_and_compressed_host_placement(monkeypatch):
    from pyscf import df, gto
    from loupdft._lib import LoupDFTError

    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    aux = df.addons.make_auxmol(mol, "def2-universal-jkfit")
    co, cv = np.split(np.eye(mol.nao), [2], axis=1)
    args = co, cv, np.array([-1., -.2]), np.ones(cv.shape[1]), [.1, .3], [1., 1.]
    monkeypatch.setenv("LOUPDFT_GTO_DIRECT", "1")
    direct = DensityFit(mol, aux)
    with pytest.raises(LoupDFTError, match="stored B"):
        direct.ri_drpa(*args)
    with pytest.raises(ValueError, match="stored B"):
        DensityFit(mol, aux, compress=1e-6)
    del direct

    monkeypatch.setenv("LOUPDFT_GTO_DIRECT", "0")
    monkeypatch.setenv("LOUPDFT_GTO_HOST_B", "1")
    monkeypatch.setenv("LOUPDFT_GTO_UNPACK_MB", "0.01")
    fit = DensityFit(mol, aux, omega=.42, compress=1.e-6)
    assert fit.b_device_cols == 0 and 0 < fit.naux < aux.nao
    assert fit.dense_bytes == 4 * mol.nao * (mol.nao + 1) * fit.naux
    ref = fit.ri_drpa(*args)[0]
    assert ref < 0
    np.testing.assert_allclose(fit.ri_drpa(*args, ozaki_slices=-1)[0], ref, rtol=2e-5, atol=1e-9)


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


def test_gpu_sr_sos_mp2_matches_canonical_pyscf():
    """GPU short-range opposite-spin MP2 (omega = -0.42, xring_mode = 3) vs exact canonical PySCF OS-MP2."""
    from pyscf import df, dft, gto

    omega = 0.42
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586", basis="cc-pvdz", verbose=0)
    auxmol = df.addons.make_auxmol(mol, "cc-pvdz-jkfit")
    mf = dft.RKS(mol, xc="pbe").density_fit(auxbasis="cc-pvdz-jkfit").run()
    nocc = mol.nelectron // 2
    co, cv = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
    eo, ev = mf.mo_energy[:nocc], mf.mo_energy[nocc:]
    omegas, weights = imaginary_freq_quadrature(24, delta_min=float(ev[0] - eo[-1]), delta_max=float(ev[-1] - eo[0]))

    fit_sr = DensityFit(mol, auxmol, omega=-omega, lindep=1e-10)
    ec_os_gpu, _, _ = fit_sr.ri_drpa(co, cv, eo, ev, omegas, weights, spin_factor=2.0, xring_mode=3)

    # Independent canonical RI reference: -sum_{ijab} |(ia | erfc(mu r)/r | jb)|^2 / (Delta_ia + Delta_jb)
    with mol.with_range_coulomb(-omega), auxmol.with_range_coulomb(-omega):
        m2c = auxmol.intor("int2c2e")
        eri3c = df.incore.aux_e2(mol, auxmol, intor="int3c2e")
    w, v = np.linalg.eigh(m2c)
    keep = w > 1e-10
    winv = (v[:, keep] / np.sqrt(w[keep])) @ v[:, keep].T
    b_ao = np.einsum("pq,ijq->pij", winv, eri3c)
    b_ia = np.einsum("pij,io,jv->pov", b_ao, co, cv)
    iajb = np.einsum("pia,pjb->iajb", b_ia, b_ia)
    denom = ev[None, :, None, None] + ev[None, None, None, :] - eo[:, None, None, None] - eo[None, None, :, None]
    ec_os_ref = float(-np.sum((iajb * iajb) / denom))
    assert abs(ec_os_gpu - ec_os_ref) < 1e-8, f"sr-SOS-MP2 diff {ec_os_gpu - ec_os_ref:.3e}"

    # Lever 1+2 TenXC-DH sanity: HJS + CAM a_sr=0.5 + sr-SOS-MP2 converges with Brillouin rSE=0
    tx_dh = TenXC(mol, omega=omega, a_lr_scf=1.0, sr_corr="sr_pbe", sr_x="hjs", a_sr=0.5,
                  c_sr_scale=0.5, c_sr_os=0.5, auxbasis="cc-pvdz-jkfit", nomega=20, xring="sosex")
    tx_dh.kernel()
    assert tx_dh.converged
    assert abs(tx_dh.e_c_rse) < 1e-8
    assert tx_dh.e_c_sr_os < -1e-2

    # 1-electron H2+ must have exact 0.0 sr-SOS-MP2 and 0.0 lr-dRPA+SOSEX correlation
    h2p = gto.M(atom="H 0 0 0; H 0 0 2.5", basis="cc-pvtz", charge=1, spin=1, verbose=0)
    tx_1e = TenXC(h2p, omega=omega, a_lr_scf=1.0, sr_corr="sr_pbe", sr_x="hjs", a_sr=0.5,
                  c_sr_scale=0.5, c_sr_os=0.5, auxbasis="def2-universal-jkfit", nomega=20, xring="sosex")
    tx_1e.kernel()
    assert tx_1e.converged
    assert tx_1e.e_c_sr_os == 0.0
    assert abs(tx_1e.e_c_drpa + tx_1e.e_c_xring) < 1e-11


@pytest.mark.parametrize("lo,hi,n,tol", [
    (.7, .7, 1, 1e-14), (.02, .16, 1, .26), (.2, .200001, 4, 1e-13), (.048, 1.8, 10, 4e-7),
    (.3, 30., 10, 5e-6), (.001, 10., 24, 2e-8), (1e-6, 1e-6, 96, 1e-13),
    (1e-5, 10., 96, 1e-9),
])
def test_os_denominators_across_active_spectrum(lo, hi, n, tol):
    from loupdft.tenxc import laplace_quadrature

    u, w = laplace_quadrature(n, lo, hi)
    assert len(u) == len(w) == n and np.all(u > 0) and np.all(w > 0)
    d = 2 * np.geomspace(lo, hi, 513)
    np.testing.assert_allclose(np.exp(-np.outer(d, u)) @ w, 1 / d, rtol=tol, atol=0)


@pytest.mark.parametrize("n,ratio,tol", [(1, 1, 1e-14), (1, 8, .34), (96, 1, 1e-13), (96, 1e6, 1e-9)])
def test_os_frequency_endpoints(n, ratio, tol):
    d = np.geomspace(1e-5, 1e-5 * ratio, 257)
    om, w = imaginary_freq_quadrature(n, d[0], d[-1])
    assert len(om) == len(w) == n and np.all(om > 0) and np.all(w > 0)
    f = d[:, None] / (d[:, None]**2 + om**2)
    np.testing.assert_allclose((2 / np.pi) * (f**2 @ w), .5 / d, rtol=tol, atol=0)


@pytest.mark.parametrize("bounds", [(0., .1), (1., .9), (1e-10, 2.)])
def test_unresolved_quadrature_ranges(bounds):
    from loupdft.tenxc import laplace_quadrature

    for rule in (laplace_quadrature, imaginary_freq_quadrature):
        with pytest.raises(ValueError, match="delta_min|rounds to 1"):
            rule(10, *bounds)


def test_os_frequency_pair_and_screened_poles():
    # The same grid supplies mode 3, free LR OS and the RPA logdet. Include unequal gaps.
    d = np.geomspace(.01, 10., 41)
    om, w = imaginary_freq_quadrature(20, d[0], d[-1])
    assert len(om) == len(w) == 20 and np.all(om > 0) and np.all(w > 0)
    response = d[:, None] / (d[:, None]**2 + om**2)
    np.testing.assert_allclose((2 / np.pi) * (response * w) @ response.T,
                               1 / (d[:, None] + d), rtol=3e-7, atol=0)
    # Integral of log(1+c/(d²+ω²)) - c/(d²+ω²), c=4d in this scalar example.
    pi = 4 * response
    integral = (np.log1p(pi) - pi) @ w
    np.testing.assert_allclose(integral, np.pi * (np.sqrt(d**2 + 4*d) - d - 2), rtol=3e-7, atol=0)


@pytest.mark.parametrize("n_laplace", [0, 10])
def test_stretched_h2_sr_cross_vs_canonical(n_laplace):
    """A small-gap full-minus-LR cancellation, independently summed over RI transitions."""
    from pyscf import df, gto

    mol = gto.M(atom="H 0 0 0; H 0 0 11", basis="def2-SVP", verbose=0)
    tx = TenXC(mol, sr_x="r2scan", a_sr=.5, a_sr_scf=0., c_sr_scale=.5, c_sr_os=.5,
               sr_mp2_mode="sr_cross", nomega=20, n_laplace=n_laplace, lr_prune=1e-6)
    tx.kernel()
    gaps = tx.mo_energy[1:] - tx.mo_energy[0]

    def canonical(aux, omega, cutoff):
        with mol.with_range_coulomb(omega), aux.with_range_coulomb(omega):
            metric = aux.intor("int2c2e")
            three = df.incore.aux_e2(mol, aux, intor="int3c2e")
        eig, v = np.linalg.eigh(metric)
        keep = eig > cutoff
        ia = np.einsum("i,ja,ijP->aP", tx.mo_coeff[:, 0], tx.mo_coeff[:, 1:], three)
        b = (ia @ v[:, keep]) / np.sqrt(eig[keep])
        return -np.sum((b @ b.T)**2 / (gaps[:, None] + gaps))

    lr = canonical(tx.auxmol_lr, tx.omega, tx.lindep_lr)
    full = canonical(tx.auxmol_j, 0., 1e-10)
    assert abs(tx.e_c_os_lr - lr) < 1e-9
    assert abs(tx.e_c_sr_os - .5 * (full - lr)) < 1e-8


def test_tenxc_v3_fast_upgrades():
    """Verify smooth-kernel compression, free ec_os_mp2, Laplace/kappa-OS-MP2, sr_cross, frozen_core, and a_sr_scf=0."""
    from pyscf import df, gto, scf
    from loupdft.gto import DensityFit
    from loupdft.tenxc import (
        TenXC, imaginary_freq_quadrature, kappa_laplace_quadrature, laplace_quadrature,
    )

    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="cc-pvtz", verbose=0)
    auxmol = df.addons.make_auxmol(mol, "def2-universal-jkfit")
    mf = scf.RHF(mol).density_fit(auxbasis="def2-universal-jkfit").run()
    nocc = mol.nelectron // 2
    co = mf.mo_coeff[:, :nocc]
    cv = mf.mo_coeff[:, nocc:]
    eo = mf.mo_energy[:nocc]
    ev = mf.mo_energy[nocc:]
    omega = 0.42

    # 1) Smooth-kernel spectral auxiliary compression on erf(0.42 r)/r
    fit_full = DensityFit(mol, auxmol, omega=omega, lindep=1e-9, compress=0.0)
    fit_comp = DensityFit(mol, auxmol, omega=omega, lindep=1e-9, compress=1e-6)
    assert fit_comp.naux < fit_full.naux, f"Expected compression: {fit_comp.naux} vs {fit_full.naux}"
    dm = mf.make_rdm1()
    k_full = fit_full.get_k(dm)
    k_comp = fit_comp.get_k(dm)
    np.testing.assert_allclose(k_comp, k_full, atol=2e-6, rtol=1e-6)
    om, wt = imaginary_freq_quadrature(20, delta_min=float(ev[0] - eo[-1]), delta_max=float(ev[-1] - eo[0]))
    ec_full, _, t_full = fit_full.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=0)
    ec_comp, _, t_comp = fit_comp.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=0)
    assert abs(ec_comp - ec_full) < 5e-6, f"Compressed lr-dRPA diff {ec_comp - ec_full:.3e}"

    # 2) Free ec_os_mp2 from mode 0 matches frequency mode 3 AND Laplace mode 4 to <1e-8 Eh
    ec_os_m3, _, _ = fit_full.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=3)
    assert abs(t_full["ec_os_mp2"] - ec_os_m3) < 1e-12
    u_lap, w_lap = laplace_quadrature(12, ev[0] - eo[-1], ev[-1] - eo[0])
    ec_os_lap, _, _ = fit_full.ri_drpa(co, cv, eo, ev, u_lap, w_lap, spin_factor=2.0, xring_mode=4)
    assert abs(ec_os_lap - ec_os_m3) < 1e-8, f"Laplace vs freq OS-MP2 diff {ec_os_lap - ec_os_m3:.3e}"

    # 3) Finite-interval Lee-Head-Gordon kappa-OS-MP2 vs canonical MO reference.
    kappa = 1.45
    u_kap, w_kap = kappa_laplace_quadrature(5, kappa=kappa)
    fit_j = DensityFit(mol, auxmol, omega=0.0)
    ec_kap_gpu, _, _ = fit_j.ri_drpa(co, cv, eo, ev, u_kap, w_kap, spin_factor=2.0, xring_mode=4)
    m2c = auxmol.intor("int2c2e")
    eri3c = df.incore.aux_e2(mol, auxmol, intor="int3c2e")
    w_m, v_m = np.linalg.eigh(m2c)
    keep = w_m > 1e-10
    winv = (v_m[:, keep] / np.sqrt(w_m[keep])) @ v_m[:, keep].T
    b_ia = np.einsum("pij,io,jv->pov", np.einsum("pq,ijq->pij", winv, eri3c), co, cv)
    iajb = np.einsum("pia,pjb->iajb", b_ia, b_ia)
    denom = ev[None, :, None, None] + ev[None, None, None, :] - eo[:, None, None, None] - eo[None, None, :, None]
    damp = (1.0 - np.exp(-kappa * denom)) ** 2
    ec_kap_ref = float(-np.sum((iajb * iajb) * damp / denom))
    assert abs(ec_kap_gpu - ec_kap_ref) < 1e-7, f"kappa-OS-MP2 diff {ec_kap_gpu - ec_kap_ref:.3e}"

    # 4) End-to-end TenXC fast upgrades: sr_cross (zero df_sr_build), kappa=1.45, frozen_core, lr_compress, ozaki_slices=5, a_sr_scf=0
    tx_fast = TenXC(mol, omega=omega, a_lr_scf=1.0, sr_corr="drpa", sr_x="hjs", a_sr=0.50, a_sr_scf=0.0,
                    c_sr_scale=0.50, c_sr_os=0.60, sr_mp2_mode="sr_cross", kappa=1.45, n_laplace=10,
                    frozen_core=True, lr_compress=1e-6, rpa_ozaki_slices=5,
                    auxbasis="def2-universal-jkfit", nomega=20, xring="none")
    e_fast = tx_fast.kernel()
    assert tx_fast.converged
    assert tx_fast.timings["df_sr_build"] == 0.0
    assert tx_fast.e_c_sr_os < -1e-2
    assert tx_fast.e_c_rse < 0.0  # non-zero orbital relaxation from a_sr_scf=0 -> a_sr=0.50
    assert np.isfinite(e_fast)


def test_sr_r2scan_mgga_and_f32_rpa_and_lr_prune():
    """Verify native GPU r2SCAN vs PySCF (<1e-10 Eh), sr-r2SCAN limits, lr_prune, FP32 RPA/MP2, and incremental V_xc."""
    from pyscf import df, dft, gto
    from loupdft.gto import DensityFit
    from loupdft.tenxc import TenXC, imaginary_freq_quadrature, laplace_quadrature, prune_auxmol_lr

    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="cc-pvtz", verbose=0)
    auxmol = df.addons.make_auxmol(mol, "def2-universal-jkfit")
    mf = dft.RKS(mol, xc="r2scan").density_fit(auxbasis="def2-universal-jkfit")
    mf.grids.level = 3
    mf.conv_tol = 1e-11
    mf.run()
    dm = mf.make_rdm1()
    nocc = mol.nelectron // 2
    co = mf.mo_coeff[:, :nocc]
    cv = mf.mo_coeff[:, nocc:]
    eo = mf.mo_energy[:nocc]
    ev = mf.mo_energy[nocc:]

    # 1) Native GPU full-range meta-GGA r2SCAN matches PySCF r2SCAN energy & V_xc to <1e-9 Eh
    fit = DensityFit(mol, auxmol, omega=0.0)
    fit.set_grid(mf.grids.coords, mf.grids.weights)
    exc_gpu, nel_gpu, vxc_gpu = fit.vxc(None, "r2scan", 1.0, 1.0, factors=co * np.sqrt(2.0))
    ni = dft.numint.NumInt()
    _, exc_ref, vxc_ref = ni.nr_rks(mol, mf.grids, "r2scan", dm)
    assert abs(exc_gpu - exc_ref) < 1e-9, f"r2SCAN Exc diff {exc_gpu - exc_ref:.3e}"
    np.testing.assert_allclose(vxc_gpu, vxc_ref, atol=1e-9, rtol=1e-9)

    # 2) sr-r2SCAN mu=0 limit == r2SCAN.
    e_sr0, _, v_sr0 = fit.vxc(None, "sr_r2scan", 1.0, 1.0, factors=co * np.sqrt(2.0), omega=0.0)
    assert abs(e_sr0 - exc_gpu) < 1e-12
    np.testing.assert_allclose(v_sr0, vxc_gpu, atol=1e-12)
    h2 = gto.M(atom="H 0 0 0; H 0 0 0.7414", basis="cc-pvtz", verbose=0)
    mf_h2 = dft.RKS(h2, xc="r2scan").run()
    co_h2 = mf_h2.mo_coeff[:, :1]
    fit_h2 = DensityFit(h2, df.addons.make_auxmol(h2, "def2-universal-jkfit"), omega=0.0)
    fit_h2.set_grid(mf_h2.grids.coords, mf_h2.grids.weights)
    # An unpolarized two-electron single orbital does not have zero correlation.
    ec_h2, _, _ = fit_h2.vxc(None, "sr_r2scan_drpa", 0.0, 1.0, factors=co_h2 * np.sqrt(2.0), omega=0.42)
    assert ec_h2 < 0.0 and np.isfinite(ec_h2)

    # 3) Pivoted-Cholesky shell pruning of auxmol_lr matches full K^lr and lr-dRPA to <1e-5 Eh
    aux_pruned = prune_auxmol_lr(auxmol, 0.42, thr=1e-6)
    assert aux_pruned.nbas < auxmol.nbas, f"Expected shell pruning: {aux_pruned.nbas} vs {auxmol.nbas}"
    fit_lr_full = DensityFit(mol, auxmol, omega=0.42, lindep=1e-9)
    fit_lr_pruned = DensityFit(mol, aux_pruned, omega=0.42, lindep=1e-9)
    np.testing.assert_allclose(fit_lr_pruned.get_k(dm), fit_lr_full.get_k(dm), atol=5e-6, rtol=5e-6)
    om, wt = imaginary_freq_quadrature(20, delta_min=float(ev[0] - eo[-1]), delta_max=float(ev[-1] - eo[0]))
    ec_full, _, _ = fit_lr_full.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=0)
    ec_prun, _, _ = fit_lr_pruned.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=0)
    assert abs(ec_prun - ec_full) < 1e-5, f"Pruned lr-dRPA diff {ec_prun - ec_full:.3e}"

    # 4) Mixed-precision FP32 SGEMM RPA & Laplace OS-MP2 (ozaki_slices=-1) matches FP64 to <1e-6 Eh
    ec_f32, _, t_f32 = fit_lr_full.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=0, ozaki_slices=-1)
    assert abs(ec_f32 - ec_full) < 1e-6, f"FP32 lr-dRPA diff {ec_f32 - ec_full:.3e}"
    u_lap, w_lap = laplace_quadrature(10, ev[0] - eo[-1], ev[-1] - eo[0])
    ec_mp2_64, _, _ = fit.ri_drpa(co, cv, eo, ev, u_lap, w_lap, spin_factor=2.0, xring_mode=4)
    ec_mp2_32, _, _ = fit.ri_drpa(co, cv, eo, ev, u_lap, w_lap, spin_factor=2.0, xring_mode=4, ozaki_slices=-1)
    assert abs(ec_mp2_32 - ec_mp2_64) < 1e-6, f"FP32 OS-MP2 diff {ec_mp2_32 - ec_mp2_64:.3e}"
    for f_tmp in (fit, fit_h2, fit_lr_full, fit_lr_pruned):
        f_tmp.close()

    # 5) End-to-end TenXC sr-r2SCAN + lr_prune + rpa_f32 + incremental V_xc matches full FP64 SCF to <2e-5 Eh
    tx_ref = TenXC(mol, omega=0.42, a_lr_scf=1.0, sr_corr="drpa", sr_x="r2scan", a_sr=0.50, a_sr_scf=0.0,
                   c_sr_scale=0.50, c_sr_os=0.50, sr_mp2_mode="sr_cross", n_laplace=10, frozen_core=True,
                   auxbasis="def2-universal-jkfit", grid_level=3, nomega=20, xring="none")
    e_ref = tx_ref.kernel()
    ref_conv = tx_ref.converged
    tx_ref._release_scf_fits()
    tx_fast = TenXC(mol, omega=0.42, a_lr_scf=1.0, sr_corr="drpa", sr_x="r2scan", a_sr=0.50, a_sr_scf=0.0,
                    c_sr_scale=0.50, c_sr_os=0.50, sr_mp2_mode="sr_cross", n_laplace=10, frozen_core=True,
                    lr_prune=1e-6, rpa_f32=True, auxbasis="def2-universal-jkfit", grid_level=3,
                    coarse_grid_level=0, single_switch=1e-2, nomega=20, xring="none")
    e_fast = tx_fast.kernel()
    fast_conv = tx_fast.converged
    tx_fast._release_scf_fits()
    assert ref_conv and fast_conv
    assert abs(e_fast - e_ref) < 2e-5, f"Fast sr-r2SCAN diff {e_fast - e_ref:.3e}"


@pytest.mark.parametrize("kind,x,c", [("sr_r2scan", 1., 0.), ("sr_r2scan", 0., 1.), ("sr_r2scan_drpa", 0., 1.)])
def test_sr_r2scan_density_and_orbital_derivatives(kind, x, c):
    """Fixed mu: vary the density scale and rotate an occupied orbital into a virtual."""
    from pyscf import df, dft, gto, scf

    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="cc-pvdz", verbose=0)
    mf = scf.RHF(mol).run()
    fit = DensityFit(mol, df.addons.make_auxmol(mol, "def2-universal-jkfit"))
    grid = dft.gen_grid.Grids(mol)
    grid.level = 1
    grid.build()
    fit.set_grid(grid.coords, grid.weights)
    co = mf.mo_coeff[:, :2] * np.sqrt(2.)
    cv = mf.mo_coeff[:, 2] * np.sqrt(2.)

    def evaluate(a):
        return fit.vxc(None, kind, x, c, factors=a, omega=0.42)

    e, _, v = evaluate(co)
    assert np.isfinite(e) and np.isfinite(v).all()
    h = 2.e-5
    fd = (evaluate(co * np.sqrt(1 + h))[0] - evaluate(co * np.sqrt(1 - h))[0]) / (2 * h)
    np.testing.assert_allclose(fd, np.sum(co * (v @ co)), atol=2.e-8, rtol=1.e-7)

    def rotate(t):
        a = co.copy()
        a[:, 1] = co[:, 1] * np.cos(t) + cv * np.sin(t)
        return a

    fd = (evaluate(rotate(h))[0] - evaluate(rotate(-h))[0]) / (2 * h)
    np.testing.assert_allclose(fd, 2 * cv @ v @ co[:, 1], atol=2.e-8, rtol=2.e-7)

    # Incremental XC must include the tau term of both the density and the potential.
    fit.set_xc_mode(1)
    _, _, v0 = evaluate(co)
    a = rotate(1.e-3)
    fit.set_xc_mode(3)
    ei, _, dv = evaluate((a - co, a + co))
    fit.set_xc_mode(0)
    ef, _, vf = evaluate(a)
    np.testing.assert_allclose(ei, ef, atol=2.e-9, rtol=0)
    # Mode 3 uses single products on both factors, so the AO difference can be
    # concentrated in the virtual block. Gate what drives SCF and orbital response
    # independently, to <1e-9 Eh each, rather than assuming a uniform AO error.
    z = v0 + dv - vf
    dm = a @ a.T
    zds = z @ dm @ mf.get_ovlp()
    assert abs(zds - zds.T).max() < 1.e-9
    assert abs(mf.mo_coeff[:, 2:].T @ z @ a).max() < 1.e-9
    assert abs(z).max() < np.finfo(np.float32).eps
    fit.set_xc_mode(2)
    _, _, dv = evaluate(a)
    np.testing.assert_allclose(v0 + dv, vf, atol=2.e-9, rtol=0)
    vg = fit.vxc_giao(None, kind, x, c, factors=co, omega=0.42)
    assert vg.shape == (3, mol.nao, mol.nao) and np.isfinite(vg).all()
    np.testing.assert_allclose(vg, -vg.transpose(0, 2, 1), atol=1e-13)


@pytest.mark.parametrize("natm,points,cache", [(2, 771, "0"), (4, 3893, "1")])
def test_signed_tau_projection_matches_unsplit(natm, points, cache, monkeypatch):
    """Partial AO/point tiles, signed quadrature and both cached and regenerated AOs."""
    from pyscf import df, gto

    monkeypatch.setenv("LOUPDFT_OZAKI", "0")
    monkeypatch.setenv("LOUPDFT_GTO_AOCACHE", cache)
    mol = gto.M(atom=[("O", (0., 0., 1.2 * i)) for i in range(natm)], basis="cc-pvqz", verbose=0)
    fit = DensityFit(mol, df.addons.make_auxmol(mol, "def2-universal-jkfit"))
    rng = np.random.default_rng(42)
    coords = rng.standard_normal((points, 3)) + mol.atom_coords().mean(axis=0)
    fit.set_grid(coords, rng.standard_normal(points) / points, block=4096)
    co = rng.standard_normal((mol.nao, mol.nelectron // 2)) / np.sqrt(mol.nao)

    def evaluate():
        return fit.vxc(None, "sr_r2scan_drpa", .5, .5, factors=co, omega=.42)[2]

    fit.set_xc_mode(1)
    reference = evaluate()
    fit.set_xc_mode(0)
    v = evaluate()
    np.testing.assert_allclose(v, reference, rtol=2.e-12, atol=1.e-13)
    np.testing.assert_array_equal(v, v.T)
    np.testing.assert_array_equal(v, evaluate())


def test_tau_w_clipping_chain_rule():
    """An indefinite density gives rho>0 but tau<tau_W at a single grid point."""
    from pyscf import df, dft, gto

    mol = gto.M(atom="H 0 0 0; H 0 0 0.9", basis="sto-3g", verbose=0)
    fit = DensityFit(mol, df.addons.make_auxmol(mol, "def2-universal-jkfit"))
    xyz = np.array([[0.35, 0.15, 0.2]])
    fit.set_grid(xyz, np.ones(1))
    dm = np.diag([1., -0.25])
    phi = dft.numint.eval_ao(mol, xyz, deriv=1)[:, 0, :]
    rho = phi[0] @ dm @ phi[0]
    grad = 2 * phi[1:] @ dm @ phi[0]
    assert rho > 0 and 0.5 * np.sum((phi[1:] @ dm) * phi[1:]) < grad @ grad / (8 * rho)
    direction = np.array([[0.2, 0.7], [0.7, -0.1]])
    for x, c in [(1., 0.), (0., 1.)]:
        def evaluate(t):
            return fit.vxc(dm + t * direction, "sr_r2scan_drpa", x, c, omega=0.42)
        v = evaluate(0.)[2]
        h = 1.e-5
        fd = (evaluate(h)[0] - evaluate(-h)[0]) / (2 * h)
        np.testing.assert_allclose(fd, np.sum(direction * v), atol=2.e-10, rtol=2.e-7)


def test_tenxc_cam_target_and_scf_consistency():
    from pyscf import gto

    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="cc-pvdz", verbose=0)
    # Equal SR/LR fractions reduce to full-range hybrid exchange independently of omega.
    tx = TenXC(mol, a_lr_scf=.35, a_sr=.35, sr_x="r2scan", grid_level=1, nomega=8)
    tx.kernel()
    co = tx.mo_coeff[:, :2] * np.sqrt(2.)
    ex, _, vx = tx.fit_j.vxc(None, "r2scan", .65, 0., factors=co)
    ec, _, vc = tx.fit_j.vxc(None, tx.sr_kind, 0., 1., factors=co, omega=tx.omega)
    parts = tx._final_parts
    v, e = tx._veff_closed(co)
    np.testing.assert_allclose(e, parts["e_j"] + .35 * parts["e_k_full"] + ex + ec, atol=1e-10, rtol=0)
    np.testing.assert_allclose(v, parts["j"] - .175 * parts["k_full"] + vx + vc, atol=1e-10, rtol=0)

    field = .01 * mol.intor_symmetric("int1e_r")[2]
    def hook(d, grid):
        return np.sum(d * field), field

    tx = TenXC(mol, neural_xc_hook=hook, grid_level=1, nomega=8)
    tx.kernel()
    assert abs(tx.e_scf - tx.e_base) < 1e-10
    assert abs(tx.e_c_rse) < 1e-8
    tx.max_cycle = 1
    with pytest.raises(RuntimeError, match="did not converge"):
        tx.kernel()
    assert not tx.converged and np.isnan(tx.e_tot)


def test_one_electron_orbitals_and_repeat_pure_sr(monkeypatch):
    from pyscf import gto

    ion = gto.M(atom="H 0 0 0; H 0 0 1.2", charge=1, spin=1, basis="cc-pvdz", verbose=0)
    cheap = TenXC(ion, a_sr_scf=0., a_sr=.5, grid_level=1, nomega=8)
    base = TenXC(ion, a_sr_scf=0., a_sr=0., grid_level=1, nomega=8)
    cheap.kernel()
    base.kernel()
    assert abs(cheap.e_scf - base.e_scf) < 1.e-10
    assert abs(cheap.e_base - base.e_base) > 1.e-5

    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="cc-pvdz", verbose=0)
    # A standalone local-DF preference must not switch TenXC's J, LR or unpruned SR fits.
    monkeypatch.setenv("LOUPDFT_GTO_FIT", "local")
    monkeypatch.setenv("LOUPDFT_GTO_GPUS", "0,0")
    tx = TenXC(mol, c_sr_os=.5, lr_prune=1e-6, grid_level=1, nomega=8, rpa_f32=True)
    e = tx.kernel()
    assert tx.auxmol_lr.nao < tx.auxmol_sr.nao
    # Independently build the unpruned short-range fit on the same orbitals.
    from loupdft.tenxc import laplace_quadrature
    no = mol.nelectron // 2
    eo, ev = tx.mo_energy[:no], tx.mo_energy[no:]
    u, w = laplace_quadrature(tx.n_laplace, ev[0] - eo[-1], ev[-1] - eo[0])
    fit = DensityFit(mol, tx.auxmol_j, fit_method="dense", gpus=[], omega=-tx.omega)
    ec, _, _ = fit.ri_drpa(tx.mo_coeff[:, :no], tx.mo_coeff[:, no:], eo, ev, u, w,
                           xring_mode=4, ozaki_slices=-1)
    assert abs(tx.e_c_sr_os - .5 * ec) < 1.e-9
    del fit
    assert abs(tx.kernel() - e) < 1.e-9


def _screened_ueg_reference(rho, weights):
    """Existing LR fit times PW92 Table I (RPA); evaluate separately on the raw PySCF grid."""
    c = np.array([[6.5668003, -32.53637759, 94.08687558, -93.33952213],
                  [-15.8538077, 127.26202136, -446.85243218, 472.26532141],
                  [20.51695864, -203.46655753, 753.14464137, -805.78327716],
                  [-12.16967857, 115.19047874, -424.19881184, 450.15035328]])

    def eps(r, mu):
        y = (4 / (9 * np.pi)) ** (1 / 3) * r * mu
        u = np.sqrt(r) / (1 + np.sqrt(r))
        g = 1 / (1 + np.exp(-np.polynomial.polynomial.polyval2d(u, y / (1 + y), c)) / y**2)
        q = .062182 * (5.1486 * np.sqrt(r) + 1.6483 * r + .23647 * r**1.5 + .20614 * r**1.75)
        return -.062182 * (1 + .082477 * r) * np.log1p(1 / q) * g

    keep = rho > 1.e-15
    rs = (3 / (4 * np.pi * rho[keep])) ** (1 / 3)
    return (weights[keep] * rho[keep]) @ (eps(rs, .42) - eps(.75 * rs, .42 / .75))


@pytest.mark.parametrize("single", [False, True])
def test_screened_energy_against_independent_ri_and_grid(single):
    """Charged, frozen O core. Use the same nodes, not an infinite-quadrature cancellation."""
    from pyscf import df, dft, gto
    from loupdft.tenxc import laplace_quadrature

    mol = gto.M(atom="O 0 0 0; H 0 0 .97", charge=-1, basis="def2-svp", verbose=0)
    tx = TenXC.screened(mol, rpa_f32=single)
    energy = tx.kernel()
    no = mol.nelectron // 2
    co = tx.mo_coeff[:, 1:no]
    cv = tx.mo_coeff[:, no:]
    eo = tx.mo_energy[1:no]
    ev = tx.mo_energy[no:]
    gap = (ev[None, :] - eo[:, None]).ravel()
    om, wt = imaginary_freq_quadrature(20, gap.min(), gap.max())
    u, w = laplace_quadrature(10, gap.min(), gap.max())

    def tensor(aux, mu):
        with mol.with_range_coulomb(mu), aux.with_range_coulomb(mu):
            metric = aux.intor("int2c2e")
            three = df.incore.aux_e2(mol, aux)
        eig, vec = np.linalg.eigh(metric)
        keep = eig > 1.e-9
        pairs = np.einsum("mi,na,mnp->iap", co, cv, three, optimize=True).reshape(len(gap), -1)
        return pairs @ (vec[:, keep] / np.sqrt(eig[keep]))

    def laplace(aux, mu):
        b = tensor(aux, mu)
        kernel = np.exp(-np.outer(u, gap))
        return -np.sum((b @ b.T)**2 * ((kernel.T * w) @ kernel))

    b = tensor(tx.auxmol_lr, .42)
    drpa = os_lr = 0.
    for freq, weight in zip(om, wt):
        pi = b.T @ ((4 * gap / (gap**2 + freq**2))[:, None] * b)
        q = .75 * np.linalg.eigvalsh(pi)
        drpa += weight * np.sum(np.log1p(q) - q) / (2 * np.pi * .75**2)
        os_lr -= weight * np.sum(pi**2) / (8 * np.pi)
    aux = df.addons.make_auxmol(mol, "def2-universal-jkfit")
    os_cross = .5 * (laplace(aux, 0.) - os_lr)
    pure = -.125 * laplace(aux, -.42)
    phi = dft.numint.eval_ao(mol, tx.grids.coords)
    rho = 2 * np.sum((phi @ tx.mo_coeff[:, :no])**2, axis=1)
    ueg = _screened_ueg_reference(rho, tx.grids.weights)
    assert abs(tx.e_c_ueg - ueg) < 1.e-10
    tol = 1.e-7 if single else 2.e-9
    np.testing.assert_allclose([tx.e_c_drpa, tx.e_c_os_lr, tx.e_c_sr_os, tx.e_c_pure_sr],
                               [drpa, os_lr, os_cross, pure], rtol=0, atol=tol)
    assert abs(energy - (tx.e_base + tx.e_c_rse + ueg + drpa + os_cross + pure)) < tol
    assert abs(tx.kernel() - energy) < 1.e-8

    # Constrain the arena below the 128 MiB FP32 threshold: the same inputs must also
    # produce normalized LR and OS energies through the occupied-streamed double path.
    from loupdft._lib import release_cached_devices
    release_cached_devices()
    fit = DensityFit(mol, tx.auxmol_lr, omega=.42, arena_gib=.10)
    es, _, ts = fit.ri_drpa(co, cv, eo, ev, om, wt, xring_mode=5, ozaki_slices=-1 if single else 0)
    np.testing.assert_allclose([es, ts["ec_os_mp2"]], [drpa, os_lr], rtol=0, atol=2.e-9)
    with pytest.raises(ValueError, match="closed-shell"):
        fit.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=1., xring_mode=5)
    with pytest.raises(ValueError, match="range-separated"):
        fit.ri_drpa(co, cv, eo, ev, u, w, xring_mode=6)


def test_screened_signed_grid_energy_does_not_change_target_potential():
    from pyscf import df, dft, gto, scf

    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="def2-svp", verbose=0)
    x = np.sqrt(2.) * scf.RHF(mol).run().mo_coeff[:, :1]
    fit = DensityFit(mol, df.addons.make_auxmol(mol, "def2-universal-jkfit"))
    coords = np.array([[.2, .5, .2], [0., 0., .7], [.4, .3, -.1], [200., 0., 0.]])
    weights = np.array([-.65, .25, 0., 1.])
    fit.set_grid(coords, weights)
    rho = (dft.numint.eval_ao(mol, coords) @ x).ravel()**2
    e, v, shift = fit._screened_target(x)
    e0, _, v0 = fit.vxc(None, "sr_r2scan_drpa", .5, .5, factors=x, omega=.42)
    assert abs(shift - _screened_ueg_reference(rho, weights)) < 1.e-12
    assert abs(e - e0) < 1.e-12
    np.testing.assert_allclose(v, v0, atol=1.e-12, rtol=0)


def test_screened_rejects_incompatible_models_and_recovers(monkeypatch):
    from pyscf import gto

    ion = gto.M(atom="H 0 0 0", basis="cc-pvdz", spin=1, verbose=0)
    with pytest.raises(ValueError, match="closed-shell"):
        TenXC.screened(ion)
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="cc-pvdz", verbose=0)
    tx = TenXC.screened(mol)
    ref = tx.kernel()
    tx.xring = "sosex"
    with pytest.raises(ValueError, match="incompatible"):
        tx.kernel()
    assert not tx.converged and np.isnan(tx.e_tot) and np.isnan(tx.e_c_pure_sr)
    tx.xring = "none"
    monkeypatch.setenv("LOUPDFT_GTO_FIT", "local")
    monkeypatch.setenv("LOUPDFT_GTO_GPUS", "0,0")
    monkeypatch.setenv("LOUPDFT_GTO_DIRECT", "1")
    with pytest.raises(ValueError, match="stored B"):
        tx.kernel()
    assert not tx.converged and np.isnan(tx.e_tot)
    monkeypatch.setenv("LOUPDFT_GTO_DIRECT", "0")
    tx.max_cycle = 1
    with pytest.raises(RuntimeError, match="did not converge"):
        tx.kernel()
    assert not tx.converged and np.isnan(tx.e_c_ueg)
    tx.max_cycle = 80
    assert abs(tx.kernel() - ref) < 1.e-8


def _response_ranks(n):
    return [int(i) for i in os.environ.get(f"LOUPDFT_TEST_GPUS{n}", ",".join(["0"] * n)).split(",")]


def _check_response(tx, ids, expected):
    devices = len(set(ids))
    assert tx.response_layout.keys() == expected.keys()
    for stage, (mode, nodes) in expected.items():
        leg = tx.response_layout[stage]
        assert leg["mode"] == mode and leg["devices"] == devices
        assert leg["backend"] == ("single" if len(ids) == 1 else "shared" if devices == 1 else "peer")
        assert leg["precision"] == ("fp32" if tx.rpa_f32 else "fp64")
        assert [r["gpu"] for r in leg["ranks"]] == ids
        at = 0
        for r in leg["ranks"]:
            assert r["first"] == at and r["count"] > 0
            assert 0 < r["compute_s"] <= leg["max_compute_s"] <= leg["wall_s"]
            at += r["count"]
        assert at == nodes


@pytest.mark.parametrize("single", [False, True])
def test_screened_response_partition_and_recovery(single, monkeypatch):
    from pyscf import gto

    ids = _response_ranks(3)
    mol = gto.M(atom="O 0 0 0; H 0 0 .97", charge=-1, basis="def2-svp", verbose=0)
    monkeypatch.setenv("LOUPDFT_GTO_GPUS", "2147483647")
    stages = {"rpa": (5, 20), "os_full": (4, 10), "os_sr": (6, 10)}
    ref = TenXC.screened(mol, rpa_f32=single, response_gpus=ids[:1])
    energy = ref.kernel()
    _check_response(ref, ids[:1], stages)
    tx = TenXC.screened(mol, rpa_f32=single, response_gpus=ids)
    for _ in range(2):
        assert abs(tx.kernel() - energy) < (2e-7 if single else 2e-9)
        _check_response(tx, ids, stages)
        for name in ("e_c_drpa", "e_c_os_lr", "e_c_sr_os", "e_c_pure_sr", "e_c_ueg"):
            assert abs(getattr(tx, name) - getattr(ref, name)) < (2e-7 if single else 2e-9)
    tx.response_gpus = (ids[0], 2147483647)
    with pytest.raises(LoupDFTError, match="invalid GPU ordinal"):
        tx.kernel()
    assert not tx.converged and not tx.response_layout and np.isnan(tx.e_tot)
    tx.response_gpus = tuple(ids)
    assert abs(tx.kernel() - energy) < (2e-7 if single else 2e-9)


@pytest.mark.parametrize("mp2,laplace,kappa,single", [
    ("sr", 0, 0., False), ("sr_cross", 0, 0., True),
    ("sr_cross", 10, 1.45, False), ("sr", 5, 0., True),
])
def test_response_node_modes(mp2, laplace, kappa, single):
    from pyscf import gto

    ids = _response_ranks(2)
    mol = gto.M(atom="H 0 0 0; H 0 0 .8", basis="cc-pvdz", verbose=0)
    opts = dict(c_sr_os=.5, sr_mp2_mode=mp2, kappa=kappa, n_laplace=laplace, rpa_f32=single,
                grid_level=0, nomega=7, lr_compress=1.e-6)
    ref = TenXC(mol, **opts)
    tx = TenXC(mol, response_gpus=ids, **opts)
    assert abs(ref.kernel() - tx.kernel()) < (2e-7 if single else 2e-9)
    assert not ref.response_layout
    stages = {"rpa": (0, 7), "os_sr" if mp2 == "sr" else "os_full": (4, laplace) if laplace else (3, 7)}
    if kappa:
        from loupdft.tenxc import kappa_laplace_quadrature

        # The finite interval rule has two panels, each with a minimum order.
        u, _ = kappa_laplace_quadrature(laplace // 2, kappa)
        stages["os_lr"] = stages["os_full"] = (4, len(u))
    _check_response(tx, ids, stages)
    for name in ("e_c_drpa", "e_c_os_lr", "e_c_sr_os"):
        assert abs(getattr(tx, name) - getattr(ref, name)) < (2e-7 if single else 2e-9)


def test_response_rejects_bad_placement_and_fallback():
    from pyscf import df, gto, scf

    mol = gto.M(atom="H 0 0 0; H 0 0 .8", basis="cc-pvdz", verbose=0)
    # TenXC v6 supports response_gpus with exchange rings; still reject Ozaki + FP32 conflict and too few nodes.
    assert TenXC(mol, response_gpus=[0, 0], xring="sosex").response_gpus == (0, 0)
    with pytest.raises(ValueError, match="Ozaki"):
        TenXC(mol, response_gpus=[0, 0], rpa_ozaki_slices=5, rpa_f32=True)
    with pytest.raises(ValueError, match="at least one"):
        TenXC(mol, response_gpus=[0, 0], nomega=1)
    mf = scf.RHF(mol).run()
    co, cv = mf.mo_coeff[:, :1], mf.mo_coeff[:, 1:]
    eo, ev = mf.mo_energy[:1], mf.mo_energy[1:]
    om, wt = imaginary_freq_quadrature(5, ev.min() - eo[0], ev.max() - eo[0])
    args = co, cv, eo, ev, om, wt
    fit = DensityFit(mol, df.addons.make_auxmol(mol, "def2-universal-jkfit"), arena_gib=.10, gpus=[0])
    with pytest.raises(LoupDFTError, match="root must own"):
        fit.ri_drpa(*args, response_gpus=[1, 0])
    for slices, precision in ((-1, "FP32"), (0, "FP64")):
        with pytest.raises(LoupDFTError, match=precision):
            fit.ri_drpa(*args, ozaki_slices=slices, response_gpus=[0, 0])
    assert fit.ri_drpa(*args)[0] < 0  # default streaming still works

    # A bad last weight fails *inside* the worker, after its stream has read B.
    # Return an error, not a partial sum, and reuse the root on the following call.
    fit = DensityFit(mol, fit.auxmol, arena_gib=.4, gpus=[0])
    ref = fit.ri_drpa(*args)[0]
    bad = wt.copy()
    bad[-1] = np.nan
    with pytest.raises(LoupDFTError, match="nonfinite response energy on rank 1"):
        fit.ri_drpa(co, cv, eo, ev, om, bad, response_gpus=[0, 0])
    assert abs(fit.ri_drpa(*args, response_gpus=[0, 0])[0] - ref) < 1.e-11


def test_sr_r2scan_one_orbital_virtual_block_matches_pyscf():
    """Physical 1-orbital densities (tau == tau_W up to FP64 roundoff) must not fold v_tau into
    v_rho/v_sigma and corrupt V_vv on H2 or He."""
    from pyscf import df, dft, gto

    for atom in ("H 0 0 0; H 0 0 0.7414", "He 0 0 0"):
        mol = gto.M(atom=atom, basis="def2-tzvp", verbose=0)
        mf = dft.RKS(mol, xc="r2scan")
        mf.grids.level = 3
        mf.kernel()
        dm = mf.make_rdm1()
        co = mf.mo_coeff[:, :1] * np.sqrt(2.0)
        _, exc_ref, vxc_ref = dft.numint.NumInt().nr_rks(mol, mf.grids, "r2scan", dm)

        fit = DensityFit(mol, df.addons.make_auxmol(mol, "def2-universal-jkfit"), omega=0.0)
        fit.set_grid(mf.grids.coords, mf.grids.weights)
        exc_gpu, _, vxc_gpu = fit.vxc(None, "r2scan", 1.0, 1.0, factors=co)
        assert abs(exc_gpu - exc_ref) < 1e-9
        # Explicitly verify the virtual-virtual block (previously corrupted by up to ~167 mHa).
        cv = mf.mo_coeff[:, 1:]
        v_vv_gpu = cv.T @ vxc_gpu @ cv
        v_vv_ref = cv.T @ vxc_ref @ cv
        np.testing.assert_allclose(v_vv_gpu, v_vv_ref, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(vxc_gpu, vxc_ref, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("omega,kappa", [(0.0, 0.0), (0.42, 0.0), (0.0, 1.45), (0.42, 1.45)])
def test_canonical_ri_mp2_os_ss_matches_pyscf(omega, kappa):
    """Exact GPU canonical RI-MP2 (xring_mode=7) matches independent 4-index OS and SS sums."""
    from pyscf import df, gto, scf

    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    mf = scf.RHF(mol).run()
    nocc = mol.nelectron // 2
    co, cv = mf.mo_coeff[:, 1:nocc], mf.mo_coeff[:, nocc:]
    eo, ev = mf.mo_energy[1:nocc], mf.mo_energy[nocc:]
    aux = df.addons.make_auxmol(mol, "def2-svp-rifit")

    # Independent NumPy canonical RI-MP2 reference.
    ctx = mol.with_range_coulomb(omega) if omega != 0.0 else _null_ctx()
    actx = aux.with_range_coulomb(omega) if omega != 0.0 else _null_ctx()
    with ctx, actx:
        m = aux.intor("int2c2e")
        j3c = df.incore.aux_e2(mol, aux)
    w, v = np.linalg.eigh(m)
    keep = w > 1e-9
    b_p = np.einsum("mi,na,mnp->iap", co, cv, j3c, optimize=True)
    b_ia = b_p @ (v[:, keep] / np.sqrt(w[keep]))
    eri = np.einsum("iap,jbp->iajb", b_ia, b_ia, optimize=True)
    d = (ev[None, :, None, None] - eo[:, None, None, None]) + (ev[None, None, None, :] - eo[None, None, :, None])
    reg = ((1.0 - np.exp(-kappa * d)) ** 2) / d if kappa > 0.0 else 1.0 / d
    os_ref = float(-np.sum(reg * eri * eri))
    ss_ref = float(-np.sum(reg * eri * (eri - eri.transpose(0, 3, 2, 1))))

    fit = DensityFit(mol, aux, omega=omega, lindep=1e-9)
    om = np.array([kappa], dtype=float)
    wt = np.array([1.0], dtype=float)
    os64, ss64, t64 = fit.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=7, ozaki_slices=0)
    assert abs(os64 - os_ref) < 1e-11 and abs(t64["ec_os_mp2"] - os_ref) < 1e-11
    assert abs(ss64 - ss_ref) < 1e-11

    os32, ss32, _ = fit.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=7, ozaki_slices=-1)
    assert abs(os32 - os_ref) < 1e-6 and abs(ss32 - ss_ref) < 1e-6

    if omega == 0.0 and kappa == 0.0:
        from loupdft._lib import release_cached_devices
        release_cached_devices()
        fit_small = DensityFit(mol, aux, omega=0.0, lindep=1e-9, arena_gib=0.01)
        osc, ssc, _ = fit_small.ri_drpa(co, cv, eo, ev, om, wt, spin_factor=2.0, xring_mode=7, ozaki_slices=0)
        assert abs(osc - os_ref) < 1e-11 and abs(ssc - ss_ref) < 1e-11


def test_tenxc_stage0_knobs_semicanonical_rifit_core():
    """Verify 3d-TM Ne core default, semicanonical target correlation orbitals, and rifit OS+SS."""
    from pyscf import gto
    from loupdft.tenxc import compute_rse_closed_shell, num_core_orbitals

    fe_co5 = gto.M(atom="Fe 0 0 0; C 0 0 1.8; O 0 0 2.95", basis="def2-svp", verbose=0)
    assert num_core_orbitals(fe_co5) == 7  # Fe: Ne (5) + C (1) + O (1)
    assert num_core_orbitals(fe_co5, freeze_3d_semicore=True) == 11  # Fe: Ar (9) + C (1) + O (1)

    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    tx_sc = TenXC(mol, omega=0.42, a_lr_scf=1.0, a_sr_scf=0.0, a_sr=0.5, sr_x="r2scan", sr_corr="drpa",
                  c_sr_scale=0.5, c_sr_os=0.5, c_sr_ss=0.5, sr_mp2_mode="sr_cross", mp2_exact=True,
                  corr_orbitals="semicanonical", rse_mode="resum", frozen_core=True,
                  lr_compress=1e-6, auxbasis="def2-universal-jkfit", auxbasis_corr="def2-svp-rifit",
                  auto_etb=False, grid_level=2, nomega=16, rpa_f32=False)
    e_sc = tx_sc.kernel()
    assert tx_sc.converged and np.isfinite(e_sc)
    assert tx_sc.e_c_sr_os < 0.0 and tx_sc.e_c_sr_ss < 0.0
    assert abs(e_sc - (tx_sc.e_base + tx_sc.e_c_rse_resum + tx_sc.e_c_drpa + tx_sc.e_c_sr_os + tx_sc.e_c_sr_ss)) < 1e-12

    tx_ref = TenXC(mol, omega=0.42, a_lr_scf=1.0, a_sr_scf=0.0, a_sr=0.5, sr_x="r2scan", sr_corr="drpa",
                   c_sr_scale=0.5, c_sr_os=0.5, c_sr_ss=0.5, sr_mp2_mode="sr_cross", mp2_exact=True,
                   corr_orbitals="scf", rse_mode="pt2", frozen_core=True,
                   lr_compress=1e-6, auxbasis="def2-universal-jkfit", auxbasis_corr="def2-svp-rifit",
                   auto_etb=False, grid_level=2, nomega=16, rpa_f32=False)
    tx_ref.kernel()
    # Semicanonical rotation preserves the SCF density, e_base, and rSE, while shifting correlation gaps.
    assert abs(tx_sc.e_base - tx_ref.e_base) < 1e-10
    assert abs(tx_sc.e_c_rse - tx_ref.e_c_rse) < 1e-10
    assert abs(tx_sc.e_c_sr_os - tx_ref.e_c_sr_os) > 1e-4
    # Re-running kernel() after SCF DF release for auxbasis_corr must rebuild cleanly and match.
    assert abs(tx_sc.kernel() - e_sc) < 1e-12


class _null_ctx:
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
