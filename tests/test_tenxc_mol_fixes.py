"""Targeted regression tests for molecular TenXC Newton-SCF arena fixes and accuracy upgrades.

Covers:
  1. Newton-SCF RKS/UKS/ROKS: zero grid thrashing inside gpu_response (eliminates bump-arena leak),
     exact mo_coeff/mo_occ reuse in veff_from_dm with fallback on untagged/mutated DMs, and L_inf/L_2
     convergence matching DIIS.
  2. Bounded-column _get_k_factors_chunked parity and _can_use_k_right 256 MiB / work_host guard.
  3. TenXC.v4 diffuse def2-*d RI-fit auto-selection (_RIFIT_MAP) and opt-in sr_corr='sr_pbe'
     (RKS==UKS parity + 1-electron exact AC-SOSEX cancellation).
  4. Variational guard in _semilocal_warm_start_closed and Fe(CO)5 closed-shell Newton parity.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.lib import tag_array

from loupdft.tenxc import TenXC


def test_veff_from_dm_mo_reuse_and_chunked_k_factors():
    """Verify _get_k_factors_chunked parity, _can_use_k_right cap, and veff_from_dm mo_coeff reuse/fallback."""
    # 1. Closed-shell H2O
    h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    tx = TenXC.v4(h2o, grid_level=2, single_switch=None, rpa_f32=False)
    tx.build()
    nocc = h2o.nelectron // 2
    mf_rhf = scf.RHF(h2o).density_fit().run()
    c_all = mf_rhf.mo_coeff
    occ = mf_rhf.mo_occ

    # Chunked K factors vs unchunked for ncol > nocc (both symmetric and asymmetric x, y)
    rng = np.random.default_rng(11)
    x_big = rng.standard_normal((h2o.nao, nocc + 4))
    y_big = rng.standard_normal((h2o.nao, nocc + 4))
    k_sym_ref = tx.fit_j.get_k_factors(x_big)
    k_sym_chk = tx._get_k_factors_chunked(tx.fit_j, x_big, max_cols=3)
    np.testing.assert_allclose(k_sym_chk, k_sym_ref, atol=1e-12, rtol=1e-12)
    k_asy_ref = tx.fit_j.get_k_factors(x_big, y_big)
    k_asy_chk = tx._get_k_factors_chunked(tx.fit_j, x_big, y_big, max_cols=3)
    np.testing.assert_allclose(k_asy_chk, k_asy_ref, atol=1e-12, rtol=1e-12)

    # _can_use_k_right respects 256 MiB cap and rejects work_host / direct fits
    assert tx._can_use_k_right(tx.fit_j, nocc) is True
    assert tx._can_use_k_right(SimpleNamespace(naux=10000, work_host=False, direct=False), 1000) is False
    assert tx._can_use_k_right(SimpleNamespace(naux=tx.fit_j.naux, work_host=True, direct=False), nocc) is False
    assert tx._can_use_k_right(SimpleNamespace(naux=tx.fit_j.naux, work_host=False, direct=True), nocc) is False

    # veff_from_dm: tagged DM uses exact nocc columns; untagged & mutated-tag DMs fall back cleanly
    mf_gpu = tx._make_gpu_pyscf_rks()
    seen_cols = []
    orig_veff = tx._veff_closed

    def spy_veff(co, return_parts=False):
        seen_cols.append(co.shape[1])
        return orig_veff(co, return_parts=return_parts)

    tx._veff_closed = spy_veff
    try:
        dm_raw = 2.0 * (c_all[:, :nocc] @ c_all[:, :nocc].T)
        dm_tagged = tag_array(dm_raw.copy(), mo_coeff=c_all, mo_occ=occ)
        v_tag = mf_gpu.get_veff(h2o, dm_tagged)
        assert seen_cols[-1] == nocc

        v_raw = mf_gpu.get_veff(h2o, dm_raw)
        np.testing.assert_allclose(v_tag, v_raw, atol=1e-11, rtol=1e-11)
        assert abs(float(v_tag.ecoul) - float(v_raw.ecoul)) < 1e-11
        assert abs(float(v_tag.exc) - float(v_raw.exc)) < 1e-11

        # Mutated DM with stale mo_coeff tag must NOT blindly reuse stale orbitals
        dm_other = scf.hf.init_guess_by_minao(h2o)
        dm_stale = tag_array(dm_other.copy(), mo_coeff=c_all, mo_occ=occ)
        v_stale = mf_gpu.get_veff(h2o, dm_stale)
        v_other = mf_gpu.get_veff(h2o, dm_other)
        np.testing.assert_allclose(v_stale, v_other, atol=1e-11, rtol=1e-11)
    finally:
        tx._veff_closed = orig_veff
        tx._release_scf_fits()

    # 2. Open-shell OH (UKS)
    oh = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="def2-svp", spin=1, verbose=0)
    tx_u = TenXC.v4(oh, grid_level=2, single_switch=None, rpa_f32=False)
    tx_u.build()
    na, nb = oh.nelec
    mf_uhf = scf.UHF(oh).density_fit().run()
    mf_ugpu = tx_u._make_gpu_pyscf_uks(na, nb)
    seen_u = []
    orig_veff_u = tx_u._veff_uks

    def spy_veff_u(coa, cob, return_parts=False):
        seen_u.append((coa.shape[1], cob.shape[1]))
        return orig_veff_u(coa, cob, return_parts=return_parts)

    tx_u._veff_uks = spy_veff_u
    try:
        dm_u_raw = np.asarray(mf_uhf.make_rdm1(), dtype=float)
        dm_u_tag = tag_array(dm_u_raw.copy(), mo_coeff=mf_uhf.mo_coeff, mo_occ=mf_uhf.mo_occ)
        vu_tag = mf_ugpu.get_veff(oh, dm_u_tag)
        assert seen_u[-1] == (na, nb)

        vu_raw = mf_ugpu.get_veff(oh, dm_u_raw)
        np.testing.assert_allclose(vu_tag, vu_raw, atol=1e-11, rtol=1e-11)
    finally:
        tx_u._veff_uks = orig_veff_u
        tx_u._release_scf_fits()


def test_newton_scf_rks_uks_roks_no_grid_thrashing():
    """Newton SCF (direct and DIIS->Newton escalation) matches DIIS and never toggles grids inside gpu_response."""
    # 1. Closed-shell CO: DIIS vs direct Newton vs forced escalation (max_cycle=2)
    co = gto.M(atom="C 0 0 0; O 0 0 1.128", basis="def2-svp", verbose=0)
    tx_diis = TenXC.v4(co, grid_level=2, coarse_grid_level=0, single_switch=None, scf_solver="diis", rpa_f32=False)
    e_diis = tx_diis.kernel()

    tx_nt = TenXC.v4(co, grid_level=2, coarse_grid_level=0, single_switch=None, scf_solver="newton", rpa_f32=False)
    tx_nt.build()
    orig_set_grid = tx_nt.fit_j.set_grid
    grid_calls = []

    def spy_set_grid(coords, weights):
        grid_calls.append(len(weights))
        return orig_set_grid(coords, weights)

    tx_nt.fit_j.set_grid = spy_set_grid
    e_nt = tx_nt.kernel()
    assert tx_nt.converged
    # At most 1 upload (initial switch from coarse_grids to fine grids), never repeated toggles per macro-iter!
    assert len(grid_calls) <= 1, f"Unexpected grid thrashing during RKS Newton: {grid_calls}"
    assert abs(tx_nt.e_scf - tx_diis.e_scf) < 1e-8
    assert abs(e_nt - e_diis) < 1e-7

    tx_esc = TenXC.v4(
        co, grid_level=2, coarse_grid_level=0, single_switch=None,
        scf_solver="auto", max_cycle=2, rpa_f32=False,
    )
    e_esc = tx_esc.kernel()
    assert tx_esc.converged
    assert abs(tx_esc.e_scf - tx_diis.e_scf) < 1e-8
    assert abs(e_esc - e_diis) < 1e-7

    # 2. Open-shell O2 triplet: UKS and ROKS forced DIIS->Newton escalation with zero grid thrashing
    o2 = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="def2-svp", spin=2, verbose=0)
    for roks in (False, True):
        tx_ref = TenXC.v4(
            o2, grid_level=2, coarse_grid_level=0, single_switch=None,
            scf_solver="diis", restricted_open=roks, rpa_f32=False,
        )
        e_ref = tx_ref.kernel()

        tx_u = TenXC.v4(
            o2, grid_level=2, coarse_grid_level=0, single_switch=None,
            scf_solver="newton", restricted_open=roks, rpa_f32=False,
        )
        tx_u.build()
        orig_sg = tx_u.fit_j.set_grid
        calls_u = []

        def spy_sg(coords, weights, _orig=orig_sg, _log=calls_u):
            _log.append(len(weights))
            return _orig(coords, weights)

        tx_u.fit_j.set_grid = spy_sg
        e_u = tx_u.kernel()
        assert tx_u.converged
        assert len(calls_u) <= 1, f"Unexpected grid thrashing during {'ROKS' if roks else 'UKS'} Newton: {calls_u}"
        assert abs(tx_u.e_scf - tx_ref.e_scf) < 1e-8
        assert abs(e_u - e_ref) < 1e-7
        if roks:
            assert abs(tx_u.s2 - 2.0) < 1e-12


def test_tenxc_v4_diffuse_rifit_auto_and_sr_corr_option():
    """TenXC.v4 auto-selects diffuse def2-*d RI-fit bases and supports explicit sr_corr='sr_pbe'."""
    expected = {
        "def2-svp": "def2-svp-rifit",
        "def2-svpd": "def2-svpd-rifit",
        "def2-tzvp": "def2-tzvp-rifit",
        "def2-tzvpd": "def2-tzvpd-rifit",
        "def2-tzvpp": "def2-tzvpp-rifit",
        "def2-tzvppd": "def2-tzvppd-rifit",
        "def2-qzvp": "def2-qzvp-rifit",
        "def2-qzvpd": "def2-qzvppd-rifit",
        "def2-qzvpp": "def2-qzvpp-rifit",
        "def2-qzvppd": "def2-qzvppd-rifit",
        "cc-pvdz": None,
    }
    for basis, aux_exp in expected.items():
        m = gto.M(atom="F 0 0 0", basis=basis, charge=-1, spin=0, verbose=0)
        tx = TenXC.v4(m)
        assert tx.auxbasis_corr == aux_exp, (basis, tx.auxbasis_corr, aux_exp)
        assert tx.sr_corr == "drpa"
        assert tx.sr_kind == "sr_r2scan_ityh_drpa"

    # End-to-end diffuse anion run with auto def2-svpd-rifit + explicit sr_corr='sr_pbe'
    f_anion = gto.M(atom="F 0 0 0", basis="def2-svpd", charge=-1, spin=0, verbose=0)
    tx_f = TenXC.v4(f_anion, grid_level=2, rpa_f32=False)
    e_f_drpa = tx_f.kernel()
    assert tx_f.converged and tx_f.auxbasis_corr == "def2-svpd-rifit" and tx_f.auxmol_corr is not None

    tx_f_pbe = TenXC.v4(f_anion, sr_corr="sr_pbe", grid_level=2, rpa_f32=False)
    assert tx_f_pbe.sr_corr == "sr_pbe" and tx_f_pbe.sr_kind == "sr_r2scan_ityh"
    e_f_pbe = tx_f_pbe.kernel()
    assert tx_f_pbe.converged and e_f_pbe < e_f_drpa  # removing negative UEG beyond-dRPA penalty lowers anion energy

    # RKS == UKS parity with sr_corr='sr_pbe' + xring='sosex'
    h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    tx_r = TenXC.v4(
        h2o, xring="sosex", sr_corr="sr_pbe", grid_level=2, conv_tol=1e-11, single_switch=None, rpa_f32=False,
    )
    e_r = tx_r.kernel()
    dm_cs = scf.hf.init_guess_by_minao(h2o)
    tx_u = TenXC.v4(
        h2o, xring="sosex", sr_corr="sr_pbe", unrestricted=True,
        grid_level=2, conv_tol=1e-11, single_switch=None, rpa_f32=False,
    )
    e_u = tx_u.kernel(dm0=(0.5 * dm_cs, 0.5 * dm_cs))
    assert abs(e_u - e_r) < 1e-8
    assert abs(tx_u.e_c_xring - tx_r.e_c_xring) < 1e-10

    # Exact 1-electron H-atom AC-SOSEX self-correlation cancellation with sr_corr='sr_pbe'
    h_mol = gto.M(atom="H 0 0 0", basis="def2-svp", spin=1, verbose=0)
    tx_h = TenXC.v4(h_mol, xring="sosex", sr_corr="sr_pbe", grid_level=2, single_switch=None, rpa_f32=False)
    tx_h.kernel()
    assert tx_h.converged
    assert abs(tx_h.e_c_drpa) > 1e-4
    assert abs(tx_h.e_c_drpa + tx_h.e_c_xring) < 1e-11


def test_feco5_closed_shell_warm_start_and_newton_parity():
    """Fe(CO)5 closed-shell DIIS (with variational warm-start guard) and Newton SCF agree with zero grid thrashing."""
    atom = (
        "Fe 0 0 0\n"
        "C 0 0 1.807\nO 0 0 2.944\n"
        "C 0 0 -1.807\nO 0 0 -2.944\n"
        "C 1.827 0 0\nO 2.964 0 0\n"
        "C -0.9135 1.5822 0\nO -1.4820 2.5669 0\n"
        "C -0.9135 -1.5822 0\nO -1.4820 -2.5669 0"
    )
    mol = gto.M(atom=atom, basis="def2-svp", verbose=0)
    tx_auto = TenXC.v4(
        mol, grid_level=2, coarse_grid_level=0, single_switch=None,
        conv_tol=1e-11, conv_tol_grad=1e-6, rpa_f32=False,
    )
    e_auto = tx_auto.kernel()
    assert tx_auto.converged and tx_auto.scf_stable is True

    tx_nt = TenXC.v4(
        mol, grid_level=2, coarse_grid_level=0, single_switch=None,
        conv_tol=1e-11, conv_tol_grad=1e-6, scf_solver="newton",
        warm_start="none", stability_check=False, rpa_f32=False,
    )
    tx_nt.build()
    orig_sg = tx_nt.fit_j.set_grid
    calls = []
    tx_nt.fit_j.set_grid = lambda coords, weights: (calls.append(len(weights)), orig_sg(coords, weights))[1]
    e_nt = tx_nt.kernel()
    assert tx_nt.converged
    assert len(calls) <= 1, f"Fe(CO)5 Newton grid thrashing: {calls}"
    assert abs(tx_nt.e_scf - tx_auto.e_scf) < 1e-8
    assert abs(e_nt - e_auto) < 1e-6
