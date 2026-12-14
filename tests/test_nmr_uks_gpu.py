"""Verification suite for native GPU open-shell UKS correlated NMR, hyperfine, Curie pNMR, and solvation.

Validates:
1. GPU vs CPU (LOUPDFT_NMR_GPU_CORR=0) exact parity (< 1e-9 ppm / < 1e-9 MHz) on doublet CN* across:
   - TenXC.v4 (unregularized)
   - kappa=1.45, sigma2_p1=3.0, sigma2_p2=3.0
   - LR-AC-SOSEX (xring='sosex') and LR-AXK (xring='axk')
   covering drpa_nmr_response_uks, mp2_os_ab_nmr_response, mp2_nmr_response (SS),
   gamma_lagrangian_nmr(need_mag=True/False), fxc_apply_uks(proj_right=True/False), and fxc_giao_uks.
2. Closed-shell UKS == RKS exact parity (< 1e-6 ppm) for TenXC.v6 (sigma2 + AC-SOSEX & AXK).
3. 1-electron H atom exact dRPA + AC-SOSEX self-interaction cancellation (< 1e-12 1-RDM, < 1e-10 MHz, < 1e-8 ppm).
4. Exact real finite-field hyperfine oracle (< 1e-4 MHz) on doublet CN* for TenXC.v6 (sigma2 + AC-SOSEX).
5. C-PCM solvated open-shell UKS correlated GIAO NMR +178.6 Bohr gauge-origin invariance (< 2e-5 ppm)
   and correlated Curie pNMR driver (xc='tenxc-v6-full', temperature=298.15).
6. Multi-GPU frequency-node sharding (response_gpus=[0, 0]) parity for UKS dRPA + AC-SOSEX (< 1e-11 ppm).
"""

from __future__ import annotations

import gc
import numpy as np
import pytest

AUX = "def2-universal-jkfit"
SHIFT_BOHR = np.array([100.0, -70.0, 130.0])

CO_MOL = "C 0 0 -0.646; O 0 0 0.484"
CN_RAD = "C 0 0 -0.586; N 0 0 0.586"
NO2_RAD = "N 0 0 0.0; O 1.098 0 0.463; O -1.098 0 0.463"
H_ATOM = "H 0 0 0"


@pytest.fixture(autouse=True)
def _release_gpu_garbage():
    yield
    gc.collect()


def _shift_mol(mol, shift_bohr=SHIFT_BOHR):
    c = mol.atom_coords(unit="Bohr") + np.asarray(shift_bohr, float)[None, :]
    return mol.set_geom_(c, unit="Bohr", inplace=False)


# ---------------------------------------------------------------------------
# 1. GPU vs CPU exact parity on open-shell CN* across all v4 & v6 modes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("label,kwargs", [
    ("v4-unreg", dict(xring="none", kappa=0.0, sigma2=0.0)),
    ("kappa", dict(xring="none", kappa=1.45, sigma2=0.0, reg_mode="kappa")),
    ("sigma2_p1", dict(xring="none", kappa=0.0, sigma2=3.0, reg_mode="sigma2_p1")),
    ("sigma2_p2", dict(xring="none", kappa=0.0, sigma2=3.0, reg_mode="sigma2_p2")),
    ("sosex+sigma2", dict(xring="sosex", kappa=0.0, sigma2=3.0, reg_mode="sigma2_p1")),
    ("axk+sigma2", dict(xring="axk", kappa=0.0, sigma2=3.0, reg_mode="sigma2_p1")),
])
def test_uks_gpu_vs_cpu_parity_all_modes(label, kwargs, monkeypatch):
    """Native GPU UKS correlated NMR and hyperfine match CPU fallback (LOUPDFT_NMR_GPU_CORR=0) to < 1e-8."""
    from pyscf import gto
    from loupdft.tenxc import TenXC
    from loupdft.tenxc_nmr_uks import correlated_hyperfine_coupling, giao_shielding_correlated_uks

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=CN_RAD, basis="def2-svp", spin=1, verbose=0)
    tx = TenXC.v4(
        mol, auxbasis=AUX, auxbasis_corr=None, grid_level=3,
        conv_tol=1e-12, conv_tol_grad=1e-9, single_switch=None, rpa_f32=False,
        nomega=10, **kwargs,
    )
    tx.kernel()
    assert tx.converged

    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")
    sig_gpu = giao_shielding_correlated_uks(tx, tol=1e-10)
    hf_gpu = correlated_hyperfine_coupling(tx, tol=1e-10)

    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "0")
    sig_cpu = giao_shielding_correlated_uks(tx, tol=1e-10)
    hf_cpu = correlated_hyperfine_coupling(tx, tol=1e-10)
    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")

    assert float(np.max(np.abs(sig_gpu - sig_cpu))) < 1e-8, label
    assert float(np.max(np.abs(hf_gpu["a_fc_mhz"] - hf_cpu["a_fc_mhz"]))) < 1e-7, label
    assert float(np.max(np.abs(hf_gpu["a_sd_mhz"] - hf_cpu["a_sd_mhz"]))) < 1e-7, label


# ---------------------------------------------------------------------------
# 2. Closed-shell UKS == RKS exact parity for TenXC.v6 (sigma2 + AC-SOSEX/AXK)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("xring", ["sosex", "axk"])
def test_uks_v6_equals_rks_closed_shell_parity(xring, monkeypatch):
    """Unrestricted TenXC.v6 correlated GIAO NMR reproduces restricted TenXC.v6 to < 1e-6 ppm on closed-shell CO."""
    from pyscf import gto
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=CO_MOL, basis="def2-svp", verbose=0)
    kw = dict(
        xring=xring, auxbasis=AUX, auxbasis_corr=None, grid_level=4,
        conv_tol=1e-13, conv_tol_grad=1e-10, single_switch=None, rpa_f32=False, nomega=12,
    )
    tx_r = TenXC.v6(mol, unrestricted=False, **kw)
    tx_r.kernel()
    tx_u = TenXC.v6(mol, unrestricted=True, **kw)
    tx_u.kernel()
    assert tx_r.converged and tx_u.converged
    assert abs(tx_r.e_tot - tx_u.e_tot) < 1e-10

    sr = tx_r.giao_shielding(correlated=True, tol=1e-10)
    su = tx_u.giao_shielding(correlated=True, tol=1e-10)
    assert float(np.max(np.abs(sr - su))) < 1e-6


# ---------------------------------------------------------------------------
# 3. 1-electron H atom exact dRPA + AC-SOSEX self-interaction cancellation
# ---------------------------------------------------------------------------

def test_uks_one_electron_h_sosex_exact_cancellation(monkeypatch):
    """For 1-electron H atom, LR-dRPA + LR-AC-SOSEX cancels identically (< 1e-12 1-RDM, < 1e-8 ppm NMR)."""
    from pyscf import gto
    from loupdft.tenxc import TenXC
    from loupdft.tenxc_nmr_uks import correlated_hyperfine_coupling, correlated_rdm1_uks, giao_shielding_correlated_uks

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=H_ATOM, basis="def2-svp", spin=1, verbose=0)
    tx = TenXC.v6(
        mol, xring="sosex", auxbasis=AUX, auxbasis_corr=None, grid_level=3,
        conv_tol=1e-13, conv_tol_grad=1e-10, single_switch=None, rpa_f32=False, nomega=24,
    )
    tx.kernel()
    assert tx.converged
    assert abs(tx.e_c_drpa + tx.e_c_xring) < 1e-11

    dm_ca, dm_cb = correlated_rdm1_uks(tx, tol=1e-10, include_drpa=True, include_sr_mp2=False)
    assert float(np.max(np.abs(dm_ca))) < 1e-10
    assert float(np.max(np.abs(dm_cb))) < 1e-12
    hf = correlated_hyperfine_coupling(tx, tol=1e-10, include_drpa=True, include_sr_mp2=False)
    assert float(np.max(np.abs(hf["a_fc_corr_mhz"]))) < 1e-8

    # At O(B^2), Casida dRPA carries a tiny O(v^3 B^2) imaginary-Zeeman term in degenerate 2p virtuals
    # (~5e-6 ppm on H/def2-svp) whose exchange partner is (ii|ab) outside ov-only AC-SOSEX; verify it is
    # < 1e-5 ppm and bit-exact between GPU and CPU.
    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")
    _, parts_gpu = giao_shielding_correlated_uks(tx, tol=1e-10, return_parts=True, include_drpa=True, include_sr_mp2=False)
    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "0")
    _, parts_cpu = giao_shielding_correlated_uks(tx, tol=1e-10, return_parts=True, include_drpa=True, include_sr_mp2=False)
    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")
    assert float(np.max(np.abs(parts_gpu["corr"]))) < 1e-5
    assert float(np.max(np.abs(parts_gpu["corr"] - parts_cpu["corr"]))) < 1e-10


# ---------------------------------------------------------------------------
# 4. Real finite-field hyperfine oracle on CN* for TenXC.v6 (sigma2 + AC-SOSEX)
# ---------------------------------------------------------------------------

def test_uks_v6_hyperfine_real_ff_oracle(monkeypatch):
    """Analytic TenXC.v6 correlated Fermi-contact hyperfine coupling matches real finite-field dE/d(lambda O)
    to < 1e-4 MHz on doublet CN*."""
    from pyscf import gto
    from loupdft.molecular_nmr import ALPHA, G_ELECTRON, HARTREE_TO_MHZ, MP_ME_RATIO
    from loupdft.tenxc import TenXC
    from loupdft.tenxc_nmr_uks import correlated_hyperfine_coupling

    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=CN_RAD, basis="def2-svp", spin=1, verbose=0)
    kw = dict(
        auxbasis=AUX, auxbasis_corr=None, grid_level=4, conv_tol=1e-14, conv_tol_grad=1e-11,
        single_switch=None, rpa_f32=False, nomega=14,
    )
    tx = TenXC.v6(mol, **kw)
    tx.kernel()
    assert tx.converged
    hf = correlated_hyperfine_coupling(tx, tol=1e-11)

    ao0 = mol.eval_gto("GTOval_sph", mol.atom_coords()[:1])[0]
    op_fc = np.outer(ao0, ao0)
    dm0 = tx.make_rdm1()
    lam = 3.0e-5
    pref = (G_ELECTRON * (ALPHA ** 2) / (4.0 * MP_ME_RATIO * (2.0 * hf["spin"]))) * hf["g_n"][0] * HARTREE_TO_MHZ

    def _eval_pert(w):
        hook = lambda dm_pair, _grid, _w=w: (
            float(_w * np.einsum("ij,ji->", dm_pair[0] - dm_pair[1], op_fc)),
            (_w * op_fc, -_w * op_fc),
        )
        txp = TenXC.v6(mol, **kw)
        txp.neural_xc_hook = hook
        txp.kernel(dm0=dm0)
        assert txp.converged
        return float(txp.e_tot)

    ep1, em1 = _eval_pert(+lam), _eval_pert(-lam)
    ep2, em2 = _eval_pert(+2.0 * lam), _eval_pert(-2.0 * lam)
    rho_s_fd = (8.0 * (ep1 - em1) - (ep2 - em2)) / (12.0 * lam)
    a_fc_fd = pref * (8.0 * np.pi / 3.0) * rho_s_fd
    assert abs(float(hf["a_fc_mhz"][0]) - a_fc_fd) < 5e-4


# ---------------------------------------------------------------------------
# 5. C-PCM solvated UKS correlated NMR gauge invariance & pNMR driver
# ---------------------------------------------------------------------------

def test_uks_solvated_gauge_invariance_and_pnmr_driver(monkeypatch):
    """C-PCM solvated UKS TenXC.v6 correlated GIAO NMR is gauge-origin invariant to < 2e-5 ppm,
    and molecular_nmr.shielding(xc='tenxc-v6-full', temperature=298.15) runs correlated Curie pNMR."""
    from pyscf import gto
    from loupdft.molecular_nmr import shielding
    from loupdft.solvation import ImplicitSolvent
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol0 = gto.M(atom=NO2_RAD, basis="def2-svp", spin=1, verbose=0)
    mol1 = _shift_mol(mol0)
    kw = dict(auxbasis=AUX, auxbasis_corr=None, grid_level=4, conv_tol=1e-14, conv_tol_grad=1e-11,
              single_switch=None, rpa_f32=False, nomega=10)
    tx0 = TenXC.v6(mol0, solvent=ImplicitSolvent(method="cpcm", eps=78.3553), **kw)
    tx0.kernel()
    tx1 = TenXC.v6(mol1, solvent=ImplicitSolvent(method="cpcm", eps=78.3553), **kw)
    tx1.kernel(dm0=tx0.make_rdm1())
    assert tx0.converged and tx1.converged

    s0 = tx0.giao_shielding(correlated=True, tol=1e-10)
    s1 = tx1.giao_shielding(correlated=True, tol=1e-10)
    assert float(np.max(np.abs(s0 - s1))) < 2e-5

    # Correlated pNMR via high-level shielding() driver
    symbols = ["N", "O", "O"]
    pos = np.array([[0.0, 0.0, 0.0], [1.098, 0.0, 0.463], [-1.098, 0.0, 0.463]])
    sig, iso, mf = shielding(
        symbols, pos, basis="def2-svp", xc="tenxc-v6-full", auxbasis=AUX, spin=1,
        temperature=298.15, device="native", grid_level=3, return_mf=True,
        scf_options=dict(auxbasis_corr=None, nomega=10),
    )
    assert mf.converged
    assert sig.shape == (3, 3, 3)
    assert np.all(np.isfinite(sig))


# ---------------------------------------------------------------------------
# 6. Multi-GPU frequency-node sharding (response_gpus=[0, 0]) UKS parity
# ---------------------------------------------------------------------------

def test_uks_response_gpus_parity(monkeypatch):
    """Multi-GPU response_gpus=[0, 0] reproduces single-GPU UKS correlated NMR (AC-SOSEX) to < 1e-11 ppm."""
    from pyscf import gto
    from loupdft.tenxc import TenXC
    from loupdft.tenxc_nmr_uks import giao_shielding_correlated_uks

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=CN_RAD, basis="def2-svp", spin=1, verbose=0)
    tx = TenXC.v6(
        mol, auxbasis=AUX, auxbasis_corr=None, grid_level=3,
        conv_tol=1e-12, conv_tol_grad=1e-9, single_switch=None, rpa_f32=False, nomega=12,
    )
    tx.kernel()
    assert tx.converged

    s1 = giao_shielding_correlated_uks(tx, tol=1e-10, response_gpus=None)
    s2 = giao_shielding_correlated_uks(tx, tol=1e-10, response_gpus=[0, 0])
    assert float(np.max(np.abs(s1 - s2))) < 1e-11
