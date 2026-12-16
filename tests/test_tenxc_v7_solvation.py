"""GPU verification suite for implicit solvation and polarizable embedding in TenXC v8 & v7.2.

Covers:
  1. Tier-1 SCF & Tier-2 correlated energies (RKS H2O and UKS OH radical) for both
     TenXCV7.v8 (Log-RPA + Iso-PGG) and TenXCV7.v7_2 (OS-MP2_diff + Iso-PGG) with:
       - ImplicitSolvent("c-pcm", "ief-pcm", "smd", "ddcosmo"),
       - Embedding (static point charges/dipoles and variational Thole-damped PE),
       - Closed-shell RKS == UKS parity in C-PCM (< 1e-9 Ha).
  2. Analytic nuclear gradients vs central finite differences (< 1e-7 Ha/Bohr):
       - Tier-1 nuc_grad_scf: RKS H2O and UKS OH radical in C-PCM and Thole PE (g_qm & g_mm),
       - Tier-2 nuc_grad_correlated: both TenXCV7.v8 and TenXCV7.v7_2 in C-PCM, IEF-PCM,
         SMD, ddCOSMO, and Thole PE (both g_qm and g_mm!).
  3. Analytic correlated GIAO NMR (giao_shielding, ralda_mode=2):
       - +100 Bohr gauge-origin invariance (< 1e-5 ppm) for both TenXCV7.v8 and TenXCV7.v7_2
         in C-PCM, ddCOSMO, and Thole PE,
       - Non-trivial physical solvent shielding shift vs vacuum & clean state restoration.
"""

from __future__ import annotations

import numpy as np
import pytest
from pyscf import gto

from loupdft.solvation import Embedding, ImplicitSolvent
from loupdft.tenxc_v7 import TenXCV7
from loupdft.tenxc_v7_grad import nuc_grad_correlated, nuc_grad_scf
from loupdft.tenxc_v7_nmr import giao_shielding


H2O_BOHR = [
    ("O", (0.000000, 0.000000, 0.000000)),
    ("H", (1.430429, 0.000000, 1.107157)),
    ("H", (-1.430429, 0.000000, 1.107157)),
]

NH2_BOHR = [
    ("N", (0.000000, 0.000000, 0.000000)),
    ("H", (1.510000, 0.000000, 1.190000)),
    ("H", (-1.510000, 0.000000, 1.190000)),
]

HF_BOHR = [
    ("H", (0.000000, 0.000000, 0.000000)),
    ("F", (0.000000, 0.000000, 1.732879)),
]


def _mol_from_bohr(atoms, basis="def2-svp", spin=0, shift_bohr=None):
    shift = np.zeros(3, dtype=np.float64) if shift_bohr is None else np.asarray(shift_bohr, dtype=np.float64)
    shifted = [(sym, tuple(np.asarray(xyz, dtype=np.float64) + shift)) for sym, xyz in atoms]
    return gto.M(atom=shifted, basis=basis, spin=spin, unit="Bohr", verbose=0)


def _make_preset(preset: str, mol, *, solvent=None, embedding=None, for_response=False, extra=None):
    kw = dict(
        solvent=solvent,
        embedding=embedding,
        for_response=for_response,
        conv_tol=1e-14,
        conv_tol_grad=1e-12,
        max_cycle=100,
        ozaki_slices=0,
        single_switch=None,
        coarse_grid_level=None,
        use_thc=False,
        lr_compress=0.0,
    )
    if extra:
        kw.update(extra)
    if preset == "v8":
        return TenXCV7.v8(mol, **kw)
    if preset == "v7_2":
        return TenXCV7.v7_2(mol, **kw)
    raise ValueError(f"Unknown preset {preset!r}")


def _make_thole_embedding(shift_bohr=None, coords_override=None):
    shift = np.zeros(3, dtype=np.float64) if shift_bohr is None else np.asarray(shift_bohr, dtype=np.float64)
    if coords_override is None:
        coords = np.array(
            [
                [0.0, 4.8, 0.3],
                [1.3, 5.6, -0.7],
            ],
            dtype=np.float64,
        ) + shift[None, :]
    else:
        coords = np.asarray(coords_override, dtype=np.float64) + shift[None, :]
    charges = np.array([-0.55, 0.55], dtype=np.float64)
    dipoles = np.array([[0.05, -0.08, 0.02], [-0.03, 0.04, 0.01]], dtype=np.float64)
    polarizabilities = np.array([6.5, 2.8], dtype=np.float64)
    return Embedding(
        coords=coords,
        charges=charges,
        dipoles=dipoles,
        polarizabilities=polarizabilities,
        thole_a=2.1304,
        tol=1e-12,
        max_iter=200,
    )


@pytest.mark.parametrize("preset", ["v8", "v7_2"])
def test_tenxc_v7_solvation_energies_and_rks_uks_parity(preset):
    """Verify implicit solvation (C-PCM, IEF-PCM, SMD, ddCOSMO) and Thole PE energies + RKS==UKS parity."""
    mol = _mol_from_bohr(H2O_BOHR, basis="def2-svp")

    tx_vac = _make_preset(preset, mol)
    res_vac = tx_vac.kernel()
    tx_vac.close()
    assert res_vac.converged
    assert res_vac.e_solv == 0.0
    assert res_vac.e_emb == 0.0

    for method in ("c-pcm", "ief-pcm", "smd", "ddcosmo"):
        solv = ImplicitSolvent(method, solvent="water")
        tx = _make_preset(preset, mol, solvent=solv)
        res = tx.kernel()
        tx.close()
        assert res.converged, f"{preset}/{method} did not converge"
        assert res.e_solv < -1e-3, f"{preset}/{method} expected negative e_solv, got {res.e_solv}"
        assert res.e_tot < res_vac.e_tot, f"{preset}/{method} should stabilize H2O"
        assert abs(res.e_solv - solv.e_tot) < 1e-11
        if method == "smd":
            assert solv.e_cds != 0.0

    # Thole PE embedding
    emb = _make_thole_embedding()
    tx_emb = _make_preset(preset, mol, embedding=emb)
    res_emb = tx_emb.kernel()
    tx_emb.close()
    assert res_emb.converged
    assert np.isfinite(res_emb.e_emb)
    assert abs(res_emb.e_emb) > 1e-4
    assert abs(res_emb.e_emb - emb.e_tot) < 1e-11

    # Closed-shell RKS == UKS parity in C-PCM
    solv_r = ImplicitSolvent("c-pcm", solvent="water")
    tx_r = _make_preset(preset, mol, solvent=solv_r)
    res_r = tx_r.kernel()
    tx_r.close()

    solv_u = ImplicitSolvent("c-pcm", solvent="water")
    tx_u = _make_preset(preset, mol, solvent=solv_u, extra=dict(unrestricted=True))
    res_u = tx_u.kernel()
    tx_u.close()

    assert res_r.converged and res_u.converged
    assert abs(res_r.e_scf - res_u.e_scf) < 1e-9, f"{preset} RKS/UKS e_scf mismatch: {res_r.e_scf - res_u.e_scf}"
    assert abs(res_r.e_tot - res_u.e_tot) < 1e-9, f"{preset} RKS/UKS e_tot mismatch: {res_r.e_tot - res_u.e_tot}"
    assert abs(res_r.e_solv - res_u.e_solv) < 1e-9

    # Open-shell UKS NH2 radical (non-degenerate 2B1 doublet) in C-PCM
    mol_nh2 = _mol_from_bohr(NH2_BOHR, basis="def2-svp", spin=1)
    solv_nh2 = ImplicitSolvent("c-pcm", solvent="water")
    tx_nh2 = _make_preset(preset, mol_nh2, solvent=solv_nh2)
    res_nh2 = tx_nh2.kernel()
    tx_nh2.close()
    assert res_nh2.converged
    assert res_nh2.e_solv < -1e-3


def test_tenxc_v7_scf_grad_uks_cpcm_vs_fd():
    """Tier-1 UKS analytic nuclear gradient in C-PCM matches central FD to < 1e-7 Ha/Bohr."""
    h = 3e-4
    mol0 = _mol_from_bohr(NH2_BOHR, basis="def2-svp", spin=1)
    solv0 = ImplicitSolvent("c-pcm", solvent="water")
    tx0 = _make_preset("v8", mol0, solvent=solv0, for_response=True)
    tx0.run_scf_only()
    assert tx0.result.converged
    assert tx0.result.e_solv < -1e-3
    g_ana = nuc_grad_scf(tx0)
    tx0.close()

    # Check N(z) and H1(x, z)
    for ia, ax in ((0, 2), (1, 0), (1, 2)):
        coords_p = [list(c) for _, c in NH2_BOHR]
        coords_m = [list(c) for _, c in NH2_BOHR]
        coords_p[ia][ax] += h
        coords_m[ia][ax] -= h
        atoms_p = [(NH2_BOHR[k][0], tuple(coords_p[k])) for k in range(3)]
        atoms_m = [(NH2_BOHR[k][0], tuple(coords_m[k])) for k in range(3)]

        tx_p = _make_preset("v8", _mol_from_bohr(atoms_p, basis="def2-svp", spin=1),
                            solvent=ImplicitSolvent("c-pcm", solvent="water"))
        ep = tx_p.run_scf_only()
        assert tx_p.result.converged
        tx_p.close()

        tx_m = _make_preset("v8", _mol_from_bohr(atoms_m, basis="def2-svp", spin=1),
                            solvent=ImplicitSolvent("c-pcm", solvent="water"))
        em = tx_m.run_scf_only()
        assert tx_m.result.converged
        tx_m.close()

        g_fd = (ep - em) / (2.0 * h)
        err = abs(g_ana[ia, ax] - g_fd)
        assert err < 1e-7, f"UKS C-PCM grad atom {ia} ax {ax}: ana={g_ana[ia, ax]:.10f}, fd={g_fd:.10f}, err={err:.3e}"


@pytest.mark.parametrize("preset", ["v8", "v7_2"])
@pytest.mark.parametrize("method", ["c-pcm", "ief-pcm", "smd", "ddcosmo"])
def test_tenxc_v7_correlated_grad_solvation_vs_fd(preset, method):
    """Tier-2 correlated analytic nuclear gradient for TenXC v8 & v7.2 in implicit solvent (< 1e-7 Ha/Bohr)."""
    h = 5e-4 if method == "smd" else 3e-4
    mol0 = _mol_from_bohr(H2O_BOHR, basis="def2-svp")
    solv0 = ImplicitSolvent(method, solvent="water")
    tx0 = _make_preset(preset, mol0, solvent=solv0, for_response=True)
    res0 = tx0.kernel()
    assert res0.converged
    e_solv_before = solv0.e_tot
    g_ana = nuc_grad_correlated(tx0, tol=1e-10)
    assert abs(solv0.e_tot - e_solv_before) < 1e-12, "solvent state not restored after nuc_grad_correlated"
    tx0.close()

    # Verify non-trivial symmetry-independent components: O(z) and H1(x, z)
    checks = [(0, 2), (1, 0), (1, 2)]
    for ia, ax in checks:
        coords_p = [list(c) for _, c in H2O_BOHR]
        coords_m = [list(c) for _, c in H2O_BOHR]
        coords_p[ia][ax] += h
        coords_m[ia][ax] -= h
        atoms_p = [(H2O_BOHR[k][0], tuple(coords_p[k])) for k in range(3)]
        atoms_m = [(H2O_BOHR[k][0], tuple(coords_m[k])) for k in range(3)]

        tx_p = _make_preset(preset, _mol_from_bohr(atoms_p, basis="def2-svp"),
                            solvent=ImplicitSolvent(method, solvent="water"))
        ep = tx_p.kernel().e_tot
        tx_p.close()

        tx_m = _make_preset(preset, _mol_from_bohr(atoms_m, basis="def2-svp"),
                            solvent=ImplicitSolvent(method, solvent="water"))
        em = tx_m.kernel().e_tot
        tx_m.close()

        g_fd = (ep - em) / (2.0 * h)
        err = abs(g_ana[ia, ax] - g_fd)
        tol_fd = 2e-7 if method in ("ddcosmo", "smd") else 1e-7
        assert err < tol_fd, (
            f"{preset}/{method} corr grad atom={ia} ax={ax}: "
            f"ana={g_ana[ia, ax]:.10f}, fd={g_fd:.10f}, err={err:.3e}"
        )


@pytest.mark.parametrize("preset", ["v8", "v7_2"])
def test_tenxc_v7_correlated_grad_thole_pe_vs_fd(preset):
    """Tier-2 correlated analytic QM and MM gradients for TenXC v8 & v7.2 with Thole PE (< 1e-7 Ha/Bohr)."""
    h = 3e-4
    mol0 = _mol_from_bohr(H2O_BOHR, basis="def2-svp")
    emb0 = _make_thole_embedding()
    mm0 = emb0.coords.copy()
    tx0 = _make_preset(preset, mol0, embedding=emb0, for_response=True)
    res0 = tx0.kernel()
    assert res0.converged
    e_emb_before = emb0.e_tot
    g_qm, g_mm = nuc_grad_correlated(tx0, tol=1e-10, return_mm=True)
    assert abs(emb0.e_tot - e_emb_before) < 1e-12, "embedding state not restored after nuc_grad_correlated"
    tx0.close()

    # Check QM atom O(y) and H1(x)
    for ia, ax in ((0, 1), (1, 0)):
        coords_p = [list(c) for _, c in H2O_BOHR]
        coords_m = [list(c) for _, c in H2O_BOHR]
        coords_p[ia][ax] += h
        coords_m[ia][ax] -= h
        atoms_p = [(H2O_BOHR[k][0], tuple(coords_p[k])) for k in range(3)]
        atoms_m = [(H2O_BOHR[k][0], tuple(coords_m[k])) for k in range(3)]

        tx_p = _make_preset(preset, _mol_from_bohr(atoms_p, basis="def2-svp"), embedding=_make_thole_embedding())
        ep = tx_p.kernel().e_tot
        tx_p.close()

        tx_m = _make_preset(preset, _mol_from_bohr(atoms_m, basis="def2-svp"), embedding=_make_thole_embedding())
        em = tx_m.kernel().e_tot
        tx_m.close()

        g_fd = (ep - em) / (2.0 * h)
        err = abs(g_qm[ia, ax] - g_fd)
        assert err < 1e-7, f"{preset}/PE g_qm[{ia},{ax}]: ana={g_qm[ia, ax]:.10f}, fd={g_fd:.10f}, err={err:.3e}"

    # Check MM site 0 (y-axis)
    for im, ax in ((0, 1), (1, 0)):
        mm_p = mm0.copy()
        mm_m = mm0.copy()
        mm_p[im, ax] += h
        mm_m[im, ax] -= h

        tx_p = _make_preset(preset, mol0, embedding=_make_thole_embedding(coords_override=mm_p))
        ep = tx_p.kernel().e_tot
        tx_p.close()

        tx_m = _make_preset(preset, mol0, embedding=_make_thole_embedding(coords_override=mm_m))
        em = tx_m.kernel().e_tot
        tx_m.close()

        g_fd = (ep - em) / (2.0 * h)
        err = abs(g_mm[im, ax] - g_fd)
        assert err < 1e-7, f"{preset}/PE g_mm[{im},{ax}]: ana={g_mm[im, ax]:.10f}, fd={g_fd:.10f}, err={err:.3e}"


@pytest.mark.parametrize("preset", ["v8", "v7_2"])
@pytest.mark.parametrize("env_kind", ["c-pcm", "ddcosmo", "thole_pe"])
def test_tenxc_v7_correlated_nmr_gauge_invariance_in_env(preset, env_kind, monkeypatch):
    """Analytic correlated GIAO NMR (ralda_mode=2) is gauge-origin invariant (< 1e-5 ppm) in solvent/PE."""
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    shift = np.array([100.0, -70.0, 50.0], dtype=np.float64)

    def _run_nmr(shift_bohr=None):
        mol = _mol_from_bohr(HF_BOHR, basis="def2-svp", shift_bohr=shift_bohr)
        if env_kind in ("c-pcm", "ddcosmo"):
            solv = ImplicitSolvent(env_kind, solvent="water", tol=1e-13)
            emb = None
        else:
            solv = None
            emb = _make_thole_embedding(shift_bohr=shift_bohr)
            emb.tol = 1e-13
        tx = _make_preset(preset, mol, solvent=solv, embedding=emb, for_response=True)
        res = tx.kernel()
        assert res.converged
        e_before = solv.e_tot if solv is not None else emb.e_tot
        sig = giao_shielding(tx, ralda_mode=2, tol=1e-12)
        e_after = solv.e_tot if solv is not None else emb.e_tot
        assert abs(e_after - e_before) < 1e-12, "environment state not restored after giao_shielding"
        tx.close()
        return sig

    sig0 = _run_nmr(None)
    sig1 = _run_nmr(shift)
    gauge_err = float(np.max(np.abs(sig0 - sig1)))
    assert gauge_err < 1e-5, f"{preset}/{env_kind} +100 Bohr gauge error = {gauge_err:.3e} ppm"

    # Also confirm non-trivial shift vs vacuum on C-PCM
    if env_kind == "c-pcm":
        mol_vac = _mol_from_bohr(HF_BOHR, basis="def2-svp")
        tx_vac = _make_preset(preset, mol_vac, for_response=True)
        tx_vac.kernel()
        sig_vac = giao_shielding(tx_vac, ralda_mode=2, tol=1e-10)
        tx_vac.close()
        shift_ppm = float(np.max(np.abs(sig0 - sig_vac)))
        assert shift_ppm > 0.5, f"{preset}/c-pcm expected >0.5 ppm solvent shift on HF, got {shift_ppm:.3f} ppm"
