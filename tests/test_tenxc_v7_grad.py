"""GPU verification tests for TenXC v7 fast SCF, frequency quadrature, and analytic nuclear gradients.

Covers:
  1. Fast SCF parity (`single_switch=1e-4` & `1e-2` vs pure FP64 `single_switch=None` < 1e-10 Ha on H2O, C6H6, O2(T)),
     chunked K parity, and `nomega=16` vs `nomega=24` (< 1e-7 Ha).
  2. Tier-1 SCF analytic nuclear gradients (`nuc_grad_scf`) vs central FD (< 1e-8 Ha/Bohr):
     - RKS: HF, H2O
     - UKS: NH2, O2(T), 1-electron H2+
  3. Tier-2 correlated analytic nuclear gradients (`nuc_grad_correlated`, RKS) vs central FD (< 1e-7 Ha/Bohr):
     - OS-MP2_diff (`include_dyson=False, include_mros=True`, both all-electron and frozen-core): HF, H2O, CO
     - LR-dRPA + OS-MP2_diff (`fxc_mode="drpa", include_dyson=True, include_mros=True`): HF, H2O, CO
     - `fxc_mode="iso_pgg"` diagnostic check + RuntimeWarning for omitted explicit dF_x^PGG/dR term.
"""

from __future__ import annotations

import warnings
import numpy as np
import pytest
from pyscf import gto

from loupdft._lib import lib as _raw_lib
from loupdft.tenxc_v7 import TenXCV7


def _has_v7_nmr_response() -> bool:
    return hasattr(_raw_lib(), "ldft_gto_v7_nmr_response")


_NEEDS_V7_NMR = pytest.mark.skipif(
    not _has_v7_nmr_response(),
    reason="ldft_gto_v7_nmr_response not yet bound in libloupdft.so",
)


def _mol_at(symbols, coords_bohr, *, basis="def2-svp", charge=0, spin=0):
    atoms = [(sym, tuple(float(v) for v in xyz)) for sym, xyz in zip(symbols, coords_bohr)]
    return gto.M(atom=atoms, basis=basis, unit="Bohr", charge=charge, spin=spin, verbose=0)


def _central_fd_grad(symbols, coords_bohr, energy_fn, *, step=1e-4, atoms_to_check=None):
    """Central finite-difference gradient (natm, 3) Ha/Bohr (computes requested atoms or all atoms)."""
    natm = len(symbols)
    g_fd = np.zeros((natm, 3), dtype=np.float64)
    idx_list = range(natm) if atoms_to_check is None else atoms_to_check
    for ia in idx_list:
        for d in range(3):
            cp = coords_bohr.copy()
            cm = coords_bohr.copy()
            cp[ia, d] += step
            cm[ia, d] -= step
            ep = energy_fn(cp)
            em = energy_fn(cm)
            g_fd[ia, d] = (ep - em) / (2.0 * step)
    return g_fd


def test_v7_fast_scf_parity_and_nomega():
    """Verify < 1e-10 Ha SCF parity (FP32+incremental vs pure FP64) and < 1e-7 Ha nomega=16 vs 24."""
    cases = [
        ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", 0, False),
        (
            "C6H6",
            "C 1.39 0 0; C 0.695 1.203775 0; C -0.695 1.203775 0; C -1.39 0 0; "
            "C -0.695 -1.203775 0; C 0.695 -1.203775 0; H 2.47 0 0; H 1.235 2.139083 0; "
            "H -1.235 2.139083 0; H -2.47 0 0; H -1.235 -2.139083 0; H 1.235 -2.139083 0",
            0,
            False,
        ),
        ("O2", "O 0 0 0; O 0 0 1.208", 2, True),
    ]
    for name, atom, spin, unres in cases:
        mol = gto.M(atom=atom, basis="def2-svp", spin=spin, verbose=0)
        with TenXCV7(
            mol,
            grid_level=3,
            dyson_grid_level=1,
            nomega=16,
            single_switch=None,
            coarse_grid_level=None,
            conv_tol=1e-11,
            conv_tol_grad=1e-7,
            ozaki_slices=0,
            unrestricted=unres,
        ) as tx_ref:
            r_ref = tx_ref.kernel()
            # Verify chunked K exact parity against full K on converged occupieds
            if not unres:
                co = tx_ref.mo_coeff[:, : mol.nelectron // 2]
                k_full = tx_ref.fit_j.get_k_factors(co)
                k_chunk = tx_ref._get_k_factors_chunked(tx_ref.fit_j, co, max_cols=2)
                assert float(np.max(np.abs(k_full - k_chunk))) < 1e-12

        with TenXCV7(
            mol,
            grid_level=3,
            dyson_grid_level=1,
            nomega=16,
            single_switch=1e-4,
            conv_tol=1e-11,
            conv_tol_grad=1e-7,
            ozaki_slices=0,
            unrestricted=unres,
        ) as tx_fast:
            r_fast = tx_fast.kernel()

        with TenXCV7(
            mol,
            grid_level=3,
            dyson_grid_level=1,
            nomega=24,
            single_switch=1e-2,  # forces polar-aligned incremental XC/K middle stage
            conv_tol=1e-11,
            conv_tol_grad=1e-7,
            ozaki_slices=0,
            unrestricted=unres,
        ) as tx_inc:
            r_inc = tx_inc.kernel()

        assert r_ref.converged and r_fast.converged and r_inc.converged
        de_fast = abs(r_fast.e_scf - r_ref.e_scf)
        de_inc = abs(r_inc.e_scf - r_ref.e_scf)
        de_nw = abs(r_ref.e_c_dyson - r_inc.e_c_dyson)
        assert de_fast < 1e-10, f"{name}: single_switch=1e-4 SCF diff = {de_fast:.3e} Ha"
        assert de_inc < 1e-10, f"{name}: single_switch=1e-2 (incremental) SCF diff = {de_inc:.3e} Ha"
        assert de_nw < 1e-7, f"{name}: nomega=16 vs 24 Dyson diff = {de_nw:.3e} Ha"


def test_v7_grad_rejects_compressed_lr():
    """Analytic nuclear gradients must raise ValueError when lr_compress > 0."""
    mol = _mol_at(["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.73]]))
    with TenXCV7(mol, lr_compress=1e-6, grid_level=2, dyson_grid_level=0) as tx:
        tx.run_scf_only()
        with pytest.raises(ValueError, match="lr_compress"):
            tx.nuc_grad(correlated=False)
        with pytest.raises(ValueError, match="lr_compress"):
            tx.nuc_grad(correlated=True)


@pytest.mark.parametrize(
    "name,symbols,coords",
    [
        ("HF", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]])),
        (
            "H2O",
            ["O", "H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 1.4305, 1.1093], [0.0, -1.4305, 1.1093]]),
        ),
    ],
)
def test_v7_nuc_grad_scf_rks(name, symbols, coords):
    """Tier-1 RKS analytic SCF nuclear gradient matches central FD to < 1e-8 Ha/Bohr."""
    kw = dict(
        grid_level=3,
        dyson_grid_level=0,
        lr_compress=0.0,
        conv_tol=1e-12,
        conv_tol_grad=1e-9,
        single_switch=1e-4,
    )
    mol0 = _mol_at(symbols, coords)
    with TenXCV7(mol0, **kw) as tx:
        tx.run_scf_only()
        g_an = tx.nuc_grad(correlated=False)

    # Translational invariance
    assert float(np.max(np.abs(g_an.sum(axis=0)))) < 1e-7

    def scf_energy(xyz):
        m = _mol_at(symbols, xyz)
        with TenXCV7(m, **kw) as t:
            return t.run_scf_only()

    g_fd = _central_fd_grad(symbols, coords, scf_energy, step=1e-4)
    err = float(np.max(np.abs(g_an - g_fd)))
    assert err < 1e-8, f"{name} RKS SCF grad FD mismatch: max_err={err:.3e}\nAN:\n{g_an}\nFD:\n{g_fd}"


@pytest.mark.parametrize(
    "name,symbols,coords,charge,spin",
    [
        (
            "NH2",
            ["N", "H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 1.515, 1.198], [0.0, -1.515, 1.198]]),
            0,
            1,
        ),
        ("O2_T", ["O", "O"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.282]]), 0, 2),
        ("H2+", ["H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]), 1, 1),
    ],
)
def test_v7_nuc_grad_scf_uks(name, symbols, coords, charge, spin):
    """Tier-1 UKS analytic SCF nuclear gradient matches central FD to < 1e-8 Ha/Bohr (including 1e nb==0)."""
    kw = dict(
        grid_level=3,
        dyson_grid_level=0,
        lr_compress=0.0,
        conv_tol=1e-12,
        conv_tol_grad=1e-9,
        single_switch=1e-4,
        unrestricted=True,
    )
    mol0 = _mol_at(symbols, coords, charge=charge, spin=spin)
    with TenXCV7(mol0, **kw) as tx:
        tx.run_scf_only()
        g_an = tx.nuc_grad(correlated=False)

    assert float(np.max(np.abs(g_an.sum(axis=0)))) < 1e-7

    def scf_energy(xyz):
        m = _mol_at(symbols, xyz, charge=charge, spin=spin)
        with TenXCV7(m, **kw) as t:
            return t.run_scf_only()

    g_fd = _central_fd_grad(symbols, coords, scf_energy, step=1e-4)
    err = float(np.max(np.abs(g_an - g_fd)))
    assert err < 1e-8, f"{name} UKS SCF grad FD mismatch: max_err={err:.3e}\nAN:\n{g_an}\nFD:\n{g_fd}"


@_NEEDS_V7_NMR
@pytest.mark.parametrize(
    "name,symbols,coords,frozen_core",
    [
        ("HF_ae", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]]), False),
        ("HF_fc", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]]), True),
        (
            "H2O_fc",
            ["O", "H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 1.4305, 1.1093], [0.0, -1.4305, 1.1093]]),
            True,
        ),
        ("CO_fc", ["C", "O"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.132]]), True),
    ],
)
def test_v7_nuc_grad_corr_mros_only(name, symbols, coords, frozen_core):
    """Tier-2 OS-MP2_diff (include_dyson=False, include_mros=True) analytic grad matches FD < 1e-7 Ha/Bohr."""
    kw = dict(
        grid_level=3,
        dyson_grid_level=0,
        lr_compress=0.0,
        frozen_core=frozen_core,
        ozaki_slices=0,
        use_thc=False,
        conv_tol=1e-12,
        conv_tol_grad=1e-9,
        single_switch=1e-4,
    )
    mol0 = _mol_at(symbols, coords)
    with TenXCV7(mol0, **kw) as tx:
        tx.kernel()
        g_an, parts = tx.nuc_grad(
            correlated=True, include_dyson=False, include_mros=True, tol=1e-10, return_parts=True
        )
    assert parts["w_symmetry_err"] < 1e-9, f"{name}: W_corr symmetry error = {parts['w_symmetry_err']:.3e}"
    assert float(np.max(np.abs(g_an.sum(axis=0)))) < 1e-7

    def e_fn(xyz):
        m = _mol_at(symbols, xyz)
        with TenXCV7(m, **kw) as t:
            r = t.kernel()
            return r.e_scf + t.c_mr_os * r.e_c_mr_os

    g_fd = _central_fd_grad(symbols, coords, e_fn, step=1e-4)
    err = float(np.max(np.abs(g_an - g_fd)))
    assert err < 1e-7, f"{name} OS-MP2_diff grad FD mismatch: max_err={err:.3e}\nAN:\n{g_an}\nFD:\n{g_fd}"


@_NEEDS_V7_NMR
@pytest.mark.parametrize(
    "name,symbols,coords",
    [
        ("HF", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]])),
        (
            "H2O",
            ["O", "H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 1.4305, 1.1093], [0.0, -1.4305, 1.1093]]),
        ),
        ("CO", ["C", "O"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.132]])),
    ],
)
def test_v7_nuc_grad_corr_drpa_and_mros(name, symbols, coords):
    """Tier-2 LR-dRPA + OS-MP2_diff (fxc_mode='drpa') analytic grad matches FD < 1e-7 Ha/Bohr."""
    kw = dict(
        fxc_mode="drpa",
        grid_level=3,
        dyson_grid_level=0,
        lr_compress=0.0,
        frozen_core=True,
        nomega=16,
        ozaki_slices=0,
        use_thc=False,
        conv_tol=1e-12,
        conv_tol_grad=1e-9,
        single_switch=1e-4,
    )
    mol0 = _mol_at(symbols, coords)
    with TenXCV7(mol0, **kw) as tx:
        tx.kernel()
        g_an, parts = tx.nuc_grad(
            correlated=True, include_dyson=True, include_mros=True, tol=1e-10, return_parts=True
        )
    assert parts["w_symmetry_err"] < 1e-9, f"{name}: W_corr symmetry error = {parts['w_symmetry_err']:.3e}"
    assert float(np.max(np.abs(g_an.sum(axis=0)))) < 1e-7

    def e_fn(xyz):
        m = _mol_at(symbols, xyz)
        with TenXCV7(m, **kw) as t:
            return t.kernel().e_tot

    g_fd = _central_fd_grad(symbols, coords, e_fn, step=1e-4)
    err = float(np.max(np.abs(g_an - g_fd)))
    assert err < 1e-7, f"{name} LR-dRPA+OS-MP2_diff grad FD mismatch: max_err={err:.3e}\nAN:\n{g_an}\nFD:\n{g_fd}"


@_NEEDS_V7_NMR
@pytest.mark.parametrize(
    "name,symbols,coords",
    [
        ("HF", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]])),
        (
            "H2O",
            ["O", "H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 1.4305, 1.1093], [0.0, -1.4305, 1.1093]]),
        ),
    ],
)
def test_v7_nuc_grad_corr_iso_pgg_diagnostic(name, symbols, coords):
    """Diagnostic check for fxc_mode='iso_pgg': emits warning and quantifies omitted dF_x^PGG/dR residual."""
    kw = dict(
        fxc_mode="iso_pgg",
        grid_level=3,
        dyson_grid_level=1,
        lr_compress=0.0,
        frozen_core=True,
        nomega=16,
        ozaki_slices=0,
        use_thc=False,
        conv_tol=1e-12,
        conv_tol_grad=1e-9,
        single_switch=1e-4,
    )
    mol0 = _mol_at(symbols, coords)
    with TenXCV7(mol0, **kw) as tx:
        tx.kernel()
        with pytest.warns(RuntimeWarning, match="dF_x\\^PGG"):
            g_an, parts = tx.nuc_grad(
                correlated=True, include_dyson=True, include_mros=True, tol=1e-10, return_parts=True
            )
    assert parts["w_symmetry_err"] < 1e-9

    def e_fn(xyz):
        m = _mol_at(symbols, xyz)
        with TenXCV7(m, **kw) as t:
            return t.kernel().e_tot

    g_fd = _central_fd_grad(symbols, coords, e_fn, step=1e-4)
    err = float(np.max(np.abs(g_an - g_fd)))
    print(f"[iso_pgg grad diagnostic] {name}: max |g_an - g_fd| = {err:.3e} Ha/Bohr (omitted explicit dF_x^PGG/dR)")
    # Omitted PGG grid/orbital derivative is small (~1e-4 to 3e-3 Ha/Bohr) compared to total gradient
    assert err < 1e-2, f"{name} iso_pgg grad unexpected huge error: {err:.3e}"


def test_v7_fit_x_release_and_thc_dispatch():
    """Verify kernel() releases fit_x post-SCF, _ensure_fit_x rebuilds lazily for grad/repeat, and THC dispatch."""
    mol_h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    with TenXCV7(mol_h2o, grid_level=3, dyson_grid_level=1, lr_compress=0.0, use_thc="auto") as tx:
        r1 = tx.kernel()
        assert tx.fit_x is None, "kernel() must release fit_x immediately after SCF before correlation"
        assert tx.used_thc is False, "use_thc='auto' must keep small H2O on exact RI"
        g_scf = tx.nuc_grad(correlated=False)
        assert tx.fit_x is not None and g_scf.shape == (3, 3)
        assert float(np.max(np.abs(g_scf.sum(axis=0)))) < 1e-7
        # Second kernel() call should cleanly rebuild fit_x and reproduce exact energy
        r2 = tx.kernel()
        assert tx.fit_x is None
        assert abs(r2.e_tot - r1.e_tot) < 1e-9

    if hasattr(_raw_lib(), "ldft_gto_thc_v7_corr"):
        with TenXCV7(mol_h2o, grid_level=3, dyson_grid_level=1, use_thc=True) as tx_thc:
            r_thc = tx_thc.kernel()
            assert tx_thc.used_thc is True
            assert tx_thc.fit_x is None
            assert abs(r_thc.e_c_dyson - r1.e_c_dyson) / mol_h2o.natm < 5e-5
            assert abs(r_thc.e_c_mr_os - r1.e_c_mr_os) / mol_h2o.natm < 1e-4

    if hasattr(_raw_lib(), "ldft_gto_thc_v7_corr_uks"):
        mol_o2 = gto.M(atom="O 0 0 0; O 0 0 1.208", basis="def2-svp", spin=2, verbose=0)
        with TenXCV7(mol_o2, grid_level=3, dyson_grid_level=1, use_thc=False, unrestricted=True) as tx_ri:
            r_ri = tx_ri.kernel()
        with TenXCV7(mol_o2, grid_level=3, dyson_grid_level=1, use_thc=True, unrestricted=True) as tx_ut:
            r_ut = tx_ut.kernel()
            assert tx_ut.used_thc is True
            assert tx_ut.fit_x is None
            assert abs(r_ut.e_c_dyson - r_ri.e_c_dyson) / mol_o2.natm < 5e-5
            assert abs(r_ut.e_c_mr_os - r_ri.e_c_mr_os) / mol_o2.natm < 1e-4
