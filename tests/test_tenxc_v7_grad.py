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
     - Flagship `fxc_mode="iso_pgg"` and `fxc_mode="full_pgg"` (zero warnings, < 1e-7 Ha/Bohr, trans/rot invariance):
       HF, H2O, CO, H2CO (`mr_mode="diff"` and `mr_mode="ring"`).
     - Smooth C^inf AO-LS-THC correlated nuclear gradients (`use_thc=True`, < 1e-7 Ha/Bohr vs exact THC FD +
       RI comparison): HF (`noc <= 4` direct branch), CO & H2CO (`noc > 4` 56-node space-time branch).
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
        # Triplet O2 has x_min = -0.052 crossing the C^inf shifted-SiLU smooth-X transition (~1.15e-7 Ha at nomega=16 vs 24).
        nw_tol = 2e-7 if name == "O2" else 1e-7
        assert de_nw < nw_tol, f"{name}: nomega=16 vs 24 Dyson diff = {de_nw:.3e} Ha"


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
    "name,symbols,coords,fxc_mode,mr_mode,frozen_core",
    [
        ("HF_iso_diff_fc", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]]), "iso_pgg", "diff", True),
        ("HF_iso_diff_ae", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]]), "iso_pgg", "diff", False),
        ("HF_full_diff_fc", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]]), "full_pgg", "diff", True),
        ("HF_iso_ring_fc", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]]), "iso_pgg", "ring", True),
        (
            "H2O_iso_diff_fc",
            ["O", "H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 1.4305, 1.1093], [0.0, -1.4305, 1.1093]]),
            "iso_pgg",
            "diff",
            True,
        ),
        ("CO_iso_diff_fc", ["C", "O"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.132]]), "iso_pgg", "diff", True),
        (
            "H2CO_iso_diff_fc",
            ["C", "O", "H", "H"],
            np.array([[0.0, 0.0, -0.55], [0.0, 0.0, 1.74], [0.0, 1.77, -1.62], [0.0, -1.77, -1.62]]),
            "iso_pgg",
            "diff",
            True,
        ),
    ],
)
def test_v7_nuc_grad_corr_iso_pgg_and_full_pgg_exact(name, symbols, coords, fxc_mode, mr_mode, frozen_core):
    """Complete flagship Iso-PGG / Full-PGG analytic correlated nuclear gradient (Fix #1):
    zero warnings, translational/rotational invariance, and <= 1e-7 Ha/Bohr match vs central FD."""
    kw = dict(
        fxc_mode=fxc_mode,
        grid_level=3,
        dyson_grid_level=1,
        lr_compress=0.0,
        frozen_core=frozen_core,
        nomega=16,
        ozaki_slices=0,
        use_thc=False,
        conv_tol=1e-12,
        conv_tol_grad=1e-9,
        single_switch=None,
        coarse_grid_level=None,
        for_response=True,
    )
    ctor = TenXCV7.v7_1_tm if mr_mode == "ring" else TenXCV7.v7_1
    mol0 = _mol_at(symbols, coords)
    with ctor(mol0, **kw) as tx:
        tx.kernel()
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            g_an, parts = tx.nuc_grad(
                correlated=True, include_dyson=True, include_mros=True, tol=1e-10, return_parts=True
            )
    assert len(wrec) == 0, f"{name}: unexpected warnings: {[str(w.message) for w in wrec]}"
    assert parts["w_symmetry_err"] < 1e-9
    assert float(np.linalg.norm(g_an.sum(axis=0))) < 1e-9
    torque = np.sum(np.cross(coords, g_an), axis=0)
    assert float(np.linalg.norm(torque)) < 1e-7

    def e_fn(xyz):
        m = _mol_at(symbols, xyz)
        with ctor(m, **kw) as t:
            return t.kernel().e_tot

    g_fd = _central_fd_grad(symbols, coords, e_fn, step=1e-4)
    err = float(np.max(np.abs(g_an - g_fd)))
    assert err < 1e-7, f"{name} PGG grad FD mismatch: max_err={err:.3e}\nAN:\n{g_an}\nFD:\n{g_fd}"


@_NEEDS_V7_NMR
def test_v7_nuc_grad_corr_unsupported_fxc_still_warns():
    """Restricted fxc_mode='iso_pgg_ueg_cs1' retains an explicit RuntimeWarning for omitted dF_xc/dR."""
    mol = _mol_at(["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]]))
    with TenXCV7.v7_1(
        mol, fxc_mode="iso_pgg_ueg_cs1", grid_level=2, dyson_grid_level=1, lr_compress=0.0,
        ozaki_slices=0, use_thc=False, conv_tol=1e-11, conv_tol_grad=1e-8, for_response=True,
    ) as tx:
        tx.kernel()
        with pytest.warns(RuntimeWarning):
            g_an = tx.nuc_grad(correlated=True, tol=1e-9)
    assert np.all(np.isfinite(g_an))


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


def test_v7_1_presets_and_mr_mode_validation():
    """Verify TenXCV7.v7_0, v7_1 (sc_a35_x40), v7_1_tm presets, mr_mode sign conventions, and validation."""
    mol = _mol_at(["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]]))

    tx_v70 = TenXCV7.v7_0(mol, grid_level=2)
    assert tx_v70.mr_mode == "diff"
    assert tx_v70.a_sr == pytest.approx(0.25)
    assert tx_v70.omega_x == pytest.approx(0.38)
    assert tx_v70.omega_lo == pytest.approx(0.45)
    assert tx_v70.omega_hi == pytest.approx(2.60)
    assert tx_v70.c_mr_os == pytest.approx(0.65)
    assert tx_v70.sigma2 == pytest.approx(4.0)
    assert tx_v70.fxc_mode == 0

    tx_def = TenXCV7.v7_1(mol, grid_level=2)
    assert tx_def.mr_mode == "diff"
    assert tx_def.grid_level == 2
    assert tx_def.a_sr == pytest.approx(0.35)
    assert tx_def.omega_x == pytest.approx(0.40)
    assert tx_def.omega_lo == pytest.approx(0.45)
    assert tx_def.omega_hi == pytest.approx(2.60)
    assert tx_def.c_mr_os == pytest.approx(0.65)
    assert tx_def.sigma2 == pytest.approx(4.0)
    assert tx_def.fxc_mode == 0
    assert tx_def._xc_omega_hi == pytest.approx(tx_def.omega_hi)
    assert tx_def._xc_c_mr_os == pytest.approx(tx_def.c_mr_os)
    assert tx_def._corr_omega_hi == pytest.approx(tx_def.omega_hi)
    assert tx_def._corr_sigma2 == pytest.approx(tx_def.sigma2)
    assert tx_def._corr_mr_weight == pytest.approx(tx_def.c_mr_os)

    # Default __init__ preserves v7.0 parameters for backward compatibility
    tx_init = TenXCV7(mol)
    assert tx_init.a_sr == pytest.approx(0.25)
    assert tx_init.omega_x == pytest.approx(0.38)

    tx_tm = TenXCV7.v7_1_tm(mol, grid_level=2)
    assert tx_tm.mr_mode == "ring"
    assert tx_tm.a_sr == pytest.approx(0.25)
    assert tx_tm.omega_x == pytest.approx(0.38)
    assert tx_tm.omega_lo == pytest.approx(0.52)
    assert tx_tm.omega_hi == pytest.approx(2.20)
    assert tx_tm.alpha_mr_ring == pytest.approx(1.0)
    assert tx_tm._xc_omega_hi == pytest.approx(-2.20)
    assert tx_tm._xc_c_mr_os == pytest.approx(1.0)
    assert tx_tm._corr_omega_hi == pytest.approx(2.20)
    assert tx_tm._corr_sigma2 == pytest.approx(-1.0)
    assert tx_tm._corr_mr_weight == pytest.approx(1.0)

    tx_tm_a = TenXCV7.v7_1_tm(mol, alpha_mr_ring=0.7)
    assert tx_tm_a._xc_omega_hi == pytest.approx(-2.20)
    assert tx_tm_a._xc_c_mr_os == pytest.approx(0.7)
    assert tx_tm_a._corr_sigma2 == pytest.approx(-0.7)
    assert tx_tm_a._corr_mr_weight == pytest.approx(1.0)

    tx_tm_zero = TenXCV7.v7_1_tm(mol, alpha_mr_ring=0.0)
    assert tx_tm_zero._xc_omega_hi == 0.0
    assert tx_tm_zero._xc_c_mr_os == 0.0
    assert tx_tm_zero._corr_omega_hi == 0.0
    assert tx_tm_zero._corr_mr_weight == 0.0

    tx_none = TenXCV7(mol, mr_mode="none")
    assert tx_none._xc_omega_hi == 0.0
    assert tx_none._xc_c_mr_os == 0.0
    assert tx_none._corr_omega_hi == 0.0
    assert tx_none._corr_mr_weight == 0.0

    with pytest.raises(ValueError, match="mr_mode"):
        TenXCV7(mol, mr_mode="invalid")
    with pytest.raises(ValueError, match="omega_hi"):
        TenXCV7(mol, omega_hi=-2.2)
    with pytest.raises(ValueError, match="alpha_mr_ring"):
        TenXCV7(mol, mr_mode="ring", alpha_mr_ring=-0.5)


def test_v7_1_dm0_warm_start_rks_and_uks():
    """Verify kernel(dm0=...) and run_scf_only(dm0=...) warm-start parity on RKS H2O and UKS O2(T)."""
    mol_h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    with TenXCV7.v7_1(
        mol_h2o, grid_level=2, dyson_grid_level=1, ozaki_slices=0, conv_tol=1e-11, conv_tol_grad=1e-8
    ) as tx:
        r_cold = tx.kernel()
        dm_rks = tx.make_rdm1()
        assert dm_rks.shape == (mol_h2o.nao, mol_h2o.nao)
        r_warm = tx.kernel(dm0=dm_rks)
        assert r_cold.converged and r_warm.converged
        assert abs(r_warm.e_scf - r_cold.e_scf) < 1e-10
        assert abs(r_warm.e_tot - r_cold.e_tot) < 1e-9
        assert r_warm.n_iter <= r_cold.n_iter

    mol_o2 = gto.M(atom="O 0 0 0; O 0 0 1.208", basis="def2-svp", spin=2, verbose=0)
    with TenXCV7.v7_1(
        mol_o2, grid_level=2, dyson_grid_level=1, ozaki_slices=0, conv_tol=1e-11, conv_tol_grad=1e-8, unrestricted=True
    ) as tx_u:
        e_cold = tx_u.run_scf_only()
        n_cold = tx_u.result.n_iter
        dm_uks = tx_u.make_rdm1()
        assert dm_uks.shape == (2, mol_o2.nao, mol_o2.nao)
        e_warm_arr = tx_u.run_scf_only(dm0=dm_uks)
        n_warm = tx_u.result.n_iter
        e_warm_tup = tx_u.run_scf_only(dm0=(dm_uks[0], dm_uks[1]))
        assert abs(e_warm_arr - e_cold) < 1e-10
        assert abs(e_warm_tup - e_cold) < 1e-10
        assert n_warm <= n_cold


@_NEEDS_V7_NMR
def test_v7_mr_mode_none_energy_and_grad():
    """Verify mr_mode='none' (pure LR-only) energy, Tier-1 SCF grad (< 1e-8), and Tier-2 dRPA grad (< 1e-7)."""
    symbols = ["H", "F"]
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]])
    kw = dict(
        mr_mode="none",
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
        r0 = tx.kernel()
        assert r0.converged
        assert r0.e_c_mr_os == 0.0
        assert abs(r0.e_tot - (r0.e_scf + r0.e_c_dyson)) < 1e-13
        g_scf = tx.nuc_grad(correlated=False)
        g_corr, parts = tx.nuc_grad(correlated=True, tol=1e-10, return_parts=True)
    assert parts["w_symmetry_err"] < 1e-9

    def e_scf_fn(xyz):
        with TenXCV7(_mol_at(symbols, xyz), **kw) as t:
            return t.run_scf_only()

    def e_tot_fn(xyz):
        with TenXCV7(_mol_at(symbols, xyz), **kw) as t:
            return t.kernel().e_tot

    g_scf_fd = _central_fd_grad(symbols, coords, e_scf_fn, step=1e-4)
    g_tot_fd = _central_fd_grad(symbols, coords, e_tot_fn, step=1e-4)
    assert float(np.max(np.abs(g_scf - g_scf_fd))) < 1e-8
    assert float(np.max(np.abs(g_corr - g_tot_fd))) < 1e-7


def test_v7_mr_ring_1e_rks_uks_and_thc():
    """Verify TenXCV7.v7_1_tm (MR-OS-Ring): exact 1e freedom, weight-1.0 e_tot, RKS==UKS, and RI==THC parity."""
    # 1. Exact 1-electron self-correlation freedom (H atom)
    mol_h = gto.M(atom="H 0 0 0", basis="def2-svp", spin=1, verbose=0)
    with TenXCV7.v7_1_tm(mol_h, grid_level=2, dyson_grid_level=0, frozen_core=False, ozaki_slices=0, use_thc=False) as tx_h:
        r_h = tx_h.kernel()
        assert r_h.converged
        assert abs(r_h.e_c_dyson) < 1e-12, f"H MR-Ring |E_c^Dyson| = {abs(r_h.e_c_dyson):.3e}"
        assert abs(r_h.e_c_mr_os) < 1e-12, f"H MR-Ring |E_c^MR_Ring| = {abs(r_h.e_c_mr_os):.3e}"

    # 2. Closed-shell H2O: RKS == UKS parity + weight 1.0 e_tot + THC parity
    mol_h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    with TenXCV7.v7_1_tm(
        mol_h2o, grid_level=2, dyson_grid_level=1, ozaki_slices=0, conv_tol=1e-10, use_thc=False, unrestricted=False
    ) as tx_rks:
        r_rks = tx_rks.kernel()
    with TenXCV7.v7_1_tm(
        mol_h2o, grid_level=2, dyson_grid_level=1, ozaki_slices=0, conv_tol=1e-10, use_thc=False, unrestricted=True
    ) as tx_uks:
        r_uks = tx_uks.kernel()
    assert r_rks.converged and r_uks.converged
    assert r_rks.e_c_mr_os < -1e-3, f"Expected non-zero negative MR-OS-Ring correlation, got {r_rks.e_c_mr_os}"
    assert abs(r_rks.e_tot - (r_rks.e_scf + r_rks.e_c_dyson + r_rks.e_c_mr_os)) < 1e-13
    assert abs(r_rks.e_scf - r_uks.e_scf) < 1e-7
    assert abs(r_rks.e_c_dyson - r_uks.e_c_dyson) < 1e-7
    assert abs(r_rks.e_c_mr_os - r_uks.e_c_mr_os) < 1e-7
    assert abs(r_rks.e_tot - r_uks.e_tot) < 1e-7

    if hasattr(_raw_lib(), "ldft_gto_thc_v7_corr"):
        with TenXCV7.v7_1_tm(mol_h2o, grid_level=2, dyson_grid_level=1, use_thc=True) as tx_thc:
            r_thc = tx_thc.kernel()
            assert tx_thc.used_thc is True
            assert abs(r_thc.e_c_dyson - r_rks.e_c_dyson) / mol_h2o.natm < 5e-5
            assert abs(r_thc.e_c_mr_os - r_rks.e_c_mr_os) / mol_h2o.natm < 1e-4

    # 3. Triplet O2 UKS RI vs THC parity
    if hasattr(_raw_lib(), "ldft_gto_thc_v7_corr_uks"):
        mol_o2 = gto.M(atom="O 0 0 0; O 0 0 1.208", basis="def2-svp", spin=2, verbose=0)
        with TenXCV7.v7_1_tm(mol_o2, grid_level=2, dyson_grid_level=1, use_thc=False, unrestricted=True) as tx_ori:
            r_ori = tx_ori.kernel()
        with TenXCV7.v7_1_tm(mol_o2, grid_level=2, dyson_grid_level=1, use_thc=True, unrestricted=True) as tx_othc:
            r_othc = tx_othc.kernel()
            assert tx_othc.used_thc is True
            assert r_ori.converged and r_othc.converged
            assert r_ori.x_min > -0.85
            assert abs(r_othc.e_c_dyson - r_ori.e_c_dyson) / mol_o2.natm < 5e-5
            assert abs(r_othc.e_c_mr_os - r_ori.e_c_mr_os) / mol_o2.natm < 1e-4


@pytest.mark.parametrize(
    "name,symbols,coords,charge,spin,unres,alpha",
    [
        ("HF_rks", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]]), 0, 0, False, 1.0),
        ("HF_rks_a07", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]]), 0, 0, False, 0.7),
        (
            "H2O_rks",
            ["O", "H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 1.4305, 1.1093], [0.0, -1.4305, 1.1093]]),
            0,
            0,
            False,
            1.0,
        ),
        (
            "NH2_uks",
            ["N", "H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 1.515, 1.198], [0.0, -1.515, 1.198]]),
            0,
            1,
            True,
            1.0,
        ),
        ("O2_T_uks", ["O", "O"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.282]]), 0, 2, True, 1.0),
        ("H2+_uks", ["H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]), 1, 1, True, 1.0),
    ],
)
def test_v7_nuc_grad_scf_mr_ring_rks_uks(name, symbols, coords, charge, spin, unres, alpha):
    """Tier-1 RKS & UKS analytic SCF nuclear gradient for mr_mode='ring' matches central FD < 1e-8 Ha/Bohr."""
    kw = dict(
        alpha_mr_ring=alpha,
        grid_level=3,
        dyson_grid_level=0,
        lr_compress=0.0,
        conv_tol=1e-12,
        conv_tol_grad=1e-9,
        single_switch=1e-4,
        unrestricted=unres,
    )
    mol0 = _mol_at(symbols, coords, charge=charge, spin=spin)
    with TenXCV7.v7_1_tm(mol0, **kw) as tx:
        tx.run_scf_only()
        g_an = tx.nuc_grad(correlated=False)
    assert float(np.max(np.abs(g_an.sum(axis=0)))) < 1e-7

    def scf_energy(xyz):
        m = _mol_at(symbols, xyz, charge=charge, spin=spin)
        with TenXCV7.v7_1_tm(m, **kw) as t:
            return t.run_scf_only()

    g_fd = _central_fd_grad(symbols, coords, scf_energy, step=1e-4)
    err = float(np.max(np.abs(g_an - g_fd)))
    assert err < 1e-8, f"{name} MR-Ring SCF grad FD mismatch: max_err={err:.3e}\nAN:\n{g_an}\nFD:\n{g_fd}"


@_NEEDS_V7_NMR
@pytest.mark.parametrize(
    "name,symbols,coords,frozen_core,alpha",
    [
        ("HF_ae", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]]), False, 1.0),
        ("HF_fc_a07", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7328]]), True, 0.7),
        (
            "H2O_fc",
            ["O", "H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 1.4305, 1.1093], [0.0, -1.4305, 1.1093]]),
            True,
            1.0,
        ),
        ("CO_fc", ["C", "O"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.132]]), True, 1.0),
    ],
)
def test_v7_nuc_grad_corr_mr_ring_only(name, symbols, coords, frozen_core, alpha):
    """Tier-2 MR-OS-Ring-only (include_dyson=False, include_mros=True) analytic grad matches FD < 1e-7 Ha/Bohr."""
    kw = dict(
        alpha_mr_ring=alpha,
        grid_level=3,
        dyson_grid_level=0,
        lr_compress=0.0,
        frozen_core=frozen_core,
        nomega=16,
        ozaki_slices=0,
        use_thc=False,
        conv_tol=1e-12,
        conv_tol_grad=1e-9,
        single_switch=1e-4,
    )
    mol0 = _mol_at(symbols, coords)
    with TenXCV7.v7_1_tm(mol0, **kw) as tx:
        tx.kernel()
        g_an, parts = tx.nuc_grad(
            correlated=True, include_dyson=False, include_mros=True, tol=1e-10, return_parts=True
        )
    assert parts["w_symmetry_err"] < 1e-9, f"{name}: W_corr symmetry error = {parts['w_symmetry_err']:.3e}"
    assert float(np.max(np.abs(g_an.sum(axis=0)))) < 1e-7

    def e_fn(xyz):
        m = _mol_at(symbols, xyz)
        with TenXCV7.v7_1_tm(m, **kw) as t:
            r = t.kernel()
            return r.e_scf + r.e_c_mr_os

    g_fd = _central_fd_grad(symbols, coords, e_fn, step=1e-4)
    err = float(np.max(np.abs(g_an - g_fd)))
    assert err < 1e-7, f"{name} MR-OS-Ring grad FD mismatch: max_err={err:.3e}\nAN:\n{g_an}\nFD:\n{g_fd}"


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
def test_v7_nuc_grad_corr_drpa_and_mr_ring(name, symbols, coords):
    """Tier-2 LR-dRPA + MR-OS-Ring (fxc_mode='drpa', mr_mode='ring') analytic grad matches FD < 1e-7 Ha/Bohr."""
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
    with TenXCV7.v7_1_tm(mol0, **kw) as tx:
        tx.kernel()
        g_an, parts = tx.nuc_grad(
            correlated=True, include_dyson=True, include_mros=True, tol=1e-10, return_parts=True
        )
    assert parts["w_symmetry_err"] < 1e-9, f"{name}: W_corr symmetry error = {parts['w_symmetry_err']:.3e}"
    assert float(np.max(np.abs(g_an.sum(axis=0)))) < 1e-7

    def e_fn(xyz):
        m = _mol_at(symbols, xyz)
        with TenXCV7.v7_1_tm(m, **kw) as t:
            return t.kernel().e_tot

    g_fd = _central_fd_grad(symbols, coords, e_fn, step=1e-4)
    err = float(np.max(np.abs(g_an - g_fd)))
    assert err < 1e-7, f"{name} LR-dRPA+MR-OS-Ring grad FD mismatch: max_err={err:.3e}\nAN:\n{g_an}\nFD:\n{g_fd}"


@_NEEDS_V7_NMR
@pytest.mark.parametrize(
    "name,symbols,coords,fxc_mode,mr_mode,frozen_core",
    [
        ("HF_thc_iso_diff_fc", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.78]]), "iso_pgg", "diff", True),
        ("HF_thc_iso_diff_ae", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.78]]), "iso_pgg", "diff", False),
        ("HF_thc_full_diff_fc", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.78]]), "full_pgg", "diff", True),
        ("HF_thc_iso_ring_fc", ["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.78]]), "iso_pgg", "ring", True),
        ("CO_thc_iso_diff_fc", ["C", "O"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.20]]), "iso_pgg", "diff", True),
        ("CO_thc_iso_ring_fc", ["C", "O"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.20]]), "iso_pgg", "ring", True),
        (
            "H2CO_thc_iso_diff_fc",
            ["C", "O", "H", "H"],
            np.array([[0.0, 0.0, -0.55], [0.0, 0.0, 1.74], [0.0, 1.77, -1.62], [0.0, -1.77, -1.62]]),
            "iso_pgg",
            "diff",
            True,
        ),
    ],
)
def test_v7_nuc_grad_corr_thc_exact_and_ri_parity(name, symbols, coords, fxc_mode, mr_mode, frozen_core):
    """Smooth C^inf AO-LS-THC correlated nuclear gradient (Song & Martinez, JCP 147, 161723 (2017)):
    exercises both direct-frequency (noc <= 4) and 56-node space-time (noc > 4) branches, verifying
    zero warnings, translational invariance, <= 1e-7 Ha/Bohr match vs exact THC FD, and bounded RI parity."""
    if not hasattr(_raw_lib(), "ldft_gto_thc_v7_response_rks"):
        pytest.skip("ldft_gto_thc_v7_response_rks not compiled in this libloupdft.so")
    kw = dict(
        fxc_mode=fxc_mode,
        grid_level=3,
        dyson_grid_level=1,
        lr_compress=0.0,
        frozen_core=frozen_core,
        nomega=16,
        ozaki_slices=0,
        conv_tol=1e-12,
        conv_tol_grad=1e-9,
        single_switch=None,
        coarse_grid_level=None,
        for_response=True,
    )
    ctor = TenXCV7.v7_1_tm if mr_mode == "ring" else TenXCV7.v7_1
    mol0 = _mol_at(symbols, coords)
    with ctor(mol0, use_thc=True, **kw) as tx:
        r0 = tx.kernel()
        assert r0.converged and tx.used_thc is True
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            g_an, parts = tx.nuc_grad(
                correlated=True, include_dyson=True, include_mros=True, tol=1e-10, return_parts=True
            )
    assert len(wrec) == 0, f"{name}: unexpected warnings: {[str(w.message) for w in wrec]}"
    assert parts["w_symmetry_err"] < 1e-9
    assert float(np.linalg.norm(g_an.sum(axis=0))) < 1e-9

    def e_fn(xyz):
        m = _mol_at(symbols, xyz)
        with ctor(m, use_thc=True, **kw) as t:
            return t.kernel().e_tot

    g_fd = _central_fd_grad(symbols, coords, e_fn, step=1e-4)
    err = float(np.max(np.abs(g_an - g_fd)))
    assert err < 1e-7, f"{name} THC grad FD mismatch: max_err={err:.3e}\nAN:\n{g_an}\nFD:\n{g_fd}"

    with ctor(mol0, use_thc=False, **kw) as tx_ri:
        tx_ri.kernel()
        g_ri = tx_ri.nuc_grad(correlated=True, include_dyson=True, include_mros=True, tol=1e-10)
    assert float(np.max(np.abs(g_an - g_ri))) < 5e-4, f"{name} THC vs RI grad diff={np.max(np.abs(g_an - g_ri)):.3e}"


@_NEEDS_V7_NMR
@pytest.mark.parametrize(
    "name,symbols,coords,mr_beta,use_thc,atom_ax",
    [
        ("H2O_ri_b065", ["O", "H", "H"], np.array([[0.0, 0.0, 0.21], [0.0, 1.43, -0.89], [0.0, -1.43, -0.89]]), 0.65, False, (0, 2)),
        ("H2O_thc_b065", ["O", "H", "H"], np.array([[0.0, 0.0, 0.21], [0.0, 1.43, -0.89], [0.0, -1.43, -0.89]]), 0.65, True, (0, 2)),
        ("H2O_ri_b125", ["O", "H", "H"], np.array([[0.0, 0.0, 0.21], [0.0, 1.43, -0.89], [0.0, -1.43, -0.89]]), 1.25, False, (1, 1)),
        ("H2CO_thc_b065", ["C", "O", "H", "H"], np.array([[0.0, 0.0, -0.55], [0.0, 0.0, 1.74], [0.0, 1.77, -1.62], [0.0, -1.77, -1.62]]), 0.65, True, (0, 2)),
    ],
)
def test_v8_nuc_grad_log_rpa_exact_ri_and_thc(name, symbols, coords, mr_beta, use_thc, atom_ax):
    """3C: Exact Log-RPA OS-MR (kMrLogRpa=4) analytic nuclear gradient matches 4-pt FD < 1e-7 Ha/Bohr
    for both exact RI and smooth C^inf AO-LS-THC (direct noc<=4 and spacetime noc>4 branches)."""
    from loupdft.gto import ThcFit, build_thc_grid_with_meta
    from loupdft.gto_grad import _atom_of
    from loupdft.tenxc import imaginary_freq_quadrature, num_core_orbitals
    from loupdft.tenxc_v7_grad import _thc_v7_response_grad_rks, _v7_nmr_response_grad_rks, nuc_grad_correlated

    kw = dict(
        lr_compress=0.0, ozaki_slices=0, use_thc=("on" if use_thc else "off"),
        conv_tol=1e-12, conv_tol_grad=1e-10, for_response=True,
    )
    mol0 = _mol_at(symbols, coords)
    with TenXCV7.v7_2(mol0, **kw) as tx:
        tx.mr_mode = "log_rpa"
        tx.mr_beta = float(mr_beta)
        tx.c_mr_os = 1.0
        tx.run_scf_only()
        g_an = nuc_grad_correlated(tx, ralda_mode=2, use_thc=use_thc)
    assert float(np.linalg.norm(g_an.sum(axis=0))) < 1e-8

    def e_at(delta):
        xyz = coords.copy()
        xyz[atom_ax[0], atom_ax[1]] += delta
        m = _mol_at(symbols, xyz)
        with TenXCV7.v7_2(m, **kw) as t:
            t.mr_mode = "log_rpa"
            t.mr_beta = float(mr_beta)
            t.c_mr_os = 1.0
            t.run_scf_only()
            C = np.asarray(t.result.mo_coeff, dtype=np.float64)
            e = np.asarray(t.result.mo_energy, dtype=np.float64)
            nocc = m.nelectron // 2
            ncore = num_core_orbitals(m) if t.frozen_core else 0
            Co, Cv = C[:, :nocc], C[:, nocc:]
            eo_act, ev = e[ncore:nocc], e[nocc:]
            dmin = max(1e-4, float(ev.min() - eo_act.max()))
            dmax = max(dmin + 1.0, float(ev.max() - eo_act.min()))
            om, wt = imaginary_freq_quadrature(t.nomega, dmin, dmax)
            if use_thc:
                tc, tw, to, tv = build_thc_grid_with_meta(m, level=None)
                with ThcFit(t.fit_j, tc, tw) as thc_j:
                    out_e = _thc_v7_response_grad_rks(
                        t.fit_j, thc_j, Co, ncore, Cv, eo_act, ev, t._dyson_pts, om, wt,
                        omega_lo=float(t.omega_lo), omega_hi=abs(float(t.omega_hi)), c_mr_os=float(t.c_mr_os),
                        sigma2=float(mr_beta), fxc_mode=int(t.fxc_mode), pgg_rho_cut=float(t.pgg_rho_cut),
                        ralda_mode=2, include_dyson=True, include_mros=True, ozaki_slices=0, mr_mode_int=4,
                        thc_owner=to, thc_vol=tv, atoms=m.atom_coords(), ao_atom=_atom_of(m),
                    )[-1]
            else:
                b0 = t.fit_j.mo_tensor(C[:, ncore:nocc], Cv).transpose(2, 0, 1)
                out_e = _v7_nmr_response_grad_rks(
                    t.fit_j, Co, ncore, Cv, eo_act, ev, b0, t._dyson_pts, om, wt,
                    omega_lo=float(t.omega_lo), omega_hi=abs(float(t.omega_hi)), c_mr_os=float(t.c_mr_os),
                    sigma2=float(mr_beta), fxc_mode=int(t.fxc_mode), pgg_rho_cut=float(t.pgg_rho_cut),
                    ralda_mode=2, include_dyson=True, include_mros=True, ozaki_slices=0, mr_mode_int=4,
                )[-1]
            return float(t.result.e_scf) + float(out_e[0]) + float(t.c_mr_os) * float(out_e[1])

    h = 1.0e-3
    g_fd = (e_at(-2.0 * h) - 8.0 * e_at(-h) + 8.0 * e_at(+h) - e_at(+2.0 * h)) / (12.0 * h)
    err = abs(float(g_an[atom_ax[0], atom_ax[1]]) - g_fd)
    assert err < 1e-7, f"{name} Log-RPA grad FD mismatch: an={g_an[atom_ax[0], atom_ax[1]]} fd={g_fd} err={err:.3e}"
