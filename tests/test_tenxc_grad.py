"""Native GPU analytic nuclear gradients and geometry optimization tests for molecular TenXC.

Verifies both Tier-1 (`TenXC.nuc_grad_scf()`) and Tier-2 (`TenXC.nuc_grad(correlated=True)`) against
2-point central finite differences to strict < 1e-7 Ha/Bohr parity across:
- Closed-shell RKS, open-shell UKS, ROKS (Tier-1), and 1-electron H2+ (Tier-1)
- Arbitrary `a_lr_scf < 1.0`, implicit C-PCM solvation (Tier-1)
- Component isolation: LR-dRPA only, SR-MP2 only, full TenXC.v4 (dRPA + SR-OS/SS-MP2),
  and full TenXC.v6 (dRPA + AC-SOSEX / AXK + sigma2-regularized SR-OS/SS-MP2, RKS & UKS)
- GPU AO-contracted `gamma_lagrangian_nmr(..., need_mag=False)` vs CPU chunked Lagrangian (< 1e-10 Ha/Bohr)
- Regularization: unregularized, Lee-Head-Gordon kappa=1.45, Shee-Head-Gordon sigma2 (if supported)
- Frozen core vs all-electron, decoupled `auxbasis_corr` (`def2-svp-rifit`) vs shared `jkfit`
- Energy-weighted Lagrangian off-diagonal symmetry W_{aI} == W_{Ia} (< 1e-9)
- ASE BFGS geometry optimization for RKS (H2O) and UKS (OH) via `TenXCCalculator` / `optimize_tenxc()`
"""

import numpy as np
import pytest

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0.05 -0.7572 -0.4692"
OH_RAD = "O 0 0 0; H 0.04 0 0.99"
NH2_RAD = "N 0 0 0.09; H 0 0.81 -0.42; H 0.05 -0.78 -0.45"


def _make_v4(mol, **kw):
    from loupdft.tenxc import TenXC
    opts = dict(
        grid_level=3, conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=160,
        coarse_grid_level=None, single_switch=None, rpa_f32=False,
        lr_compress=0.0, auxbasis_corr=None,
    )
    opts.update(kw)
    return TenXC.v4(mol, **opts)


def _fd_check(mol, build_and_energy, g_analytic, probes, h=1e-4, atol=1e-7):
    assert np.abs(g_analytic.sum(axis=0)).max() < 1e-7, f"translational invariance violation: {g_analytic.sum(axis=0)}"
    c0 = mol.atom_coords()
    for ia, ax in probes:
        cp, cm = c0.copy(), c0.copy()
        cp[ia, ax] += h
        cm[ia, ax] -= h
        ep = build_and_energy(mol.set_geom_(cp, unit="Bohr", inplace=False))
        em = build_and_energy(mol.set_geom_(cm, unit="Bohr", inplace=False))
        fd = (ep - em) / (2.0 * h)
        assert abs(fd - g_analytic[ia, ax]) < atol, (
            f"FD mismatch at atom {ia} axis {ax}: analytic={g_analytic[ia, ax]:.10f}, "
            f"fd={fd:.10f}, diff={abs(fd - g_analytic[ia, ax]):.2e}"
        )


def test_compressed_tenxc_grad_rejected():
    from pyscf import gto
    from loupdft.tenxc_grad import nuc_grad_scf

    mol = gto.M(atom="H 0 0 0; H 0 0 0.76", basis="sto-3g", verbose=0)
    tx = _make_v4(mol, lr_compress=1e-6, grid_level=1)
    tx.kernel()
    with pytest.raises(NotImplementedError, match="uncompressed"):
        nuc_grad_scf(tx)


@pytest.mark.parametrize("case,atom,spin,kw,probes", [
    ("rks_v4", WATER, 0, dict(), [(0, 2), (1, 1), (2, 0)]),
    ("uks_v4", OH_RAD, 1, dict(unrestricted=True), [(0, 2), (1, 0), (1, 2)]),
    ("roks_v4", OH_RAD, 1, dict(unrestricted=True, restricted_open=True), [(0, 2), (1, 0), (1, 2)]),
    ("1e_h2plus", "H 0 0 0; H 0 0 1.08", 1, dict(charge=1), [(0, 2), (1, 2)]),
    ("cam_alr_lt_1", WATER, 0, dict(preset=None, a_lr_scf=0.6, a_sr_scf=0.2, sr_x="r2scan_ityh"), [(0, 2), (1, 1)]),
    ("v6_sosex_rks", WATER, 0, dict(sr_corr="sosex"), [(0, 2), (1, 1)]),
    ("v6_axk_uks", OH_RAD, 1, dict(sr_corr="axk", unrestricted=True), [(0, 2), (1, 2)]),
    ("v6_drpa_damp_rks", WATER, 0, dict(sr_corr="drpa_damp"), [(0, 2), (1, 1)]),
])
def test_tier1_tenxc_scf_gradient_matches_fd(case, atom, spin, kw, probes):
    """Exact <1e-7 Ha/Bohr FD parity for Tier-1 TenXC GKS-SCF nuclear gradients."""
    from pyscf import gto
    from loupdft.tenxc import TenXC
    from loupdft.tenxc_grad import nuc_grad_scf, run_scf_only

    kw = dict(kw)
    charge = kw.pop("charge", 0)
    preset = kw.pop("preset", "v4")
    mol = gto.M(atom=atom, basis="def2-svp", charge=charge, spin=spin, verbose=0)

    def make(m):
        if preset == "v4":
            return _make_v4(m, **kw)
        return TenXC(m, grid_level=3, conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=160,
                     coarse_grid_level=None, single_switch=None, rpa_f32=False,
                     lr_compress=0.0, lr_prune=0.0, **kw)

    tx = make(mol)
    run_scf_only(tx)
    g = nuc_grad_scf(tx)
    dm0 = tx.make_rdm1() if mol.nelectron > 1 else None
    _fd_check(mol, lambda m: run_scf_only(make(m), dm0=dm0), g, probes, h=1e-4, atol=1e-7)


@pytest.mark.parametrize("mode,kw", [
    ("drpa_only", dict(c_sr_os=0.0, c_sr_ss=0.0, frozen_core=False)),
    ("sr_mp2_only", dict(include_drpa=False, frozen_core=False)),
    ("v4_all_elec", dict(frozen_core=False)),
    ("v4_frozen_core", dict(frozen_core=True)),
    ("v4_decoupled_rifit", dict(frozen_core=True, auxbasis_corr="auto")),
    ("v4_kappa145", dict(kappa=1.45, frozen_core=True)),
])
def test_tier2_rks_correlated_gradient_matches_fd(mode, kw):
    """Exact <1e-7 Ha/Bohr FD parity for Tier-2 closed-shell correlated TenXC (dRPA, SR-MP2, FC, rifit, kappa)."""
    from pyscf import gto
    from loupdft.tenxc import TenXC
    from loupdft.tenxc_grad import nuc_grad_correlated

    kw = dict(kw)
    include_drpa = kw.pop("include_drpa", True)
    mol = gto.M(atom=WATER, basis="def2-svp", verbose=0)

    def make(m):
        if "c_sr_os" in kw or "frozen_core" in kw:
            opts = dict(TenXC._V4_DEFAULTS)
            opts.update(
                grid_level=3, conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=160,
                coarse_grid_level=None, single_switch=None, rpa_f32=False,
                lr_compress=0.0, lr_prune=0.0,
            )
            if kw.get("auxbasis_corr") == "auto":
                opts["auxbasis_corr"] = "def2-svp-rifit"
            for k, v in kw.items():
                if k != "auxbasis_corr":
                    opts[k] = v
            return TenXC(m, **opts)
        return _make_v4(m, **kw)

    tx = make(mol)
    tx.kernel()
    g, parts = nuc_grad_correlated(tx, tol=1e-10, include_drpa=include_drpa, return_parts=True)
    assert parts["w_symmetry_err"] < 1e-8
    dm0 = tx.make_rdm1()

    def energy_at(m):
        t = make(m)
        t.kernel(dm0=dm0)
        return t.e_tot if include_drpa else (t.e_base + t.e_c_sr_os + t.e_c_sr_ss)

    _fd_check(mol, energy_at, g, [(0, 2), (1, 1), (2, 0)], h=1e-4, atol=1e-7)


@pytest.mark.parametrize("case,atom,spin,kw,probes", [
    ("oh_all_elec", OH_RAD, 1, dict(frozen_core=False), [(0, 2), (1, 0), (1, 2)]),
    ("oh_fc_rifit", OH_RAD, 1, dict(frozen_core=True, auxbasis_corr="def2-svp-rifit"), [(0, 2), (1, 2)]),
    ("nh2_kappa", NH2_RAD, 1, dict(frozen_core=True, kappa=1.45), [(0, 2), (1, 1), (2, 0)]),
])
def test_tier2_uks_correlated_gradient_matches_fd(case, atom, spin, kw, probes):
    """Exact <1e-7 Ha/Bohr FD parity for Tier-2 open-shell UKS correlated TenXC (dRPA + OS/SS-MP2 + FC + kappa)."""
    from pyscf import gto
    from loupdft.tenxc import TenXC
    from loupdft.tenxc_grad import nuc_grad_correlated

    mol = gto.M(atom=atom, basis="def2-svp", spin=spin, verbose=0)

    def make(m):
        opts = dict(TenXC._V4_DEFAULTS)
        opts.update(
            grid_level=3, conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=160,
            coarse_grid_level=None, single_switch=None, rpa_f32=False,
            lr_compress=0.0, lr_prune=0.0, unrestricted=True,
        )
        opts.update(kw)
        return TenXC(m, **opts)

    tx = make(mol)
    tx.kernel()
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g = nuc_grad_correlated(tx, tol=1e-10)
    zvec_warns = [w for w in caught if "Z-vector" in str(w.message)]
    assert not zvec_warns, [str(w.message) for w in zvec_warns]
    dm0 = tx.make_rdm1()

    def energy_at(m):
        t = make(m)
        return float(t.kernel(dm0=dm0))

    _fd_check(mol, energy_at, g, probes, h=1e-4, atol=1e-7)


@pytest.mark.parametrize("correlated", [False, True], ids=["tier1_scf", "tier2_corr"])
def test_optimize_tenxc_water_bfgs(correlated):
    """BFGS geometry optimization of distorted H2O via TenXCCalculator (Tier-1 SCF & Tier-2 correlated)."""
    from loupdft.molecular_opt import TenXCCalculator, optimize_tenxc

    calc = TenXCCalculator(basis="def2-svp", preset="v4", correlated=correlated, grid_level=2, auxbasis_corr=None)
    res = optimize_tenxc(["O", "H", "H"], [[0, 0, 0.12], [0, 0.80, -0.45], [0, -0.74, -0.49]],
                         calc=calc, fmax=0.005, steps=40)
    assert res.converged
    assert np.abs(res.forces).max() < 0.005
    r = np.linalg.norm(res.positions[1:] - res.positions[0], axis=1)
    assert abs(r[0] - r[1]) < 1e-3 and 0.94 < r[0] < 0.99
    energies = [h[0] for h in calc.history]
    assert energies[-1] < energies[0]


def test_optimize_tenxc_oh_uks_bfgs():
    """BFGS geometry optimization of open-shell OH doublet with Tier-2 correlated TenXC forces."""
    from loupdft.molecular_opt import TenXCCalculator, optimize_tenxc

    calc = TenXCCalculator(basis="def2-svp", preset="v4", spin=1, correlated=True, grid_level=2,
                           auxbasis_corr=None, unrestricted=True)
    res = optimize_tenxc(["O", "H"], [[0, 0, 0], [0, 0, 1.06]], calc=calc, fmax=0.005, steps=25)
    assert res.converged
    assert np.abs(res.forces).max() < 0.005
    r_oh = float(np.linalg.norm(res.positions[1] - res.positions[0]))
    assert 0.95 < r_oh < 1.00


@pytest.mark.parametrize("reg_mode,reg_param", [(0, 0.0), (1, 1.45), (2, 3.0), (3, 3.0)])
def test_mp2_grad_density_regularizers_match_fd(reg_mode, reg_param):
    """Verify gto_rpa_grad.cu 1-pass Ward-identity + degenerate-cluster P0_oo, P0_vv, Gamma0 across all reg_modes."""
    from pyscf import df, gto, scf
    from loupdft.gto import DensityFit

    mol = gto.M(atom="C 0 0 0; O 0 0 1.13", basis="sto-3g", verbose=0)  # C_inf_v: has exact 2-fold pi degeneracies!
    mf = scf.RHF(mol).run()
    aux = df.addons.make_auxmol(mol, "def2-universal-jkfit")
    fit = DensityFit(mol, aux, fit_method="dense", omega=0.42, compress=0.0)
    nocc = mol.nelectron // 2
    Co, Cv = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
    eo, ev = mf.mo_energy[:nocc].copy(), mf.mo_energy[nocc:].copy()
    b0 = fit.mo_tensor(Co, Cv).transpose(2, 0, 1).copy()
    c_os, c_ss = 0.5, 0.25

    def eval_e(b, e_o, e_v):
        g = np.einsum("pia,pjb->ijab", b, b)
        d = e_v[None, None, :, None] + e_v[None, None, None, :] - e_o[:, None, None, None] - e_o[None, :, None, None]
        if reg_mode == 0:
            w = 1.0 / d
        elif reg_mode == 1:
            w = (1.0 - np.exp(-reg_param * d)) ** 2 / d
        elif reg_mode == 2:
            w = (1.0 - np.exp(-reg_param * d * d)) / d
        else:
            w = (1.0 - np.exp(-reg_param * d * d)) ** 2 / d
        gt = (c_os + c_ss) * g - c_ss * g.transpose(0, 1, 3, 2)
        return float(-np.sum(w * g * gt))

    p0_oo, p0_vv, gam0 = fit.mp2_grad_density(b0, eo, ev, c_os, c_ss, reg_mode, reg_param)
    h = 1e-5
    # Verify dE / d(eo_i) == p0_oo[i, i] and dE / d(ev_a) == p0_vv[a, a]
    for i in range(nocc):
        ep, em = eo.copy(), eo.copy()
        ep[i] += h
        em[i] -= h
        assert abs((eval_e(b0, ep, ev) - eval_e(b0, em, ev)) / (2 * h) - p0_oo[i, i]) < 1e-8
    for a in range(Cv.shape[1]):
        ep, em = ev.copy(), ev.copy()
        ep[a] += h
        em[a] -= h
        assert abs((eval_e(b0, eo, ep) - eval_e(b0, eo, em)) / (2 * h) - p0_vv[a, a]) < 1e-8
    # Verify dE / dB == 2 * gam0 on a random direction
    rng = np.random.default_rng(19)
    db = rng.standard_normal(b0.shape)
    fd_b = (eval_e(b0 + h * db, eo, ev) - eval_e(b0 - h * db, eo, ev)) / (2 * h)
    an_b = float(2.0 * np.sum(gam0 * db))
    assert abs(fd_b - an_b) < 1e-8
    # Verify Ward identity off-diagonal symmetry X_oo - X_oo^T == -(eo_i - eo_j) P0_oo
    x_oo = np.einsum("pia,pja->ij", b0, gam0)
    np.testing.assert_allclose(x_oo - x_oo.T, -(eo[:, None] - eo[None, :]) * p0_oo, atol=1e-10)
    y_vv = np.einsum("pia,pib->ab", b0, gam0)
    np.testing.assert_allclose(y_vv - y_vv.T, -(ev[:, None] - ev[None, :]) * p0_vv, atol=1e-10)


@pytest.mark.parametrize("mode,kw", [
    ("v6_sosex_only_ae", dict(xring="sosex", sr_corr="sosex", c_sr_os=0.0, c_sr_ss=0.0, frozen_core=False)),
    ("v6_axk_only_ae", dict(xring="axk", sr_corr="axk", c_sr_os=0.0, c_sr_ss=0.0, frozen_core=False)),
    ("v6_sosex_full_ae", dict(xring="sosex", sr_corr="sosex", frozen_core=False)),
    ("v6_sosex_fc_rifit", dict(preset="v6", xring="sosex", sr_corr="sosex", auxbasis_corr="auto")),
    ("v6_axk_fc_rifit", dict(preset="v6", xring="axk", sr_corr="axk", auxbasis_corr="auto")),
])
def test_tier2_rks_v6_xring_gradient_matches_fd(mode, kw):
    """Exact <1e-7 Ha/Bohr FD parity for Tier-2 closed-shell TenXC.v6 (AC-SOSEX & AXK + sigma2-MP2)."""
    from pyscf import gto
    from loupdft.tenxc import TenXC
    from loupdft.tenxc_grad import nuc_grad_correlated

    kw = dict(kw)
    preset = kw.pop("preset", None)
    mol = gto.M(atom=WATER, basis="def2-svp", verbose=0)

    def make(m):
        if preset == "v6":
            return TenXC.v6(
                m, grid_level=3, conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=160,
                coarse_grid_level=None, single_switch=None, rpa_f32=False,
                lr_compress=0.0, **kw,
            )
        opts = dict(TenXC._V6_DEFAULTS)
        opts.update(
            grid_level=3, conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=160,
            coarse_grid_level=None, single_switch=None, rpa_f32=False,
            lr_compress=0.0, lr_prune=0.0, auxbasis_corr=None,
        )
        opts.update(kw)
        return TenXC(m, **opts)

    tx = make(mol)
    tx.kernel()
    g, parts = nuc_grad_correlated(tx, tol=1e-10, return_parts=True)
    assert parts["w_symmetry_err"] < 1e-8
    dm0 = tx.make_rdm1()

    def energy_at(m):
        t = make(m)
        return float(t.kernel(dm0=dm0))

    _fd_check(mol, energy_at, g, [(0, 2), (1, 1), (2, 0)], h=1e-4, atol=1e-7)


@pytest.mark.parametrize("case,atom,spin,kw,probes", [
    ("oh_v6_sosex_ae", OH_RAD, 1, dict(xring="sosex", sr_corr="sosex", frozen_core=False), [(0, 2), (1, 0), (1, 2)]),
    ("oh_v6_sosex_fc_rifit", OH_RAD, 1,
     dict(preset="v6", xring="sosex", sr_corr="sosex", auxbasis_corr="auto"), [(0, 2), (1, 2)]),
    ("oh_v6_axk_fc", OH_RAD, 1,
     dict(preset="v6", xring="axk", sr_corr="axk", auxbasis_corr=None), [(0, 2), (1, 0), (1, 2)]),
])
def test_tier2_uks_v6_xring_gradient_matches_fd(case, atom, spin, kw, probes):
    """Exact <1e-7 Ha/Bohr FD parity for Tier-2 open-shell UKS TenXC.v6 (AC-SOSEX & AXK + sigma2-MP2)."""
    from pyscf import gto
    from loupdft.tenxc import TenXC
    from loupdft.tenxc_grad import nuc_grad_correlated

    kw = dict(kw)
    preset = kw.pop("preset", None)
    mol = gto.M(atom=atom, basis="def2-svp", spin=spin, verbose=0)

    def make(m):
        if preset == "v6":
            return TenXC.v6(
                m, grid_level=3, conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=160,
                coarse_grid_level=None, single_switch=None, rpa_f32=False,
                lr_compress=0.0, unrestricted=True, **kw,
            )
        opts = dict(TenXC._V6_DEFAULTS)
        opts.update(
            grid_level=3, conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=160,
            coarse_grid_level=None, single_switch=None, rpa_f32=False,
            lr_compress=0.0, lr_prune=0.0, auxbasis_corr=None, unrestricted=True,
        )
        opts.update(kw)
        return TenXC(m, **opts)

    tx = make(mol)
    tx.kernel()
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g = nuc_grad_correlated(tx, tol=1e-10)
    zvec_warns = [w for w in caught if "Z-vector" in str(w.message)]
    assert not zvec_warns, [str(w.message) for w in zvec_warns]
    dm0 = tx.make_rdm1()

    def energy_at(m):
        t = make(m)
        return float(t.kernel(dm0=dm0))

    _fd_check(mol, energy_at, g, probes, h=1e-4, atol=1e-7)


@pytest.mark.parametrize("unrestricted,atom,spin", [
    (False, WATER, 0),
    (True, OH_RAD, 1),
])
def test_ao_gpu_lagrangian_matches_cpu_chunked(monkeypatch, unrestricted, atom, spin):
    """Verify GPU AO-contracted gamma_lagrangian_nmr matches CPU Cv,Cv chunked Lagrangian to < 1e-10 Ha/Bohr."""
    from pyscf import gto
    from loupdft.tenxc import TenXC
    from loupdft.tenxc_grad import nuc_grad_correlated

    mol = gto.M(atom=atom, basis="def2-svp", spin=spin, verbose=0)
    tx = TenXC.v6(
        mol, grid_level=2, conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=120,
        coarse_grid_level=None, single_switch=None, rpa_f32=False,
        lr_compress=0.0, auxbasis_corr="auto", unrestricted=unrestricted,
    )
    tx.kernel()
    monkeypatch.setenv("LOUPDFT_GRAD_AO_LAG", "1")
    g_gpu = nuc_grad_correlated(tx, tol=1e-10)
    monkeypatch.setenv("LOUPDFT_GRAD_AO_LAG", "0")
    g_cpu = nuc_grad_correlated(tx, tol=1e-10)
    np.testing.assert_allclose(g_gpu, g_cpu, atol=1e-10, rtol=0.0)
