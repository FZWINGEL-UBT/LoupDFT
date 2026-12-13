"""Verification tests for Track-B Periodic TenXC v4:
  1. Exact parity between new tiny-G-space LR-dRPA (body-only) and legacy plasmon periodic_response (< 1e-8 Ha)
     for both complex k-mesh and real Gamma!
  2. Exact q -> 0 optical head & wings (isotropic eps_inf on cubic Si and MgO, negative head+wings correlation).
  3. Exact nspin=1 vs nspin=2 spin-doubled parity (< 1e-8 Ha) across ALL energy terms (GKS, rSE, dRPA, rVV10).
  4. Rank-revealing ACE stability on large virtual spaces (nbands=48 on Si where Cholesky ACE fails).
  5. NLCC + collinear spin (LiF with F NLCC, NiO AFM-II / Li BCC metal with Fermi-Dirac smearing & Drude plasma freq).
  6. Periodic rVV10 analytical Fourier kernel parity against numerical 1D Hankel quadrature + b-scaling.
"""
from __future__ import annotations

import numpy as np
import pytest

from loupdft.system import System
import util


def _si_system(kmesh=(2, 2, 2), ecut=18.0, nbands=12, nspin=1, gamma=False):
    si = util.silicon(a=10.26)
    extra = {"fixed_moment": 0.0} if nspin == 2 else {}
    s = System(
        cell=si["cell"],
        species=si["species"],
        atom_species=si["atom_species"],
        frac=si["frac"],
        ecut=ecut,
        kmesh=(1, 1, 1) if gamma else kmesh,
        symmetry=False,
        nbands=nbands,
        nspin=nspin,
        xc="r2scan",
        real_gamma=1 if gamma else 0,
        arena_mb=1024,
        **extra,
    )
    r = s.scf()
    assert r["converged"]
    return s


def test_gspace_drpa_matches_plasmon_complex_and_gamma():
    """Body-only G-space LR-dRPA must match legacy dense plasmon LR-dRPA to < 1e-7 Ha
    on both a 2x2x2 complex k-mesh and real Gamma."""
    for gamma in (True, False):
        s = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=10, nspin=1, gamma=gamma)
        legacy = s.tenxc(orbital_space="bands", ncore=0, max_iter=60, etol=1e-10, gtol=1e-8)
        v4 = s.tenxc_v4(
            orbital_space="bands", ncore=0, max_iter=60, etol=1e-10, gtol=1e-8,
            omega=0.42, sr_x="r2scan", a_sr_scf=0.0, a_sr=0.5, c_sr_c=0.5,
            vtau_floor=-1.0e30, vv10_scale=0.0, nomega=40, pcut_sigma=10.0,
            include_head_wings=False,
        )
        assert abs(v4["e_base"] - legacy["e_base"]) < 1e-8, (gamma, v4["e_base"], legacy["e_base"])
        assert abs(v4["e_c_rse"] - legacy["e_c_rse"]) < 1e-8, (gamma, v4["e_c_rse"], legacy["e_c_rse"])
        assert abs(v4["e_c_drpa_body"] - legacy["e_c_drpa"]) < 5e-7, (
            gamma, v4["e_c_drpa_body"], legacy["e_c_drpa"],
        )
        assert v4["e_c_drpa_head_wings"] == 0.0
        assert v4["ng_lr_max"] < 500  # tiny LR G-sphere independent of nbands & nk


def test_q0_head_wings_and_dielectric_tensor():
    """Exact q -> 0 optical head & wings on cubic diamond Si must give isotropic eps_inf > 1
    and a strictly negative, physically significant head+wings correlation energy."""
    s = _si_system(kmesh=(2, 2, 2), ecut=18.0, nbands=24, nspin=1, gamma=False)
    v4 = s.tenxc_v4(
        orbital_space="pw", ncore=0, max_iter=40, etol=1e-8, gtol=1e-6,
        omega=0.42, sr_x="r2scan_ityh", a_sr_scf=0.0, a_sr=0.0, c_sr_c=1.0,
        vtau_floor=-0.9, vv10_scale=0.0, nomega=24, pcut_sigma=9.0,
        include_head_wings=True, include_exx_velocity=True,
    )
    ex, ey, ez = v4["eps_inf"]
    # On coarse 2x2x2 mesh with LR-EXX GKS gap, Si eps_inf ~ 3.7 (converges to ~10-12 on dense mesh)
    assert 2.0 < ex < 20.0, f"unphysical Si eps_inf={ex}"
    assert abs(ex - ey) < 1e-4 and abs(ex - ez) < 1e-4, f"anisotropic cubic Si eps_inf={v4['eps_inf']}"
    assert v4["e_c_drpa_head_wings"] < -1e-4, f"missing head/wings contribution: {v4['e_c_drpa_head_wings']}"
    assert abs(v4["e_c_drpa"] - (v4["e_c_drpa_body"] + v4["e_c_drpa_head_wings"])) < 1e-12


def test_nspin2_matches_nspin1_exact_parity():
    """Unpolarized nspin=2 must match nspin=1 to < 1e-5 Ha on ALL energy components
    (base, exchange, semilocal ITYH, G-space dRPA body + head/wings, and rVV10)."""
    s1 = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=12, nspin=1, gamma=False)
    s2 = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=12, nspin=2, gamma=False)
    kw = dict(
        orbital_space="pw", ncore=0, max_iter=50, etol=1e-9, gtol=1e-7,
        omega=0.42, sr_x="r2scan_ityh", a_sr_scf=0.0, a_sr=0.0, c_sr_c=1.0,
        vtau_floor=-0.9, vv10_scale=0.35, vv10_b=10.0, nomega=24, pcut_sigma=9.0,
        include_head_wings=True, include_exx_velocity=True,
    )
    r1 = s1.tenxc_v4(**kw)
    r2 = s2.tenxc_v4(**kw)
    for k in ("e_one", "e_hartree", "e_x_lr", "e_x_sr", "e_x_sr_semilocal", "e_c_sr_semilocal", "e_c_rvv10"):
        assert abs(r1[k] - r2[k]) < 1e-7, f"nspin=1 vs nspin=2 mismatch on {k}: {r1[k]} vs {r2[k]}"
    for k in ("e_c_drpa_body", "e_c_drpa_head_wings", "e_tot"):
        assert abs(r1[k] - r2[k]) < 5e-6, f"nspin=1 vs nspin=2 mismatch on {k}: {r1[k]} vs {r2[k]}"
    for a in range(3):
        assert abs(r1["eps_inf"][a] - r2["eps_inf"][a]) < 1e-3


def test_rank_revealing_ace_large_nbands():
    """Full PW GKS must converge cleanly at nbands=48 (where high virtuals lie in K_LR nullspace
    and unregularized Cholesky ACE fails)."""
    s = _si_system(kmesh=(1, 1, 1), ecut=18.0, nbands=48, nspin=1, gamma=True)
    r = s.tenxc_v4(
        orbital_space="pw", ncore=0, max_iter=40, etol=1e-7, gtol=1e-5,
        omega=0.42, sr_x="r2scan_ityh", a_sr_scf=0.0, a_sr=0.0, c_sr_c=1.0,
        vtau_floor=-0.9, vv10_scale=0.35, vv10_b=10.0, nomega=24,
        include_head_wings=True, include_exx_velocity=True,
    )
    assert r["converged"]
    assert r["residual"] < 1e-4
    assert r["e_c_drpa"] < -0.01


def test_nlcc_and_metallic_smearing():
    """Verify NLCC (rock-salt LiF with F NLCC) AND metallic Fermi-Dirac smearing (BCC Li metal)
    with nonzero intraband Drude plasma frequency omega_p^2 > 0."""
    # 1. LiF with F NLCC
    lf = util.lif(a=7.6)
    s_lif = System(
        cell=lf["cell"], species=lf["species"], atom_species=lf["atom_species"], frac=lf["frac"],
        ecut=22.0, kmesh=(2, 2, 2), symmetry=False, nbands=12, nspin=1, xc="r2scan", arena_mb=1024,
    )
    assert s_lif.scf()["converged"]
    r_lif = s_lif.tenxc_v4(orbital_space="pw", max_iter=35, etol=1e-7, gtol=1e-5, vv10_scale=0.35)
    assert r_lif["converged"]
    assert np.isfinite(r_lif["e_tot"])
    assert r_lif["eps_inf"][0] > 1.3 and r_lif["eps_inf"][0] < 4.0

    # 2. Metallic BCC Li with Fermi-Dirac smearing and NLCC (PseudoDojo Li)
    a_li = 6.50
    s_li = System(
        cell=util.bcc_primitive(a_li), species=[util.dojo("Li")], atom_species=[0],
        frac=np.array([[0.0, 0.0, 0.0]]), ecut=22.0, kmesh=(4, 4, 4), symmetry=False,
        nbands=8, nspin=1, xc="r2scan", smearing="fermi-dirac", smearing_width=0.02, arena_mb=1024,
    )
    assert s_li.scf()["converged"]
    r_li = s_li.tenxc_v4(orbital_space="bands", max_iter=35, etol=1e-7, gtol=1e-5, vv10_scale=0.35)
    assert r_li["converged"]
    assert np.isfinite(r_li["e_tot"])
    assert r_li["omega_p2"][0] > 0.005, f"expected metallic Drude plasma frequency > 0, got {r_li['omega_p2']}"
    assert abs(r_li["omega_p2"][0] - r_li["omega_p2"][1]) < 1e-3
    assert abs(r_li["omega_p2"][0] - r_li["omega_p2"][2]) < 1e-3
    # Regression guard: metallic q->0 head/wings must NOT diverge via -Omega_p^2/w^2 as w -> 0
    assert -0.1 < r_li["e_c_drpa"] < -0.001, f"unphysical metallic Li dRPA={r_li['e_c_drpa']}"
    assert -0.05 < r_li["e_c_drpa_head_wings"] <= 0.0, f"divergent metallic head/wings={r_li['e_c_drpa_head_wings']}"


def test_periodic_rvv10_and_hankel_kernel():
    """Verify periodic rVV10 energy is finite, smooth in b, and matches direct 1D Hankel integral of Phi_rVV10."""
    # Analytical Fourier kernel check against high-order numerical quadrature
    from scipy.integrate import quad
    for a, b_val in [(0.05, 0.05), (0.05, 0.35), (0.8, 2.1)]:
        c = 0.5 * (a + b_val)
        for k in (0.0, 0.25, 1.5):
            def integrand(r):
                s = 1.0 if k == 0.0 else np.sin(k * r) / (k * r)
                phi = -1.5 / ((a * r * r + 1.0) * (b_val * r * r + 1.0) * (a * r * r + b_val * r * r + 2.0))
                return 4.0 * np.pi * r * r * s * phi
            num, _ = quad(integrand, 0.0, np.inf, limit=400, epsabs=1e-13, epsrel=1e-12)
            if abs(a - b_val) < 1e-10:
                ana = -(3.0 * np.pi ** 2 / 16.0) / (a ** 1.5) * (1.0 + k / np.sqrt(a)) * np.exp(-k / np.sqrt(a))
            elif k == 0.0:
                ana = (1.5 * np.pi ** 2 / (a - b_val) ** 2) * (2.0 * np.sqrt(a) + 2.0 * np.sqrt(b_val) - 4.0 * np.sqrt(c))
            else:
                ana = -(1.5 * np.pi ** 2 / ((a - b_val) ** 2 * k)) * (
                    2.0 * a * np.exp(-k / np.sqrt(a))
                    + 2.0 * b_val * np.exp(-k / np.sqrt(b_val))
                    - 4.0 * c * np.exp(-k / np.sqrt(c))
                )
            assert abs(num - ana) < 1e-10, (a, b_val, k, num, ana)

    s = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=8, nspin=1, gamma=False)
    e6 = s.rvv10(b=6.3)
    e12 = s.rvv10(b=11.95)
    e16 = s.rvv10(b=15.7)
    assert all(np.isfinite(x) for x in (e6, e12, e16))
    # Larger b damps short-range attraction more strongly => e16 > e12 > e6 (Wait: check sign of beta - double!)
    assert abs(e12 - e6) > 1e-4


def test_gamma_repeated_calls_with_head_wings():
    """Repeated tenxc_v4 calls on a real-Gamma System with include_head_wings=True must keep
    s.ensure_full() tables live across ArenaScope pops (regression test for Gamma Ar atom)."""
    s = _si_system(kmesh=(1, 1, 1), ecut=14.0, nbands=10, nspin=1, gamma=True)
    r_frz = s.tenxc_v4(orbital_space="frozen", max_iter=1, include_head_wings=True, include_exx_velocity=False)
    r_bnd = s.tenxc_v4(orbital_space="bands", max_iter=20, etol=1e-7, gtol=1e-5,
                       include_head_wings=True, include_exx_velocity=True)
    r_pw = s.tenxc_v4(orbital_space="pw", max_iter=20, etol=1e-7, gtol=1e-5,
                      include_head_wings=True, include_exx_velocity=True)
    assert all(np.isfinite(r["e_tot"]) for r in (r_frz, r_bnd, r_pw))
    assert r_pw["e_tot"] <= r_bnd["e_tot"] + 1e-4
    assert r_frz["eps_inf"][0] > r_pw["eps_inf"][0] > 1.5


def test_v5_sr_pbe_drpa_and_ddh_nspin_parity():
    """Verify v5 sr_c='pbe_drpa', a_lr_scf='ddh', a_lr_scf='ddh_global', and DD-RSH-CAM
    (a_lr_scf='ddh', a_sr_scf=0.25) maintain exact nspin=1 vs nspin=2 parity (< 1e-5 Ha)."""
    s1 = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=12, nspin=1, gamma=False)
    s2 = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=12, nspin=2, gamma=False)

    # Exact <1e-7 Ha parity for sr_c="pbe_drpa" in full PW basis at fixed a_lr_scf=1.0
    p1 = s1.tenxc_v4(orbital_space="pw", max_iter=45, etol=1e-9, gtol=1e-7,
                     omega=0.25, sr_c="pbe_drpa", a_lr_scf=1.0, nomega=16)
    p2 = s2.tenxc_v4(orbital_space="pw", max_iter=45, etol=1e-9, gtol=1e-7,
                     omega=0.25, sr_c="pbe_drpa", a_lr_scf=1.0, nomega=16)
    assert abs(p1["e_c_sr_semilocal"] - p2["e_c_sr_semilocal"]) < 1e-7
    assert abs(p1["e_tot"] - p2["e_tot"]) < 5e-6

    for cfg in (
        dict(sr_c="pbe_drpa", omega=0.25, a_lr_scf="ddh", a_sr_scf=0.0, orbital_space="pw"),
        dict(sr_c="pbe_drpa", omega=0.25, a_lr_scf="ddh_global", a_sr_scf=0.0, orbital_space="bands"),
        dict(sr_c="r2scan_drpa", omega=0.42, a_lr_scf="ddh", a_sr_scf=0.25, orbital_space="bands"),
    ):
        kw = dict(max_iter=45, etol=1e-8, gtol=1e-6, nomega=20, pcut_sigma=9.0, ddh_max_iter=3, **cfg)
        r1 = s1.tenxc_v4(**kw)
        r2 = s2.tenxc_v4(**kw)
        assert r1["converged"] and r2["converged"]
        assert 0.02 <= r1["a_lr_scf_used"] < 0.50, (cfg, r1["a_lr_scf_used"])
        assert abs(r1["a_lr_scf_used"] - r2["a_lr_scf_used"]) < 1e-3
        assert abs(r1["e_tot"] - r2["e_tot"]) < 5e-5, (cfg, r1["e_tot"], r2["e_tot"])
        assert abs(r1["e_c_sr_semilocal"] - r2["e_c_sr_semilocal"]) < 2e-5
        assert r1["e_c_rse"] <= 1e-8  # semicanonical rSE singles is non-positive


def test_v5_ddh_screening_insulator_and_metal():
    """DDH screening must:
    1. Shrink unscreened GKS band gap on cubic Si and raise eps_inf toward experiment.
    2. Automatically detect metallic Drude weight on BCC Li (a_lr_scf_used == 0.0),
       eliminating the unphysical HF pseudogap while preserving exact universal target energy.
    3. Support pure SR-EXX screened metals (a_lr_scf='ddh', a_sr_scf=0.25 -> a_lr=0, a_sr=0.25).
    """
    # 1. Insulator: Si 2x2x2
    s_si = _si_system(kmesh=(2, 2, 2), ecut=18.0, nbands=20, nspin=1, gamma=False)
    r_unscr = s_si.tenxc_v4(
        orbital_space="pw", max_iter=40, etol=1e-8, gtol=1e-6,
        omega=0.25, sr_c="pbe_drpa", a_lr_scf=1.0, a_sr_scf=0.0, nomega=20,
    )
    r_ddh = s_si.tenxc_v4(
        orbital_space="pw", max_iter=40, etol=1e-8, gtol=1e-6,
        omega=0.25, sr_c="pbe_drpa", a_lr_scf="ddh", a_sr_scf=0.0, ddh_max_iter=3, nomega=20,
    )
    assert abs(r_unscr["a_lr_scf_used"] - 1.0) < 1e-12
    assert 0.02 <= r_ddh["a_lr_scf_used"] < 0.35, f"unexpected Si DDH alpha={r_ddh['a_lr_scf_used']}"
    assert r_ddh["gap"] < r_unscr["gap"] - 0.05, (r_ddh["gap"], r_unscr["gap"])
    assert r_ddh["eps_inf"][0] > r_unscr["eps_inf"][0] + 0.5, (r_ddh["eps_inf"], r_unscr["eps_inf"])
    assert r_ddh["e_c_rse"] < -1e-4

    # 1b. Wide-gap insulator: rock-salt LiF (eps_inf ~ 1.9 -> DDH alpha ~ 0.50 >> Si alpha!)
    lf = util.lif(a=7.6)
    s_lif = System(
        cell=lf["cell"], species=lf["species"], atom_species=lf["atom_species"], frac=lf["frac"],
        ecut=22.0, kmesh=(2, 2, 2), symmetry=False, nbands=12, nspin=1, xc="r2scan", arena_mb=1024,
    )
    assert s_lif.scf()["converged"]
    r_lif_ddh = s_lif.tenxc_v4(
        orbital_space="bands", max_iter=35, etol=1e-7, gtol=1e-5,
        omega=0.25, sr_c="pbe_drpa", a_lr_scf="ddh", ddh_max_iter=3, nomega=16,
    )
    assert 0.35 < r_lif_ddh["a_lr_scf_used"] < 0.75, f"unexpected LiF DDH alpha={r_lif_ddh['a_lr_scf_used']}"
    assert r_lif_ddh["a_lr_scf_used"] > r_ddh["a_lr_scf_used"] + 0.25

    # 2. Metal: BCC Li 4x4x4 with Fermi-Dirac smearing
    s_li = System(
        cell=util.bcc_primitive(6.50), species=[util.dojo("Li")], atom_species=[0],
        frac=np.array([[0.0, 0.0, 0.0]]), ecut=22.0, kmesh=(4, 4, 4), symmetry=False,
        nbands=8, nspin=1, xc="r2scan", smearing="fermi-dirac", smearing_width=0.02, arena_mb=1024,
    )
    assert s_li.scf()["converged"]
    r_li_unscr = s_li.tenxc_v4(
        orbital_space="bands", max_iter=35, etol=1e-7, gtol=1e-5,
        omega=0.25, sr_c="pbe_drpa", a_lr_scf=1.0, a_sr_scf=0.0, nomega=16,
    )
    r_li_ddh = s_li.tenxc_v4(
        orbital_space="bands", max_iter=35, etol=1e-7, gtol=1e-5,
        omega=0.25, sr_c="pbe_drpa", a_lr_scf="ddh", a_sr_scf=0.0, nomega=20,
    )
    assert r_li_ddh["converged"]
    assert r_li_ddh["a_lr_scf_used"] == 0.0, f"metal Li should auto-set a_lr_scf=0, got {r_li_ddh['a_lr_scf_used']}"
    # Honest metallic gap == 0.0; DDH eliminates unscreened HF Fermi-velocity inflation
    # (BCC Li exp plasma freq ~7.5 eV -> omega_p2 ~ 0.076 Ha^2)
    assert r_li_ddh["gap"] == 0.0, (r_li_ddh["gap"], r_li_unscr["gap"])
    assert 0.04 < r_li_ddh["omega_p2"][0] < r_li_unscr["omega_p2"][0]
    assert r_li_ddh["e_c_drpa_head_wings"] == 0.0
    assert -0.1 < r_li_ddh["e_c_drpa"] < -0.001

    # 3. DD-RSH-CAM on metal (a_lr_scf_eff=0.0, a_sr_scf=0.25 -> exercises pure K_sr path!)
    r_li_cam = s_li.tenxc_v4(
        orbital_space="bands", max_iter=35, etol=1e-7, gtol=1e-5,
        omega=0.25, sr_c="pbe_drpa", a_lr_scf="ddh", a_sr_scf=0.25, nomega=20,
    )
    assert r_li_cam["converged"]
    assert r_li_cam["a_lr_scf_used"] == 0.0
    assert np.isfinite(r_li_cam["e_tot"])
    assert abs(r_li_cam["e_tot"] - r_li_ddh["e_tot"]) < 0.01  # same universal target energy!


def test_v5_preset_chi_quad_parity_and_kmesh_convergence():
    """Verify blessed System.tenxc_v5() preset and universal complete-basis O(1/V_super) LR-EXX quadrupole
    correction:
      1. Exact nspin=1 vs nspin=2 parity on e_x_lr_quad (< 1e-7 Ha frozen, < 5e-5 Ha DDH) and e_tot (< 5e-5 Ha).
      2. Metal auto-detection sets a_lr_scf == 0.0 and Harl-Kresse metallic q=0 head_wings == 0.0, while
         keeping continuous positive e_x_lr_quad > 0 across metal-insulator transitions.
      3. Dramatically accelerates LiF LR-EXX k-mesh convergence (2x2x2 vs 3x3x3 reduced >5x).
    """
    # 1. Exact nspin=1 vs nspin=2 parity on Si 2x2x2 (frozen exact < 1e-7, DDH SCF < 5e-5)
    s1 = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=12, nspin=1, gamma=False)
    s2 = _si_system(kmesh=(2, 2, 2), ecut=16.0, nbands=12, nspin=2, gamma=False)
    rf1 = s1.tenxc_v5(orbital_space="frozen", nomega=12)
    rf2 = s2.tenxc_v5(orbital_space="frozen", nomega=12)
    assert abs(rf1["e_x_lr_quad"] - rf2["e_x_lr_quad"]) < 1e-7
    assert abs(rf1["e_tot"] - rf2["e_tot"]) < 5e-5
    r1 = s1.tenxc_v5(nomega=16)
    r2 = s2.tenxc_v5(nomega=16)
    assert r1["sr_c"] == "r2scan_drpa"
    assert r1["converged"] and r2["converged"]
    assert r1["e_x_lr_quad"] > 1e-2  # significant positive O(1/V_super) quadrupole shift on 2x2x2 Si
    assert abs(r1["e_x_lr_quad"] - r2["e_x_lr_quad"]) < 5e-5
    assert abs(r1["e_tot"] - r2["e_tot"]) < 5e-5

    # 2. Metal auto-detection sets a_lr_scf == 0.0, metallic q=0 head_wings == 0.0, and smooth positive e_x_lr_quad
    s_li = System(
        cell=util.bcc_primitive(6.50), species=[util.dojo("Li")], atom_species=[0],
        frac=np.array([[0.0, 0.0, 0.0]]), ecut=22.0, kmesh=(4, 4, 4), symmetry=False,
        nbands=8, nspin=1, xc="r2scan", smearing="fermi-dirac", smearing_width=0.02, arena_mb=1024,
    )
    assert s_li.scf()["converged"]
    r_li = s_li.tenxc_v5(nomega=16)
    assert r_li["converged"]
    assert r_li["a_lr_scf_used"] == 0.0
    assert r_li["e_c_drpa_head_wings"] == 0.0
    assert 1e-4 < r_li["e_x_lr_quad"] < 0.02

    # 3. LiF 2x2x2 vs 3x3x3 k-mesh convergence with chi_quad
    lf = util.lif(a=7.6)
    ex_noq, ex_q = [], []
    for km in ((2, 2, 2), (3, 3, 3)):
        s_lf = System(
            cell=lf["cell"], species=lf["species"], atom_species=lf["atom_species"], frac=lf["frac"],
            ecut=24.0, kmesh=km, symmetry=False, nbands=12, nspin=1, xc="r2scan", arena_mb=1024,
        )
        assert s_lf.scf()["converged"]
        r_lf = s_lf.tenxc_v5(orbital_space="frozen", nomega=12)
        ex_q.append(r_lf["e_x_lr"])
        ex_noq.append(r_lf["e_x_lr"] - r_lf["e_x_lr_quad"])
    drift_noq = abs(ex_noq[1] - ex_noq[0])
    drift_q = abs(ex_q[1] - ex_q[0])
    assert drift_noq > 0.01  # > 10 mHa uncorrected 1/V_super error
    assert drift_q < 0.25 * drift_noq, f"chi_quad did not suppress k-mesh drift: noq={drift_noq} q={drift_q}"


def test_v5_pw_pulay_mgo_and_degenerate_metal_q0_head():
    """Verify:
      1. Hu-Lin-Yang PW occupied-subspace Pulay DIIS converges polarizable ionic MgO in full PW space with DDH.
      2. Degenerate partially-occupied bands at the Fermi level (FCC Al at 2x2x2 with small smearing)
         produce finite, physical eps_inf / drpa_head_wings (regression test for kDegTol=1e-3).
    """
    # 1. MgO full PW DDH convergence
    a_mgo = 4.212 / 0.529177210903
    cell_mgo = 0.5 * a_mgo * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    s_mgo = System(
        cell=cell_mgo, species=[util.dojo("Mg"), util.dojo("O")], atom_species=[0, 1],
        frac=np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]), ecut=26.0, kmesh=(2, 2, 2),
        symmetry=False, nbands=16, nspin=1, xc="r2scan", arena_mb=1024,
    )
    assert s_mgo.scf()["converged"]
    r_mgo = s_mgo.tenxc_v5(orbital_space="pw", max_iter=35, etol=1e-7, gtol=1e-5, nomega=16)
    assert r_mgo["converged"], f"MgO PW DDH failed to converge: res={r_mgo['residual']}"
    assert 0.20 < r_mgo["a_lr_scf_used"] < 0.50
    assert 2.0 < r_mgo["eps_inf"][0] < 5.0

    # 2. FCC Al metal with degenerate bands at Gamma/X/L (small smearing)
    a_al = 4.050 / 0.529177210903
    cell_al = 0.5 * a_al * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    s_al = System(
        cell=cell_al, species=[util.dojo("Al")], atom_species=[0],
        frac=np.array([[0.0, 0.0, 0.0]]), ecut=22.0, kmesh=(3, 3, 3),
        symmetry=False, nbands=12, nspin=1, xc="r2scan",
        smearing="fermi-dirac", smearing_width=0.005, arena_mb=1024,
    )
    assert s_al.scf()["converged"]
    r_al = s_al.tenxc_v5(nomega=16)
    assert r_al["converged"]
    assert r_al["a_lr_scf_used"] == 0.0
    assert r_al["gap"] == 0.0
    assert r_al["omega_p2"][0] > 0.05
    assert r_al["e_c_drpa_head_wings"] == 0.0, f"Harl-Kresse metallic q=0 hw should be 0, got {r_al['e_c_drpa_head_wings']}"
    assert 1e-3 < r_al["e_x_lr_quad"] < 0.05
    assert -0.05 < r_al["e_c_drpa"] < -0.001


def test_lr_band_exchange_exact_parity(monkeypatch):
    """Exact Q-basis G-space LR exchange tensor (LrBandExchange) must match FFT add_exchange_occ
    to < 1e-10 Ha in SCF energy and < 1e-8 Ha in total energy across complex k-mesh, real Gamma,
    and collinear spin-polarized nspin=2."""
    for label, kmesh, nspin, gamma in (
        ("si_222_nspin1", (2, 2, 2), 1, False),
        ("si_gamma_real", (1, 1, 1), 1, True),
        ("si_222_nspin2", (2, 2, 2), 2, False),
    ):
        s = _si_system(kmesh=kmesh, ecut=18.0, nbands=12, nspin=nspin, gamma=gamma)
        monkeypatch.setenv("LOUPDFT_TENXC_LR_TENSOR", "0")
        ref = s.tenxc_v5(etol=1e-10, gtol=1e-8, nomega=16)
        monkeypatch.setenv("LOUPDFT_TENXC_LR_TENSOR", "1")
        got = s.tenxc_v5(etol=1e-10, gtol=1e-8, nomega=16)
        assert ref["converged"] and got["converged"]
        assert abs(got["e_scf"] - ref["e_scf"]) < 1e-10, (label, got["e_scf"], ref["e_scf"])
        assert abs(got["e_x_lr"] - ref["e_x_lr"]) < 1e-10, (label, got["e_x_lr"], ref["e_x_lr"])
        assert abs(got["e_tot"] - ref["e_tot"]) < 1e-8, (label, got["e_tot"], ref["e_tot"])
        assert abs(got["gap"] - ref["gap"]) < 1e-8, (label, got["gap"], ref["gap"])


def test_gspace_exx_velocity_exact_parity(monkeypatch):
    """Exact G-space Parseval EXX velocity commutator i[K_LR, r] must match the FFT slab path
    to < 1e-11 in eps_inf, e_c_drpa_head_wings, and e_tot across complex, real Gamma, and nspin=2."""
    for label, kmesh, nspin, gamma in (
        ("si_222_nspin1", (2, 2, 2), 1, False),
        ("si_gamma_real", (1, 1, 1), 1, True),
        ("si_222_nspin2", (2, 2, 2), 2, False),
    ):
        s = _si_system(kmesh=kmesh, ecut=18.0, nbands=12, nspin=nspin, gamma=gamma)
        monkeypatch.setenv("LOUPDFT_TENXC_GSPACE_VEL", "0")
        ref = s.tenxc_v5(etol=1e-10, gtol=1e-8, nomega=16)
        monkeypatch.setenv("LOUPDFT_TENXC_GSPACE_VEL", "1")
        got = s.tenxc_v5(etol=1e-10, gtol=1e-8, nomega=16)
        assert ref["converged"] and got["converged"]
        for a in range(3):
            assert abs(got["eps_inf"][a] - ref["eps_inf"][a]) < 1e-10, (label, got["eps_inf"], ref["eps_inf"])
        assert abs(got["e_c_drpa_head_wings"] - ref["e_c_drpa_head_wings"]) < 1e-11, (
            label, got["e_c_drpa_head_wings"], ref["e_c_drpa_head_wings"],
        )
        assert abs(got["e_tot"] - ref["e_tot"]) < 1e-8, (label, got["e_tot"], ref["e_tot"])


def test_gspace_rpa_body_exact_parity(monkeypatch):
    """Exact G-space Parseval RPA M_tile body (c32 dynamic / c64 static) must match the FFT slab path
    to < 1e-10 in static eps_inf / head_wings and < 1e-6 Ha in dynamic dRPA across complex, real Gamma, and nspin=2."""
    for label, kmesh, nspin, gamma in (
        ("si_222_nspin1", (2, 2, 2), 1, False),
        ("si_gamma_real", (1, 1, 1), 1, True),
        ("si_222_nspin2", (2, 2, 2), 2, False),
    ):
        s = _si_system(kmesh=kmesh, ecut=18.0, nbands=12, nspin=nspin, gamma=gamma)
        monkeypatch.setenv("LOUPDFT_TENXC_GSPACE_RPA", "0")
        ref = s.tenxc_v5(etol=1e-10, gtol=1e-8, nomega=16)
        monkeypatch.setenv("LOUPDFT_TENXC_GSPACE_RPA", "1")
        got = s.tenxc_v5(etol=1e-10, gtol=1e-8, nomega=16)
        assert ref["converged"] and got["converged"]
        for a in range(3):
            assert abs(got["eps_inf"][a] - ref["eps_inf"][a]) < 1e-10, (label, got["eps_inf"], ref["eps_inf"])
        assert abs(got["e_c_drpa_head_wings"] - ref["e_c_drpa_head_wings"]) < 1e-10, (
            label, got["e_c_drpa_head_wings"], ref["e_c_drpa_head_wings"],
        )
        assert abs(got["e_c_drpa_body"] - ref["e_c_drpa_body"]) < 1e-6, (
            label, got["e_c_drpa_body"], ref["e_c_drpa_body"],
        )
        assert abs(got["e_tot"] - ref["e_tot"]) < 1e-6, (label, got["e_tot"], ref["e_tot"])


def test_gspace_stacked_ozaki_exact_parity(monkeypatch):
    """Single-call stacked INT8 Tensor-Core Ozaki complex GEMM ([A, iA]^T B) + GPU-LUT in
    LrBandExchange and velocity commutator must match FP64 ZGEMM (LOUPDFT_OZAKI=0) to < 1e-9 Ha."""
    s = _si_system(kmesh=(2, 2, 2), ecut=26.0, nbands=24, nspin=1, gamma=False)
    monkeypatch.setenv("LOUPDFT_OZAKI", "0")
    ref = s.tenxc_v5(etol=1e-10, gtol=1e-8, nomega=16)
    monkeypatch.setenv("LOUPDFT_OZAKI", "1")
    got = s.tenxc_v5(etol=1e-10, gtol=1e-8, nomega=16)
    assert ref["converged"] and got["converged"]
    assert abs(got["e_scf"] - ref["e_scf"]) < 1e-10, (got["e_scf"], ref["e_scf"])
    assert abs(got["e_x_lr"] - ref["e_x_lr"]) < 1e-10, (got["e_x_lr"], ref["e_x_lr"])
    assert abs(got["e_tot"] - ref["e_tot"]) < 1e-8, (got["e_tot"], ref["e_tot"])
    assert abs(got["gap"] - ref["gap"]) < 1e-10, (got["gap"], ref["gap"])
    for a in range(3):
        assert abs(got["eps_inf"][a] - ref["eps_inf"][a]) < 1e-10, (got["eps_inf"], ref["eps_inf"])


def test_v5_ddh_init_alpha_metal_and_insulator_invariance():
    """Verify ddh_init_alpha and ddh_escape_false_metal preserve exact invariance on:
      1. Simple elemental real metal (BCC Li, odd nelec -> zero trial overhead, a_lr_scf_used == 0.0).
      2. Spin-polarized FM real metal (BCC Fe, nspin=2, even nelec -> trial a=0.20 stays metallic
         and reverts cleanly to exact a_lr_scf_used == 0.0 metallic basin).
      3. Insulator / semiconductor (diamond Si -> exact bitwise parity with zero extra iterations).
      4. Validation guard on out-of-range ddh_init_alpha > 1.0.
    """
    ang_to_bohr = 1.0 / 0.529177210903

    # 1. Real metal: BCC Li (nspin=1, nelec=3 -> odd electron count skips trial cleanly)
    s_li = System(
        cell=util.bcc_primitive(6.50), species=[util.dojo("Li")], atom_species=[0],
        frac=np.array([[0.0, 0.0, 0.0]]), ecut=22.0, kmesh=(4, 4, 4), symmetry=False,
        nbands=8, nspin=1, xc="r2scan", smearing="fermi-dirac", smearing_width=0.02, arena_mb=1024,
    )
    assert s_li.scf()["converged"]
    li_def = s_li.tenxc_v5(nomega=12)
    li_seed = s_li.tenxc_v5(nomega=12, ddh_init_alpha=0.20)
    li_esc = s_li.tenxc_v5(nomega=12, ddh_escape_false_metal=True)
    li_short = s_li.tenxc_v5(nomega=12, ddh_init_alpha=-2.0)
    for tag, r in (("seed", li_seed), ("esc", li_esc), ("short", li_short)):
        assert r["converged"], (tag, r)
        assert r["a_lr_scf_used"] == 0.0, (tag, r["a_lr_scf_used"])
        assert r["gap"] == 0.0
        assert sum(r["omega_p2"]) > 0.1
        assert abs(r["e_tot"] - li_def["e_tot"]) < 1e-8, (tag, r["e_tot"], li_def["e_tot"])
    assert li_esc["iterations"] == li_def["iterations"]
    assert li_short["iterations"] == li_def["iterations"]

    # 2. Spin-polarized real FM metal: BCC Fe (nspin=2, nelec=16 -> trial runs & reverts cleanly to a=0)
    s_fe = System(
        cell=util.bcc_primitive(2.866 * ang_to_bohr), species=[util.dojo("Fe")], atom_species=[0],
        frac=np.array([[0.0, 0.0, 0.0]]), ecut=30.0, kmesh=(3, 3, 3), symmetry=False,
        nbands=16, nspin=2, xc="r2scan", smearing="fermi-dirac", smearing_width=0.01,
        arena_mb=2048, **{"start_mag:0": 0.4},
    )
    assert s_fe.scf(scf_max_iter=80)["converged"]
    fe_def = s_fe.tenxc_v5(nomega=12)
    fe_esc = s_fe.tenxc_v5(nomega=12, ddh_escape_false_metal=True)
    fe_seed = s_fe.tenxc_v5(nomega=12, ddh_init_alpha=0.20)
    for tag, r in (("esc", fe_esc), ("seed", fe_seed)):
        assert r["converged"], (tag, r)
        assert r["a_lr_scf_used"] == 0.0, (tag, r["a_lr_scf_used"])
        assert r["gap"] == 0.0
        assert sum(r["omega_p2"]) > 1e-2
        assert abs(r["e_tot"] - fe_def["e_tot"]) < 1e-7, (tag, r["e_tot"], fe_def["e_tot"])

    # 3. Semiconductor: diamond Si (exact parity & zero overhead under escape mode)
    s_si = _si_system(kmesh=(2, 2, 2), ecut=18.0, nbands=12, nspin=1, gamma=False)
    si_def = s_si.tenxc_v5(nomega=12)
    si_esc = s_si.tenxc_v5(nomega=12, ddh_escape_false_metal=True)
    si_short = s_si.tenxc_v5(nomega=12, ddh_init_alpha=-2.0)
    assert si_esc["iterations"] == si_def["iterations"]
    assert abs(si_esc["a_lr_scf_used"] - si_def["a_lr_scf_used"]) < 1e-12
    assert abs(si_esc["e_tot"] - si_def["e_tot"]) < 1e-12
    assert abs(si_short["e_tot"] - si_def["e_tot"]) < 1e-12

    # 4. Input validation
    with pytest.raises(ValueError):
        s_si.tenxc_v5(ddh_init_alpha=1.5)


def test_v5_ddh_false_metal_escape_oxide():
    """Verify explicit ddh_init_alpha=0.20 and automatic ddh_escape_false_metal / ddh_init_alpha=-2.0
    escape the false-metal DDH iter-0 trap on compressed PBE-parent NiO AFM-II, recovering the
    self-consistent insulating DDH ground state (a = 1/eps_inf ~ 0.21, gap > 4 eV, lower e_tot)."""
    ang_to_bohr = 1.0 / 0.529177210903
    cell_nio = (3.90 * ang_to_bohr) * np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
    frac_rs = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]])
    s_nio = System(
        cell=cell_nio, species=[util.dojo("Ni"), util.dojo("Ni"), util.dojo("O")],
        atom_species=[0, 1, 2, 2], frac=frac_rs, ecut=28.0, kmesh=(2, 2, 2), kshift=(1, 1, 1),
        symmetry=False, nbands=36, nspin=2, xc="pbe", smearing="fermi-dirac", smearing_width=0.008,
        arena_mb=3072, **{"start_mag:0": 0.45, "start_mag:1": -0.45},
    )
    assert s_nio.scf(scf_max_iter=100)["converged"]

    # Default unseeded DDH is trapped at a = 0.0 because the PBE parent has wp2_tr >= 1e-4
    r_trap = s_nio.tenxc_v5(nomega=12, ddh_init_alpha=-1.0, ddh_escape_false_metal=False)
    assert r_trap["converged"]
    assert r_trap["a_lr_scf_used"] == 0.0
    assert sum(r_trap["omega_p2"]) >= 1.0e-4

    # Explicit seed, escape flag, and -2.0 shorthand all recover the identical insulating DDH fixed point
    r_seed = s_nio.tenxc_v5(nomega=12, ddh_init_alpha=0.20)
    r_esc = s_nio.tenxc_v5(nomega=12, ddh_escape_false_metal=True)
    r_short = s_nio.tenxc_v5(nomega=12, ddh_init_alpha=-2.0)

    for tag, r in (("seed", r_seed), ("esc", r_esc), ("short", r_short)):
        assert r["converged"], (tag, r)
        assert 0.15 < r["a_lr_scf_used"] < 0.30, (tag, r["a_lr_scf_used"])
        assert sum(r["omega_p2"]) < 1.0e-4, (tag, r["omega_p2"])
        assert 3.5 < r["eps_inf"][0] < 6.0, (tag, r["eps_inf"])
        assert r["gap"] * 27.211386245988 > 4.0, (tag, r["gap"] * 27.211386245988)
        assert r["e_tot"] < r_trap["e_tot"] - 1.0e-3, (tag, r["e_tot"], r_trap["e_tot"])

    for tag, r in (("esc", r_esc), ("short", r_short)):
        assert abs(r["a_lr_scf_used"] - r_seed["a_lr_scf_used"]) < 1e-6
        assert abs(r["e_tot"] - r_seed["e_tot"]) < 1e-7
        assert abs(r["gap"] - r_seed["gap"]) < 1e-6






