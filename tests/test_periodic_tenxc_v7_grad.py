"""Finite-difference verification gates for Periodic TenXC v7/v8 analytic nuclear forces and Cauchy stress.

PLAN.md §5.5 & TenXC v8 Workstream 4C:
  - Gates EVERY atomic force component (natoms x 3) against fresh central finite-difference totals (< 1e-6 Ha/Bohr).
  - Gates ALL 6 independent strain/stress components (xx, yy, zz, yz, xz, xy, constant basis_cell) against
    fresh central finite-difference totals (< 1e-6 Ha/Bohr^3).
  - Covers displaced insulating Si (PBE and r2SCAN meta-GGA parent, multi-k & real_gamma=1), polar SiC,
    NLCC MgO and LiF, and spin-polarized insulating H3 doublet (nspin=2, nocc=[2, 1]) across
    exact-FFT and fixed-grid Bloch-ISDF (dRPA, Iso-PGG, PGG+UEG, Full-PGG, MR-OS-Ring, SEX-1shot,
    rSE(inf) and PT2, with and without q->0 head/wings & LR-EXX quadrupole).
"""

from __future__ import annotations

import numpy as np
import pytest

from loupdft.pyref.ewald import strained
from loupdft.system import System
import util

TIGHT_SCF = dict(scf_etol=1e-13, scf_rtol=1e-10, scf_max_iter=200)

STRAIN_DIRS = [
    ("xx", np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])),
    ("yy", np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])),
    ("zz", np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])),
    ("yz", np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.5, 0.0]])),
    ("xz", np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])),
    ("xy", np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])),
]


def _distorted_cell(base_cell: np.ndarray) -> np.ndarray:
    """Apply a small triclinic shear so all 6 stress components are nonzero while preserving the gap."""
    shear = np.array([
        [1.000, 0.008, -0.006],
        [0.008, 1.006, 0.005],
        [-0.006, 0.005, 0.996],
    ])
    return np.asarray(base_cell, dtype=float) @ shear.T


def _displaced_si():
    cell = _distorted_cell(util.fcc_primitive(10.26))
    frac = np.array([[0.031, -0.017, 0.023], [0.289, 0.227, 0.278]], dtype=float)
    return dict(cell=cell, species=[util.upf("Si")], atom_species=[0, 0], frac=frac)


def _displaced_sic():
    cell = _distorted_cell(util.fcc_primitive(8.24))
    frac = np.array([[0.021, -0.013, 0.019], [0.283, 0.229, 0.275]], dtype=float)
    return dict(cell=cell, species=[util.dojo("Si"), util.dojo("C")], atom_species=[0, 1], frac=frac)


def _displaced_mgo():
    cell = _distorted_cell(util.fcc_primitive(7.96))
    frac = np.array([[0.019, -0.011, 0.017], [0.534, 0.477, 0.525]], dtype=float)
    return dict(cell=cell, species=[util.dojo("Mg"), util.dojo("O")], atom_species=[0, 1], frac=frac)


def _displaced_lif_nlcc():
    cell = _distorted_cell(util.fcc_primitive(7.61))
    frac = np.array([[0.019, -0.011, 0.017], [0.534, 0.477, 0.525]], dtype=float)
    return dict(cell=cell, species=[util.upf("Li"), util.upf("F")], atom_species=[0, 1], frac=frac)


def _eval_energy(st, *, xc, ecut, nbands, kmesh, v7_kw, basis_cell=None) -> float:
    with System(
        ecut=ecut,
        kmesh=kmesh,
        symmetry=False,
        xc=xc,
        nbands=nbands,
        precision="double",
        real_gamma=0,
        basis_cell=basis_cell,
        arena_mb=1024,
        **st,
    ) as s:
        r = s.scf(**TIGHT_SCF)
        assert r["converged"]
        res = s.tenxc_v7(sex_mode="frozen", mr_mode="none", use_isdf_pi="fft", polish_bands=True, **v7_kw)
        assert res["converged"]
        return float(res["e_tot"])


def _eval_grad(st, *, xc, ecut, nbands, kmesh, v7_kw):
    with System(
        ecut=ecut,
        kmesh=kmesh,
        symmetry=False,
        xc=xc,
        nbands=nbands,
        precision="double",
        real_gamma=0,
        arena_mb=1024,
        **st,
    ) as s:
        r = s.scf(**TIGHT_SCF)
        assert r["converged"]
        ks_fs = s.forces_and_stress()
        g = s.tenxc_v7_forces_and_stress(
            sex_mode="frozen", mr_mode="none", use_isdf_pi="fft", **v7_kw
        )
        g["volume"] = s.get_d("volume")
        g["ks_forces"] = ks_fs["forces"]
        g["ks_stress"] = ks_fs["stress"]
        return g


@pytest.mark.parametrize(
    "case_name,make_st,xc,ecut,nbands,kmesh,v7_kw",
    [
        (
            "si_pbe_drpa_body",
            _displaced_si,
            "pbe",
            12.0,
            10,
            (2, 2, 2),
            dict(lr_mode="drpa", rse_mode="resum", a_sr=0.25, nomega=8,
                 include_head_wings=False, include_exx_quadrupole=False),
        ),
        (
            "si_pbe_pggueg_hw_quad",
            _displaced_si,
            "pbe",
            12.0,
            10,
            (2, 2, 2),
            dict(lr_mode="pgg_ueg", rse_mode="resum", a_sr=0.25, nomega=8,
                 include_head_wings=True, include_exx_quadrupole=True),
        ),
        (
            "si_r2scan_isopgg_pt2_hw_quad",
            _displaced_si,
            "r2scan",
            12.0,
            12,
            (2, 2, 2),
            dict(lr_mode="iso_pgg", rse_mode="pt2", a_sr=0.0, nomega=8,
                 include_head_wings=True, include_exx_quadrupole=True),
        ),
        (
            "sic_r2scan_pggueg_hw_quad",
            _displaced_sic,
            "r2scan",
            14.0,
            10,
            (2, 2, 2),
            dict(lr_mode="pgg_ueg", rse_mode="resum", a_sr=0.25, nomega=8,
                 include_head_wings=True, include_exx_quadrupole=True),
        ),
        (
            "mgo_pbe_pggueg_hw_quad",
            _displaced_mgo,
            "pbe",
            28.0,
            12,
            (2, 2, 2),
            dict(lr_mode="pgg_ueg", rse_mode="resum", a_sr=0.25, nomega=8,
                 include_head_wings=True, include_exx_quadrupole=True),
        ),
        (
            "lif_nlcc_pbe_pggueg_hw_quad",
            _displaced_lif_nlcc,
            "pbe",
            28.0,
            10,
            (2, 2, 2),
            dict(lr_mode="pgg_ueg", rse_mode="resum", a_sr=0.25, nomega=8,
                 include_head_wings=True, include_exx_quadrupole=True),
        ),
    ],
)
def test_periodic_tenxc_v7_all_forces_and_all_six_strains(
    monkeypatch, case_name, make_st, xc, ecut, nbands, kmesh, v7_kw
):
    """Gate EVERY atomic force component and ALL 6 independent strain/stress components vs central FD (< 1e-6)."""
    monkeypatch.setenv("LOUPDFT_V7_F32", "0")
    st = make_st()
    g = _eval_grad(st, xc=xc, ecut=ecut, nbands=nbands, kmesh=kmesh, v7_kw=v7_kw)

    f_ana = g["forces"]
    sig_ana = g["stress"]
    vol = g["volume"]
    assert f_ana.shape == (len(st["atom_species"]), 3)
    assert sig_ana.shape == (3, 3)
    assert np.abs(sig_ana - sig_ana.T).max() < 1e-13
    assert g["sternheimer_res"] < 1e-9
    assert g["dfpt_res"] < 1e-9

    # Confirm TenXC derivatives materially differ from parent KS derivatives (PLAN.md §5.5)
    assert np.abs(f_ana - g["ks_forces"]).max() > 1e-4
    assert np.abs(sig_ana - g["ks_stress"]).max() > 1e-5

    # 1. Gate EVERY atomic force component (natoms x 3) against fresh central FD
    inv_cell = np.linalg.inv(st["cell"])
    h_r = 2.0e-4
    f_fd = np.zeros_like(f_ana)
    for ia in range(f_ana.shape[0]):
        for ic in range(3):
            disp = np.zeros_like(f_ana)
            disp[ia, ic] = 1.0
            plus = dict(st, frac=st["frac"] + h_r * (disp @ inv_cell))
            minus = dict(st, frac=st["frac"] - h_r * (disp @ inv_cell))
            ep = _eval_energy(plus, xc=xc, ecut=ecut, nbands=nbands, kmesh=kmesh, v7_kw=v7_kw)
            em = _eval_energy(minus, xc=xc, ecut=ecut, nbands=nbands, kmesh=kmesh, v7_kw=v7_kw)
            f_fd[ia, ic] = -(ep - em) / (2.0 * h_r)

    max_f_err = float(np.abs(f_ana - f_fd).max())
    assert max_f_err < 1.0e-6, f"{case_name}: max force err={max_f_err:.3e}\nana={f_ana}\nfd={f_fd}"

    # 2. Gate ALL 6 independent strain/stress components at constant basis_cell against fresh central FD
    h_eps = 2.0e-4
    s_errs = {}
    for label, emat in STRAIN_DIRS:
        plus = dict(st, cell=strained(st["cell"], h_eps * emat))
        minus = dict(st, cell=strained(st["cell"], -h_eps * emat))
        ep = _eval_energy(
            plus, xc=xc, ecut=ecut, nbands=nbands, kmesh=kmesh, v7_kw=v7_kw, basis_cell=st["cell"]
        )
        em = _eval_energy(
            minus, xc=xc, ecut=ecut, nbands=nbands, kmesh=kmesh, v7_kw=v7_kw, basis_cell=st["cell"]
        )
        # dE/dh = sum_ab (dE/d eps_ab) emat_ab = -vol * sum_ab sig_ab emat_ab
        s_fd = -(ep - em) / (2.0 * h_eps * vol)
        s_an = float(np.sum(sig_ana * emat))
        s_errs[label] = abs(s_an - s_fd)

    max_s_err = max(s_errs.values())
    print(
        f"\n[FD-GATE] {case_name:30s} | max_F_err={max_f_err:.3e} Ha/Bohr | "
        f"max_S_err={max_s_err:.3e} Ha/Bohr^3 | "
        f"stern_res={g['sternheimer_res']:.2e} | dfpt_res={g['dfpt_res']:.2e} | "
        f"|dF_ks|={np.abs(f_ana - g['ks_forces']).max():.3e} | "
        f"|dS_ks|={np.abs(sig_ana - g['ks_stress']).max():.3e}",
        flush=True,
    )
    assert max_s_err < 1.0e-6, f"{case_name}: max stress err={max_s_err:.3e}, per_comp={s_errs}"


def _displaced_h3_doublet():
    """H2 dimer + displaced H atom in a triclinic box: strictly insulating UKS doublet (nocc=[2, 1])."""
    cell = _distorted_cell(np.diag([7.4, 7.8, 8.2]))
    frac = np.array(
        [
            [0.15, 0.18, 0.21],
            [0.33, 0.21, 0.24],
            [0.64, 0.67, 0.61],
        ],
        dtype=float,
    )
    return dict(
        cell=cell,
        species=[util.upf("H")],
        atom_species=[0, 0, 0],
        frac=frac,
        nspin=2,
        fixed_moment=1.0,
        **{"start_mag:0": 0.35},
    )


def _eval_v8_energy(
    st, *, xc, ecut, nbands, kmesh, real_gamma, v7_kw, basis_cell=None, fixed_isdf_idx=None
) -> float:
    kw = dict(v7_kw)
    if fixed_isdf_idx is not None:
        kw["fixed_isdf_idx"] = fixed_isdf_idx
    with System(
        ecut=ecut,
        kmesh=kmesh,
        symmetry=False,
        xc=xc,
        nbands=nbands,
        precision="double",
        real_gamma=real_gamma,
        basis_cell=basis_cell,
        arena_mb=1536,
        **st,
    ) as s:
        r = s.scf(**TIGHT_SCF)
        assert r["converged"], f"SCF failed to converge: {r}"
        res = s.tenxc_v7(polish_bands=True, **kw)
        assert res["converged"], f"tenxc_v7 failed: {res}"
        return float(res["e_tot"])


def _eval_v8_grad(st, *, xc, ecut, nbands, kmesh, real_gamma, v7_kw, fixed_isdf_idx=None):
    kw = dict(v7_kw)
    if fixed_isdf_idx is not None:
        kw["fixed_isdf_idx"] = fixed_isdf_idx
    with System(
        ecut=ecut,
        kmesh=kmesh,
        symmetry=False,
        xc=xc,
        nbands=nbands,
        precision="double",
        real_gamma=real_gamma,
        arena_mb=1536,
        **st,
    ) as s:
        r = s.scf(**TIGHT_SCF)
        assert r["converged"], f"SCF failed to converge: {r}"
        ks_fs = s.forces_and_stress()
        g = s.tenxc_v7_forces_and_stress(**kw)
        g["volume"] = s.get_d("volume")
        g["ks_forces"] = ks_fs["forces"]
        g["ks_stress"] = ks_fs["stress"]
        return g


@pytest.mark.parametrize(
    "case_name,v7_kw",
    [
        (
            "exact_fft_frozen_pggueg_hw",
            dict(
                sex_mode="frozen",
                mr_mode="none",
                lr_mode="pgg_ueg",
                rse_mode="resum",
                use_isdf_pi="fft",
                a_sr=0.25,
                nomega=6,
                include_head_wings=True,
                include_exx_quadrupole=True,
            ),
        ),
        (
            "isdf_1shot_fullpgg_ring_hw",
            dict(
                sex_mode="1shot",
                mr_mode="ring",
                lr_mode="full_pgg",
                rse_mode="resum",
                use_isdf_pi="isdf",
                n_mu=48,
                a_sr=0.0,
                omega_x=0.45,
                nomega=6,
                include_head_wings=True,
                include_exx_quadrupole=True,
            ),
        ),
    ],
)
def test_periodic_tenxc_v8_rks_vs_uks_grad_parity(monkeypatch, case_name, v7_kw):
    """Closed-shell nspin=1 and nspin=2 (fixed_moment=0) must agree on energy, forces, and stress."""
    monkeypatch.setenv("LOUPDFT_V7_F32", "0")
    st_rks = _displaced_si()
    st_uks = dict(st_rks, nspin=2, fixed_moment=0.0)

    g_rks = _eval_v8_grad(
        st_rks, xc="r2scan", ecut=12.0, nbands=10, kmesh=(2, 2, 2), real_gamma=0, v7_kw=v7_kw
    )
    idx = g_rks.get("isdf_idx", None)
    if idx is not None and len(idx) == 0:
        idx = None
    g_uks = _eval_v8_grad(
        st_uks,
        xc="r2scan",
        ecut=12.0,
        nbands=10,
        kmesh=(2, 2, 2),
        real_gamma=0,
        v7_kw=v7_kw,
        fixed_isdf_idx=idx,
    )

    assert g_rks["sternheimer_res"] < 1e-9
    assert g_rks["dfpt_res"] < 1e-9
    assert g_uks["sternheimer_res"] < 1e-9
    assert g_uks["dfpt_res"] < 1e-9
    if idx is not None:
        assert np.array_equal(g_uks["isdf_idx"], idx)

    de = abs(g_rks["e_tot"] - g_uks["e_tot"])
    df = float(np.abs(g_rks["forces"] - g_uks["forces"]).max())
    ds = float(np.abs(g_rks["stress"] - g_uks["stress"]).max())
    assert de < 1e-10, f"{case_name}: RKS vs UKS energy mismatch {de:.3e}"
    assert df < 1e-9, f"{case_name}: RKS vs UKS force mismatch {df:.3e}"
    assert ds < 1e-9, f"{case_name}: RKS vs UKS stress mismatch {ds:.3e}"


@pytest.mark.parametrize(
    "case_name,make_st,xc,ecut,nbands,kmesh,real_gamma,h_r,h_eps,v7_kw",
    [
        (
            "si_pbe_1shot_fullpgg_ring_hw",
            _displaced_si,
            "pbe",
            12.0,
            10,
            (2, 2, 2),
            0,
            2.0e-4,
            2.0e-4,
            dict(
                sex_mode="1shot",
                mr_mode="ring",
                lr_mode="full_pgg",
                rse_mode="resum",
                use_isdf_pi="isdf",
                n_mu=48,
                a_sr=0.0,
                omega_x=0.45,
                nomega=6,
                include_head_wings=True,
                include_exx_quadrupole=True,
            ),
        ),
        (
            "si_r2scan_1shot_fullpgg_ring_asr25_ox50",
            _displaced_si,
            "r2scan",
            12.0,
            12,
            (2, 2, 2),
            0,
            2.0e-4,
            1.0e-4,
            dict(
                sex_mode="1shot",
                mr_mode="ring",
                lr_mode="full_pgg",
                rse_mode="resum",
                use_isdf_pi="isdf",
                n_mu=48,
                a_sr=0.25,
                omega_x=0.50,
                nomega=6,
                include_head_wings=True,
                include_exx_quadrupole=True,
            ),
        ),
        (
            "si_gamma_real_r2scan_1shot_fullpgg_ring",
            _displaced_si,
            "r2scan",
            12.0,
            11,
            (1, 1, 1),
            1,
            5.0e-5,
            1.0e-4,
            dict(
                sex_mode="1shot",
                mr_mode="ring",
                lr_mode="full_pgg",
                rse_mode="resum",
                use_isdf_pi="isdf",
                n_mu=48,
                a_sr=0.0,
                omega_x=0.45,
                nomega=6,
                include_head_wings=True,
                include_exx_quadrupole=True,
            ),
        ),
        (
            "lif_nlcc_r2scan_1shot_fullpgg_ring_hw",
            _displaced_lif_nlcc,
            "r2scan",
            24.0,
            10,
            (2, 2, 2),
            0,
            2.0e-4,
            2.0e-4,
            dict(
                sex_mode="1shot",
                mr_mode="ring",
                lr_mode="full_pgg",
                rse_mode="resum",
                use_isdf_pi="isdf",
                n_mu=48,
                a_sr=0.0,
                omega_x=0.45,
                nomega=6,
                include_head_wings=True,
                include_exx_quadrupole=True,
            ),
        ),
        (
            "h3_uks_r2scan_fft_pggueg_hw",
            _displaced_h3_doublet,
            "r2scan",
            14.0,
            8,
            (2, 2, 2),
            0,
            2.0e-4,
            2.0e-4,
            dict(
                sex_mode="frozen",
                mr_mode="none",
                lr_mode="pgg_ueg",
                rse_mode="resum",
                use_isdf_pi="fft",
                a_sr=0.25,
                nomega=6,
                include_head_wings=True,
                include_exx_quadrupole=True,
            ),
        ),
        (
            "h3_uks_r2scan_1shot_fullpgg_ring_hw",
            _displaced_h3_doublet,
            "r2scan",
            14.0,
            8,
            (2, 2, 2),
            0,
            2.0e-4,
            2.0e-4,
            dict(
                sex_mode="1shot",
                mr_mode="ring",
                lr_mode="full_pgg",
                rse_mode="resum",
                use_isdf_pi="isdf",
                n_mu=40,
                a_sr=0.25,
                omega_x=0.45,
                nomega=6,
                include_head_wings=True,
                include_exx_quadrupole=True,
            ),
        ),
    ],
)
def test_periodic_tenxc_v8_production_forces_and_stress_fd(
    monkeypatch, case_name, make_st, xc, ecut, nbands, kmesh, real_gamma, h_r, h_eps, v7_kw
):
    """Gate v8 production analytic forces & 6-component Cauchy stress (UKS, ISDF, Full-PGG, Ring, SEX-1shot)."""
    monkeypatch.setenv("LOUPDFT_V7_F32", "0")
    st = make_st()
    g = _eval_v8_grad(
        st, xc=xc, ecut=ecut, nbands=nbands, kmesh=kmesh, real_gamma=real_gamma, v7_kw=v7_kw
    )

    f_ana = g["forces"]
    sig_ana = g["stress"]
    vol = g["volume"]
    idx = g.get("isdf_idx", None)
    if idx is not None and len(idx) == 0:
        idx = None
    if v7_kw.get("use_isdf_pi") == "isdf" or v7_kw.get("mr_mode") == "ring":
        assert idx is not None and len(idx) > 0

    assert f_ana.shape == (len(st["atom_species"]), 3)
    assert sig_ana.shape == (3, 3)
    assert np.abs(sig_ana - sig_ana.T).max() < 1e-13
    assert g["sternheimer_res"] < 1e-9
    assert g["dfpt_res"] < 1e-9
    assert np.abs(f_ana - g["ks_forces"]).max() > 1e-4
    assert np.abs(sig_ana - g["ks_stress"]).max() > 1e-6

    inv_cell = np.linalg.inv(st["cell"])
    f_fd = np.zeros_like(f_ana)
    for ia in range(f_ana.shape[0]):
        for ic in range(3):
            disp = np.zeros_like(f_ana)
            disp[ia, ic] = 1.0
            plus = dict(st, frac=st["frac"] + h_r * (disp @ inv_cell))
            minus = dict(st, frac=st["frac"] - h_r * (disp @ inv_cell))
            ep = _eval_v8_energy(
                plus,
                xc=xc,
                ecut=ecut,
                nbands=nbands,
                kmesh=kmesh,
                real_gamma=real_gamma,
                v7_kw=v7_kw,
                fixed_isdf_idx=idx,
            )
            em = _eval_v8_energy(
                minus,
                xc=xc,
                ecut=ecut,
                nbands=nbands,
                kmesh=kmesh,
                real_gamma=real_gamma,
                v7_kw=v7_kw,
                fixed_isdf_idx=idx,
            )
            f_fd[ia, ic] = -(ep - em) / (2.0 * h_r)

    max_f_err = float(np.abs(f_ana - f_fd).max())
    assert max_f_err < 1.0e-6, f"{case_name}: max force err={max_f_err:.3e}\nana={f_ana}\nfd={f_fd}"

    s_errs = {}
    for label, emat in STRAIN_DIRS:
        plus = dict(st, cell=strained(st["cell"], h_eps * emat))
        minus = dict(st, cell=strained(st["cell"], -h_eps * emat))
        ep = _eval_v8_energy(
            plus,
            xc=xc,
            ecut=ecut,
            nbands=nbands,
            kmesh=kmesh,
            real_gamma=real_gamma,
            v7_kw=v7_kw,
            basis_cell=st["cell"],
            fixed_isdf_idx=idx,
        )
        em = _eval_v8_energy(
            minus,
            xc=xc,
            ecut=ecut,
            nbands=nbands,
            kmesh=kmesh,
            real_gamma=real_gamma,
            v7_kw=v7_kw,
            basis_cell=st["cell"],
            fixed_isdf_idx=idx,
        )
        s_fd = -(ep - em) / (2.0 * h_eps * vol)
        s_an = float(np.sum(sig_ana * emat))
        s_errs[label] = abs(s_an - s_fd)

    max_s_err = max(s_errs.values())
    print(
        f"\n[FD-GATE-v8] {case_name:36s} | max_F_err={max_f_err:.3e} Ha/Bohr | "
        f"max_S_err={max_s_err:.3e} Ha/Bohr^3 | "
        f"stern_res={g['sternheimer_res']:.2e} | dfpt_res={g['dfpt_res']:.2e}",
        flush=True,
    )
    assert max_s_err < 1.0e-6, f"{case_name}: max stress err={max_s_err:.3e}, per_comp={s_errs}"
