"""Finite-difference verification gates for Periodic TenXC v7 analytic nuclear forces and Cauchy stress.

PLAN.md §5.5:
  - Gates EVERY atomic force component (natoms x 3) against fresh central finite-difference totals (< 1e-6 Ha/Bohr).
  - Gates ALL 6 independent strain/stress components (xx, yy, zz, yz, xz, xy, constant basis_cell) against
    fresh central finite-difference totals (< 1e-6 Ha/Bohr^3).
  - Covers displaced insulating Si (PBE and r2SCAN meta-GGA parent), polar SiC, and NLCC MgO across
    dRPA, Iso-PGG, and PGG+UEG, both rSE(inf) and PT2, with and without q->0 head/wings & LR-EXX quadrupole.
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
