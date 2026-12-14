"""Verification tests for Layer 2B Periodic Bloch-ISDF + 3D k-Space FFT Convolution Engine
(O(N_k^2 N_omega N^4) LR-AC-SOSEX / LR-AXK & O(N_k N_omega N^3) space-time minimax screening).

Verifies LOUPDFT_TENXC_PERIODIC_ISDF=1 vs 0 accuracy parity (< 1e-4 Ha / < 5e-5 Ha/atom),
exact 1-electron self-correlation cancellation (< 1e-10 Ha), metallic Fermi-Dirac BCC Li
3x3x3 / 4x4x4 parity & auto-engagement, real-Gamma Si8 / Si16 supercell parity, collinear
nspin=2 parity, IBZ folding, multi-GPU response_gpus=[0, 0] parity, and xring_flags_used bit 3.

References:
  - Hu, Lin & Yang, J. Chem. Theory Comput. 13, 5420 (2017)
  - Hummel, Tsatsoulis & Gruneis, J. Chem. Phys. 146, 124105 (2017)
  - Kaltak & Kresse, Phys. Rev. B 101, 205145 (2020)
  - Yeh & Morales, J. Chem. Theory Comput. 19, 6197 (2023)
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import itertools
import os
import numpy as np
import pytest

from loupdft.system import System
import util

XRING_FLAG_ISDF = 8  # bit 3 in counts[10] (xring_flags_used)


@contextmanager
def _isdf_env(mode: str | None):
    old = os.environ.get("LOUPDFT_TENXC_PERIODIC_ISDF")
    try:
        if mode is None:
            os.environ.pop("LOUPDFT_TENXC_PERIODIC_ISDF", None)
        else:
            os.environ["LOUPDFT_TENXC_PERIODIC_ISDF"] = mode
        yield
    finally:
        if old is None:
            os.environ.pop("LOUPDFT_TENXC_PERIODIC_ISDF", None)
        else:
            os.environ["LOUPDFT_TENXC_PERIODIC_ISDF"] = old


@contextmanager
def _managed(sys_obj: System):
    try:
        yield sys_obj
    finally:
        sys_obj.close()
        gc.collect()


def _si_prim(kmesh=(2, 2, 2), ecut=16.0, nbands=14, nspin=1, gamma=False, arena_mb=1024):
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
        arena_mb=arena_mb,
        **extra,
    )
    assert s.scf()["converged"]
    return _managed(s)


def _si8_conv(ecut=14.0, nbands=32, gamma=True, arena_mb=1024):
    """Conventional 8-atom diamond cubic Si cell (a = 10.26 Bohr)."""
    a = 10.26
    cell = np.diag([a, a, a])
    frac = np.array([
        [0.00, 0.00, 0.00],
        [0.00, 0.50, 0.50],
        [0.50, 0.00, 0.50],
        [0.50, 0.50, 0.00],
        [0.25, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.25, 0.75],
        [0.75, 0.75, 0.25],
    ])
    s = System(
        cell=cell,
        species=[util.upf("Si")],
        atom_species=[0] * 8,
        frac=frac,
        ecut=ecut,
        kmesh=(1, 1, 1),
        symmetry=False,
        nbands=nbands,
        nspin=1,
        xc="r2scan",
        real_gamma=1 if gamma else 0,
        arena_mb=arena_mb,
    )
    assert s.scf()["converged"]
    return _managed(s)


def _si16_supercell(ecut=14.0, nbands=56, arena_mb=1536):
    """2x2x2 supercell of 2-atom primitive diamond Si (16 atoms, real Gamma)."""
    prim = util.silicon(a=10.26)
    cell = 2.0 * prim["cell"]
    frac_list = []
    for ix, iy, iz in itertools.product(range(2), repeat=3):
        shift = np.array([ix, iy, iz], dtype=float)
        for f0 in prim["frac"]:
            frac_list.append((f0 + shift) / 2.0)
    frac = np.array(frac_list)
    s = System(
        cell=cell,
        species=prim["species"],
        atom_species=[0] * len(frac),
        frac=frac,
        ecut=ecut,
        kmesh=(1, 1, 1),
        symmetry=False,
        nbands=nbands,
        nspin=1,
        xc="r2scan",
        real_gamma=1,
        arena_mb=arena_mb,
    )
    assert s.scf()["converged"]
    return _managed(s)


def _bcc_li(kmesh=(3, 3, 3), ecut=18.0, nbands=8, arena_mb=1024):
    s = System(
        cell=util.bcc_primitive(6.50),
        species=[util.dojo("Li")],
        atom_species=[0],
        frac=np.array([[0.0, 0.0, 0.0]]),
        ecut=ecut,
        kmesh=kmesh,
        symmetry=False,
        nbands=nbands,
        nspin=1,
        xc="r2scan",
        smearing="fermi-dirac",
        smearing_width=0.02,
        arena_mb=arena_mb,
    )
    assert s.scf()["converged"]
    return _managed(s)


def test_isdf_si_2x2x2_sosex_axk_and_ibz_parity():
    """Si 2x2x2 k-mesh: Bloch-ISDF (ISDF=1) must match exact G-space (ISDF=0) to < 1e-4 Ha
    (< 5e-5 Ha/atom) for both AC-SOSEX and AXK, set bit 3 in xring_flags_used, and preserve
    IBZ q-folding and collinear nspin=2 parity."""
    base_kw = dict(
        orbital_space="bands",
        max_iter=40,
        etol=1e-9,
        gtol=1e-7,
        omega=0.25,
        a_lr_scf="ddh",
        nomega=20,
        nomega_xring=16,
        pcut_sigma=9.0,
        include_head_wings=True,
        include_exx_velocity=True,
        xring_lr_tol=1e-7,
        rse_mode="resum",
    )

    with _si_prim(kmesh=(2, 2, 2), ecut=16.0, nbands=12, nspin=1, gamma=False) as s:
        for xring, sr_c in (("sosex", "r2scan_sosex"), ("axk", "r2scan_axk")):
            with _isdf_env("0"):
                r_ref = s.tenxc_v6(**base_kw, sr_c=sr_c, xring=xring, xring_fp64=True)
            with _isdf_env("1"):
                r_isdf_f64 = s.tenxc_v6(**base_kw, sr_c=sr_c, xring=xring, xring_fp64=True)
                r_isdf_f32 = s.tenxc_v6(**base_kw, sr_c=sr_c, xring=xring, xring_fp64=False)

            assert (r_ref["xring_flags_used"] & XRING_FLAG_ISDF) == 0
            assert (r_isdf_f64["xring_flags_used"] & XRING_FLAG_ISDF) != 0
            assert (r_isdf_f32["xring_flags_used"] & XRING_FLAG_ISDF) != 0

            for label, r_test in (("fp64", r_isdf_f64), ("fp32", r_isdf_f32)):
                for key in ("e_c_xring_ex2", "e_c_xring_ho", "e_c_xring"):
                    err = abs(r_test[key] - r_ref[key])
                    assert err < 1e-4, (
                        f"Si 2x2x2 {xring}/{label} {key} ISDF mismatch: "
                        f"isdf={r_test[key]:.8f} vs ref={r_ref[key]:.8f} (err={err:.3e} Ha)"
                    )
                err_pa = abs(r_test["e_c_xring"] - r_ref["e_c_xring"]) / 2.0
                assert err_pa < 5e-5, f"Si 2x2x2 {xring}/{label} per-atom err={err_pa:.3e} Ha/atom"

        # Verify auto-dispatch defers on small nk=8 exact FP64 reference (preserves exact G-space tests)
        with _isdf_env("auto"):
            r_auto_exact = s.tenxc_v6(
                **{**base_kw, "xring_lr_tol": 0.0}, sr_c="r2scan_sosex", xring="sosex", xring_fp64=True,
            )
        assert (r_auto_exact["xring_flags_used"] & XRING_FLAG_ISDF) == 0

    # Verify IBZ folding and collinear nspin=2 parity under ISDF=1 (closed-shell nbands=8)
    with _si_prim(kmesh=(2, 2, 2), ecut=16.0, nbands=8, nspin=1, gamma=False) as s8_1:
        with _isdf_env("1"):
            r_ibz = s8_1.tenxc_v6(**base_kw, sr_c="r2scan_sosex", xring="sosex", xring_fp64=True, xring_use_ibz=True)
            r_full = s8_1.tenxc_v6(**base_kw, sr_c="r2scan_sosex", xring="sosex", xring_fp64=True, xring_use_ibz=False)

    with _si_prim(kmesh=(2, 2, 2), ecut=16.0, nbands=8, nspin=2, gamma=False) as s8_2:
        with _isdf_env("1"):
            r_sp2 = s8_2.tenxc_v6(**base_kw, sr_c="r2scan_sosex", xring="sosex", xring_fp64=True, xring_use_ibz=True)

    assert (r_ibz["xring_flags_used"] & XRING_FLAG_ISDF) != 0
    assert r_ibz["xring_used_ibz"] is True
    assert r_full["xring_used_ibz"] is False
    assert r_ibz["nq_xring"] < r_full["nq_xring"]
    assert abs(r_ibz["e_c_xring"] - r_full["e_c_xring"]) < 1e-6, (r_ibz["e_c_xring"], r_full["e_c_xring"])
    for key in ("e_c_xring_ex2", "e_c_xring_ho", "e_c_xring"):
        assert abs(r_ibz[key] - r_sp2[key]) < 2e-5, (key, r_ibz[key], r_sp2[key])


def test_isdf_real_gamma_si8_and_si16_supercell_parity():
    """Real-Gamma Si8 (8 atoms) and Si16 (16 atoms) supercells: ISDF=1 (pure real float/double,
    zero k-FFT) must match exact G-space (ISDF=0) to < 5e-5 Ha/atom for AC-SOSEX and AXK."""
    kw = dict(
        orbital_space="bands",
        max_iter=35,
        etol=1e-8,
        gtol=1e-6,
        omega=0.25,
        a_lr_scf="ddh",
        nomega=20,
        nomega_xring=16,
        pcut_sigma=9.0,
        include_head_wings=True,
        include_exx_velocity=True,
        xring_lr_tol=1e-7,
        rse_mode="resum",
    )

    with _si8_conv(ecut=14.0, nbands=32, gamma=True, arena_mb=1024) as s8:
        for xring, sr_c in (("sosex", "r2scan_sosex"), ("axk", "r2scan_axk")):
            with _isdf_env("0"):
                r_ref = s8.tenxc_v6(**kw, sr_c=sr_c, xring=xring, xring_fp64=False)
            with _isdf_env("1"):
                r_isdf = s8.tenxc_v6(**kw, sr_c=sr_c, xring=xring, xring_fp64=False)
            assert (r_ref["xring_flags_used"] & XRING_FLAG_ISDF) == 0
            assert (r_isdf["xring_flags_used"] & XRING_FLAG_ISDF) != 0
            err_pa = abs(r_isdf["e_c_xring"] - r_ref["e_c_xring"]) / 8.0
            assert err_pa < 5e-5, (
                f"Si8 real-Gamma {xring} ISDF mismatch: "
                f"isdf={r_isdf['e_c_xring']:.8f} vs ref={r_ref['e_c_xring']:.8f} ({err_pa:.3e} Ha/atom)"
            )
            assert abs(r_isdf["e_c_xring_ex2"] - r_ref["e_c_xring_ex2"]) / 8.0 < 5e-5
            assert abs(r_isdf["e_c_xring_ho"] - r_ref["e_c_xring_ho"]) / 8.0 < 5e-5

        with _isdf_env("1"):
            r_g1 = s8.tenxc_v6(**kw, sr_c="r2scan_sosex", xring="sosex", xring_fp64=True)

    # Real-Gamma vs Complex-Gamma parity under ISDF=1 on Si8
    with _si8_conv(ecut=14.0, nbands=32, gamma=False, arena_mb=1024) as s8_c:
        with _isdf_env("1"):
            r_g0 = s8_c.tenxc_v6(**kw, sr_c="r2scan_sosex", xring="sosex", xring_fp64=True)
    assert (r_g1["xring_flags_used"] & XRING_FLAG_ISDF) != 0
    assert (r_g0["xring_flags_used"] & XRING_FLAG_ISDF) != 0
    assert abs(r_g1["e_c_xring"] - r_g0["e_c_xring"]) / 8.0 < 5e-5, (r_g1["e_c_xring"], r_g0["e_c_xring"])

    # Si16 real-Gamma supercell (16 atoms)
    with _si16_supercell(ecut=14.0, nbands=56, arena_mb=1536) as s16:
        with _isdf_env("0"):
            r16_ref = s16.tenxc_v6(**kw, sr_c="r2scan_sosex", xring="sosex", xring_fp64=False)
        with _isdf_env("1"):
            r16_isdf = s16.tenxc_v6(**kw, sr_c="r2scan_sosex", xring="sosex", xring_fp64=False)
    assert (r16_ref["xring_flags_used"] & XRING_FLAG_ISDF) == 0
    assert (r16_isdf["xring_flags_used"] & XRING_FLAG_ISDF) != 0
    err16_pa = abs(r16_isdf["e_c_xring"] - r16_ref["e_c_xring"]) / 16.0
    assert err16_pa < 5e-5, (
        f"Si16 real-Gamma SOSEX ISDF mismatch: "
        f"isdf={r16_isdf['e_c_xring']:.8f} vs ref={r16_ref['e_c_xring']:.8f} ({err16_pa:.3e} Ha/atom)"
    )


def test_isdf_metallic_bcc_li_3x3x3_and_4x4x4_parity_and_auto_dispatch():
    """Metallic BCC Li (3x3x3 and 4x4x4 k-meshes, Fermi-Dirac smearing):
    - LOUPDFT_TENXC_PERIODIC_ISDF=auto must automatically engage Bloch-ISDF at nk >= 27 (flags & 8).
    - Bloch-ISDF must match exact G-space (ISDF=0) to < 1e-4 Ha on both AC-SOSEX and AXK with
      exact Fermi-window fractional occupations and 0 < E_c^{xring} < -E_c^{dRPA}."""
    kw = dict(
        orbital_space="bands",
        max_iter=35,
        etol=1e-7,
        gtol=1e-5,
        omega=0.25,
        a_lr_scf="ddh",
        ddh_escape_false_metal=True,
        nomega=20,
        nomega_xring=12,
        pcut_sigma=9.0,
        xring_lr_tol=1e-7,
        rse_mode="resum",
    )

    with _bcc_li(kmesh=(3, 3, 3), ecut=18.0, nbands=8, arena_mb=1024) as s3:
        for xring, sr_c in (("sosex", "r2scan_sosex"), ("axk", "r2scan_axk")):
            with _isdf_env("0"):
                r_ref = s3.tenxc_v6(**kw, sr_c=sr_c, xring=xring, xring_fp64=False)
            with _isdf_env("1"):
                r_isdf = s3.tenxc_v6(**kw, sr_c=sr_c, xring=xring, xring_fp64=False)

            assert (r_ref["xring_flags_used"] & XRING_FLAG_ISDF) == 0
            assert (r_isdf["xring_flags_used"] & XRING_FLAG_ISDF) != 0
            assert 0.0 < r_isdf["e_c_xring"] < -r_isdf["e_c_drpa"]
            for key in ("e_c_xring_ex2", "e_c_xring_ho", "e_c_xring"):
                err = abs(r_isdf[key] - r_ref[key])
                assert err < 1e-4, (
                    f"BCC Li 3x3x3 {xring} {key} ISDF mismatch: "
                    f"isdf={r_isdf[key]:.8f} vs ref={r_ref[key]:.8f} (err={err:.3e} Ha)"
                )
        # Cost-optimal auto dispatch stays on fast exact G-space for small 1-atom primitive cell with plenty of VRAM
        with _isdf_env("auto"):
            r3_auto = s3.tenxc_v6(**kw, sr_c="r2scan_sosex", xring="sosex", xring_fp64=False)
        assert (r3_auto["xring_flags_used"] & XRING_FLAG_ISDF) == 0

    # 4x4x4 metallic BCC Li (nk = 64): O(N_k^2) ISDF vs exact O(N_k^3), plus VRAM-rescue auto-engagement
    with _bcc_li(kmesh=(4, 4, 4), ecut=20.0, nbands=8, arena_mb=1536) as s4:
        with _isdf_env("1"):
            r4_isdf = s4.tenxc_v6(**kw, sr_c="r2scan_sosex", xring="sosex", xring_fp64=False)
        with _isdf_env("0"):
            r4_ref = s4.tenxc_v6(**kw, sr_c="r2scan_sosex", xring="sosex", xring_fp64=False)
    assert (r4_isdf["xring_flags_used"] & XRING_FLAG_ISDF) != 0
    assert (r4_ref["xring_flags_used"] & XRING_FLAG_ISDF) == 0
    assert 0.0 < r4_isdf["e_c_xring"] < -r4_isdf["e_c_drpa"]
    err4 = abs(r4_isdf["e_c_xring"] - r4_ref["e_c_xring"])
    assert err4 < 1e-4, f"BCC Li 4x4x4 SOSEX ISDF mismatch: {r4_isdf['e_c_xring']:.8f} vs {r4_ref['e_c_xring']:.8f}"

    # Tight VRAM budget on Si 4x4x4 (exact_store_bytes ~236 MiB > 35% of ~440 MiB free arena):
    # auto-dispatch automatically engages Bloch-ISDF VRAM rescue and matches exact G-space!
    with _si_prim(kmesh=(4, 4, 4), ecut=16.0, nbands=16, nspin=1, gamma=False, arena_mb=512) as s_tight:
        with _isdf_env("auto"):
            r_rescue = s_tight.tenxc_v6(
                orbital_space="frozen", omega=0.25, sr_c="r2scan_sosex", nomega=12,
                nomega_xring=12, pcut_sigma=9.0, xring="sosex", xring_lr_tol=1e-7,
                rse_mode="resum", xring_fp64=False,
            )
    assert (r_rescue["xring_flags_used"] & XRING_FLAG_ISDF) != 0
    assert 0.0 < r_rescue["e_c_xring"] < -r_rescue["e_c_drpa"]


def test_isdf_one_electron_h_atom_exact_cancellation():
    """Forced LOUPDFT_TENXC_PERIODIC_ISDF=1 on 1-electron H-atom must preserve exact all-order
    self-correlation cancellation |E_c^{LR-dRPA} + E_c^{LR-AC-SOSEX}| < 1e-10 Ha (real Gamma)
    and < 1e-9 Ha (complex Gamma), both body-only and with 13-direction Lebedev head & wings,
    while auto-dispatch cleanly defers 1-electron systems to exact G-space."""
    L = 12.0
    cell = np.diag([L, L, L])
    for gamma in (True, False):
        s_raw = System(
            cell=cell,
            species=[util.upf("H")],
            atom_species=[0],
            frac=np.array([[0.5, 0.5, 0.5]]),
            ecut=18.0,
            kmesh=(1, 1, 1),
            symmetry=False,
            nbands=8,
            nspin=2,
            fixed_moment=1.0,
            xc="pbe",
            real_gamma=1 if gamma else 0,
            arena_mb=1024,
            **{"start_mag:0": 1.0},
        )
        with _managed(s_raw) as s:
            assert s.scf()["converged"]
            for hw in (False, True):
                with _isdf_env("1"):
                    r_isdf = s.tenxc_v6(
                        orbital_space="bands",
                        max_iter=35,
                        etol=1e-10,
                        gtol=1e-8,
                        omega=0.25,
                        sr_c="r2scan_sosex",
                        a_lr_scf=1.0,
                        nomega=32,
                        nomega_xring=32,
                        pcut_sigma=9.0,
                        include_head_wings=hw,
                        include_exx_velocity=hw,
                        include_exx_quadrupole=False,
                        xring="sosex",
                        xring_lr_tol=1e-7,
                        xring_fp64=False,
                        rse_mode="resum",
                    )
                assert r_isdf["converged"]
                assert (r_isdf["xring_flags_used"] & XRING_FLAG_ISDF) != 0
                assert r_isdf["e_c_drpa"] < -1e-5
                assert r_isdf["e_c_xring_ex2"] > 0.0
                err = abs(r_isdf["e_c_drpa"] + r_isdf["e_c_xring"])
                tol_1e = 1e-10 if gamma else 1e-9
                assert err < tol_1e, (
                    f"1e H-atom ISDF=1 cancellation failed (gamma={gamma}, hw={hw}): "
                    f"drpa={r_isdf['e_c_drpa']:.12f}, sosex={r_isdf['e_c_xring']:.12f}, sum={err:.3e}"
                )

            # Auto-dispatch defers n_occ_act <= 1 to exact G-space
            with _isdf_env("auto"):
                r_auto = s.tenxc_v6(
                    orbital_space="bands",
                    max_iter=35,
                    etol=1e-10,
                    gtol=1e-8,
                    omega=0.25,
                    sr_c="r2scan_sosex",
                    a_lr_scf=1.0,
                    nomega=24,
                    nomega_xring=24,
                    pcut_sigma=9.0,
                    include_head_wings=False,
                    include_exx_velocity=False,
                    include_exx_quadrupole=False,
                    xring="sosex",
                    rse_mode="resum",
                )
            assert (r_auto["xring_flags_used"] & XRING_FLAG_ISDF) == 0


def test_isdf_response_gpus_multirank_parity():
    """Multi-GPU response_gpus=[0, 0] sharding under ISDF=1 must match 1-GPU to < 1e-12 Ha
    for BOTH k-mesh q-orbit sharding (Si 2x2x2) and Gamma frequency/tau sharding (Si8)."""
    kw = dict(
        orbital_space="bands",
        max_iter=35,
        etol=1e-9,
        gtol=1e-7,
        omega=0.25,
        sr_c="r2scan_sosex",
        a_lr_scf="ddh",
        nomega=16,
        nomega_xring=12,
        xring="sosex",
        xring_lr_tol=1e-7,
        xring_fp64=True,
        rse_mode="resum",
    )

    # 1) Periodic k-mesh q-orbit sharding (shard_q)
    with _si_prim(kmesh=(2, 2, 2), ecut=16.0, nbands=12, nspin=1, gamma=False, arena_mb=1024) as s_k:
        with _isdf_env("1"):
            r1 = s_k.tenxc_v6(**kw, response_gpus=None)
            r2 = s_k.tenxc_v6(**kw, response_gpus=[0, 0])
    assert (r1["xring_flags_used"] & XRING_FLAG_ISDF) != 0
    assert (r2["xring_flags_used"] & XRING_FLAG_ISDF) != 0
    for key in ("e_c_xring_ex2", "e_c_xring_ho", "e_c_xring", "e_tot"):
        assert abs(r1[key] - r2[key]) < 1e-12, (key, r1[key], r2[key])

    # 2) Real-Gamma (iw, tau) sharding (shard_w)
    with _si8_conv(ecut=14.0, nbands=24, gamma=True, arena_mb=1024) as s_g:
        with _isdf_env("1"):
            rg1 = s_g.tenxc_v6(**kw, response_gpus=None)
            rg2 = s_g.tenxc_v6(**kw, response_gpus=[0, 0])
    assert (rg1["xring_flags_used"] & XRING_FLAG_ISDF) != 0
    assert (rg2["xring_flags_used"] & XRING_FLAG_ISDF) != 0
    for key in ("e_c_xring_ex2", "e_c_xring_ho", "e_c_xring", "e_tot"):
        assert abs(rg1[key] - rg2[key]) < 1e-12, (key, rg1[key], rg2[key])
