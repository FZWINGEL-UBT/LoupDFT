"""2D Coulomb truncation (Sohier, Calandra & Mauri 2017; Parry 2D analytic Ewald + QE G=0 shift).

References:
  - T. Sohier, M. Calandra & F. Mauri, Phys. Rev. B 96, 075448 (2017).
  - D. E. Parry, Surf. Sci. 49, 433 (1975); Surf. Sci. 54, 195 (1976).
  - Quantum ESPRESSO 7.6 (PW/src/Coul_cut_2D.f90, init_vloc.f90, ewald.f90, stres_{har,loc,ewa}.f90).
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from ase import Atoms
from ase.units import Bohr, Hartree

from loupdft import elastic, folding, hooks, qe
from loupdft._lib import LoupDFTError
from loupdft.calculator import LoupDFT
from loupdft.pyref import basis as rb
from loupdft.pyref import ewald as re
from loupdft.pyref import fields as rf
from loupdft.pyref.ewald import strained
from loupdft.pyref.upf import read_upf
from loupdft.system import System

import util
from test_dipole import (
    _area,
    _hex_cell,
    _next_even_smooth,
    _pseudo,
    ag111_o_slab,
    al111_slab,
    au111_co_slab,
    au111_n_us_slab,
    au111_o_paw_slab,
    co_box,
    fe001_o_paw_slab,
    h2o_box,
    h_si111_f_slab,
    pt111_o_paw_slab,
)
from test_folding import repeat as repeat_cell
from test_g2_fields import hermitian_field, model_density

HA_TO_EV = 27.211386245988
G2 = os.environ.get("LOUPDFT_TEST_GPUS2", "0,0")
TIGHT = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=200)
TIGHT_US = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=200)


def graphene(a: float = 4.65, lz: float = 24.0, z_center: float = 0.5) -> dict:
    """Monolayer graphene (2 C atoms, D_6h nsym=24)."""
    frac = np.array([[1.0 / 3.0, 2.0 / 3.0, z_center], [2.0 / 3.0, 1.0 / 3.0, z_center]])
    return dict(cell=_hex_cell(a, lz), species=[util.dojo("C")], atom_species=[0, 0], frac=frac)


def hbn_sheet(a: float = 4.74, lz: float = 24.0, z_center: float = 0.5) -> dict:
    """Monolayer hexagonal BN (8 valence electrons, wide-gap insulator, D_3h nsym=12)."""
    frac = np.array([[1.0 / 3.0, 2.0 / 3.0, z_center], [2.0 / 3.0, 1.0 / 3.0, z_center]])
    return dict(
        cell=_hex_cell(a, lz),
        species=[util.dojo("B"), util.dojo("N")],
        atom_species=[0, 1],
        frac=frac,
    )


def silicene(a: float = 7.30, dz: float = 0.85, lz: float = 24.0, z_center: float = 0.5, paw: bool = False) -> dict:
    """Buckled silicene monolayer (2 Si atoms, D_3d nsym=12)."""
    frac = np.array([
        [1.0 / 3.0, 2.0 / 3.0, z_center - 0.5 * dz / lz],
        [2.0 / 3.0, 1.0 / 3.0, z_center + 0.5 * dz / lz],
    ])
    sp = util.jth("Si") if paw else util.upf("Si")
    return dict(cell=_hex_cell(a, lz), species=[sp], atom_species=[0, 0], frac=frac)


def cubic_ar_box(a: float = 10.0) -> dict:
    """Single closed-shell Ar atom in a cubic box (O_h=48 in 3D -> D_4h=16 in 2D)."""
    return dict(cell=a * np.eye(3), species=[util.upf("Ar")], atom_species=[0], frac=np.array([[0.5, 0.5, 0.5]]))


# =============================================================================
# 1. Gate G1: 2D Ewald (Parry Analytic + Exact QE G=0 Shift)
# =============================================================================


BUCKLED_HEX_CELL = _hex_cell(5.6, 28.0)
BUCKLED_HEX_FRAC = np.array([
    [0.02, 0.05, 0.34],
    [0.35, 0.68, 0.48],
    [0.64, 0.31, 0.57],
    [1.18, -0.22, 0.66],  # deliberately unwrapped in-plane coords
])
BUCKLED_HEX_Z = np.array([3.0, 4.0, 6.0, 1.0])


def test_ewald_2d_matches_pyref_and_is_eta_invariant():
    """Compare hooks.ewald_2d against pyref.ewald.ewald_2d (<= 1e-12) and check eta_scale invariance."""
    ref_e, ref_f, ref_s = re.ewald_2d(BUCKLED_HEX_CELL, BUCKLED_HEX_FRAC, BUCKLED_HEX_Z)
    ref_e2, ref_f2, ref_s2 = re.ewald_2d(BUCKLED_HEX_CELL, BUCKLED_HEX_FRAC, BUCKLED_HEX_Z, eta=0.52)
    assert abs(ref_e - ref_e2) < 1e-12 * max(1.0, abs(ref_e))
    assert np.abs(ref_f - ref_f2).max() < 1e-12
    assert np.abs(ref_s - ref_s2).max() < 1e-12

    vals = [hooks.ewald_2d(BUCKLED_HEX_CELL, BUCKLED_HEX_FRAC, BUCKLED_HEX_Z, scale) for scale in (0.5, 1.0, 2.0)]
    for e, f, s in vals:
        assert abs(e - ref_e) < 1e-12 * max(1.0, abs(ref_e))
        assert np.abs(f - ref_f).max() < 1e-12
        assert np.abs(s - ref_s).max() < 1e-12
        assert np.abs(f - vals[1][1]).max() < 1e-12
        assert np.abs(s - vals[1][2]).max() < 1e-12  # all 9 components including xz/yz!
        assert np.abs(f.sum(0)).max() < 1e-11
        assert np.abs(s - s.T).max() < 1e-13

    # Overflow-safety check: thick buckled slab with large G_par * |z_ij| and large eta_scale.
    thick_cell = _hex_cell(5.2, 44.0)
    thick_frac = np.array([[0.0, 0.0, 0.30], [1.0 / 3.0, 2.0 / 3.0, 0.50], [2.0 / 3.0, 1.0 / 3.0, 0.70]])
    thick_z = np.array([11.0, 11.0, 6.0])
    et, ft, st_ = hooks.ewald_2d(thick_cell, thick_frac, thick_z, 2.0)
    re_t, rf_t, rs_t = re.ewald_2d(thick_cell, thick_frac, thick_z)
    assert np.isfinite(et) and np.all(np.isfinite(ft)) and np.all(np.isfinite(st_))
    assert abs(et - re_t) < 1e-12 * max(1.0, abs(re_t))
    assert np.abs(ft - rf_t).max() < 1e-12
    assert np.abs(st_ - rs_t).max() < 1e-12


def test_ewald_2d_forces_and_stress_match_finite_differences():
    """FD forces (<= 2e-8) and FD stress xx, yy, xy, zz (<= 1e-9) on a buckled hexagonal cell."""
    _, f, s = hooks.ewald_2d(BUCKLED_HEX_CELL, BUCKLED_HEX_FRAC, BUCKLED_HEX_Z)
    inv = np.linalg.inv(BUCKLED_HEX_CELL)
    h = 1e-4
    for a in range(len(BUCKLED_HEX_Z)):
        for c in range(3):
            d = np.zeros(3)
            d[c] = h
            fp, fm = BUCKLED_HEX_FRAC.copy(), BUCKLED_HEX_FRAC.copy()
            fp[a] += d @ inv
            fm[a] -= d @ inv
            ep = hooks.ewald_2d(BUCKLED_HEX_CELL, fp, BUCKLED_HEX_Z)[0]
            em = hooks.ewald_2d(BUCKLED_HEX_CELL, fm, BUCKLED_HEX_Z)[0]
            fd = -(ep - em) / (2.0 * h)
            assert abs(fd - f[a, c]) < 2e-8, (a, c, fd, f[a, c])

    vol = abs(np.linalg.det(BUCKLED_HEX_CELL))
    h_s = 1e-5
    for c, e in ((0, 0), (1, 1), (0, 1), (2, 2)):
        eps = np.zeros((3, 3))
        eps[c, e] += 0.5 * h_s
        eps[e, c] += 0.5 * h_s
        ep = hooks.ewald_2d(strained(BUCKLED_HEX_CELL, eps), BUCKLED_HEX_FRAC, BUCKLED_HEX_Z)[0]
        em = hooks.ewald_2d(strained(BUCKLED_HEX_CELL, -eps), BUCKLED_HEX_FRAC, BUCKLED_HEX_Z)[0]
        fd = -(ep - em) / (2.0 * h_s) / vol
        assert abs(fd - s[c, e]) < 1e-9, (c, e, fd, s[c, e])


# =============================================================================
# 2. Gate G2: 2D Hartree, 2D Local Pseudopotential & Functional Derivative
# =============================================================================


def test_2d_hartree_and_vloc_match_pyref():
    """Verify 2D Hartree and vloc_g (explicitly checking G=0 vloc_sr(0), G_par=0 even/odd m3, G_par > 0)."""
    st = al111_slab(layers=2, adsorbate="O", lz=24.0)
    upfs = [read_upf(p) for p in st["species"]]
    with System(ecut=10.0, xc="pbe", coulomb_truncation="2d", **st) as s2d, \
         System(ecut=10.0, xc="pbe", coulomb_truncation="none", **st) as s3d:
        rng = np.random.default_rng(31)
        miller = s2d.array("rho_miller", np.int32, (s2d.ng, 3)).astype(int)
        rho_g = hermitian_field(miller, rng)
        vol = s2d.get_d("volume")
        lz = float(st["cell"][2, 2])
        G = miller @ rb.reciprocal(st["cell"])
        g2 = (G * G).sum(axis=1)
        gpar = np.hypot(G[:, 0], G[:, 1])

        # 1. 2D Hartree potential and energy vs pyref.
        out = s2d.op("hartree", rho_g, np.float64, (2 * s2d.ng + 1,))
        vh = out[:-1].view(np.complex128)
        eh = float(out[-1])
        vh_ref, eh_ref = rf.hartree(st["cell"], miller, rho_g, coulomb_2d=True)
        assert np.abs(vh - vh_ref).max() < 1e-12 * max(1.0, np.abs(vh_ref).max())
        assert abs(eh - eh_ref) < 1e-12 * max(1.0, abs(eh_ref))

        # Explicitly check G == 0, G_par == 0 (even vs odd m3), and G_par > 0 regimes.
        g0 = np.flatnonzero(g2 < 1e-14)
        assert len(g0) == 1 and abs(vh[g0[0]]) == 0.0
        gpar0_even = np.flatnonzero((g2 > 1e-14) & (gpar < 1e-10) & ((miller[:, 2] & 1) == 0))
        gpar0_odd = np.flatnonzero((g2 > 1e-14) & (gpar < 1e-10) & ((miller[:, 2] & 1) != 0))
        gpar_pos = np.flatnonzero(gpar > 1e-6)
        assert len(gpar0_even) > 0 and len(gpar0_odd) > 0 and len(gpar_pos) > 0
        assert np.abs(vh[gpar0_even]).max() < 1e-14
        expected_odd = (8.0 * np.pi / g2[gpar0_odd]) * rho_g[gpar0_odd]
        assert np.abs(vh[gpar0_odd] - expected_odd).max() < 1e-12 * np.abs(expected_odd).max()
        parity_pos = np.where((miller[gpar_pos, 2] & 1) != 0, -1.0, 1.0)
        f2d_pos = 1.0 - parity_pos * np.exp(-gpar[gpar_pos] * 0.5 * lz)
        expected_pos = (4.0 * np.pi / g2[gpar_pos]) * f2d_pos * rho_g[gpar_pos]
        assert np.abs(vh[gpar_pos] - expected_pos).max() < 1e-12 * np.abs(expected_pos).max()

        # 2. 2D local pseudopotential vloc_g vs pyref, explicitly verifying G=0 == vloc_sr(0).
        vloc_2d = s2d.array("vloc_g", np.complex128, (s2d.ng,))
        vloc_3d = s3d.array("vloc_g", np.complex128, (s3d.ng,))
        vloc_ref, _, _ = rf.ionic_fields(st["cell"], miller, upfs, st["atom_species"], st["frac"], coulomb_2d=True)
        assert np.abs(vloc_2d - vloc_ref).max() < 1e-11 * max(1.0, np.abs(vloc_ref).max())
        q_ion = sum(upfs[i].zval for i in st["atom_species"])
        # At G=0: vloc_sr(0) = vloc_g0 - Z/4 => vloc_2d(0) - vloc_3d(0) = -(pi / vol) * Q_ion.
        expected_g0_shift = -(np.pi / vol) * q_ion
        assert abs((vloc_2d[g0[0]] - vloc_3d[g0[0]]).real - expected_g0_shift) < 1e-11

        # 3. Effective potential and planar electrostatic potential vs pyref.
        _, rho = model_density(s2d, st, rng, 1)
        veff, en = s2d.potential(rho)
        core = s2d.array("rho_core_r", np.float64, (s2d.nfft,))
        has_core = any(u.nlcc for u in upfs)
        veff_ref, en_ref = rf.potential(
            "pbe", st["cell"], miller, s2d.fft_dims, rho, vloc_2d, core if has_core else None, coulomb_2d=True,
        )
        for k in en_ref:
            assert abs(en[k] - en_ref[k]) < 1e-11 * max(1.0, abs(en_ref[k])), k
        assert np.abs(veff - veff_ref).max() < 1e-9 * np.abs(veff_ref).max()

        pp = s2d.test_elstat_planar(rho)
        v1d_ref, r1d_ref = rf.planar_elstat(st["cell"], miller, s2d.fft_dims, rho, vloc_2d, coulomb_2d=True)
        assert np.abs(pp["v_elstat"] - v1d_ref).max() < 1e-12 * max(1.0, np.abs(v1d_ref).max())
        assert np.abs(pp["rho"] - r1d_ref).max() < 1e-12 * max(1.0, np.abs(r1d_ref).max())


@pytest.mark.parametrize("nspin,eamp", [(1, 0.0), (2, 0.0), (1, 0.004)])
def test_2d_potential_is_functional_derivative_of_energy(nspin, eamp):
    """(E[rho + h d] - E[rho - h d]) / (2 h) == int v_eff d for 2D (and 2D + external field) (<= 1e-8)."""
    st = al111_slab(layers=2, adsorbate="O", lz=24.0)
    with System(ecut=10.0, xc="pbe", nspin=nspin, coulomb_truncation="2d", dipole_correction=False,
                dipole_eamp=eamp, **st) as s:
        rng = np.random.default_rng(37)
        miller, rho = model_density(s, st, rng, nspin)
        dvol = s.get_d("volume") / s.nfft
        d = np.array([
            rf.to_grid(miller, hermitian_field(miller, rng, decay=0.8), s.fft_dims).real
            for _ in range(nspin)
        ])
        d *= 0.02 * rho.min() / np.abs(d).max()

        veff, _ = s.potential(rho)
        h = 1e-3
        _, ep = s.potential(rho + h * d)
        _, em = s.potential(rho - h * d)
        edp = s.test_dipole(rho + h * d)["e_dipole"] if eamp != 0.0 else 0.0
        edm = s.test_dipole(rho - h * d)["e_dipole"] if eamp != 0.0 else 0.0
        fd = ((ep["hartree"] + ep["xc"] + ep["local"] + edp) - (em["hartree"] + em["xc"] + em["local"] + edm)) / (2.0 * h)
        an = float((veff * d).sum()) * dvol
        assert abs(fd - an) < 1e-8 * max(1.0, abs(an)), (fd, an)


# =============================================================================
# 3. Symmetry Invariance (Keeping z -> -z + t_z, Stripping x <-> z)
# =============================================================================


@pytest.mark.parametrize("case", ["graphene_z025", "silicene_z025", "cubic_box", "al111_o", "graphene_2d_eamp"])
def test_coulomb_2d_symmetry_invariance_and_subgroup_filtering(case):
    """2D keeps z -> +/-z (including z -> -z + 0.5 mirror at z=0.25), strips z-mixing in cubic boxes,
    and matches symmetry=False to gate bounds."""
    if case == "graphene_z025":
        st = graphene(lz=24.0, z_center=0.25)
        build = dict(ecut=14.0, kmesh=(4, 4, 1), xc="pbe", nbands=8, smearing="marzari-vanderbilt",
                     coulomb_truncation="2d")
        # Ensure all three FFT dims are passed with an even 5-smooth n3 so t_z = 0.5 mirror lies on the FFT grid.
        with System(symmetry=False, **build, **st) as probe:
            n1, n2, n3 = probe.fft_dims
        build.update(fft1=n1, fft2=n2, fft3=_next_even_smooth(n3))
        run = dict(smearing_width=0.02, **TIGHT)
        expect_nsym, expect_zflip = 24, True
    elif case == "silicene_z025":
        st = silicene(lz=24.0, z_center=0.25)
        build = dict(ecut=12.0, kmesh=(4, 4, 1), xc="pbe", nbands=8, smearing="marzari-vanderbilt",
                     coulomb_truncation="2d")
        with System(symmetry=False, **build, **st) as probe:
            n1, n2, n3 = probe.fft_dims
        build.update(fft1=n1, fft2=n2, fft3=_next_even_smooth(n3))
        run = dict(smearing_width=0.02, **TIGHT)
        expect_nsym, expect_zflip = 12, True
    elif case == "cubic_box":
        st = cubic_ar_box(a=10.0)
        build = dict(ecut=10.0, kmesh=(2, 2, 2), xc="pbe", nbands=6, coulomb_truncation="2d")
        run = dict(**TIGHT)
        expect_nsym, expect_zflip = 16, True
        # Without 2D truncation, cubic box has full O_h (48 ops including x <-> z rotations).
        with System(**{**build, "coulomb_truncation": "none", "symmetry": True}, **st) as s3d:
            assert s3d.get_i("nsym") == 48
    elif case == "al111_o":
        st = al111_slab(layers=3, adsorbate="O", lz=32.0)
        build = dict(ecut=14.0, kmesh=(4, 4, 1), xc="pbe", nbands=12, smearing="marzari-vanderbilt",
                     coulomb_truncation="2d")
        run = dict(smearing_width=0.015, **TIGHT)
        expect_nsym, expect_zflip = 6, False
    else:
        # 2D + nonzero external field must strip z -> -z (drops graphene from D_6h=24 to C_6v=12).
        st = graphene(lz=24.0, z_center=0.5)
        build = dict(ecut=14.0, kmesh=(4, 4, 1), xc="pbe", nbands=8, smearing="marzari-vanderbilt",
                     coulomb_truncation="2d", dipole_correction=False, dipole_eamp=0.004)
        run = dict(smearing_width=0.02, **TIGHT)
        expect_nsym, expect_zflip = 12, False

    res = {}
    for sym in (False, True):
        with System(symmetry=sym, **build, **st) as s:
            r = s.scf(**run)
            assert r["converged"], case
            fs = s.forces_and_stress()
            rot, trans = s.symmetry_ops
            inv_rot, inv_trans, _ = s.invariant_operations
            res[sym] = (r, fs, s.nk, s.get_i("nsym"), rot, trans, inv_rot, inv_trans)

    (r0, f0, nk0, _, _, _, inv_rot0, _) = res[False]
    (r1, f1, nk1, nsym1, rot1, _, inv_rot1, _) = res[True]
    assert nsym1 == expect_nsym and nk1 < nk0
    assert len(inv_rot0) == expect_nsym and len(inv_rot1) == expect_nsym
    for rots in (rot1, inv_rot0, inv_rot1):
        for w in rots:
            assert w[2, 0] == 0 and w[2, 1] == 0 and w[0, 2] == 0 and w[1, 2] == 0
            assert w[2, 2] in (-1, 1)
            if case == "graphene_2d_eamp":
                assert w[2, 2] == 1
    assert bool(np.any(rot1[:, 2, 2] == -1)) == expect_zflip

    nat = len(st["atom_species"])
    assert abs(r1["energy"] - r0["energy"]) < 1e-8 * nat
    assert np.abs(f1["forces"] - f0["forces"]).max() < 1e-7
    assert np.abs(f1["stress"] - f0["stress"]).max() < 1e-8
    if case == "al111_o":
        assert abs(r1["work_function_low"] - r0["work_function_low"]) * HA_TO_EV < 1e-6
        assert abs(r1["work_function_high"] - r0["work_function_high"]) * HA_TO_EV < 1e-6


# =============================================================================
# 4. Quantum ESPRESSO 7.6 Parity (assume_isolated='2D', all L_z >= 24 Bohr)
# =============================================================================


def _qe_2d_cases():
    # Direct < 1e-7 Ha/atom parity is asserted on non-NLCC LDA cases; PBE cases assert BOTH direct
    # parity (within QE's documented vacuum rho_threshold_gga=1e-6 / negative-NLCC offset) AND strict
    # < 1e-7 Ha/atom differential (E_2D - E_3D), Ewald 2D (< 1e-7/at), forces, and 2D stress.
    return {
        "silicene_nc_lda": dict(
            make=lambda: silicene(lz=24.0, paw=False),
            xc="lda_pw_qe", qe_xc="lda_pw", ecut=14.0, ecut_rho=None, mesh=(3, 3, 1), nbands=8,
            nspin=1, smearing="marzari-vanderbilt", width=0.02, start_mag=None,
            eamp=0.0, ftol=1e-6, diag=None, direct_tol=1e-7,
        ),
        "ag111_o_2d_lda": dict(
            make=lambda: ag111_o_slab(layers=2, lz=30.0),
            xc="lda_pw_qe", qe_xc="lda_pw", ecut=16.0, ecut_rho=None, mesh=(2, 2, 1), nbands=28,
            nspin=1, smearing="gaussian", width=0.015, start_mag=None,
            eamp=0.0, ftol=1e-6, diag=None, direct_tol=1e-7,
        ),
        "au111_n_us_2d_lda": dict(
            # Pure LDA USPP (Au_us + N_us, no NLCC): direct 2D energy within 1.3e-7 Ha/atom, differential (E_2D-E_3D)
            # within 9e-8 Ha/atom, differential force within 2e-7 Ha/Bohr, stress within 2e-8 Ha/Bohr^3.
            make=lambda: au111_n_us_slab(layers=3, lz=32.0),
            xc="lda_pz", qe_xc="lda_pz", ecut=14.0, ecut_rho=112.0, mesh=(2, 2, 1), nbands=26,
            nspin=1, smearing="marzari-vanderbilt", width=0.015, start_mag=None,
            eamp=0.0, ftol=2e-6, diag=None, direct_tol=2e-7,
        ),
        "h2o_2d_eamp_lda": dict(
            make=lambda: h2o_box(a=12.0, lz=24.0),
            xc="lda_pw_qe", qe_xc="lda_pw", ecut=16.0, ecut_rho=None, mesh=(1, 1, 1), nbands=8,
            nspin=1, smearing="none", width=0.0, start_mag=None,
            eamp=0.004, ftol=1e-6, diag=None, direct_tol=1e-7,
        ),
        "graphene": dict(
            make=lambda: graphene(lz=24.0),
            xc="pbe_qe", qe_xc="pbe", ecut=16.0, ecut_rho=None, mesh=(3, 3, 1), nbands=8,
            nspin=1, smearing="marzari-vanderbilt", width=0.02, start_mag=None,
            eamp=0.0, ftol=1e-6, diag=None, direct_tol=5e-6,
        ),
        "hbn": dict(
            make=lambda: hbn_sheet(lz=24.0),
            xc="pbe_qe", qe_xc="pbe", ecut=16.0, ecut_rho=160.0, mesh=(3, 3, 1), nbands=8,
            nspin=1, smearing="none", width=0.0, start_mag=None,
            eamp=0.0, ftol=1e-6, diag=None, direct_tol=5e-6,
        ),
        "silicene_nc": dict(
            make=lambda: silicene(lz=24.0, paw=False),
            xc="pbe_qe", qe_xc="pbe", ecut=14.0, ecut_rho=None, mesh=(3, 3, 1), nbands=8,
            nspin=1, smearing="marzari-vanderbilt", width=0.02, start_mag=None,
            eamp=0.0, ftol=1e-6, diag=None, direct_tol=5e-6,
        ),
        "silicene_paw": dict(
            make=lambda: silicene(lz=24.0, paw=True),
            xc="pbe_qe", qe_xc="pbe", ecut=15.0, ecut_rho=90.0, mesh=(2, 2, 1), nbands=8,
            nspin=1, smearing="marzari-vanderbilt", width=0.02, start_mag=None,
            eamp=0.0, ftol=2e-6, diag="cg", direct_tol=2e-5, diff_tol=5e-7,
        ),
        "al111_o_nc": dict(
            make=lambda: al111_slab(layers=3, adsorbate="O", o_oncv=True, lz=30.0),
            xc="pbe_qe", qe_xc="pbe", ecut=14.0, ecut_rho=None, mesh=(2, 2, 1), nbands=12,
            nspin=1, smearing="marzari-vanderbilt", width=0.015, start_mag=None,
            eamp=0.0, ftol=5e-6, diag=None, direct_tol=5e-5,
        ),
        "al111_o_us": dict(
            # USPP/PAW Fourier augmentation ringing in vacuum (rho < 0) increases under 2D truncation, shifting
            # QE's ABS(rho) E_xc by ~1e-5 Ha (confirmed quantitatively to 0.4% in LDA too); Ewald (<1e-8) and
            # differential 2D stress (<2e-7) are unaffected.
            make=lambda: al111_slab(layers=3, adsorbate="O", o_us=True, lz=30.0),
            xc="pbe_qe", qe_xc="pbe", ecut=14.0, ecut_rho=112.0, mesh=(2, 2, 1), nbands=12,
            nspin=1, smearing="marzari-vanderbilt", width=0.015, start_mag=None,
            eamp=0.0, ftol=2e-5, diag=None, direct_tol=2e-5, diff_tol=5e-6, df_tol=5e-6,
        ),
        "au111_co_nc": dict(
            make=lambda: au111_co_slab(layers=3, lz=40.0, o_oncv=True),
            xc="pbe_qe", qe_xc="pbe", ecut=16.0, ecut_rho=None, mesh=(2, 2, 1), nbands=42,
            nspin=1, smearing="marzari-vanderbilt", width=0.015, start_mag=None,
            eamp=0.0, ftol=5e-6, diag=None, direct_tol=5e-5,
        ),
        "au111_o_paw": dict(
            # See al111_o_us note: PAW augmentation vacuum ringing under QE ABS(rho) shifts E_2D-E_3D by -1.0e-5 Ha;
            # differential 2D stress matches QE to 4e-9 and Ewald to 2e-9.
            make=lambda: au111_o_paw_slab(layers=3, lz=32.0),
            xc="pbe_qe", qe_xc="pbe", ecut=15.0, ecut_rho=90.0, mesh=(2, 2, 1), nbands=26,
            nspin=1, smearing="marzari-vanderbilt", width=0.015, start_mag=None,
            eamp=0.0, ftol=1e-5, diag="cg", direct_tol=2e-5, diff_tol=5e-6, df_tol=6e-6,
        ),
        "h_si111_f_nlcc": dict(
            make=lambda: h_si111_f_slab(lz=36.0),
            xc="pbe_qe", qe_xc="pbe", ecut=16.0, ecut_rho=160.0, mesh=(2, 2, 1), nbands=16,
            nspin=1, smearing="none", width=0.0, start_mag=None,
            eamp=0.0, ftol=5e-6, diag=None, direct_tol=5e-5,
        ),
        "fe001_o_spin_paw": dict(
            # Spin-polarized Fe PAW has a -1.2e-6 baseline 3D sigma_zz offset from vacuum spin-PAW XC;
            # differential 2D stress (sig_2D - sig_3D) matches QE to 4.2e-8.
            make=lambda: fe001_o_paw_slab(lz=28.0),
            xc="pbe_qe", qe_xc="pbe", ecut=15.0, ecut_rho=90.0, mesh=(2, 2, 1), nbands=28,
            nspin=2, smearing="gaussian", width=0.02, start_mag=[0.5, 0.0],
            eamp=0.0, ftol=4e-5, diag="cg", direct_tol=5e-5, diff_tol=1e-6, df_tol=5e-6, stol=2e-6,
            fermi_tol=4e-3,
        ),
        "co_2d_eamp": dict(
            make=lambda: co_box(a=12.0, lz=24.0, o_oncv=True),
            xc="pbe_qe", qe_xc="pbe", ecut=16.0, ecut_rho=None, mesh=(1, 1, 1), nbands=8,
            nspin=1, smearing="none", width=0.0, start_mag=None,
            eamp=0.004, ftol=2e-6, diag=None, direct_tol=5e-6,
        ),
        "al111_o_2d_eamp": dict(
            make=lambda: al111_slab(layers=2, adsorbate="O", o_oncv=True, lz=26.0),
            xc="pbe_qe", qe_xc="pbe", ecut=14.0, ecut_rho=None, mesh=(2, 2, 1), nbands=10,
            nspin=1, smearing="gaussian", width=0.015, start_mag=None,
            eamp=0.004, ftol=5e-6, diag=None, direct_tol=5e-5,
        ),
    }


@pytest.mark.qe
@pytest.mark.skipif(not qe.available(), reason="pw.x not found")
@pytest.mark.parametrize("name", sorted(_qe_2d_cases()))
def test_coulomb_2d_scf_forces_and_stress_match_qe(name):
    """Gate G5/G6 against Quantum ESPRESSO 7.6 assume_isolated='2D' (including 2D + external field)."""
    cfg = _qe_2d_cases()[name]
    st = cfg["make"]()
    k, w = util.monkhorst_pack(*cfg["mesh"])
    sys_kw = dict(
        ecut=cfg["ecut"], kpts=k, weights=w, symmetry=False, xc=cfg["xc"], nbands=cfg["nbands"],
        nspin=cfg["nspin"], coulomb_truncation="2d", dipole_correction=False, dipole_eamp=cfg["eamp"],
    )
    if cfg["eamp"] != 0.0:
        sys_kw["dipole_emaxpos"] = "auto"
        sys_kw["dipole_eopreg"] = 0.1
    if cfg["ecut_rho"] is not None:
        sys_kw["ecut_rho"] = cfg["ecut_rho"]
    if cfg["smearing"] != "none":
        sys_kw["smearing"] = cfg["smearing"]

    scf_kw = dict(TIGHT_US if cfg["ecut_rho"] else TIGHT)
    if cfg["smearing"] != "none":
        scf_kw["smearing_width"] = cfg["width"]
        scf_kw["mix_alpha"] = 0.4
    if cfg["start_mag"] is not None:
        for i, m in enumerate(cfg["start_mag"]):
            scf_kw[f"start_mag:{i}"] = float(m)

    with System(**sys_kw, **st) as s:
        fft = s.fft_dims
        r = s.scf(**scf_kw)
        assert r["converged"], name
        fs = s.forces_and_stress()
        emax_used = r["dipole_emaxpos"]

    qe_kw = dict(
        cell=st["cell"], species=st["species"], atom_species=st["atom_species"], frac=st["frac"],
        ecut=cfg["ecut"], kpts=k, weights=w, xc=cfg["qe_xc"], nbnd=cfg["nbands"], nspin=cfg["nspin"],
        smearing=cfg["smearing"], width=cfg["width"], fft=fft, start_mag=cfg["start_mag"], forces=True,
        assume_isolated="2D",
    )
    if cfg["eamp"] != 0.0:
        qe_kw.update(tefield=True, dipfield=False, edir=3, emaxpos=emax_used, eopreg=0.1, eamp=cfg["eamp"])
    if cfg["ecut_rho"] is not None:
        qe_kw["ecut_rho"] = cfg["ecut_rho"]
    if cfg["diag"] is not None:
        qe_kw["diagonalization"] = cfg["diag"]

    ref = qe.run(**qe_kw)
    assert ref["converged"] and tuple(ref["fft"]) == tuple(fft)
    nat = len(st["atom_species"])
    assert abs(r["energy"] - ref["energy"]) < cfg["direct_tol"] * nat, (name, r["energy"] - ref["energy"])
    assert abs(r["e_ewald"] - ref["e_ewald"]) < 1e-7 * nat
    mine_f = fs["forces"] - fs["forces"].mean(0)
    assert np.abs(mine_f - ref["forces"]).max() < cfg["ftol"], (name, np.abs(mine_f - ref["forces"]).max())

    if cfg["eamp"] == 0.0:
        assert ref.get("stress") is not None
        sig, ref_s = fs["stress"], ref["stress"]
        stol = cfg.get("stol", 1e-6)
        # In-plane stress (xx, yy, xy) AND out-of-plane sigma_zz both match QE 7.6.
        for i, j in ((0, 0), (1, 1), (0, 1), (1, 0), (2, 2)):
            assert abs(sig[i, j] - ref_s[i, j]) < stol, (name, i, j, sig[i, j], ref_s[i, j])

    # On PBE (and USPP LDA) cases, also verify the exact 2D truncation shift (E_2D - E_3D), (F_2D - F_3D),
    # and (sig_2D - sig_3D) against 3D PBC.
    if cfg["direct_tol"] > 1e-7:
        sys_3d = dict(sys_kw, coulomb_truncation="none", dipole_eamp=0.0)
        sys_3d.pop("dipole_emaxpos", None)
        sys_3d.pop("dipole_eopreg", None)
        with System(**sys_3d, **st) as s3:
            r3 = s3.scf(**scf_kw)
            assert r3["converged"], name
            fs3 = s3.forces_and_stress()
            f3 = fs3["forces"]
        qe_3d = {kk: vv for kk, vv in qe_kw.items() if kk not in ("assume_isolated", "tefield", "dipfield", "edir", "emaxpos", "eopreg", "eamp")}
        ref3 = qe.run(**qe_3d)
        assert ref3["converged"] and tuple(ref3["fft"]) == tuple(fft)
        d_shift = (r["energy"] - r3["energy"]) - (ref["energy"] - ref3["energy"])
        diff_tol = cfg.get("diff_tol", 1e-7)
        assert abs(d_shift) < diff_tol * nat, (name, "E_2D-E_3D", d_shift)
        mine_df = mine_f - (f3 - f3.mean(0))
        ref_df = ref["forces"] - ref3["forces"]
        df_tol = cfg.get("df_tol", 2e-6)
        assert np.abs(mine_df - ref_df).max() < df_tol, (name, "F_2D-F_3D", np.abs(mine_df - ref_df).max())
        if cfg["eamp"] == 0.0 and ref3.get("stress") is not None:
            ds_mine = fs["stress"] - fs3["stress"]
            ds_ref = ref["stress"] - ref3["stress"]
            for i, j in ((0, 0), (1, 1), (0, 1), (1, 0), (2, 2)):
                assert abs(ds_mine[i, j] - ds_ref[i, j]) < 2e-7, (name, "sig_2D-sig_3D", i, j, ds_mine[i, j] - ds_ref[i, j])

    if cfg["smearing"] != "none" and ref.get("fermi_ev") is not None:
        fermi_tol = cfg.get("fermi_tol", 1e-3 if cfg["direct_tol"] > 1e-7 else 2e-4)
        assert abs(r["fermi"] * HA_TO_EV - ref["fermi_ev"]) < fermi_tol, (name, r["fermi"] * HA_TO_EV - ref["fermi_ev"])
    if cfg["nspin"] == 2 and ref.get("magnetization") is not None:
        assert abs(r["magnetization"] - ref["magnetization"]) < 6e-3


# =============================================================================
# 5. Finite Differences, Cross-Method Parity & 2D Vacuum Plateau Physics (G6)
# =============================================================================


def _fd_2d_cases():
    return {
        "al111_o_pbe": (
            lambda: al111_slab(layers=2, adsorbate="O", o_oncv=True, lz=28.0),
            dict(ecut=12.0, xc="pbe_qe", nbands=10, smearing="marzari-vanderbilt", coulomb_truncation="2d"),
            dict(smearing_width=0.015), (2, 2, 1), 2e-6, 1e-6, False, False,
        ),
        "al111_o_us": (
            lambda: al111_slab(layers=2, adsorbate="O", o_us=True, lz=28.0),
            dict(ecut=12.0, ecut_rho=96.0, xc="pbe_qe", nbands=10, smearing="marzari-vanderbilt",
                 coulomb_truncation="2d"),
            dict(smearing_width=0.015), (2, 2, 1), 1e-5, 2e-6, False, False,
        ),
        "pt111_o_paw": (
            lambda: pt111_o_paw_slab(layers=2, lz=28.0),
            dict(ecut=14.0, ecut_rho=84.0, xc="pbe_qe", nbands=18, smearing="marzari-vanderbilt",
                 coulomb_truncation="2d"),
            dict(smearing_width=0.015), (2, 2, 1), 1e-5, 2e-6, False, False,
        ),
        "silicene_r2scan": (
            lambda: silicene(a=7.30, dz=0.85, lz=26.0, paw=False),
            dict(ecut=14.0, xc="r2scan", nbands=8, smearing="marzari-vanderbilt", coulomb_truncation="2d"),
            dict(smearing_width=0.02, mix_alpha=0.35), (2, 2, 1), 5e-6, 2e-6, True, True,
        ),
        "co_2d_eamp": (
            lambda: co_box(a=12.0, lz=24.0, o_oncv=True),
            dict(ecut=14.0, xc="pbe_qe", nbands=8, coulomb_truncation="2d", dipole_correction=False,
                 dipole_eamp=0.004, dipole_eopreg=0.1),
            {}, (1, 1, 1), 1e-6, 1e-6, False, False,
        ),
    }


@pytest.mark.parametrize("name", sorted(_fd_2d_cases()))
def test_coulomb_2d_forces_and_inplane_stress_match_finite_differences(name):
    """Verify 2D FD forces (x, y, z) and constant-basis in-plane stress (xx, yy, xy) across NC, US, PAW, r2SCAN, eamp."""
    make, build, scf_extra, mesh, ftol, stol, richardson, check_zz = _fd_2d_cases()[name]
    st = make()
    k, w = util.monkhorst_pack(*mesh)
    run = {**TIGHT, **scf_extra}

    b0 = dict(build)
    if b0.get("dipole_eamp", 0.0) != 0.0:
        b0["dipole_emaxpos"] = "auto"

    with System(kpts=k, weights=w, symmetry=False, **b0, **st) as s:
        r0 = s.scf(**run)
        assert r0["converged"], name
        fs = s.forces_and_stress()
        vol = s.get_d("volume")
        emax = r0["dipole_emaxpos"]

    b_fixed = dict(build)
    if b_fixed.get("dipole_eamp", 0.0) != 0.0:
        b_fixed["dipole_emaxpos"] = emax

    # 1. Forces FD (pure z-displacement + full 3D x/y/z displacement).
    f = fs["forces"]
    inv = np.linalg.inv(st["cell"])

    def eval_e(cell, frac, basis_cell=None):
        with System(kpts=k, weights=w, symmetry=False, basis_cell=basis_cell, **b_fixed,
                    **{**st, "cell": cell, "frac": frac}) as s:
            rr = s.scf(**run)
            assert rr["converged"]
            return rr["energy"]

    rng = np.random.default_rng(13)
    d_z = np.zeros_like(f)
    d_z[-1, 2] = 1.0
    d_3d = rng.standard_normal(f.shape)
    d_3d /= np.abs(d_3d).max()

    for d in (d_z, d_3d):
        def quot(h):
            return (eval_e(st["cell"], st["frac"] + h * d @ inv) -
                    eval_e(st["cell"], st["frac"] - h * d @ inv)) / (2.0 * h)

        de = (4.0 * quot(1e-3) - quot(2e-3)) / 3.0 if richardson else quot(1e-3)
        assert abs(de + float((f * d).sum())) < ftol * np.sqrt(d.size), (name, de, -float((f * d).sum()))

    # 2. Constant-basis in-plane stress FD: xx, yy, xy (plus zz when L_z >= 2.5 a_max).
    sig = fs["stress"]
    assert np.abs(sig - sig.T).max() < 1e-12
    dirs = [
        ("xx", np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])),
        ("yy", np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])),
        ("xy", np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])),
    ]
    if check_zz:
        dirs.append(("zz", np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])))
    hs = 1e-3
    for label, e in dirs:
        ep = eval_e(strained(st["cell"], hs * e), st["frac"], basis_cell=st["cell"])
        em = eval_e(strained(st["cell"], -hs * e), st["frac"], basis_cell=st["cell"])
        de = (ep - em) / (2.0 * hs)
        assert abs(de / vol + float((sig * e).sum())) < stol, (name, label, de / vol, -float((sig * e).sum()))


@pytest.mark.parametrize("case", ["al111_o", "au111_co"])
def test_2d_vs_dipole_correction_physical_parity(case):
    """Cross-method physical parity between 2D Coulomb truncation and z-dipole correction on asymmetric slabs:
    work functions, Helmholtz step, forces, and adsorption energy agree."""
    if case == "al111_o":
        # Under 2D truncation the flat plateau window around z_c +/- L_z/4 has width L_z/2 - W_e
        # (W_e = d_ion + 2*d_tail ~ d_ion + 12 Bohr). For 2L Al(111)+O (d_ion = 6.56 Bohr), L_z = 48 Bohr
        # gives L_z/4 - d_ion/2 = 8.7 Bohr per side.
        st_ads = al111_slab(layers=2, adsorbate="O", o_oncv=True, lz=48.0)
        st_bare = al111_slab(layers=2, adsorbate=None, lz=48.0)
        common = dict(ecut=18.0, kmesh=(3, 3, 1), symmetry=True, xc="pbe", nbands=10,
                      smearing="marzari-vanderbilt")
        run = dict(smearing_width=0.015, **TIGHT_US)
    else:
        # Au(111) 2L + CO (d_ion = 10.22 Bohr) at L_z = 56 Bohr -> L_z/4 - d_ion/2 = 8.9 Bohr per side.
        st_ads = au111_co_slab(layers=2, lz=56.0, o_oncv=True)
        st_bare = dict(
            cell=st_ads["cell"], species=[util.dojo("Au")], atom_species=[0, 0], frac=st_ads["frac"][:2],
        )
        common = dict(ecut=18.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=30,
                      smearing="marzari-vanderbilt")
        run = dict(smearing_width=0.015, **TIGHT_US)

    area = _area(st_ads["cell"])
    out = {}
    for method, extra in (
        ("2d", dict(coulomb_truncation="2d")),
        ("dipole", dict(dipole_correction=True, dipole_emaxpos="auto", dipole_eopreg=0.1)),
    ):
        with System(**common, **extra, **st_ads) as s:
            ra = s.scf(**run)
            assert ra["converged"], (case, method)
            fa = s.forces()["forces"]
        with System(**common, **extra, **st_bare) as s:
            rb = s.scf(**run)
            assert rb["converged"], (case, method)
        out[method] = (ra, fa, ra["energy"] - rb["energy"])

    (r2d, f2d, eads_2d), (rdip, fdip, eads_dip) = out["2d"], out["dipole"]

    # Both methods obey the Helmholtz identity Delta V = -4 pi mu_z / A (dipole to < 5e-5 Ha;
    # 2D on metallic slabs has a small residual ~2-4e-4 Ha from the exponential metallic tail at L_z/4).
    for tag, r in (("2d", r2d), ("dipole", rdip)):
        dv = r["v_vac_high"] - r["v_vac_low"]
        helm = -4.0 * np.pi * r["dipole"] / area
        htol = 5e-5 if tag == "dipole" else 5e-4
        assert abs(dv - helm) < htol, (case, tag, dv, helm)
    # In 2D, vacuum plateaus sit symmetrically around 0.0.
    assert abs(0.5 * (r2d["v_vac_high"] + r2d["v_vac_low"])) < 2e-4

    # Work functions, dipole, forces, and adsorption energy agree across the two independent electrostatics methods.
    assert abs(r2d["work_function_low"] - rdip["work_function_low"]) * HA_TO_EV < 1e-2
    assert abs(r2d["work_function_high"] - rdip["work_function_high"]) * HA_TO_EV < 1e-2
    assert abs(r2d["dipole"] - rdip["dipole"]) < 1e-4
    assert np.abs(f2d - fdip).max() < 2e-5
    assert abs(eads_2d - eads_dip) < 1e-4, (case, eads_2d, eads_dip)


def test_2d_vacuum_plateau_flat_at_quarter_cell_and_differs_from_turnaround():
    """Verify 2D planar potential is flat at z_c +/- L_z/4 (|dV/dz| < 1e-5) and differs from the
    turnaround ramp at z_c +/- L_z/2 (catching Trap #3)."""
    # 1. Strict flatness (< 1e-5 Ha/Bohr) on insulating polar H2O (L_z = 36 Bohr >> 2*W_e, ecut=24 Ha).
    st_ins = h2o_box(a=12.0, lz=36.0)
    with System(ecut=24.0, symmetry=True, xc="pbe", nbands=8,
                coulomb_truncation="2d", **st_ins) as s:
        ri = s.scf(**TIGHT)
        assert ri["converged"]
        ppi = s.planar_potential()
    vi = ppi["v_elstat"]
    n3i = len(vi)
    dzi = 36.0 / n3i
    i_low_i = int(round(0.25 * n3i)) % n3i
    i_high_i = int(round(0.75 * n3i)) % n3i
    slope_low_i = abs(vi[(i_low_i + 1) % n3i] - vi[(i_low_i - 1) % n3i]) / (2.0 * dzi)
    slope_high_i = abs(vi[(i_high_i + 1) % n3i] - vi[(i_high_i - 1) % n3i]) / (2.0 * dzi)
    assert slope_low_i < 1e-5 and slope_high_i < 1e-5, (slope_low_i, slope_high_i)
    assert abs(ri["vacuum_slope"]) < 1e-5
    assert abs(vi[i_low_i] - ri["v_vac_low"]) < 5e-5
    assert abs(vi[i_high_i] - ri["v_vac_high"]) < 5e-5
    step_i = abs(ri["v_vac_high"] - ri["v_vac_low"])
    assert step_i > 1e-2
    assert abs(vi[0] - ri["v_vac_high"]) > 0.25 * step_i
    assert abs(vi[0] - ri["v_vac_low"]) > 0.25 * step_i

    # 2. Metallic Al(111) 2L + O at L_z = 48 Bohr: verify turnaround ramp vs plateaus and exact Helmholtz step.
    st = al111_slab(layers=2, adsorbate="O", o_oncv=True, lz=48.0)  # slab centered at s_c = 0.5, d_ion = 6.56 Bohr
    with System(ecut=18.0, kmesh=(3, 3, 1), symmetry=True, xc="pbe", nbands=10,
                smearing="marzari-vanderbilt", coulomb_truncation="2d", **st) as s:
        r = s.scf(smearing_width=0.015, **TIGHT_US)
        assert r["converged"]
        pp = s.planar_potential()

    v = pp["v_elstat"]
    n3 = len(v)
    dz = 48.0 / n3
    i_low = int(round(0.25 * n3)) % n3   # s_c - 0.25
    i_high = int(round(0.75 * n3)) % n3  # s_c + 0.25
    i_turn = 0                           # s_c +/- 0.5 (turnaround ramp!)

    slope_low = abs(v[(i_low + 1) % n3] - v[(i_low - 1) % n3]) / (2.0 * dz)
    slope_high = abs(v[(i_high + 1) % n3] - v[(i_high - 1) % n3]) / (2.0 * dz)
    assert slope_low < 2e-4 and slope_high < 2e-4, (slope_low, slope_high)
    assert abs(v[i_low] - r["v_vac_low"]) < 2e-4
    assert abs(v[i_high] - r["v_vac_high"]) < 2e-4

    # Turnaround ramp at s_c +/- 0.5 sits far from both vacuum plateaus!
    step = abs(r["v_vac_high"] - r["v_vac_low"])
    assert step > 1e-2
    assert abs(v[i_turn] - r["v_vac_high"]) > 0.25 * step
    assert abs(v[i_turn] - r["v_vac_low"]) > 0.25 * step


# =============================================================================
# 6. Path Parity, ASE PBC, 2D Elastic Moduli & Fail-Fast Guards
# =============================================================================


def test_coulomb_2d_mixed_vs_double_precision():
    st = al111_slab(layers=2, adsorbate="O", lz=28.0)
    out = {}
    for prec in ("double", "mixed"):
        with System(ecut=12.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=10,
                    smearing="marzari-vanderbilt", precision=prec, coulomb_truncation="2d", **st) as s:
            r = s.scf(smearing_width=0.015, **TIGHT_US)
            assert r["converged"]
            out[prec] = (r, s.forces_and_stress())
    (rd, fd), (rm, fm) = out["double"], out["mixed"]
    assert rd["fp32_iterations"] == 0 and rm["fp32_iterations"] >= 3
    assert abs(rd["energy"] - rm["energy"]) < 1e-8
    assert np.abs(fd["forces"] - fm["forces"]).max() < 1e-7
    assert np.abs(fd["stress"] - fm["stress"]).max() < 1e-8


def test_coulomb_2d_real_gamma_vs_complex():
    st = co_box(a=12.0, lz=24.0)
    out = {}
    for rg in (1, 0):
        with System(ecut=12.0, xc="pbe", nbands=8, real_gamma=rg, coulomb_truncation="2d", **st) as s:
            assert s.get_i("real_gamma") == rg
            r = s.scf(**TIGHT_US)
            assert r["converged"]
            out[rg] = (r, s.forces_and_stress())
    (r1, f1), (r0, f0) = out[1], out[0]
    assert abs(r1["energy"] - r0["energy"]) < 1e-10
    assert np.abs(f1["forces"] - f0["forces"]).max() < 1e-8
    assert np.abs(f1["stress"] - f0["stress"]).max() < 1e-9


def test_coulomb_2d_dual_grid_parity():
    st = al111_slab(layers=2, adsorbate="O", lz=28.0)
    out = {}
    for dual in (1, 0):
        with System(ecut=12.0, ecut_rho=96.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=10,
                    smearing="marzari-vanderbilt", dual_grid=dual, coulomb_truncation="2d", **st) as s:
            assert s.get_i("dual_grid") == dual
            r = s.scf(smearing_width=0.015, **TIGHT_US)
            assert r["converged"]
            out[dual] = (r, s.forces_and_stress())
    (r1, f1), (r0, f0) = out[1], out[0]
    assert abs(r1["energy"] - r0["energy"]) < 2e-9
    assert np.abs(f1["forces"] - f0["forces"]).max() < 2e-7
    assert np.abs(f1["stress"] - f0["stress"]).max() < 2e-8


def test_coulomb_2d_set_positions_and_adopt_warm_restart():
    st = al111_slab(layers=2, adsorbate="O", lz=28.0)
    build = dict(ecut=12.0, kmesh=(2, 2, 1), symmetry=False, xc="pbe", nbands=10,
                 smearing="marzari-vanderbilt", coulomb_truncation="2d")
    run = dict(smearing_width=0.015, **TIGHT_US)
    frac1 = st["frac"].copy()
    frac1[-1, 2] += 0.01

    with System(**build, **st) as s:
        assert s.scf(**run)["converged"]
        s.set_positions(frac1)
        r1 = s.scf(**run)
        assert r1["converged"] and r1["restarted"]
        f1 = s.forces_and_stress()

        with System(**build, **{**st, "frac": frac1}) as sc:
            rc = sc.scf(**run)
            fc = sc.forces_and_stress()
        assert abs(r1["energy"] - rc["energy"]) < 5e-9
        assert np.abs(f1["forces"] - fc["forces"]).max() < 2e-6
        assert np.abs(f1["stress"] - fc["stress"]).max() < 5e-8

        cell_s = strained(st["cell"], np.diag([0.002, 0.002, 0.0]))
        with System(**build, **{**st, "cell": cell_s, "frac": frac1}) as b:
            b.adopt(s)
            rb = b.scf(**run)
            assert rb["converged"] and rb["restarted"]
            fb = b.forces_and_stress()
        with System(**build, **{**st, "cell": cell_s, "frac": frac1}) as bc:
            rbc = bc.scf(**run)
            fbc = bc.forces_and_stress()
        assert abs(rb["energy"] - rbc["energy"]) < 5e-9
        assert np.abs(fb["forces"] - fbc["forces"]).max() < 2e-6
        assert np.abs(fb["stress"] - fbc["stress"]).max() < 5e-8

        # adopt() must refuse mismatched coulomb_truncation.
        with System(**{**build, "coulomb_truncation": "none"}, **{**st, "cell": cell_s, "frac": frac1}) as bad:
            with pytest.raises(RuntimeError):
                bad.adopt(s)


def test_coulomb_2d_direct_min():
    """direct_min=2 reaches the SCF ground state on both insulator h-BN and metallic Al(111)+O in 2D."""
    # 1. Insulator h-BN (scf_direct.cu).
    st_bn = hbn_sheet(lz=24.0)
    build_bn = dict(ecut=14.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=8, coulomb_truncation="2d")
    with System(**build_bn, **st_bn) as s:
        r0 = s.scf(**TIGHT_US)
        f0 = s.forces_and_stress()
    with System(**build_bn, direct_min=2, **st_bn) as s:
        r1 = s.scf(**TIGHT_US, direct_min=2)
        assert r1["converged"] and r1["direct_iterations"] > 0
        f1 = s.forces_and_stress()
    assert abs(r1["energy"] - r0["energy"]) < 5e-9
    assert np.abs(f1["forces"] - f0["forces"]).max() < 2e-6
    assert np.abs(f1["stress"] - f0["stress"]).max() < 2e-7

    # 2. Metallic slab Al(111) + O (scf_direct_ensemble.cu).
    st_al = al111_slab(layers=2, adsorbate="O", lz=28.0)
    build_al = dict(ecut=12.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=10,
                    smearing="marzari-vanderbilt", coulomb_truncation="2d")
    with System(**build_al, **st_al) as s:
        rm0 = s.scf(smearing_width=0.02, **TIGHT_US)
        fm0 = s.forces()["forces"]
    with System(**build_al, direct_min=2, **st_al) as s:
        rm1 = s.scf(smearing_width=0.02, scf_etol=1e-11, scf_rtol=1e-7, scf_max_iter=200, direct_min=2)
        assert rm1["converged"] and rm1["direct_iterations"] > 0
        fm1 = s.forces()["forces"]
    assert abs(rm1["energy"] - rm0["energy"]) < 1e-8
    assert np.abs(fm1 - fm0).max() < 2e-5


def test_coulomb_2d_cuda_graphs_parity():
    st = al111_slab(layers=2, adsorbate="O", lz=28.0)
    build = dict(ecut=12.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=10,
                 smearing="marzari-vanderbilt", coulomb_truncation="2d")
    out = {}
    for g in (0, 1):
        with System(**build, **st) as s:
            r = s.scf(smearing_width=0.015, scf_etol=1e-11, scf_rtol=1e-8, scf_max_iter=150, cuda_graphs=g)
            assert r["converged"]
            out[g] = (r, s.forces_and_stress())
    (r0, f0), (r1, f1) = out[0], out[1]
    assert r0["graph_replays"] == 0 and r1["graph_replays"] > 0
    assert r1["iterations"] == r0["iterations"]
    assert abs(r1["energy"] - r0["energy"]) < 1e-10
    assert np.abs(f1["forces"] - f0["forces"]).max() < 1e-8
    assert np.abs(f1["stress"] - f0["stress"]).max() < 1e-9


@pytest.mark.parametrize("mode", ["k_split", "band_split"])
def test_coulomb_2d_multi_gpu_parity(mode):
    if mode == "k_split":
        st = al111_slab(layers=2, adsorbate="O", lz=28.0)
        build = dict(ecut=12.0, kmesh=(2, 2, 1), symmetry=False, xc="pbe", nbands=10,
                     smearing="marzari-vanderbilt", coulomb_truncation="2d")
        run = dict(smearing_width=0.015, **TIGHT_US)
    else:
        st = co_box(a=12.0, lz=24.0)
        build = dict(ecut=12.0, xc="pbe", nbands=8, coulomb_truncation="2d")
        run = dict(**TIGHT_US)

    out = []
    for gpus in (None, G2):
        extra = {} if gpus is None else dict(gpus=gpus)
        with System(**build, **extra, **st) as s:
            r = s.scf(**run)
            assert r["converged"]
            out.append((r, s.forces_and_stress()))
    (r1, f1), (r2, f2) = out
    assert abs(r1["energy"] - r2["energy"]) < 1e-10
    assert np.abs(f1["forces"] - f2["forces"]).max() < 1e-8
    assert np.abs(f1["stress"] - f2["stress"]).max() < 1e-9


def test_coulomb_2d_folding_2x2x1_slab():
    """2x2x1 slab folding under 2D truncation keeps a3 intact and scales extensive vs intensive quantities."""
    motif = al111_slab(layers=2, adsorbate="O", lz=28.0)
    big = repeat_cell(motif, (2, 2, 1))
    params = dict(ecut=12.0, kmesh=(1, 1, 1), xc="pbe", nbands=40, smearing="marzari-vanderbilt",
                  coulomb_truncation="2d")
    run = dict(smearing_width=0.02, **TIGHT_US)

    out = folding.calculate(big, params, **run)
    assert out["converged"] and out["copies"] == 4
    fft = out["supercell_fft"]
    assert fft is not None

    with System(fft1=fft[0], fft2=fft[1], fft3=fft[2], symmetry=False, **params, **big) as s:
        r = s.scf(**run)
        assert r["converged"]
        fs = s.forces_and_stress()
        pp = s.planar_potential()

    nat = len(big["atom_species"])
    assert abs(out["energy"] - r["energy"]) < 2e-8 * nat
    assert abs(out["dipole"] - r["dipole"]) < 1e-6
    assert abs(out["work_function_low"] - r["work_function_low"]) * HA_TO_EV < 1e-5
    assert abs(out["work_function_high"] - r["work_function_high"]) * HA_TO_EV < 1e-5
    assert np.abs(out["forces"] - fs["forces"]).max() < 2e-6
    assert np.abs(out["stress"] - fs["stress"]).max() < 5e-8
    assert np.abs(out["v_elstat_planar"] - pp["v_elstat"]).max() < 1e-6


def test_coulomb_2d_ase_calculator_pbc_and_work_functions():
    """ASE pbc=(True, True, False) accepted for coulomb_truncation='2d' and work functions match System."""
    st = al111_slab(layers=2, adsorbate="O", lz=34.0)
    pp_map = {"Al": util.dojo("Al"), "O": util.dojo("O")}
    atoms = Atoms(
        symbols=["Al", "Al", "O"],
        scaled_positions=st["frac"],
        cell=st["cell"] * Bohr,
        pbc=(True, True, False),
    )
    calc = LoupDFT(
        pseudopotentials=pp_map, ecut=12.0 * Hartree, kpts=(2, 2, 1), xc="pbe", nbands=10,
        smearing=("marzari-vanderbilt", 0.015 * Hartree), symmetry=True, remove_net_force=False,
        coulomb_truncation="2D", scf=dict(scf_etol=1e-11, scf_rtol=1e-9),
    )
    atoms.calc = calc
    e_ev = atoms.get_potential_energy()
    f_ev = atoms.get_forces()
    dip_ase = atoms.get_dipole_moment()
    wf_low_ev, wf_high_ev = calc.get_work_functions()
    v_low_ev, v_high_ev = calc.get_vacuum_levels()
    planar_ase = calc.get_planar_potential()

    with System(ecut=12.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=10,
                smearing="marzari-vanderbilt", coulomb_truncation="2d", **st) as s:
        r = s.scf(smearing_width=0.015, scf_etol=1e-11, scf_rtol=1e-9)
        fs = s.forces()
        planar_sys = s.planar_potential()

    assert abs(e_ev - r["energy"] * Hartree) < 1e-7
    assert np.abs(f_ev - fs["forces"] * Hartree / Bohr).max() < 1e-6
    assert np.allclose(dip_ase, [0.0, 0.0, r["dipole"] * Bohr], atol=1e-8)
    assert abs(v_low_ev - r["v_vac_low"] * Hartree) < 1e-7
    assert abs(v_high_ev - r["v_vac_high"] * Hartree) < 1e-7
    assert abs(wf_low_ev - r["work_function_low"] * Hartree) < 1e-7
    assert abs(wf_high_ev - r["work_function_high"] * Hartree) < 1e-7
    assert np.allclose(planar_ase["v_elstat"], planar_sys["v_elstat"] * Hartree, atol=1e-7)
    calc.close()

    # pbc=(True, True, False) must be refused when coulomb_truncation='none', and pbc=False always refused.
    atoms_none = atoms.copy()
    atoms_none.calc = LoupDFT(pseudopotentials=pp_map, ecut=12.0 * Hartree, coulomb_truncation="none")
    with pytest.raises(ValueError):
        atoms_none.get_potential_energy()

    atoms_0d = atoms.copy()
    atoms_0d.pbc = False
    atoms_0d.calc = LoupDFT(pseudopotentials=pp_map, ecut=12.0 * Hartree, coulomb_truncation="2d")
    with pytest.raises(ValueError):
        atoms_0d.get_potential_energy()

    atoms_zero_c = atoms.copy()
    cell_zero = np.array(atoms.cell, dtype=float)
    cell_zero[2] = 0.0
    atoms_zero_c.set_cell(cell_zero, scale_atoms=False)
    atoms_zero_c.calc = LoupDFT(pseudopotentials=pp_map, ecut=12.0 * Hartree, coulomb_truncation="2d")
    with pytest.raises(ValueError):
        atoms_zero_c.get_potential_energy()


def test_coulomb_2d_elastic_guards_and_stiffness_2d():
    """3D elastic.stiffness/cubic refused for 2D; elastic.stiffness_2d returns isotropic 2D moduli of graphene."""
    st = graphene(a=4.65, lz=24.0)
    params = dict(ecut=14.0, kmesh=(3, 3, 1), symmetry=True, xc="pbe", nbands=8,
                  smearing="marzari-vanderbilt", coulomb_truncation="2d")
    with pytest.raises(ValueError):
        elastic.stiffness(st, params)
    with pytest.raises(ValueError):
        elastic.cubic(st, params)

    res = elastic.stiffness_2d(st, params, h=1e-3, smearing_width=0.02, scf_etol=1e-11, scf_rtol=1e-9)
    c_nm = res["C_n_per_m"]
    c_au = res["C_ha_bohr2"]
    assert c_au.shape == (3, 3) and res["sigma0"].shape == (3,)
    assert res["asymmetry"] < 2e-5
    assert np.allclose(c_nm, c_au * elastic.N_PER_M, atol=1e-9)
    # Hexagonal 2D sheet is elastically isotropic in-plane: C11 == C22 > C12 > 0 and C66 == (C11 - C12) / 2.
    assert abs(c_nm[0, 0] - c_nm[1, 1]) < 2.0
    assert abs(c_nm[0, 2]) < 2.0 and abs(c_nm[1, 2]) < 2.0
    assert abs(c_nm[2, 2] - 0.5 * (c_nm[0, 0] - c_nm[0, 1])) < 5.0
    assert 200.0 < c_nm[0, 0] < 500.0, c_nm


def test_coulomb_2d_fail_fast_guards():
    """Verify hard guards: d_ion >= L_z/2 (commit & set_positions), tilted cell, 2D+dipfield,
    label_packed, nmr, and build-time key refusal after commit()."""
    st_co = co_box(a=12.0, lz=24.0)

    # 1. Atomic z-span d_ion >= L_z / 2 at commit().
    st_thick = dict(
        cell=np.diag([10.0, 10.0, 16.0]),
        species=[util.dojo("C"), util.dojo("O")],
        atom_species=[0, 1],
        frac=np.array([[0.5, 0.5, 0.25], [0.5, 0.5, 0.75]]),  # d_ion = 8.0 == L_z / 2
    )
    with pytest.raises((LoupDFTError, RuntimeError)):
        System(ecut=10.0, xc="pbe", nbands=8, coulomb_truncation="2d", **st_thick)

    # 2. Moving atoms so d_ion >= L_z / 2 via set_positions().
    with System(ecut=10.0, xc="pbe", nbands=8, coulomb_truncation="2d", **st_co) as s:
        bad_frac = np.array([[0.5, 0.5, 0.20], [0.5, 0.5, 0.70]])  # span = 12.0 == L_z / 2
        with pytest.raises((LoupDFTError, RuntimeError)):
            s.set_positions(bad_frac)

    # 3. Tilted cells (a2 not along z, or a0/a1 out of xy-plane).
    tilted_a3 = dict(st_co, cell=np.array([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [1.0, 0.0, 24.0]]))
    tilted_a1 = dict(st_co, cell=np.array([[12.0, 0.0, 0.5], [0.0, 12.0, 0.0], [0.0, 0.0, 24.0]]))
    for bad_st in (tilted_a3, tilted_a1):
        with pytest.raises((LoupDFTError, RuntimeError)):
            System(ecut=10.0, xc="pbe", nbands=8, coulomb_truncation="2d", **bad_st)

    # 4. Mutual exclusion: 2D + dipole_correction=True.
    with pytest.raises((LoupDFTError, RuntimeError)):
        System(ecut=10.0, xc="pbe", nbands=8, coulomb_truncation="2d", dipole_correction=True, **st_co)

    # 5. Build-time key refusal after commit() and label_packed refusal.
    with System(ecut=10.0, xc="pbe", nbands=8, coulomb_truncation="2d", **st_co) as s:
        with pytest.raises((LoupDFTError, RuntimeError)):
            s.set(coulomb_truncation="none")
        frames = np.array([st_co["frac"], st_co["frac"] + np.array([[0, 0, 0.002], [0, 0, -0.002]])])
        with pytest.raises((LoupDFTError, RuntimeError)):
            s.label_packed(frames, forces=False)

    # 6. NMR refused with 2D Coulomb truncation.
    st_si_gipaw = dict(
        cell=np.diag([10.0, 10.0, 20.0]),
        species=[_pseudo("Si.pbe-tm-gipaw.UPF2")],
        atom_species=[0, 0],
        frac=np.array([[0.5, 0.5, 0.42], [0.5, 0.5, 0.58]]),
    )
    with pytest.raises((LoupDFTError, RuntimeError, ValueError)):
        with System(ecut=10.0, xc="pbe_qe", nbands=8, nmr=1, coulomb_truncation="2d", **st_si_gipaw) as s:
            s.scf(scf_etol=1e-9, scf_rtol=1e-7)
            s.nmr()
