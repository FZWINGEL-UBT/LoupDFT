"""Self-consistent z-dipole correction, external sawtooth electric fields, vacuum levels, and work functions.

References:
  - J. Neugebauer & M. Scheffler, Phys. Rev. B 46, 16067 (1992).
  - L. Bengtsson, Phys. Rev. B 59, 12301 (1999).
  - Quantum ESPRESSO 7.6 (PW/src/extfield.f90, compute_dip.f90, add_efield.f90, printpot.f90).
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import PropertyNotImplementedError
from ase.units import Bohr, Hartree

from loupdft import elastic, folding, qe
from loupdft._lib import LoupDFTError
from loupdft.calculator import LoupDFT
from loupdft.pyref import fields as rf
from loupdft.pyref.ewald import strained
from loupdft.pyref.upf import read_upf
from loupdft.system import System

import util
from test_folding import repeat as repeat_cell
from test_g2_fields import hermitian_field, model_density

HA_TO_EV = 27.211386245988
G2 = os.environ.get("LOUPDFT_TEST_GPUS2", "0,0")
TIGHT = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=200)
TIGHT_US = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=200)


def _pseudo(filename: str) -> str:
    p = util.PSEUDO_DIR / filename
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run tools/collect_pseudos.sh")
    return str(p)


def _hex_cell(a: float, lz: float) -> np.ndarray:
    return np.array([
        [a, 0.0, 0.0],
        [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
        [0.0, 0.0, lz],
    ])


def _next_even_smooth(n: int) -> int:
    """Smallest even 5-smooth integer >= n (so +0.5 fractional shifts align with FFT planes)."""
    while True:
        if n % 2 == 0:
            x = n
            for p in (2, 3, 5):
                while x % p == 0:
                    x //= p
            if x == 1:
                return n
        n += 1


def _area(cell: np.ndarray) -> float:
    return float(np.linalg.norm(np.cross(cell[0], cell[1])))


def co_box(a: float = 12.0, lz: float = 24.0, bond: float = 2.132, z_shift: float = 0.0,
           o_oncv: bool = False) -> dict:
    """Polar CO molecule oriented along +z (10 valence electrons, closed-shell insulator)."""
    z0 = 0.5 + z_shift
    frac = np.array([
        [0.5, 0.5, z0 - 0.5 * bond / lz],
        [0.5, 0.5, z0 + 0.5 * bond / lz],
    ])
    return dict(
        cell=np.diag([a, a, lz]),
        species=[util.dojo("C"), util.upf("O") if o_oncv else util.dojo("O")],
        atom_species=[0, 1],
        frac=frac,
    )


def h2o_box(a: float = 12.0, lz: float = 24.0) -> dict:
    """Polar H2O molecule oriented along +z (8 valence electrons, non-NLCC H.dojo + O_ONCV)."""
    dx = 1.43 / a
    dz = 1.11 / lz
    frac = np.array([
        [0.5, 0.5, 0.50],
        [0.5 + dx, 0.5, 0.50 + dz],
        [0.5 - dx, 0.5, 0.50 + dz],
    ])
    return dict(
        cell=np.diag([a, a, lz]),
        species=[util.upf("O"), util.dojo("H")],
        atom_species=[0, 1, 1],
        frac=frac,
    )


def ag111_o_slab(layers: int = 2, lz: float = 30.0) -> dict:
    """Hexagonal Ag(111) slab + fcc-hollow O (non-NLCC Ag_ONCV + O_ONCV, C_3v nsym=6)."""
    a_fcc = 7.72
    a = a_fcc / np.sqrt(2.0)
    d111 = a_fcc / np.sqrt(3.0)
    xy_stack = [(0.0, 0.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0 / 3.0)]
    xy = [xy_stack[i % 3] for i in range(layers)] + [xy_stack[layers % 3]]
    z_bohr = [i * d111 for i in range(layers)] + [(layers - 1) * d111 + 2.40]
    z_arr = np.asarray(z_bohr, dtype=float)
    z_frac = 0.5 + (z_arr - 0.5 * (z_arr[0] + z_arr[-1])) / lz
    frac = np.array([[x, y, z] for (x, y), z in zip(xy, z_frac)])
    return dict(
        cell=_hex_cell(a, lz),
        species=[util.upf("Ag"), util.upf("O")],
        atom_species=[0] * layers + [1],
        frac=frac,
    )


def al111_slab(layers: int = 3, adsorbate: str | None = "O", o_us: bool = False,
               lz: float = 30.0, z_shift: float = 0.0, d_ads: float = 2.15,
               o_oncv: bool = False) -> dict:
    """Hexagonal Al(111) slab (gamma=120 deg) with optional fcc-hollow O adsorbate (C_3v, nsym=6)."""
    a_fcc = 7.63
    a = a_fcc / np.sqrt(2.0)
    d111 = a_fcc / np.sqrt(3.0)
    xy_stack = [(0.0, 0.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0 / 3.0)]
    z_bohr = [i * d111 for i in range(layers)]
    xy = [xy_stack[i % 3] for i in range(layers)]
    species = [util.dojo("Al")]
    atom_species = [0] * layers
    if adsorbate == "O":
        # Place O on the next fcc-hollow site (preserving exact C_3v symmetry).
        xy.append(xy_stack[layers % 3])
        z_bohr.append((layers - 1) * d111 + d_ads)
        o_pp = _pseudo("O.pbe-rrkjus-gipaw-dc.UPF2") if o_us else (util.upf("O") if o_oncv else util.dojo("O"))
        species.append(o_pp)
        atom_species.append(1)
    z_arr = np.asarray(z_bohr, dtype=float)
    z_frac = 0.5 + z_shift + (z_arr - 0.5 * (z_arr[0] + z_arr[-1])) / lz
    frac = np.array([[x, y, z] for (x, y), z in zip(xy, z_frac)])
    return dict(cell=_hex_cell(a, lz), species=species, atom_species=atom_species, frac=frac)


def au111_co_slab(layers: int = 3, lz: float = 36.0, z_shift: float = 0.0, o_oncv: bool = False) -> dict:
    """Hexagonal Au(111) slab + vertical on-top CO adsorbate (PBE NC, C_3v nsym=6)."""
    a_fcc = 7.71
    a = a_fcc / np.sqrt(2.0)
    d111 = a_fcc / np.sqrt(3.0)
    xy_stack = [(0.0, 0.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0 / 3.0)]
    xy = [xy_stack[i % 3] for i in range(layers)]
    top_xy = xy[-1]
    z_top = (layers - 1) * d111
    z_bohr = [i * d111 for i in range(layers)] + [z_top + 3.80, z_top + 3.80 + 2.15]
    xy += [top_xy, top_xy]
    z_arr = np.asarray(z_bohr, dtype=float)
    z_frac = 0.5 + z_shift + (z_arr - 0.5 * (z_arr[0] + z_arr[-1])) / lz
    frac = np.array([[x, y, z] for (x, y), z in zip(xy, z_frac)])
    return dict(
        cell=_hex_cell(a, lz),
        species=[util.dojo("Au"), util.dojo("C"), util.upf("O") if o_oncv else util.dojo("O")],
        atom_species=[0] * layers + [1, 2],
        frac=frac,
    )


def au111_o_paw_slab(layers: int = 3, lz: float = 32.0) -> dict:
    """Hexagonal Au(111) 3L + fcc-hollow O (JTH 1.1 PAW PBE, C_3v, non-overlapping PAW spheres)."""
    a_fcc = 7.71
    a = a_fcc / np.sqrt(2.0)
    d111 = a_fcc / np.sqrt(3.0)
    xy_stack = [(0.0, 0.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0 / 3.0)]
    xy = [xy_stack[i % 3] for i in range(layers)] + [xy_stack[layers % 3]]
    z_bohr = [i * d111 for i in range(layers)] + [(layers - 1) * d111 + 2.55]
    z_arr = np.asarray(z_bohr, dtype=float)
    z_frac = 0.5 + (z_arr - 0.5 * (z_arr[0] + z_arr[-1])) / lz
    frac = np.array([[x, y, z] for (x, y), z in zip(xy, z_frac)])
    return dict(
        cell=_hex_cell(a, lz),
        species=[util.jth("Au"), util.jth("O")],
        atom_species=[0] * layers + [1],
        frac=frac,
    )


def pt111_o_paw_slab(layers: int = 3, lz: float = 32.0) -> dict:
    """Hexagonal Pt(111) 3L + fcc-hollow O (JTH 1.1 PAW PBE, non-overlapping PAW spheres)."""
    a_fcc = 7.41
    a = a_fcc / np.sqrt(2.0)
    d111 = a_fcc / np.sqrt(3.0)
    xy_stack = [(0.0, 0.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0 / 3.0)]
    xy = [xy_stack[i % 3] for i in range(layers)] + [xy_stack[layers % 3]]
    z_bohr = [i * d111 for i in range(layers)] + [(layers - 1) * d111 + 2.65]
    z_arr = np.asarray(z_bohr, dtype=float)
    z_frac = 0.5 + (z_arr - 0.5 * (z_arr[0] + z_arr[-1])) / lz
    frac = np.array([[x, y, z] for (x, y), z in zip(xy, z_frac)])
    return dict(
        cell=_hex_cell(a, lz),
        species=[util.jth("Pt"), util.jth("O")],
        atom_species=[0] * layers + [1],
        frac=frac,
    )


def au111_n_us_slab(layers: int = 3, lz: float = 32.0) -> dict:
    """Hexagonal Au(111) 3L + fcc-hollow N (LDA USPP Au_us + N_ONCV_LDA)."""
    a_fcc = 7.71
    a = a_fcc / np.sqrt(2.0)
    d111 = a_fcc / np.sqrt(3.0)
    xy_stack = [(0.0, 0.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0 / 3.0)]
    xy = [xy_stack[i % 3] for i in range(layers)] + [xy_stack[layers % 3]]
    z_bohr = [i * d111 for i in range(layers)] + [(layers - 1) * d111 + 2.40]
    z_arr = np.asarray(z_bohr, dtype=float)
    z_frac = 0.5 + (z_arr - 0.5 * (z_arr[0] + z_arr[-1])) / lz
    frac = np.array([[x, y, z] for (x, y), z in zip(xy, z_frac)])
    return dict(
        cell=_hex_cell(a, lz),
        species=[util.upf("Au_us"), util.upf("N")],
        atom_species=[0] * layers + [1],
        frac=frac,
    )


def h_si111_f_slab(lz: float = 32.0) -> dict:
    """Asymmetric H-Si(111)-F 2-bilayer hexagonal slab (24 electrons, wide-gap insulator, F has NLCC)."""
    a_cub = 10.26
    a = a_cub / np.sqrt(2.0)
    d_intra = np.sqrt(3.0) / 12.0 * a_cub
    d_inter = np.sqrt(3.0) / 4.0 * a_cub
    z_bohr = np.array([
        -2.80,
        0.0,
        d_intra,
        d_intra + d_inter,
        2.0 * d_intra + d_inter,
        2.0 * d_intra + d_inter + 3.05,
    ])
    z_frac = 0.5 + (z_bohr - 0.5 * (z_bohr[0] + z_bohr[-1])) / lz
    xy = [
        (0.0, 0.0),
        (0.0, 0.0),
        (1.0 / 3.0, 2.0 / 3.0),
        (1.0 / 3.0, 2.0 / 3.0),
        (2.0 / 3.0, 1.0 / 3.0),
        (2.0 / 3.0, 1.0 / 3.0),
    ]
    frac = np.array([[x, y, z] for (x, y), z in zip(xy, z_frac)])
    return dict(
        cell=_hex_cell(a, lz),
        species=[util.dojo("H"), util.upf("Si"), util.upf("F")],
        atom_species=[0, 1, 1, 1, 1, 2],
        frac=frac,
    )


def fe001_o_paw_slab(lz: float = 28.0) -> dict:
    """Spin-polarized BCC Fe(001) 2L + 4-fold hollow O (JTH 1.1 PAW PBE, C_4v nsym=8)."""
    a = 5.40
    z_bohr = np.array([0.0, 0.5 * a, 0.5 * a + 1.40])
    z_frac = 0.5 + (z_bohr - 0.5 * (z_bohr[0] + z_bohr[-1])) / lz
    frac = np.array([
        [0.0, 0.0, z_frac[0]],
        [0.5, 0.5, z_frac[1]],
        [0.0, 0.0, z_frac[2]],
    ])
    return dict(
        cell=np.diag([a, a, lz]),
        species=[util.jth("Fe"), util.jth("O")],
        atom_species=[0, 0, 1],
        frac=frac,
    )


def _species_z(st: dict) -> np.ndarray:
    upfs = [read_upf(p) for p in st["species"]]
    return np.array([upfs[i].zval for i in st["atom_species"]], dtype=float)


# =============================================================================
# 1. G2 / G4 Operator & Variational Functional-Derivative Tests
# =============================================================================


def test_sawtooth_and_auto_emaxpos_properties():
    """Verify sawtooth periodicity, continuity, zero mean, slopes, and auto-gap placement."""
    w = 0.1
    emax = 0.95  # jump spans [0.95, 1.0) U [0.0, 0.05] (wrap-around)
    s = np.linspace(0.0, 1.0, 10000, endpoint=False)
    sw = rf.sawtooth(emax, w, s)
    assert abs(sw.mean()) < 1e-12
    assert abs(rf.sawtooth(emax, w, 0.25) - rf.sawtooth(emax, w, 1.25)) < 1e-14
    # Physical region slope == +1, jump region slope == -(1-w)/w (piecewise linear: h = 1e-3 has zero truncation).
    h = 1e-3
    assert abs((rf.sawtooth(emax, w, 0.5 + h) - rf.sawtooth(emax, w, 0.5 - h)) / (2 * h) - 1.0) < 1e-12
    assert abs((rf.sawtooth(emax, w, 0.0 + h) - rf.sawtooth(emax, w, 0.0 - h)) / (2 * h) + (1.0 - w) / w) < 1e-12
    # Auto placement for centered and wrapped slabs puts jump midpoint in the largest vacuum gap.
    st0 = al111_slab(layers=2, lz=26.0, z_shift=0.0)
    st1 = al111_slab(layers=2, lz=26.0, z_shift=0.5)
    e0 = rf.find_auto_emaxpos(st0["frac"], w)
    e1 = rf.find_auto_emaxpos(st1["frac"], w)
    assert abs(((e0 + 0.5 * w) % 1.0) - 0.0) < 1e-12 or abs(((e0 + 0.5 * w) % 1.0) - 1.0) < 1e-12
    assert abs(((e1 - e0 - 0.5) % 1.0)) < 1e-12


@pytest.mark.parametrize("dipfield,eamp,emaxpos,nspin", [
    (True, 0.0, "auto", 1),
    (True, 0.0, 0.05, 1),
    (True, 0.004, "auto", 1),
    (False, 0.004, 0.95, 1),
    (True, 0.0, "auto", 2),
])
def test_dipole_operator_and_planar_elstat_match_pyref(dipfield, eamp, emaxpos, nspin):
    """Compare GPU dipole operator and planar electrostatic potential against independent pyref (<= 1e-12)."""
    st = al111_slab(layers=2, lz=24.0)
    z = _species_z(st)
    with System(ecut=10.0, xc="pbe", nspin=nspin, dipole_correction=dipfield, dipole_emaxpos=emaxpos,
                dipole_eopreg=0.1, dipole_eamp=eamp, **st) as s:
        rng = np.random.default_rng(19)
        miller, rho = model_density(s, st, rng, nspin)
        got = s.test_dipole(rho)
        emax_used = s.get_d("dipole_emaxpos_used")
        ref_vsaw, ref_ed, ref_fd, ref_sd, ref_info = rf.dipole_correction(
            st["cell"], s.fft_dims, rho, st["frac"], z, emaxpos=emaxpos, eopreg=0.1, eamp=eamp, dipfield=dipfield,
        )
        assert abs(emax_used - ref_info["emaxpos"]) < 1e-12
        assert np.abs(got["v_saw"] - ref_vsaw.ravel()).max() < 1e-12 * max(1.0, np.abs(ref_vsaw).max())
        assert abs(got["e_dipole"] - ref_ed) < 1e-12 * max(1.0, abs(ref_ed))
        assert abs(got["dipole"] - ref_info["dipole"]) < 1e-12 * max(1.0, abs(ref_info["dipole"]))
        assert abs(got["dipole_el"] - ref_info["dipole_el"]) < 1e-12 * max(1.0, abs(ref_info["dipole_el"]))
        assert abs(got["dipole_ion"] - ref_info["dipole_ion"]) < 1e-12 * max(1.0, abs(ref_info["dipole_ion"]))
        assert abs(got["dipole_field"] - ref_info["dipole_field"]) < 1e-12 * max(1.0, abs(ref_info["dipole_field"]))
        assert np.abs(got["forces_dipole"] - ref_fd).max() < 1e-12 * max(1.0, np.abs(ref_fd).max())
        assert np.abs(got["stress_dipole"] - ref_sd).max() < 1e-12 * max(1.0, np.abs(ref_sd).max())

        # Planar electrostatic potential V_loc + V_H + V_saw (strictly excluding V_xc).
        pp = s.test_elstat_planar(rho)
        vloc_g = s.array("vloc_g", np.complex128, (s.ng,))
        ref_v1d, ref_r1d = rf.planar_elstat(
            st["cell"], miller, s.fft_dims, rho, vloc_g, coulomb_2d=False,
            dipole_opt=dict(frac=st["frac"], z=z, emaxpos=emaxpos, eopreg=0.1, eamp=eamp, dipfield=dipfield),
        )
        assert np.allclose(pp["z"], np.arange(s.fft_dims[2]) / s.fft_dims[2], atol=1e-14)
        assert np.abs(pp["v_elstat"] - ref_v1d).max() < 1e-12 * max(1.0, np.abs(ref_v1d).max())
        assert np.abs(pp["rho"] - ref_r1d).max() < 1e-12 * max(1.0, np.abs(ref_r1d).max())


@pytest.mark.parametrize("dipfield,eamp", [(True, 0.0), (True, 0.004), (False, 0.004)])
@pytest.mark.parametrize("nspin", [1, 2])
def test_dipole_potential_is_functional_derivative_of_energy(dipfield, eamp, nspin):
    """(E[rho + h d] - E[rho - h d]) / (2 h) == int v_eff d across all 3 dipole/eamp modes (<= 1e-8)."""
    st = al111_slab(layers=2, lz=24.0)
    with System(ecut=10.0, xc="pbe", nspin=nspin, dipole_correction=dipfield, dipole_emaxpos="auto",
                dipole_eopreg=0.1, dipole_eamp=eamp, **st) as s:
        rng = np.random.default_rng(29)
        miller, rho = model_density(s, st, rng, nspin)
        dvol = s.get_d("volume") / s.nfft
        d = np.array([
            rf.to_grid(miller, hermitian_field(miller, rng, decay=0.8), s.fft_dims).real
            for _ in range(nspin)
        ])
        d *= 0.02 * rho.min() / np.abs(d).max()

        # 1. Isolated dipole functional derivative: dE_dip / drho == v_saw.
        h = 1e-3
        dip0 = s.test_dipole(rho)
        fd_dip = (s.test_dipole(rho + h * d)["e_dipole"] - s.test_dipole(rho - h * d)["e_dipole"]) / (2.0 * h)
        an_dip = float((dip0["v_saw"] * d.sum(0)).sum()) * dvol
        assert abs(fd_dip - an_dip) < 1e-10 * max(1.0, abs(an_dip)), (fd_dip, an_dip)

        # 2. Full effective potential derivative: d(E_H + E_xc + E_loc + E_dip)/drho == veff.
        veff, _ = s.potential(rho)
        _, ep = s.potential(rho + h * d)
        _, em = s.potential(rho - h * d)
        edp = s.test_dipole(rho + h * d)["e_dipole"]
        edm = s.test_dipole(rho - h * d)["e_dipole"]
        e_plus = ep["hartree"] + ep["xc"] + ep["local"] + edp
        e_minus = em["hartree"] + em["xc"] + em["local"] + edm
        fd = (e_plus - e_minus) / (2.0 * h)
        an = float((veff * d).sum()) * dvol
        assert abs(fd - an) < 1e-8 * max(1.0, abs(an)), (fd, an)


# =============================================================================
# 2. Symmetry Invariance (C_3v Preservation & Subgroup Filtering)
# =============================================================================


@pytest.mark.parametrize("case", ["al111_o", "au111_co", "al111_sym"])
def test_dipole_symmetry_invariance_and_subgroup_filtering(case):
    """Dipole correction preserves in-plane C_3v (nsym==6) while stripping z-flips and nonzero t_z."""
    if case == "al111_o":
        st = al111_slab(layers=3, adsorbate="O", lz=30.0)
        build = dict(ecut=14.0, kmesh=(4, 4, 1), xc="pbe", nbands=12, smearing="marzari-vanderbilt",
                     dipole_correction=True, dipole_emaxpos="auto", dipole_eopreg=0.1)
        run = dict(smearing_width=0.015, **TIGHT)
        expect_nsym = 6
    elif case == "au111_co":
        st = au111_co_slab(layers=3, lz=36.0)
        build = dict(ecut=14.0, kmesh=(3, 3, 1), xc="pbe", nbands=42, smearing="marzari-vanderbilt",
                     dipole_correction=True, dipole_emaxpos="auto", dipole_eopreg=0.1)
        run = dict(smearing_width=0.015, **TIGHT)
        expect_nsym = 6
    else:
        st = al111_slab(layers=3, adsorbate=None, lz=30.0)
        # Put middle layer at (0, 0, 0.5) so inversion has zero fractional translation on any FFT grid.
        st["frac"] = st["frac"].copy()
        st["frac"][:, 0] = (st["frac"][:, 0] - 1.0 / 3.0) % 1.0
        st["frac"][:, 1] = (st["frac"][:, 1] - 2.0 / 3.0) % 1.0
        build = dict(ecut=14.0, kmesh=(4, 4, 1), xc="pbe", nbands=10, smearing="marzari-vanderbilt",
                     dipole_correction=True, dipole_emaxpos="auto", dipole_eopreg=0.1)
        run = dict(smearing_width=0.015, **TIGHT)
        expect_nsym = 6
        # Without dipole correction, bare symmetric Al(111) 3L has D_3d (12 ops including z -> -z).
        with System(**{**build, "dipole_correction": False, "symmetry": True}, **st) as s_plain:
            assert s_plain.get_i("nsym") == 12
            rot_plain, _ = s_plain.symmetry_ops
            assert np.any(rot_plain[:, 2, 2] == -1)

    res = {}
    for sym in (False, True):
        with System(symmetry=sym, **build, **st) as s:
            r = s.scf(**run)
            assert r["converged"]
            fs = s.forces_and_stress()
            rot, trans = s.symmetry_ops
            inv_rot, inv_trans, _ = s.invariant_operations
            res[sym] = (r, fs, s.nk, s.get_i("nsym"), rot, trans, inv_rot, inv_trans)

    (r0, f0, nk0, _, _, _, inv_rot0, inv_trans0) = res[False]
    (r1, f1, nk1, nsym1, rot1, trans1, inv_rot1, inv_trans1) = res[True]
    assert nsym1 == expect_nsym and nk1 < nk0
    assert len(inv_rot0) == expect_nsym and len(inv_rot1) == expect_nsym
    # Every retained operation (both symmetry_ops and invariant_operations) must fix z with t_z == 0 mod 1.
    for rots, trans in ((rot1, trans1), (inv_rot0, inv_trans0), (inv_rot1, inv_trans1)):
        for w, t in zip(rots, trans):
            assert w[2, 0] == 0 and w[2, 1] == 0 and w[0, 2] == 0 and w[1, 2] == 0 and w[2, 2] == 1
            assert abs(t[2] - np.round(t[2])) < 1e-6

    nat = len(st["atom_species"])
    assert abs(r1["energy"] - r0["energy"]) < 1e-8 * nat
    assert abs(r1["e_dipole"] - r0["e_dipole"]) < 1e-8 * nat
    assert abs(r1["dipole"] - r0["dipole"]) < 1e-7
    assert np.abs(f1["forces"] - f0["forces"]).max() < 1e-7
    assert np.abs(f1["stress"] - f0["stress"]).max() < 1e-8
    assert abs(r1["work_function_low"] - r0["work_function_low"]) * HA_TO_EV < 1e-6
    assert abs(r1["work_function_high"] - r0["work_function_high"]) * HA_TO_EV < 1e-6


# =============================================================================
# 3. Wrapped Slab z-Shift Invariance
# =============================================================================


def test_wrapped_slab_z_shift_invariance():
    """Shifting a slab by +0.5 along z (across the z=0 boundary) and shifting emaxpos by +0.5 mod 1 leaves
    energy, dipole, forces, stress, and both work functions invariant to <= 1e-10."""
    st0 = al111_slab(layers=2, adsorbate="O", lz=28.0, z_shift=0.0)
    st1 = al111_slab(layers=2, adsorbate="O", lz=28.0, z_shift=0.5)
    # Pick an even fft3 so the +0.5 shift maps grid planes onto grid planes with zero egg-box difference.
    with System(ecut=12.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=10,
                smearing="marzari-vanderbilt", dipole_correction=True, **st0) as probe:
        n1, n2, n3 = probe.fft_dims
    n3 = _next_even_smooth(n3)

    common = dict(ecut=12.0, fft1=n1, fft2=n2, fft3=n3, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=10,
                  smearing="marzari-vanderbilt", dipole_correction=True, dipole_eopreg=0.1, precision="double")
    run = dict(smearing_width=0.015, **TIGHT)

    for emax0, emax1 in ((0.05, 0.55), ("auto", "auto")):
        with System(dipole_emaxpos=emax0, **common, **st0) as s0:
            r0 = s0.scf(**run)
            assert r0["converged"]
            f0 = s0.forces_and_stress()
        with System(dipole_emaxpos=emax1, **common, **st1) as s1:
            r1 = s1.scf(**run)
            assert r1["converged"]
            f1 = s1.forces_and_stress()

        assert abs(((r1["dipole_emaxpos"] - r0["dipole_emaxpos"] - 0.5) % 1.0)) < 1e-10 or \
               abs(((r1["dipole_emaxpos"] - r0["dipole_emaxpos"] - 0.5) % 1.0) - 1.0) < 1e-10
        assert abs(r1["energy"] - r0["energy"]) < 1e-10
        assert abs(r1["e_dipole"] - r0["e_dipole"]) < 1e-10
        assert abs(r1["dipole"] - r0["dipole"]) < 1e-8
        assert abs(r1["work_function_low"] - r0["work_function_low"]) < 1e-9
        assert abs(r1["work_function_high"] - r0["work_function_high"]) < 1e-9
        assert np.abs(f1["forces"] - f0["forces"]).max() < 1e-8
        assert np.abs(f1["stress"] - f0["stress"]).max() < 1e-9


# =============================================================================
# 4. Quantum ESPRESSO 7.6 Parity (G5 / G6 + .ef1 Planar Potential & Work Functions)
# =============================================================================


def _qe_dipole_cases():
    # Direct < 1e-7 Ha/atom parity is asserted on non-NLCC LDA cases (where QE 7.6 has no vacuum
    # rho_threshold_gga=1e-6 GGA cutoff and no negative-rho_core ABS(rho) evaluation).
    # PBE cases assert BOTH direct total-energy parity (within the documented QE vacuum-XC offset)
    # AND strict < 1e-7 Ha/atom differential (E_dip - E_3D) + forces + e_dipole + .ef1 parity.
    return {
        "h2o_gamma_lda": dict(
            make=lambda: h2o_box(a=12.0, lz=24.0),
            xc="lda_pw_qe", qe_xc="lda_pw", ecut=16.0, ecut_rho=None, mesh=(1, 1, 1), nbands=8,
            nspin=1, smearing="none", width=0.0, start_mag=None,
            dipfield=True, eamp=0.0, emaxpos="auto", ftol=1e-6, diag=None, check_ef1=True, direct_tol=1e-7,
        ),
        "ag111_o_lda": dict(
            make=lambda: ag111_o_slab(layers=2, lz=30.0),
            xc="lda_pw_qe", qe_xc="lda_pw", ecut=16.0, ecut_rho=None, mesh=(2, 2, 1), nbands=28,
            nspin=1, smearing="gaussian", width=0.015, start_mag=None,
            dipfield=True, eamp=0.0, emaxpos="auto", ftol=1e-6, diag=None, check_ef1=True, direct_tol=1e-7,
        ),
        "au111_n_us": dict(
            make=lambda: au111_n_us_slab(layers=3, lz=32.0),
            xc="lda_pz", qe_xc="lda_pz", ecut=14.0, ecut_rho=112.0, mesh=(2, 2, 1), nbands=26,
            nspin=1, smearing="marzari-vanderbilt", width=0.015, start_mag=None,
            dipfield=True, eamp=0.0, emaxpos="auto", ftol=2e-6, diag=None, check_ef1=False, direct_tol=1e-7,
        ),
        "h2o_eamp_lda": dict(
            make=lambda: h2o_box(a=12.0, lz=24.0),
            xc="lda_pw_qe", qe_xc="lda_pw", ecut=16.0, ecut_rho=None, mesh=(1, 1, 1), nbands=8,
            nspin=1, smearing="none", width=0.0, start_mag=None,
            dipfield=False, eamp=0.004, emaxpos=0.05, ftol=1e-6, diag=None, check_ef1=False, direct_tol=1e-7,
        ),
        "co_gamma": dict(
            make=lambda: co_box(a=12.0, lz=24.0, o_oncv=True),
            xc="pbe_qe", qe_xc="pbe", ecut=16.0, ecut_rho=None, mesh=(1, 1, 1), nbands=8,
            nspin=1, smearing="none", width=0.0, start_mag=None,
            dipfield=True, eamp=0.0, emaxpos="auto", ftol=2e-6, diag=None, check_ef1=True, direct_tol=5e-6,
        ),
        "co_k221": dict(
            make=lambda: co_box(a=12.0, lz=24.0, o_oncv=True),
            xc="pbe_qe", qe_xc="pbe", ecut=16.0, ecut_rho=None, mesh=(2, 2, 1), nbands=8,
            nspin=1, smearing="none", width=0.0, start_mag=None,
            dipfield=True, eamp=0.0, emaxpos=0.05, ftol=2e-6, diag=None, check_ef1=False, direct_tol=5e-6,
        ),
        "al111_o_nc": dict(
            make=lambda: al111_slab(layers=3, adsorbate="O", o_oncv=True, lz=30.0),
            xc="pbe_qe", qe_xc="pbe", ecut=14.0, ecut_rho=None, mesh=(2, 2, 1), nbands=12,
            nspin=1, smearing="marzari-vanderbilt", width=0.015, start_mag=None,
            dipfield=True, eamp=0.0, emaxpos="auto", ftol=5e-6, diag=None, check_ef1=True, direct_tol=5e-5,
        ),
        "au111_co_nc": dict(
            make=lambda: au111_co_slab(layers=3, lz=36.0, o_oncv=True),
            xc="pbe_qe", qe_xc="pbe", ecut=16.0, ecut_rho=None, mesh=(2, 2, 1), nbands=42,
            nspin=1, smearing="marzari-vanderbilt", width=0.015, start_mag=None,
            dipfield=True, eamp=0.0, emaxpos="auto", ftol=5e-6, diag=None, check_ef1=True, direct_tol=5e-5,
        ),
        "au111_o_paw": dict(
            make=lambda: au111_o_paw_slab(layers=3, lz=32.0),
            xc="pbe_qe", qe_xc="pbe", ecut=15.0, ecut_rho=90.0, mesh=(2, 2, 1), nbands=26,
            nspin=1, smearing="marzari-vanderbilt", width=0.015, start_mag=None,
            dipfield=True, eamp=0.0, emaxpos="auto", ftol=5e-6, diag="cg", check_ef1=False, direct_tol=2e-5,
        ),
        "al111_o_us": dict(
            make=lambda: al111_slab(layers=3, adsorbate="O", o_us=True, lz=30.0),
            xc="pbe_qe", qe_xc="pbe", ecut=14.0, ecut_rho=112.0, mesh=(2, 2, 1), nbands=12,
            nspin=1, smearing="marzari-vanderbilt", width=0.015, start_mag=None,
            dipfield=True, eamp=0.0, emaxpos="auto", ftol=2e-5, diag=None, check_ef1=False, direct_tol=2e-5,
        ),
        "h_si111_f_nlcc": dict(
            make=lambda: h_si111_f_slab(lz=32.0),
            xc="pbe_qe", qe_xc="pbe", ecut=16.0, ecut_rho=160.0, mesh=(2, 2, 1), nbands=16,
            nspin=1, smearing="none", width=0.0, start_mag=None,
            dipfield=True, eamp=0.0, emaxpos="auto", ftol=5e-6, diag=None, check_ef1=False, direct_tol=5e-5,
        ),
        "fe001_o_spin_paw": dict(
            make=lambda: fe001_o_paw_slab(lz=28.0),
            xc="pbe_qe", qe_xc="pbe", ecut=15.0, ecut_rho=90.0, mesh=(2, 2, 1), nbands=28,
            nspin=2, smearing="gaussian", width=0.02, start_mag=[0.5, 0.0],
            dipfield=True, eamp=0.0, emaxpos="auto", ftol=4e-5, diag="cg", check_ef1=False, direct_tol=5e-5,
            diff_tol=5e-7, df_tol=5e-6, dip_tol=5e-4, fermi_tol=4e-3,
        ),
        "co_eamp_dip_on": dict(
            make=lambda: co_box(a=12.0, lz=24.0, o_oncv=True),
            xc="pbe_qe", qe_xc="pbe", ecut=16.0, ecut_rho=None, mesh=(1, 1, 1), nbands=8,
            nspin=1, smearing="none", width=0.0, start_mag=None,
            dipfield=True, eamp=0.004, emaxpos=0.05, ftol=2e-6, diag=None, check_ef1=False, direct_tol=5e-6,
        ),
        "co_eamp_dip_off": dict(
            make=lambda: co_box(a=12.0, lz=24.0, o_oncv=True),
            xc="pbe_qe", qe_xc="pbe", ecut=16.0, ecut_rho=None, mesh=(1, 1, 1), nbands=8,
            nspin=1, smearing="none", width=0.0, start_mag=None,
            dipfield=False, eamp=0.004, emaxpos=0.05, ftol=2e-6, diag=None, check_ef1=False, direct_tol=5e-6,
        ),
    }


@pytest.mark.qe
@pytest.mark.skipif(not qe.available(), reason="pw.x not found")
@pytest.mark.parametrize("name", sorted(_qe_dipole_cases()))
def test_dipole_scf_forces_and_planar_potential_match_qe(name):
    """Gate G5/G6 against Quantum ESPRESSO 7.6 (tefield + dipfield / eamp + .ef1 planar potential)."""
    cfg = _qe_dipole_cases()[name]
    st = cfg["make"]()
    k, w = util.monkhorst_pack(*cfg["mesh"])
    sys_kw = dict(
        ecut=cfg["ecut"], kpts=k, weights=w, symmetry=False, xc=cfg["xc"], nbands=cfg["nbands"],
        nspin=cfg["nspin"], dipole_correction=cfg["dipfield"], dipole_emaxpos=cfg["emaxpos"],
        dipole_eopreg=0.1, dipole_eamp=cfg["eamp"],
    )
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
        fs = s.forces()
        pp = s.planar_potential()
        emax_used = r["dipole_emaxpos"]

    qe_kw = dict(
        cell=st["cell"], species=st["species"], atom_species=st["atom_species"], frac=st["frac"],
        ecut=cfg["ecut"], kpts=k, weights=w, xc=cfg["qe_xc"], nbnd=cfg["nbands"], nspin=cfg["nspin"],
        smearing=cfg["smearing"], width=cfg["width"], fft=fft, start_mag=cfg["start_mag"], forces=True,
        tefield=True, dipfield=cfg["dipfield"], edir=3, emaxpos=emax_used, eopreg=0.1, eamp=cfg["eamp"],
    )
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

    # On PBE cases (where QE's vacuum rho_threshold_gga=1e-6 and negative-NLCC ABS(rho) shift absolute
    # E_xc by 1e-6..3e-5 Ha), also verify the exact dipole/field shift (E_dip - E_3D) and (F_dip - F_3D)
    # against 3D PBC to strict Gate G5/G6 (< 1e-7 Ha/atom, < 1e-6 Ha/Bohr).
    if cfg["direct_tol"] > 1e-7:
        sys_3d = dict(sys_kw, dipole_correction=False, dipole_eamp=0.0)
        with System(**sys_3d, **st) as s3:
            r3 = s3.scf(**scf_kw)
            assert r3["converged"], name
            f3 = s3.forces()["forces"]
        qe_3d = {kk: vv for kk, vv in qe_kw.items() if kk not in ("tefield", "dipfield", "edir", "emaxpos", "eopreg", "eamp")}
        ref3 = qe.run(**qe_3d)
        assert ref3["converged"] and tuple(ref3["fft"]) == tuple(fft)
        d_shift = (r["energy"] - r3["energy"]) - (ref["energy"] - ref3["energy"])
        diff_tol = cfg.get("diff_tol", 1e-7)
        assert abs(d_shift) < diff_tol * nat, (name, "E_dip-E_3D", d_shift)
        mine_df = mine_f - (f3 - f3.mean(0))
        ref_df = ref["forces"] - ref3["forces"]
        df_tol = cfg.get("df_tol", 2e-6)
        assert np.abs(mine_df - ref_df).max() < df_tol, (name, "F_dip-F_3D", np.abs(mine_df - ref_df).max())

    if cfg["dipfield"]:
        assert ref["e_dipole"] is not None
        assert abs(r["e_dipole"] - ref["e_dipole"]) < 2e-6 * nat
        if ref["dipole"] is not None:
            assert abs(r["dipole"] - ref["dipole"]) < cfg.get("dip_tol", 2e-4)  # QE prints 4 decimals (F15.4)
        if ref["dipole_field"] is not None:
            assert abs(r["dipole_field"] - ref["dipole_field"]) < 1e-4  # QE prints 4 decimals (F15.4)

    if cfg["smearing"] != "none" and ref.get("fermi_ev") is not None:
        fermi_tol = cfg.get("fermi_tol", 1e-3 if cfg["direct_tol"] > 1e-7 else 2e-4)
        assert abs(r["fermi"] * HA_TO_EV - ref["fermi_ev"]) < fermi_tol, (name, r["fermi"] * HA_TO_EV - ref["fermi_ev"])
    if cfg["nspin"] == 2 and ref.get("magnetization") is not None:
        assert abs(r["magnetization"] - ref["magnetization"]) < 6e-3

    # Verify planar electrostatic potential and work functions directly against QE 7.6 .ef1 output.
    if cfg["check_ef1"] and cfg["dipfield"] and cfg["eamp"] == 0.0:
        assert "ef1_v_elstat_ev" in ref, f"QE 7.6 .ef1 missing for {name}"
        v_mine_ev = pp["v_elstat"] * HA_TO_EV
        ef1_tol = 1e-5 if cfg["direct_tol"] <= 1e-7 else 5e-4
        assert np.abs(v_mine_ev - ref["ef1_v_elstat_ev"]).max() < ef1_tol, (
            name, np.abs(v_mine_ev - ref["ef1_v_elstat_ev"]).max(),
        )
        if cfg["smearing"] != "none":
            vac_qe = rf.extract_vacuum_levels(
                st["cell"], ref["ef1_v_elstat_ev"] / HA_TO_EV, rho_planar=pp["rho"], fermi=ref["fermi"],
                mode="dipole", emaxpos=emax_used, eopreg=0.1,
            )
            wf_tol = 2e-4 if cfg["direct_tol"] <= 1e-7 else 5e-4
            assert abs(r["work_function_low"] - vac_qe["work_function_low"]) * HA_TO_EV < wf_tol
            assert abs(r["work_function_high"] - vac_qe["work_function_high"]) * HA_TO_EV < wf_tol


# =============================================================================
# 5. Finite Differences & Vacuum Physics (G6)
# =============================================================================


def _fd_force_cases():
    return {
        "co_pbe": (
            lambda: co_box(a=12.0, lz=24.0, o_oncv=True),
            dict(ecut=14.0, xc="pbe_qe", nbands=8, dipole_correction=True, dipole_eopreg=0.1),
            {}, (1, 1, 1), 1e-6, False,
        ),
        "al111_o_pbe": (
            lambda: al111_slab(layers=2, adsorbate="O", o_oncv=True, lz=26.0),
            dict(ecut=12.0, xc="pbe_qe", nbands=10, smearing="marzari-vanderbilt",
                 dipole_correction=True, dipole_eopreg=0.1),
            dict(smearing_width=0.015), (2, 2, 1), 2e-6, False,
        ),
        "co_lda_pw": (
            lambda: co_box(a=12.0, lz=24.0, o_oncv=True),
            dict(ecut=14.0, xc="lda_pw_qe", nbands=8, dipole_correction=True, dipole_eopreg=0.1),
            {}, (1, 1, 1), 1e-6, False,
        ),
        "h2o_r2scan": (
            # Non-NLCC polar molecule (H.dojo + O_ONCV) so r2SCAN core-tau cutoff aliasing is absent.
            lambda: h2o_box(a=12.0, lz=24.0),
            dict(ecut=16.0, xc="r2scan", nbands=8, dipole_correction=True, dipole_eopreg=0.1),
            dict(mix_alpha=0.35), (1, 1, 1), 2e-6, False,
        ),
        "al111_o_us": (
            lambda: al111_slab(layers=2, adsorbate="O", o_us=True, lz=26.0),
            dict(ecut=12.0, ecut_rho=96.0, xc="pbe_qe", nbands=10, smearing="marzari-vanderbilt",
                 dipole_correction=True, dipole_eopreg=0.1),
            dict(smearing_width=0.015), (2, 2, 1), 1e-5, False,
        ),
        "au111_o_paw": (
            lambda: au111_o_paw_slab(layers=2, lz=28.0),
            dict(ecut=14.0, ecut_rho=84.0, xc="pbe_qe", nbands=18, smearing="marzari-vanderbilt",
                 dipole_correction=True, dipole_eopreg=0.1),
            dict(smearing_width=0.015), (2, 2, 1), 1e-5, False,
        ),
        "co_eamp_dip_on": (
            lambda: co_box(a=12.0, lz=24.0, o_oncv=True),
            dict(ecut=14.0, xc="pbe_qe", nbands=8, dipole_correction=True, dipole_eopreg=0.1, dipole_eamp=0.004),
            {}, (1, 1, 1), 1e-6, False,
        ),
        "co_eamp_dip_off": (
            lambda: co_box(a=12.0, lz=24.0, o_oncv=True),
            dict(ecut=14.0, xc="pbe_qe", nbands=8, dipole_correction=False, dipole_eopreg=0.1, dipole_eamp=0.004),
            {}, (1, 1, 1), 1e-6, False,
        ),
    }


@pytest.mark.parametrize("name", sorted(_fd_force_cases()))
def test_dipole_forces_match_finite_differences(name):
    """Verify analytic forces (including forces_dipole) against central/Richardson FD in x, y, and z."""
    make, build, scf_extra, mesh, tol, richardson = _fd_force_cases()[name]
    st = make()
    k, w = util.monkhorst_pack(*mesh)
    run = {**TIGHT, **scf_extra}

    with System(kpts=k, weights=w, symmetry=False, dipole_emaxpos="auto", **build, **st) as s:
        r0 = s.scf(**run)
        assert r0["converged"], name
        fs = s.forces()
        emax = r0["dipole_emaxpos"]

    f = fs["forces"]
    assert np.abs(fs["forces_dipole"]).max() > 1e-4, name
    inv = np.linalg.inv(st["cell"])

    def eval_energy(frac):
        with System(kpts=k, weights=w, symmetry=False, dipole_emaxpos=emax, **build, **{**st, "frac": frac}) as s:
            rr = s.scf(**run)
            assert rr["converged"]
            return rr["energy"]

    def fd_dir(d, h):
        ep = eval_energy(st["frac"] + h * d @ inv)
        em = eval_energy(st["frac"] - h * d @ inv)
        return (ep - em) / (2.0 * h)

    # Probe both a pure z-displacement (directly exercising forces_dipole) and a full 3D x/y/z vector.
    rng = np.random.default_rng(7)
    d_z = np.zeros_like(f)
    d_z[-1, 2] = 1.0
    d_3d = rng.standard_normal(f.shape)
    d_3d /= np.abs(d_3d).max()

    for d in (d_z, d_3d):
        if richardson:
            de = (4.0 * fd_dir(d, 1e-3) - fd_dir(d, 2e-3)) / 3.0
        else:
            de = fd_dir(d, 1e-3)
        assert abs(de + float((f * d).sum())) < tol * np.sqrt(d.size), (name, de, -float((f * d).sum()))


def _fd_stress_cases():
    return {
        "al111_o_pbe": (
            lambda: al111_slab(layers=2, adsorbate="O", o_oncv=True, lz=26.0),
            dict(ecut=12.0, xc="pbe_qe", nbands=10, smearing="marzari-vanderbilt",
                 dipole_correction=True, dipole_eopreg=0.1),
            dict(smearing_width=0.015), (2, 2, 1), 1e-6,
        ),
        "al111_o_eamp": (
            lambda: al111_slab(layers=2, adsorbate="O", o_oncv=True, lz=26.0),
            dict(ecut=12.0, xc="pbe_qe", nbands=10, smearing="marzari-vanderbilt",
                 dipole_correction=True, dipole_eopreg=0.1, dipole_eamp=0.004),
            dict(smearing_width=0.015), (2, 2, 1), 1e-6,
        ),
        "al111_o_us": (
            lambda: al111_slab(layers=2, adsorbate="O", o_us=True, lz=26.0),
            dict(ecut=12.0, ecut_rho=96.0, xc="pbe_qe", nbands=10, smearing="marzari-vanderbilt",
                 dipole_correction=True, dipole_eopreg=0.1),
            dict(smearing_width=0.015), (2, 2, 1), 2e-6,
        ),
        "au111_o_paw": (
            lambda: au111_o_paw_slab(layers=2, lz=28.0),
            dict(ecut=14.0, ecut_rho=84.0, xc="pbe_qe", nbands=18, smearing="marzari-vanderbilt",
                 dipole_correction=True, dipole_eopreg=0.1),
            dict(smearing_width=0.015), (2, 2, 1), 2e-6,
        ),
    }


@pytest.mark.parametrize("name", sorted(_fd_stress_cases()))
def test_dipole_stress_matches_finite_differences_at_constant_basis(name):
    """Constant-basis FD stress (xx, yy, xy, zz) across NC, USPP (augmentation+dipole), and PAW."""
    make, build, scf_extra, mesh, tol = _fd_stress_cases()[name]
    st = make()
    k, w = util.monkhorst_pack(*mesh)
    run = {**TIGHT, **scf_extra}

    with System(kpts=k, weights=w, symmetry=False, dipole_emaxpos="auto", **build, **st) as s:
        r0 = s.scf(**run)
        assert r0["converged"], name
        st_res = s.stress()
        vol = s.get_d("volume")
        emax = r0["dipole_emaxpos"]

    sig = st_res["stress"]
    assert np.abs(sig - sig.T).max() < 1e-12
    assert np.abs(st_res["stress_dipole"]).max() > 2e-7, name

    # Four orthogonal/in-plane strains that preserve a3 = (0, 0, L_z): xx, yy, xy, zz.
    strain_dirs = [
        ("xx", np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])),
        ("yy", np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])),
        ("xy", np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])),
        ("zz", np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])),
    ]
    h = 1e-3
    for label, e in strain_dirs:
        energies = []
        for sign in (1.0, -1.0):
            cell_s = strained(st["cell"], sign * h * e)
            with System(kpts=k, weights=w, symmetry=False, basis_cell=st["cell"], dipole_emaxpos=emax,
                        **build, **{**st, "cell": cell_s}) as s:
                rr = s.scf(**run)
                assert rr["converged"]
                energies.append(rr["energy"])
        de = (energies[0] - energies[1]) / (2.0 * h)
        assert abs(de / vol + float((sig * e).sum())) < tol, (name, label, de / vol, -float((sig * e).sum()))


def test_vacuum_plateau_helmholtz_and_box_size_convergence():
    """Verify flat vacuum plateau (|dV/dz| < 1e-5), exact Helmholtz step, NaN under eamp != 0,
    and L_z = 22, 30, 38 Bohr work-function and adsorption-energy stability vs 3D PBC O(1/L_z) drift."""
    build_base = dict(ecut=24.0, kmesh=(3, 3, 1), symmetry=True, xc="pbe", nbands=10,
                      smearing="marzari-vanderbilt", dipole_emaxpos="auto", dipole_eopreg=0.1)
    run = dict(smearing_width=0.015, **TIGHT)

    # 1a. Strict vacuum flatness (< 1e-5 Ha/Bohr) and exact Helmholtz step on insulating polar H2O (non-NLCC, lz=32 Bohr).
    st_ins = h2o_box(a=12.0, lz=32.0)
    area_ins = _area(st_ins["cell"])
    with System(ecut=24.0, symmetry=True, xc="pbe", nbands=8,
                dipole_correction=True, dipole_emaxpos="auto", dipole_eopreg=0.1, **st_ins) as s:
        ri = s.scf(**TIGHT)
        assert ri["converged"]
        ppi = s.planar_potential()
    assert abs(ri["vacuum_slope"]) < 1e-5, ri["vacuum_slope"]
    assert abs(ri["dipole_jump_charge"]) < 5e-5, ri["dipole_jump_charge"]
    helm_ins = -4.0 * np.pi * ri["dipole"] / area_ins
    assert abs((ri["v_vac_high"] - ri["v_vac_low"]) - helm_ins) < 1e-5
    vac_ref = rf.extract_vacuum_levels(
        st_ins["cell"], ppi["v_elstat"], ppi["rho"], fermi=ri["fermi"],
        mode="dipole", emaxpos=ri["dipole_emaxpos"], eopreg=0.1,
    )
    assert abs(vac_ref["vacuum_slope"]) < 1e-5

    # 1b. Metallic Al(111) 2L + O Helmholtz identity and work-function step.
    st30 = al111_slab(layers=2, adsorbate="O", o_oncv=True, lz=38.0)
    area = _area(st30["cell"])
    with System(dipole_correction=True, **build_base, **st30) as s:
        r = s.scf(**run)
        assert r["converged"]
    assert abs(r["vacuum_slope"]) < 5e-5, r["vacuum_slope"]
    assert abs(r["dipole_jump_charge"]) < 5e-5, r["dipole_jump_charge"]
    helmholtz = -4.0 * np.pi * r["dipole"] / area
    assert abs((r["v_vac_high"] - r["v_vac_low"]) - helmholtz) < 2e-5
    assert abs((r["work_function_high"] - r["work_function_low"]) - helmholtz) < 2e-5

    # 2. Nonzero external field slopes the vacuum -> v_vac_* and work_function_* must be NaN.
    eamp = 0.004
    st_co = co_box(a=12.0, lz=24.0, o_oncv=True)
    with System(ecut=14.0, xc="pbe", nbands=8, dipole_correction=True, dipole_emaxpos=0.05,
                dipole_eopreg=0.1, dipole_eamp=eamp, **st_co) as s:
        re = s.scf(**TIGHT)
        assert re["converged"]
        ppe = s.planar_potential()
    for key in ("v_vac_low", "v_vac_high", "work_function_low", "work_function_high"):
        assert np.isnan(re[key]), (key, re[key])
    assert np.isfinite(re["dipole"])
    # Check vacuum slope in the quiet region immediately past the jump matches +eamp.
    n3 = len(ppe["v_elstat"])
    dz = 24.0 / n3
    i_vac = int(round(0.22 * n3))
    slope = (ppe["v_elstat"][i_vac + 1] - ppe["v_elstat"][i_vac - 1]) / (2.0 * dz)
    assert abs(slope - eamp) < 5e-4, (slope, eamp)

    # 3. Box-size convergence L_z = 30, 38, 46 Bohr: dipole correction stabilizes Phi and E_ads vs 3D PBC.
    phi_low, phi_high = [], []
    eads_dip, eads_pbc = [], []
    for lz in (30.0, 38.0, 46.0):
        st_ads = al111_slab(layers=2, adsorbate="O", o_oncv=True, lz=lz)
        st_bare = al111_slab(layers=2, adsorbate=None, lz=lz)
        with System(dipole_correction=True, **build_base, **st_ads) as s:
            ra = s.scf(**run)
            assert ra["converged"]
        with System(dipole_correction=True, **build_base, **st_bare) as s:
            rb = s.scf(**run)
            assert rb["converged"]
        phi_low.append(ra["work_function_low"] * HA_TO_EV)
        phi_high.append(ra["work_function_high"] * HA_TO_EV)
        eads_dip.append(ra["energy"] - rb["energy"])

        with System(dipole_correction=False, **build_base, **st_ads) as s:
            ra0 = s.scf(**run)
            assert ra0["converged"]
        with System(dipole_correction=False, **build_base, **st_bare) as s:
            rb0 = s.scf(**run)
            assert rb0["converged"]
        eads_pbc.append(ra0["energy"] - rb0["energy"])

    # Work functions stay flat to < 6 meV across L_z = 30..46 Bohr (and < 2 meV from 38 -> 46 Bohr).
    assert abs(phi_low[-1] - phi_low[0]) < 6e-3, phi_low
    assert abs(phi_high[-1] - phi_high[0]) < 6e-3, phi_high
    assert abs(phi_low[-1] - phi_low[1]) < 2e-3, phi_low
    assert abs(phi_high[-1] - phi_high[1]) < 2e-3, phi_high
    drift_dip = abs(eads_dip[-1] - eads_dip[0])
    drift_pbc = abs(eads_pbc[-1] - eads_pbc[0])
    assert drift_dip < 1e-3, (eads_dip, drift_dip)
    assert abs(eads_dip[-1] - eads_dip[1]) < 3e-4, eads_dip
    assert drift_dip < 0.7 * drift_pbc, (drift_dip, drift_pbc)


# =============================================================================
# 6. Path Parity & Guards
# =============================================================================


def test_dipole_mixed_vs_double_precision():
    st = al111_slab(layers=2, adsorbate="O", lz=26.0)
    out = {}
    for prec in ("double", "mixed"):
        with System(ecut=12.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=10,
                    smearing="marzari-vanderbilt", precision=prec, dipole_correction=True,
                    dipole_emaxpos="auto", dipole_eopreg=0.1, **st) as s:
            r = s.scf(smearing_width=0.015, **TIGHT_US)
            assert r["converged"]
            out[prec] = (r, s.forces_and_stress())
    (rd, fd), (rm, fm) = out["double"], out["mixed"]
    assert rd["fp32_iterations"] == 0 and rm["fp32_iterations"] >= 3
    assert abs(rd["energy"] - rm["energy"]) < 1e-8
    assert abs(rd["dipole"] - rm["dipole"]) < 1e-7
    assert abs(rd["work_function_high"] - rm["work_function_high"]) * HA_TO_EV < 1e-6
    assert np.abs(fd["forces"] - fm["forces"]).max() < 1e-7
    assert np.abs(fd["stress"] - fm["stress"]).max() < 1e-8


def test_dipole_real_gamma_vs_complex():
    st = co_box(a=12.0, lz=24.0)
    out = {}
    for rg in (1, 0):
        with System(ecut=12.0, xc="pbe", nbands=8, real_gamma=rg, dipole_correction=True,
                    dipole_emaxpos="auto", dipole_eopreg=0.1, **st) as s:
            assert s.get_i("real_gamma") == rg
            r = s.scf(**TIGHT_US)
            assert r["converged"]
            out[rg] = (r, s.forces_and_stress())
    (r1, f1), (r0, f0) = out[1], out[0]
    assert abs(r1["energy"] - r0["energy"]) < 1e-10
    assert abs(r1["dipole"] - r0["dipole"]) < 1e-8
    assert np.abs(f1["forces"] - f0["forces"]).max() < 1e-8
    assert np.abs(f1["stress"] - f0["stress"]).max() < 1e-9


def test_dipole_dual_grid_parity():
    st = al111_slab(layers=2, adsorbate="O", lz=26.0)
    out = {}
    for dual in (1, 0):
        with System(ecut=12.0, ecut_rho=96.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=10,
                    smearing="marzari-vanderbilt", dual_grid=dual, dipole_correction=True,
                    dipole_emaxpos="auto", dipole_eopreg=0.1, **st) as s:
            assert s.get_i("dual_grid") == dual
            r = s.scf(smearing_width=0.015, **TIGHT_US)
            assert r["converged"]
            out[dual] = (r, s.forces_and_stress())
    (r1, f1), (r0, f0) = out[1], out[0]
    assert abs(r1["energy"] - r0["energy"]) < 2e-9
    assert abs(r1["dipole"] - r0["dipole"]) < 1e-8
    assert np.abs(f1["forces"] - f0["forces"]).max() < 2e-7
    assert np.abs(f1["stress"] - f0["stress"]).max() < 2e-8


def test_dipole_set_positions_freezes_emaxpos_and_adopt_warm_restart():
    """Verify frozen dipole_emaxpos_used across set_positions(), warm-restart parity, and adopt() guards."""
    st = al111_slab(layers=2, adsorbate="O", lz=26.0, o_oncv=True)
    build = dict(ecut=12.0, kmesh=(2, 2, 1), symmetry=False, xc="pbe", nbands=10,
                 smearing="marzari-vanderbilt", dipole_correction=True, dipole_emaxpos="auto",
                 dipole_eopreg=0.1)
    run = dict(smearing_width=0.015, **TIGHT_US)

    frac1 = st["frac"].copy()
    frac1[-1, 2] += 0.015  # move O outward; auto would shift if not frozen!

    with System(**build, **st) as s:
        r0 = s.scf(**run)
        assert r0["converged"] and not r0["restarted"]
        emax0 = r0["dipole_emaxpos"]
        assert abs(s.get_d("dipole_emaxpos_used") - emax0) < 1e-14

        s.set_positions(frac1)
        assert abs(s.get_d("dipole_emaxpos_used") - emax0) < 1e-14
        r1 = s.scf(**run)
        assert r1["converged"] and r1["restarted"]
        assert abs(r1["dipole_emaxpos"] - emax0) < 1e-14
        f1 = s.forces_and_stress()

        # Cold reference at the SAME frozen emaxpos must match.
        with System(**{**build, "dipole_emaxpos": emax0}, **{**st, "frac": frac1}) as sc:
            rc = sc.scf(**run)
            assert rc["converged"]
            fc = sc.forces_and_stress()
        assert abs(r1["energy"] - rc["energy"]) < 5e-9
        assert abs(r1["dipole"] - rc["dipole"]) < 1e-7
        assert np.abs(f1["forces"] - fc["forces"]).max() < 2e-6
        assert np.abs(f1["stress"] - fc["stress"]).max() < 5e-8

        # adopt() across a small in-plane strain (keeping orthogonal a3).
        cell_s = strained(st["cell"], np.diag([0.002, 0.002, 0.0]))
        with System(**{**build, "dipole_emaxpos": emax0}, **{**st, "cell": cell_s, "frac": frac1}) as b:
            b.adopt(s)
            rb = b.scf(**run)
            assert rb["converged"] and rb["restarted"]
            fb = b.forces_and_stress()
        with System(**{**build, "dipole_emaxpos": emax0}, **{**st, "cell": cell_s, "frac": frac1}) as bc:
            rbc = bc.scf(**run)
            fbc = bc.forces_and_stress()
        assert abs(rb["energy"] - rbc["energy"]) < 5e-9
        assert np.abs(fb["forces"] - fbc["forces"]).max() < 2e-6
        assert np.abs(fb["stress"] - fbc["stress"]).max() < 5e-8

        # adopt() must refuse mismatched dipole_correction / dipole_eamp / dipole_emaxpos.
        with System(**{**build, "dipole_correction": False}, **{**st, "cell": cell_s, "frac": frac1}) as bad1:
            with pytest.raises(RuntimeError):
                bad1.adopt(s)
        with System(**{**build, "dipole_emaxpos": emax0, "dipole_eamp": 0.002},
                    **{**st, "cell": cell_s, "frac": frac1}) as bad2:
            with pytest.raises(RuntimeError):
                bad2.adopt(s)
        with System(**{**build, "dipole_emaxpos": (emax0 + 0.05) % 1.0},
                    **{**st, "cell": cell_s, "frac": frac1}) as bad3:
            with pytest.raises(RuntimeError):
                bad3.adopt(s)


def test_dipole_eigensolvers_and_direct_min():
    """LOBPCG, Davidson, CheFSI, and direct_min=2 (both insulator scf_direct and metallic ensemble)."""
    # 1. Insulator CO: LOBPCG vs Davidson vs CheFSI vs direct_min=2.
    st_co = co_box(a=12.0, lz=24.0)
    base_co = dict(ecut=12.0, xc="pbe", nbands=8, dipole_correction=True, dipole_emaxpos="auto", dipole_eopreg=0.1)
    out = {}
    for label, b_ext, r_ext in (
        ("lobpcg", dict(eigensolver="lobpcg"), {}),
        ("davidson", dict(eigensolver="davidson", precision="double"), dict(eig_iter=6)),
        ("chefsi", dict(eigensolver="chefsi"), {}),
        ("direct_min", dict(direct_min=2), dict(direct_min=2)),
    ):
        with System(**base_co, **b_ext, **st_co) as s:
            r = s.scf(**TIGHT_US, **r_ext)
            assert r["converged"], label
            if label == "direct_min":
                assert r["direct_iterations"] > 0
            out[label] = (r, s.forces()["forces"])
    r0, f0 = out["lobpcg"]
    for label in ("davidson", "chefsi", "direct_min"):
        r, f = out[label]
        assert abs(r["energy"] - r0["energy"]) < 1e-8, label
        assert abs(r["dipole"] - r0["dipole"]) < 1e-7, label
        assert np.abs(f - f0).max() < 2e-6, label

    # 2. Metallic slab Al(111) + O: SCF vs ensemble direct_min=2 (scf_direct_ensemble.cu; Gaussian smearing
    # keeps the free-energy functional monotone in eta, unlike cold smearing which fails on 2L Al(111)+O
    # even without dipole correction).
    st_al = al111_slab(layers=2, adsorbate="O", lz=26.0)
    base_al = dict(ecut=12.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=10,
                   smearing="gaussian", dipole_correction=True, dipole_emaxpos="auto", dipole_eopreg=0.1)
    with System(**base_al, **st_al) as s:
        rm0 = s.scf(smearing_width=0.02, **TIGHT_US)
        assert rm0["converged"]
        fm0 = s.forces()["forces"]
    with System(**base_al, direct_min=2, **st_al) as s:
        rm1 = s.scf(smearing_width=0.02, scf_etol=1e-11, scf_rtol=1e-7, scf_max_iter=200,
                    direct_min=2, direct_min_iter=400)
        assert rm1["converged"] and rm1["direct_iterations"] > 0
        fm1 = s.forces()["forces"]
    assert abs(rm1["energy"] - rm0["energy"]) < 1e-8
    assert abs(rm1["dipole"] - rm0["dipole"]) < 1e-6
    assert np.abs(fm1 - fm0).max() < 2e-5


def test_dipole_cuda_graphs_parity():
    st = al111_slab(layers=2, adsorbate="O", lz=26.0)
    build = dict(ecut=12.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=10,
                 smearing="marzari-vanderbilt", dipole_correction=True, dipole_emaxpos="auto", dipole_eopreg=0.1)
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
def test_dipole_multi_gpu_parity(mode):
    """Multi-GPU k-split (2x2x1 slab) and band-split (Gamma CO): verifies waves_only_ zeroing of dipole terms."""
    if mode == "k_split":
        st = al111_slab(layers=2, adsorbate="O", lz=26.0)
        build = dict(ecut=12.0, kmesh=(2, 2, 1), symmetry=False, xc="pbe", nbands=10,
                     smearing="marzari-vanderbilt", dipole_correction=True, dipole_emaxpos="auto", dipole_eopreg=0.1)
        run = dict(smearing_width=0.015, **TIGHT_US)
    else:
        st = co_box(a=12.0, lz=24.0)
        build = dict(ecut=12.0, xc="pbe", nbands=8, dipole_correction=True, dipole_emaxpos="auto", dipole_eopreg=0.1)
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
    assert abs(r1["e_dipole"] - r2["e_dipole"]) < 1e-10
    assert abs(r1["dipole"] - r2["dipole"]) < 1e-9
    assert np.abs(f1["forces"] - f2["forces"]).max() < 1e-8
    assert np.abs(f1["forces_dipole"] - f2["forces_dipole"]).max() < 1e-10
    assert np.abs(f1["stress"] - f2["stress"]).max() < 1e-9
    assert np.abs(f1["stress_dipole"] - f2["stress_dipole"]).max() < 1e-10


def test_dipole_folding_2x2x1_slab():
    """2x2x1 slab folding preserves a3, scales extensive quantities by 4x, and keeps intensive ones unscaled."""
    motif = al111_slab(layers=2, adsorbate="O", lz=26.0)
    big = repeat_cell(motif, (2, 2, 1))
    params = dict(ecut=12.0, kmesh=(1, 1, 1), xc="pbe", nbands=40, smearing="marzari-vanderbilt",
                  dipole_correction=True, dipole_emaxpos="auto", dipole_eopreg=0.1)
    run = dict(smearing_width=0.02, **TIGHT_US)

    # Confirm in_plane_only=True refuses to fold along z even if a structure repeats along z.
    z_rep = repeat_cell(motif, (1, 1, 2))
    assert folding.find(z_rep, in_plane_only=False) is not None
    assert folding.find(z_rep, in_plane_only=True) is None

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
    assert abs(out["e_dipole"] - r["e_dipole"]) < 2e-8 * nat
    assert abs(out["dipole"] - r["dipole"]) < 1e-6
    assert abs(out["dipole_field"] - r["dipole_field"]) < 1e-7
    assert abs(out["work_function_low"] - r["work_function_low"]) * HA_TO_EV < 1e-5
    assert abs(out["work_function_high"] - r["work_function_high"]) * HA_TO_EV < 1e-5
    assert np.abs(out["forces"] - fs["forces"]).max() < 2e-6
    assert np.abs(out["stress"] - fs["stress"]).max() < 5e-8
    assert np.abs(out["v_elstat_planar"] - pp["v_elstat"]).max() < 1e-6


def test_dipole_ase_calculator_units_and_methods():
    """Verify ASE LoupDFT dipole parameters, V/A eamp conversion, get_dipole_moment, vacuum/work functions."""
    st = al111_slab(layers=2, adsorbate="O", lz=26.0)
    pp_map = {"Al": util.dojo("Al"), "O": util.dojo("O")}
    atoms = Atoms(
        symbols=["Al", "Al", "O"],
        scaled_positions=st["frac"],
        cell=st["cell"] * Bohr,
        pbc=True,
    )
    calc = LoupDFT(
        pseudopotentials=pp_map, ecut=12.0 * Hartree, kpts=(2, 2, 1), xc="pbe", nbands=10,
        smearing=("marzari-vanderbilt", 0.015 * Hartree), symmetry=True, remove_net_force=False,
        dipole_correction=True, dipole_emaxpos="auto", dipole_eopreg=0.1,
        scf=dict(scf_etol=1e-11, scf_rtol=1e-9),
    )
    atoms.calc = calc
    e_ev = atoms.get_potential_energy()
    f_ev = atoms.get_forces()
    dip_ase = atoms.get_dipole_moment()
    ef_ev = calc.get_fermi_level()
    v_low_ev, v_high_ev = calc.get_vacuum_levels()
    wf_low_ev, wf_high_ev = calc.get_work_functions()
    planar_ase = calc.get_planar_potential()
    # Custom tuples must not leak into calc.results (keeps ASE Trajectory / extxyz clean).
    for val in calc.results.values():
        assert not isinstance(val, (tuple, dict))

    with System(ecut=12.0, kmesh=(2, 2, 1), symmetry=True, xc="pbe", nbands=10,
                smearing="marzari-vanderbilt", dipole_correction=True, dipole_emaxpos="auto",
                dipole_eopreg=0.1, **st) as s:
        r = s.scf(smearing_width=0.015, scf_etol=1e-11, scf_rtol=1e-9)
        fs = s.forces()
        planar_sys = s.planar_potential()

    assert abs(e_ev - r["energy"] * Hartree) < 1e-7
    assert np.abs(f_ev - fs["forces"] * Hartree / Bohr).max() < 1e-6
    assert np.allclose(dip_ase, [0.0, 0.0, r["dipole"] * Bohr], atol=1e-8)
    assert abs(ef_ev - r["fermi"] * Hartree) < 1e-7
    assert abs(v_low_ev - r["v_vac_low"] * Hartree) < 1e-7
    assert abs(v_high_ev - r["v_vac_high"] * Hartree) < 1e-7
    assert abs(wf_low_ev - r["work_function_low"] * Hartree) < 1e-7
    assert abs(wf_high_ev - r["work_function_high"] * Hartree) < 1e-7
    assert np.allclose(planar_ase["z"], planar_sys["z"] * (26.0 * Bohr), atol=1e-10)
    assert np.allclose(planar_ase["v_elstat"], planar_sys["v_elstat"] * Hartree, atol=1e-7)
    assert np.allclose(planar_ase["rho"], planar_sys["rho"] / (Bohr ** 3), atol=1e-8)
    calc.close()

    # External field conversion: dipole_eamp in V/A inside ASE == dipole_eamp * Bohr / Hartree in System.
    st_co = co_box(a=12.0, lz=24.0)
    eamp_au = 0.004
    eamp_va = eamp_au * Hartree / Bohr
    co_atoms = Atoms("CO", scaled_positions=st_co["frac"], cell=st_co["cell"] * Bohr, pbc=True)
    co_calc = LoupDFT(
        pseudopotentials={"C": util.dojo("C"), "O": util.dojo("O")},
        ecut=12.0 * Hartree, kpts=(1, 1, 1), xc="pbe", nbands=8, symmetry=False,
        dipole_correction=True, dipole_emaxpos=0.05, dipole_eopreg=0.1, dipole_eamp=eamp_va,
        scf=dict(scf_etol=1e-11, scf_rtol=1e-9),
    )
    co_atoms.calc = co_calc
    e_field_ase = co_atoms.get_potential_energy()
    dip_field_ase = co_atoms.get_dipole_moment()
    assert all(np.isnan(x) for x in co_calc.get_vacuum_levels())
    assert all(np.isnan(x) for x in co_calc.get_work_functions())
    with System(ecut=12.0, xc="pbe", nbands=8, dipole_correction=True, dipole_emaxpos=0.05,
                dipole_eopreg=0.1, dipole_eamp=eamp_au, **st_co) as s:
        r_field = s.scf(scf_etol=1e-11, scf_rtol=1e-9)
    assert abs(e_field_ase - r_field["energy"] * Hartree) < 1e-7
    assert np.allclose(dip_field_ase, [0.0, 0.0, r_field["dipole"] * Bohr], atol=1e-8)
    co_calc.close()

    # Bulk system without dipole / 2D must refuse get_dipole_moment() rather than returning bogus zeros.
    si_atoms = bulk("Si", "diamond", a=10.2 * Bohr)
    si_calc = LoupDFT(pseudopotentials={"Si": util.upf("Si")}, ecut=10.0 * Hartree, kpts=(2, 2, 2), xc="pbe", nbands=8)
    si_atoms.calc = si_calc
    si_atoms.get_potential_energy()
    with pytest.raises(PropertyNotImplementedError):
        si_atoms.get_dipole_moment()
    si_calc.close()


def test_dipole_fail_fast_guards():
    """Verify hard guards: atom/augmentation in jump, tilted a3, 2D+dipfield, label_packed, nmr, build keys, elastic."""
    st_co = co_box(a=12.0, lz=24.0)

    # 1. Atom inside sawtooth jump region at commit().
    with pytest.raises((LoupDFTError, RuntimeError)):
        System(ecut=10.0, xc="pbe", nbands=8, dipole_correction=True, dipole_emaxpos=0.45,
               dipole_eopreg=0.1, **st_co)

    # 2. Atom moved into sawtooth jump region via set_positions().
    with System(ecut=10.0, xc="pbe", nbands=8, dipole_correction=True, dipole_emaxpos=0.0,
                dipole_eopreg=0.1, **st_co) as s:
        bad_frac = st_co["frac"].copy()
        bad_frac[0, 2] = 0.05
        with pytest.raises((LoupDFTError, RuntimeError)):
            s.set_positions(bad_frac)

    # 3. USPP/PAW augmentation sphere overlapping sawtooth jump region.
    st_paw = au111_o_paw_slab(layers=1, lz=24.0)
    # Place jump edge within 1.0 Bohr of Au (r_aug = 2.5 Bohr > 1.0 Bohr).
    z_au = float(st_paw["frac"][0, 2])
    with pytest.raises((LoupDFTError, RuntimeError)):
        System(ecut=12.0, ecut_rho=72.0, xc="pbe", nbands=16, smearing="marzari-vanderbilt",
               dipole_correction=True, dipole_emaxpos=(z_au - 0.1 - 0.5 / 24.0) % 1.0,
               dipole_eopreg=0.1, **st_paw)

    # 4. Tilted a3 (non-orthogonal cell).
    tilted = dict(st_co, cell=np.array([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [1.5, 0.0, 24.0]]))
    with pytest.raises((LoupDFTError, RuntimeError)):
        System(ecut=10.0, xc="pbe", nbands=8, dipole_correction=True, **tilted)

    # 5. Mutual exclusion: coulomb_truncation="2d" + dipole_correction=True.
    with pytest.raises((LoupDFTError, RuntimeError)):
        System(ecut=10.0, xc="pbe", nbands=8, coulomb_truncation="2d", dipole_correction=True, **st_co)

    # 6. Build-time key refusal after commit().
    with System(ecut=10.0, xc="pbe", nbands=8, dipole_correction=True, dipole_emaxpos=0.05,
                dipole_eopreg=0.1, **st_co) as s:
        for kw in (
            dict(dipole_correction=0),
            dict(dipole_emaxpos=0.2),
            dict(dipole_eopreg=0.2),
            dict(dipole_eamp=0.001),
            dict(coulomb_truncation="2d"),
        ):
            with pytest.raises((LoupDFTError, RuntimeError)):
                s.set(**kw)

        # 7. label_packed refused with dipole correction.
        frames = np.array([st_co["frac"], st_co["frac"] + np.array([[0, 0, 0.002], [0, 0, -0.002]])])
        with pytest.raises((LoupDFTError, RuntimeError)):
            s.label_packed(frames, forces=False)

    # 8. NMR refused with dipole correction.
    st_si_gipaw = dict(
        cell=np.diag([10.0, 10.0, 20.0]),
        species=[_pseudo("Si.pbe-tm-gipaw.UPF2")],
        atom_species=[0, 0],
        frac=np.array([[0.5, 0.5, 0.42], [0.5, 0.5, 0.58]]),
    )
    with pytest.raises((LoupDFTError, RuntimeError, ValueError)):
        with System(ecut=10.0, xc="pbe_qe", nbands=8, nmr=1, dipole_correction=True, **st_si_gipaw) as s:
            s.scf(scf_etol=1e-9, scf_rtol=1e-7)
            s.nmr()

    # 9. 3D elastic.stiffness / elastic.cubic refused with dipole correction.
    params = dict(ecut=10.0, xc="pbe", nbands=8, dipole_correction=True)
    with pytest.raises(ValueError):
        elastic.stiffness(st_co, params)
    with pytest.raises(ValueError):
        elastic.cubic(st_co, params)
