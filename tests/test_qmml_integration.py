"""Integration tests for loupdft.qmml (Mode A, Mode B, PolarMacePolarizer, solvated GIAO/pNMR).

Tests are cleanly partitioned so:
  - Pure-Python geometry, PBC carving, Kabsch, LJ forces, BMS/SEM statistics, catalog validation,
    and analytical mock-ForceField PolarMacePolarizer derivative checks run anywhere (no LoupMD needed).
  - Solvated LoupDFT closed-shell/open-shell GIAO, pNMR, gauge-origin invariance (+100, -70, +130 Bohr),
    and diffuse-basis spill-out guard tests run once loupdft.solvation & NativeUKS are present.
  - Cross-engine LoupMD MACE-POLAR-1-M Track 3A & Mode B NVE tests are guarded by
    ``pytest.mark.skipif`` when ``loupmd`` is not on ``PYTHONPATH`` so pure LoupDFT test runs pass cleanly.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from benchmarks.solvation_nmr.molecules import (
    MOLECULES,
    SOLVENT_PRESETS,
    build_solvated_water_box,
    get_molecule,
    get_solvent,
    validate_catalog,
)
from loupdft.qmml import (
    ANG_TO_BOHR,
    BOHR_TO_ANG,
    POLAR_SIGMA_D_BOHR,
    CoupledMDConfig,
    CoupledQMMLMD,
    PolarMacePolarizer,
    SnapshotNMRConfig,
    SnapshotNMRPipeline,
    bms_external_correction_ppm,
    block_average_sem,
    convergence_curve,
    eval_lj_non_electrostatic,
    internal_chemical_shift,
    kabsch_align,
    rotate_shielding_tensors,
    unwrap_and_carve_droplet,
)

_HAS_LOUPMD = importlib.util.find_spec("loupmd") is not None
_HAS_PYSCF = importlib.util.find_spec("pyscf") is not None
_HAS_ASE = importlib.util.find_spec("ase") is not None
_HAS_SOLVATION = importlib.util.find_spec("loupdft.solvation") is not None
try:
    from loupdft.gto_scf import NativeUKS as _NativeUKS  # noqa: F401
    _HAS_UKS = True
except Exception:
    _HAS_UKS = False

GAUGE_SHIFT_BOHR = (100.0, -70.0, 130.0)


# =============================================================================
# 1. Pure-Python Unit & Mathematical Exactness Tests (Zero GPU / Zero LoupMD)
# =============================================================================

def test_benchmark_molecule_catalog_and_solvents():
    summary = validate_catalog()
    assert len(summary) >= 21
    assert len(SOLVENT_PRESETS) == 5
    for req in ("water", "tms", "alanine", "caffeine", "acetate", "glycine_zwitterion",
                "acetone", "pyridine", "benzene", "ala4",
                "acetone_4h2o", "glycine_6h2o", "pyridine_3h2o", "acetate_2h2o",
                "oh_radical", "no2_radical", "ch3_radical", "o2_triplet",
                "phenoxyl_radical", "tempo_radical", "tempo_3h2o"):
        assert req in MOLECULES
    assert get_molecule("tempo_radical").spin == 1
    assert get_molecule("o2_triplet").spin == 2
    assert get_molecule("acetate").charge == -1
    assert get_solvent("chloroform").name == "cdcl3"
    assert abs(get_solvent("water").eps - 78.3553) < 1e-3
    if _HAS_ASE:
        box, mids, qm_ids = build_solvated_water_box(get_molecule("acetone"), box_length_ang=12.0, seed=42)
        assert all(box.pbc) and len(box) == len(mids) and qm_ids == (0,)
        assert len(box) > get_molecule("acetone").natm


def test_unwrap_and_carve_droplet_preserves_bonds_across_triclinic_pbc():
    """Solute and waters split across triclinic PBC walls must unwrap with zero torn bonds."""
    # Skewed triclinic box
    cell = np.array([
        [20.0, 0.0, 0.0],
        [3.0, 20.0, 0.0],
        [1.5, 2.0, 20.0],
    ], dtype=np.float64)

    # Solute water straddling the x=0/20 boundary
    w0 = np.array([[0.15, 0.10, 0.10], [0.15, 0.86, -0.49], [0.15, -0.66, -0.49]])
    # 1st-shell water at 2.8 A from solute, shifted by lattice vector +a0 - a1
    w1_true = w0 + np.array([2.80, 0.20, 0.0])
    w1_wrapped = w1_true.copy()
    w1_wrapped[0] += cell[0]
    w1_wrapped[1] -= cell[1]
    w1_wrapped[2] += cell[0] + cell[2]
    # 2nd-shell water at 7.0 A (goes into E)
    w2_true = w0 + np.array([7.0, -1.0, 0.5])
    w2_wrapped = w2_true - cell[0]
    # Outer water at 10.5 A (exceeds r_drop=9.0 A -> outer continuum)
    w3_true = w0 + np.array([9.6, 0.0, 0.0])
    w3_wrapped = w3_true.copy()

    pos = np.vstack([w0, w1_wrapped, w2_wrapped, w3_wrapped])
    # Wrap raw solute atom 2 across cell[2] as well
    pos[2] += cell[2]
    syms = ["O", "H", "H"] * 4
    mids = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]

    dr = unwrap_and_carve_droplet(
        pos, cell, syms, mids, qm_mol_ids=(0,), r_qm_shell=3.5, r_drop=9.0
    )
    # Solute + w1 in Q (6 atoms), w2 in E (3 atoms), w3 in outer (3 atoms)
    assert len(dr.solute_indices) == 3
    assert len(dr.qm_indices) == 6
    assert len(dr.emb_indices) == 3
    assert len(dr.outer_indices) == 3
    assert dr.n_qm_solvent_mols == 1
    assert dr.n_emb_mols == 1
    assert dr.n_outer_mols == 1
    assert dr.needs_outer_continuum is True

    # Every water O-H bond length must be preserved to machine precision (~0.962 A)
    ref_oh = np.linalg.norm(w0[1] - w0[0])
    for blk in (dr.qm_positions[0:3], dr.qm_positions[3:6], dr.emb_positions[0:3]):
        assert abs(np.linalg.norm(blk[1] - blk[0]) - ref_oh) < 1e-12
        assert abs(np.linalg.norm(blk[2] - blk[0]) - ref_oh) < 1e-12


def test_kabsch_align_and_tensor_back_rotation():
    rng = np.random.default_rng(11)
    ref = get_molecule("alanine").coords_ang()
    # Random proper 3D rotation + translation
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    shift = np.array([12.3, -4.5, 7.8])
    moved = ref @ q.T + shift[None, :]

    res = kabsch_align(moved, ref)
    assert abs(np.linalg.det(res.rotation) - 1.0) < 1e-12
    assert res.rmsd < 1e-12
    np.testing.assert_allclose(res.aligned, ref, atol=1e-11)

    # Rank-2 shielding tensor transformation & trace invariance
    sigma_ref = rng.standard_normal((len(ref), 3, 3))
    sigma_moved = rotate_shielding_tensors(sigma_ref, q)
    sigma_back = rotate_shielding_tensors(sigma_moved, res.rotation)
    np.testing.assert_allclose(sigma_back, sigma_ref, atol=1e-11)
    np.testing.assert_allclose(
        np.trace(sigma_moved, axis1=1, axis2=2),
        np.trace(sigma_ref, axis1=1, axis2=2),
        atol=1e-12,
    )


def test_lj_non_electrostatic_fd_and_newton_third_law():
    qm_syms = ["C", "O"]
    qm_pos = np.array([[0.0, 0.0, 0.0], [0.0, 1.22, 0.0]])
    env_syms = ["O", "H", "H"]
    env_pos = np.array([[2.85, 1.45, 0.2], [2.10, 1.35, 0.1], [3.15, 2.25, -0.2]])

    e0, fq, fe = eval_lj_non_electrostatic(qm_syms, qm_pos, env_syms, env_pos)
    assert np.isfinite(e0)
    # Exact Newton's third law
    np.testing.assert_allclose(np.sum(fq, axis=0) + np.sum(fe, axis=0), 0.0, atol=1e-14)

    # Central finite difference check on all QM and ENV coordinates
    h = 1e-5
    for i in range(len(qm_syms)):
        for d in range(3):
            p_plus = qm_pos.copy()
            p_minus = qm_pos.copy()
            p_plus[i, d] += h
            p_minus[i, d] -= h
            ep, _, _ = eval_lj_non_electrostatic(qm_syms, p_plus, env_syms, env_pos)
            em, _, _ = eval_lj_non_electrostatic(qm_syms, p_minus, env_syms, env_pos)
            fd_f = -(ep - em) / (2.0 * h)
            assert abs(fq[i, d] - fd_f) < 1e-7
    for j in range(len(env_syms)):
        for d in range(3):
            p_plus = env_pos.copy()
            p_minus = env_pos.copy()
            p_plus[j, d] += h
            p_minus[j, d] -= h
            ep, _, _ = eval_lj_non_electrostatic(qm_syms, qm_pos, env_syms, p_plus)
            em, _, _ = eval_lj_non_electrostatic(qm_syms, qm_pos, env_syms, p_minus)
            fd_f = -(ep - em) / (2.0 * h)
            assert abs(fe[j, d] - fd_f) < 1e-7


def test_bms_sem_and_shard_merge(tmp_path: Path):
    # Live & Chan (1970): water (-9.032) vs CDCl3 (-9.29)
    d_par = bms_external_correction_ppm(-9.032, -9.29, geometry="parallel")
    d_perp = bms_external_correction_ppm(-9.032, -9.29, geometry="perpendicular")
    assert abs(d_par - (-9.032 - (-9.29)) / 3.0) < 1e-12
    assert abs(d_perp + 0.5 * d_par) < 1e-12

    rng = np.random.default_rng(99)
    samples = 180.0 + rng.normal(0.0, 1.5, size=(40, 3))
    m, sem = block_average_sem(samples, block_size=2)
    curve = convergence_curve(samples, block_size=2)
    assert curve["mean"].shape == (40, 3)
    np.testing.assert_allclose(curve["mean"][-1], m, atol=1e-14)
    np.testing.assert_allclose(curve["sem"][-1], sem, atol=1e-14)
    np.testing.assert_allclose(internal_chemical_shift(m, 185.0), 185.0 - m, atol=1e-14)

    # Shard merge test
    shards = []
    for sidx in range(4):
        idx = list(range(sidx, 40, 4))
        p = tmp_path / f"shard_{sidx}.json"
        p.write_text(json.dumps({
            "level": "2", "xc": "pbe0", "basis": "pcSseg-2", "spin": 0,
            "solute_symbols": ["C", "O", "H"],
            "frame_indices": idx,
            "sigma_iso_samples": samples[idx].tolist(),
        }), encoding="utf-8")
        shards.append(p)
    merged = SnapshotNMRPipeline.merge_shards(shards, block_size=2)
    assert merged["n_snapshots"] == 40
    np.testing.assert_allclose(merged["sigma_iso_mean"], m, atol=1e-12)
    np.testing.assert_allclose(merged["sigma_iso_sem"], sem, atol=1e-12)


class _AnalyticalMockPolarFF:
    """Exact differentiable mock of LoupMD MACE-POLAR-1-M external-field ABI for FD derivative tests.

    Implements a non-variational energy E(R; phi, grad_phi) with non-zero channel-1 feature coupling
    so BOTH the non-variational feature adjoint (dphi, dgrad_phi) AND the mean-potential gauge
    subtraction chain-rule correction on forces are tested to machine precision!
    """

    def __init__(self, label: str = "polar1-m", long_range: bool = True, net_charge: float = 0.0):
        self.label = label
        self.name = label
        self.long_range = long_range
        self.net_charge = float(net_charge)
        self._phi = None
        self._grad = None
        self._hess = None
        self._last_qp = None
        self._last_dphi = None
        self._last_dgrad = None

    def set_external_field(self, phi_ext, grad_phi_ext, hess_phi_ext=None):
        self._phi = np.asarray(phi_ext, dtype=np.float64).copy()
        self._grad = np.asarray(grad_phi_ext, dtype=np.float64).copy()
        self._hess = None if hess_phi_ext is None else np.asarray(hess_phi_ext, dtype=np.float64).copy()

    def clear_external_field(self):
        self._phi = None
        self._grad = None
        self._hess = None

    def evaluate(self, atoms):
        pos = np.asarray(atoms.get_positions(), dtype=np.float64)
        n = len(pos)
        # Simple internal harmonic energy around origin
        k_int = 0.15
        e_int = 0.5 * k_int * float(np.sum(pos ** 2))
        f_int = -k_int * pos

        # Deterministic site weights (non-zero mean on channel 0 and channel 1!)
        idx = np.arange(1, n + 1, dtype=np.float64)
        q0 = np.sin(idx)
        q0 = q0 - np.mean(q0) + self.net_charge / n
        w_feat0 = 0.25 + 0.05 * idx          # non-zero mean feature coupling on s=0
        w_feat1 = -0.18 + 0.03 * idx         # non-zero mean feature coupling on s=1
        alpha_p = 0.30 + 0.04 * idx          # induced dipole polarizability
        beta_g1 = 0.12 * idx                 # channel-1 gradient feature coupling

        if self._phi is None:
            qp = np.zeros((n, 4), dtype=np.float64)
            qp[:, 0] = q0
            self._last_qp = qp
            self._last_dphi = np.zeros((n, 2), dtype=np.float64)
            self._last_dgrad = np.zeros((n, 2, 3), dtype=np.float64)
            return e_int, f_int, None

        phi = self._phi    # (N, 2)
        grad = self._grad  # (N, 2, 3)

        # Energy: direct + quadratic polarization + non-variational nonlinear feature terms
        # E_ext_total = sum_a [ (q0_a + w_feat0_a) * phi_{a,0} + w_feat1_a * phi_{a,1}
        #                       + 0.2 * phi_{a,0}^2
        #                       - 0.5 * alpha_p_a * |grad_{a,0}|^2 + beta_g1_a * (grad_{a,0} . grad_{a,1}) ]
        e_ext = (
            float(np.sum((q0 + w_feat0) * phi[:, 0]))
            + float(np.sum(w_feat1 * phi[:, 1]))
            + 0.2 * float(np.sum(phi[:, 0] ** 2))
            - 0.5 * float(np.sum(alpha_p[:, None] * (grad[:, 0, :] ** 2)))
            + float(np.sum(beta_g1[:, None] * grad[:, 0, :] * grad[:, 1, :]))
        )
        dphi = np.zeros((n, 2), dtype=np.float64)
        dphi[:, 0] = q0 + w_feat0 + 0.4 * phi[:, 0]
        dphi[:, 1] = w_feat1

        dgrad = np.zeros((n, 2, 3), dtype=np.float64)
        dgrad[:, 0, :] = -alpha_p[:, None] * grad[:, 0, :] + beta_g1[:, None] * grad[:, 1, :]
        dgrad[:, 1, :] = beta_g1[:, None] * grad[:, 0, :]

        # Physical multipoles
        qp = np.zeros((n, 4), dtype=np.float64)
        qp[:, 0] = q0
        qp[:, 1:4] = -alpha_p[:, None] * grad[:, 0, :]

        # Exact external-field force: F_a = -sum_s [ dphi_{a,s} * grad_{a,s} + dgrad_{a,s} . hess_{a,s} ]
        f_ext = -dphi[:, 0:1] * grad[:, 0, :] - dphi[:, 1:2] * grad[:, 1, :]
        if self._hess is not None:
            for s in range(2):
                h = self._hess[:, s, :]  # (N, 6): xx, xy, xz, yy, yz, zz
                dg = dgrad[:, s, :]
                f_ext[:, 0] -= dg[:, 0] * h[:, 0] + dg[:, 1] * h[:, 1] + dg[:, 2] * h[:, 2]
                f_ext[:, 1] -= dg[:, 0] * h[:, 1] + dg[:, 1] * h[:, 3] + dg[:, 2] * h[:, 4]
                f_ext[:, 2] -= dg[:, 0] * h[:, 2] + dg[:, 1] * h[:, 4] + dg[:, 2] * h[:, 5]

        self._last_qp = qp
        self._last_dphi = dphi
        self._last_dgrad = dgrad
        return e_int + e_ext, f_int + f_ext, None

    def get_charges(self):
        return self._last_qp.copy()

    def get_external_field_adjoint(self):
        return self._last_dphi.copy(), self._last_dgrad.copy()


@pytest.mark.skipif(not _HAS_ASE, reason="ASE required for PolarMacePolarizer mock test")
def test_polar_mace_polarizer_guards_and_exact_gauge_fd():
    """Verify POLAR-1-S guard, unit conversions, and exact FD parity of adjoint & forces with gauge subtraction."""
    syms = ["O", "H", "H"]
    pos_ang = np.array([[3.0, 0.2, -0.1], [3.75, 0.80, -0.3], [3.70, -0.45, 0.25]])

    # 1. POLAR-1-S must raise by default and warn with allow_monopole_only=True
    ff_small = _AnalyticalMockPolarFF(label="polar1-s", long_range=True)
    with pytest.raises(ValueError, match="monopole-only"):
        PolarMacePolarizer(ff_small, solvent_species=syms, solvent_positions_ang=pos_ang)
    with pytest.warns(UserWarning, match="monopole-only"):
        p_small = PolarMacePolarizer(ff_small, solvent_species=syms, solvent_positions_ang=pos_ang,
                                     allow_monopole_only=True)
        p_small.close()

    # 2. Non-long-range model (e.g. MACE-OFF24) must raise
    ff_off = _AnalyticalMockPolarFF(label="off24-medium", long_range=False)
    with pytest.raises(ValueError, match="MACE-POLAR-1"):
        PolarMacePolarizer(ff_off, solvent_species=syms, solvent_positions_ang=pos_ang)

    # 3. Synthetic point charge Q at origin creating smooth Gaussian potential phi(r) = Q * erf(z*r) / r
    def _analytic_field_au(coords_bohr: np.ndarray, q_src: float = 1.35):
        sigmas = np.asarray([1.5 / BOHR_TO_ANG, 3.0 / BOHR_TO_ANG], dtype=np.float64)
        n = len(coords_bohr)
        phi = np.zeros((n, 2), dtype=np.float64)
        grad = np.zeros((n, 2, 3), dtype=np.float64)
        hess = np.zeros((n, 2, 6), dtype=np.float64)
        for s, sig in enumerate(sigmas):
            z = 1.0 / (math.sqrt(2.0) * sig)
            for a in range(n):
                rvec = coords_bohr[a]
                r = float(np.linalg.norm(rvec))
                zr = z * r
                g_exp = (2.0 / math.sqrt(math.pi)) * z * math.exp(-zr * zr)
                f0 = math.erf(zr) / r
                # df0/dr = (g_exp - f0) / r
                c1 = (g_exp - f0) / (r * r)  # so grad = q * c1 * rvec
                # d(c1)/dr / r = (-2*z^2*g_exp - 3*c1) / r^2
                c2 = (-2.0 * (z ** 2) * g_exp - 3.0 * c1) / (r * r)
                phi[a, s] = q_src * f0
                grad[a, s] = q_src * c1 * rvec
                hmat = q_src * (c1 * np.eye(3) + c2 * np.outer(rvec, rvec))
                hess[a, s] = [hmat[0, 0], hmat[0, 1], hmat[0, 2], hmat[1, 1], hmat[1, 2], hmat[2, 2]]
        return phi, grad, hess

    for net_q in (0.0, -0.5):
        ff = _AnalyticalMockPolarFF(label="polar1-m", long_range=True, net_charge=net_q)
        pol = PolarMacePolarizer(
            ff,
            solvent_species=syms,
            solvent_positions_ang=pos_ang,
            mode="variational",
            gauge_subtract_mean=True,
        )
        pos_bohr = pos_ang * ANG_TO_BOHR
        phi0, grad0, hess0 = _analytic_field_au(pos_bohr)
        q_e, dip_bohr, e_ha, dphi_au, dgrad_au = pol(phi0, grad0, is_final=True, hess_phi_qm_2s=hess0)
        f_mm_au = pol.last_mm_forces_au()

        assert e_ha is not None and dphi_au is not None and dgrad_au is not None
        # FD check on dE/dphi_au and dE/dgrad_au
        h = 1e-6
        for a in range(len(syms)):
            for s in range(2):
                pp = phi0.copy(); pm = phi0.copy()
                pp[a, s] += h; pm[a, s] -= h
                _, _, ep, _, _ = pol(pp, grad0, hess_phi_qm_2s=hess0)
                _, _, em, _, _ = pol(pm, grad0, hess_phi_qm_2s=hess0)
                assert abs(dphi_au[a, s] - (ep - em) / (2.0 * h)) < 1e-8
                for c in range(3):
                    gp = grad0.copy(); gm = grad0.copy()
                    gp[a, s, c] += h; gm[a, s, c] -= h
                    _, _, ep, _, _ = pol(phi0, gp, hess_phi_qm_2s=hess0)
                    _, _, em, _, _ = pol(phi0, gm, hess_phi_qm_2s=hess0)
                    assert abs(dgrad_au[a, s, c] - (ep - em) / (2.0 * h)) < 1e-8

        # FD check on total MM nuclear forces (moving atom + updating analytic field simultaneously!)
        hr = 1e-5  # Bohr
        for a in range(len(syms)):
            for c in range(3):
                pb_p = pos_bohr.copy(); pb_m = pos_bohr.copy()
                pb_p[a, c] += hr; pb_m[a, c] -= hr
                pol.update_solvent_positions(pb_p * BOHR_TO_ANG)
                p_p, g_p, h_p = _analytic_field_au(pb_p)
                _, _, ep, _, _ = pol(p_p, g_p, hess_phi_qm_2s=h_p)
                pol.update_solvent_positions(pb_m * BOHR_TO_ANG)
                p_m, g_m, h_m = _analytic_field_au(pb_m)
                _, _, em, _, _ = pol(p_m, g_m, hess_phi_qm_2s=h_m)
                fd_f = -(ep - em) / (2.0 * hr)
                assert abs(f_mm_au[a, c] - fd_f) < 1e-7, (
                    f"Force mismatch atom {a} comp {c} (Q={net_q}): analytic={f_mm_au[a, c]} fd={fd_f}"
                )

        # Verify mode="physical" returns None for e_pol and Fock adjoints
        pol_phys = PolarMacePolarizer(
            ff, solvent_species=syms, solvent_positions_ang=pos_ang, mode="physical"
        )
        qp, dp, e_pol_p, dphi_p, dgrad_p = pol_phys(phi0, grad0)
        assert e_pol_p is None and dphi_p is None and dgrad_p is None
        np.testing.assert_allclose(qp, q_e, atol=1e-12)
        np.testing.assert_allclose(dp, dip_bohr, atol=1e-12)
        pol.close()


# =============================================================================
# 2. LoupDFT Solvation + Closed-Shell & Open-Shell GIAO / pNMR GPU Tests
# =============================================================================

@pytest.mark.skipif(not (_HAS_PYSCF and _HAS_SOLVATION), reason="Requires PySCF + loupdft.solvation")
@pytest.mark.parametrize("method", ["cpcm", "iefpcm", "smd", "ddcosmo", "ddpcm"])
def test_closed_shell_implicit_giao_gauge_invariance(method, monkeypatch):
    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import giao_shielding
    from loupdft.solvation import ImplicitSolvent

    # Exact FP64 GIAO/CPHF isolates analytic gauge invariance from default FP32 K rounding at |R|=178 Bohr
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    spec = get_molecule("water")
    mol0 = spec.build_pyscf_mol(basis="def2-svp")
    mol1 = spec.build_pyscf_mol(basis="def2-svp", shift_bohr=GAUGE_SHIFT_BOHR)

    s0 = ImplicitSolvent(method=method, solvent="water")
    s1 = ImplicitSolvent(method=method, solvent="water")
    mf0 = NativeRKS(mol0, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3,
                    conv_tol=1e-13, conv_tol_grad=1e-10, solvent=s0)
    try:
        mf0.kernel()
        assert mf0.converged
        e0 = mf0.e_tot
        sig0 = giao_shielding(mf0, tol=1e-12)
    finally:
        mf0.close()

    mf1 = NativeRKS(mol1, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3,
                    conv_tol=1e-13, conv_tol_grad=1e-10, solvent=s1)
    try:
        mf1.kernel()
        assert mf1.converged
        e1 = mf1.e_tot
        sig1 = giao_shielding(mf1, tol=1e-12)
    finally:
        mf1.close()

    assert abs(e0 - e1) < 1e-11
    # At |d| = 178 Bohr (94 A!), gto_rys ~1e-11 spline noise scales as ~1e-8 ppm/Bohr (< 2e-6 ppm)
    assert float(np.max(np.abs(sig1 - sig0))) < 5e-6


@pytest.mark.skipif(not (_HAS_PYSCF and _HAS_SOLVATION and _HAS_UKS), reason="Requires PySCF + solvation + NativeUKS")
@pytest.mark.parametrize("mol_name", ["oh_radical", "no2_radical", "o2_triplet"])
def test_open_shell_solvated_giao_pnmr_and_gauge_invariance(mol_name, monkeypatch):
    from loupdft.gto_scf import NativeUKS
    from loupdft.molecular_nmr import hyperfine_coupling, pnmr_shielding
    from loupdft.solvation import ImplicitSolvent

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    spec = get_molecule(mol_name)
    mol0 = spec.build_pyscf_mol(basis="def2-svp")
    mol1 = spec.build_pyscf_mol(basis="def2-svp", shift_bohr=GAUGE_SHIFT_BOHR)

    s0 = ImplicitSolvent(method="iefpcm", solvent="water")
    s1 = ImplicitSolvent(method="iefpcm", solvent="water")
    mf0 = NativeUKS(mol0, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3,
                    conv_tol=1e-13, conv_tol_grad=1e-10, solvent=s0)
    try:
        mf0.kernel()
        assert mf0.converged
        e0 = mf0.e_tot
        dm0_ref = mf0.make_rdm1()  # fixes identical 2Pi lobe on spatially degenerate linear OH*
        p0 = pnmr_shielding(mf0, temperature=298.15, tol=1e-12)
        p2 = pnmr_shielding(mf0, temperature=596.30, tol=1e-12)  # 2*T -> exact 0.5x Curie scaling
        hfc = hyperfine_coupling(mf0)
    finally:
        mf0.close()

    mf1 = NativeUKS(mol1, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3,
                    conv_tol=1e-13, conv_tol_grad=1e-10, solvent=s1)
    try:
        mf1.kernel(dm0=dm0_ref)
        assert mf1.converged
        e1 = mf1.e_tot
        p1 = pnmr_shielding(mf1, temperature=298.15, tol=1e-12)
    finally:
        mf1.close()

    assert abs(e0 - e1) < 1e-11
    assert float(np.max(np.abs(p1["sigma_orb"] - p0["sigma_orb"]))) < 5e-6
    # Paramagnetic hyperfine shifts reach ~80,000 ppm on OH* -> check both 1e-9 relative & 5e-6 ppm abs
    np.testing.assert_allclose(p1["sigma_total"], p0["sigma_total"], rtol=1e-9, atol=5e-6)
    assert float(np.max(np.abs(np.trace(p0["a_sd_mhz"], axis1=1, axis2=2)))) < 1e-9
    np.testing.assert_allclose(p2["sigma_fc"], 0.5 * p0["sigma_fc"], atol=1e-10)
    np.testing.assert_allclose(p2["sigma_sd"], 0.5 * p0["sigma_sd"], atol=1e-10)
    assert "a_fc_mhz" in hfc and "a_sd_mhz" in hfc


@pytest.mark.skipif(not (_HAS_PYSCF and _HAS_SOLVATION), reason="Requires PySCF + loupdft.solvation")
def test_spillout_guard_acetate_smeared_vs_bare():
    """Gaussian-smeared embedding reduces diffuse-basis spill-out vs bare point charge on acetate- + H+ (1.6 A)."""
    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import giao_shielding
    from loupdft.solvation import Embedding

    acetate = get_molecule("acetate")
    o1 = np.asarray(acetate.positions[2], dtype=np.float64)
    u = np.array([0.65, 0.76, 0.0]); u /= np.linalg.norm(u)
    h1 = o1 + 1.60 * u
    o_w = h1 + 0.96 * u
    perp = np.array([-u[1], u[0], 0.0])
    ang = math.radians(104.5)
    h2 = o_w + 0.96 * (-math.cos(ang) * u + math.sin(ang) * perp)
    w_pos_bohr = np.vstack([o_w, h1, h2]) * ANG_TO_BOHR
    w_q = np.array([-0.834, 0.417, 0.417], dtype=np.float64)

    mol = acetate.build_pyscf_mol(basis="aug-cc-pvdz")
    e_bare = Embedding(coords=w_pos_bohr, charges=w_q, alphas=0.0)
    mf_b = NativeRKS(mol, xc="pbe0", auxbasis="etb", grid_level=3, conv_tol=1e-10, embedding=e_bare)
    try:
        mf_b.kernel()
        assert mf_b.converged
        eb = mf_b.e_tot
        sig_b = giao_shielding(mf_b)
    finally:
        mf_b.close()

    e_smear = Embedding(coords=w_pos_bohr, charges=w_q, smearing_sigma=POLAR_SIGMA_D_BOHR)
    mf_s = NativeRKS(mol, xc="pbe0", auxbasis="etb", grid_level=3, conv_tol=1e-10, embedding=e_smear)
    try:
        mf_s.kernel()
        assert mf_s.converged
        es = mf_s.e_tot
        sig_s = giao_shielding(mf_s)
    finally:
        mf_s.close()

    assert np.all(np.isfinite(sig_b)) and np.all(np.isfinite(sig_s))
    # Bare positive charge at 1.6 A artificially pulls diffuse density deeper than Gaussian-smeared charge
    assert es > eb


@pytest.mark.skipif(not (_HAS_PYSCF and _HAS_SOLVATION and _HAS_ASE), reason="Requires PySCF + solvation + ASE")
def test_mode_a_snapshot_pipeline_sharding_and_thole(tmp_path: Path):
    """End-to-end Mode A SnapshotNMRPipeline with Level 3B Thole PE and 2-shard merge parity."""
    cl = get_molecule("acetone_4h2o")
    base_atoms = cl.to_ase()
    rng = np.random.default_rng(5)
    frames = []
    for _ in range(4):
        a = base_atoms.copy()
        a.positions = a.positions + rng.normal(0.0, 0.02, size=a.positions.shape)
        frames.append(a)

    cfg = SnapshotNMRConfig(
        level="3b",
        xc="pbe",
        basis="def2-svp",
        auxbasis="def2-universal-jkfit",
        grid_level=2,
        conv_tol=1e-11,
        conv_tol_grad=1e-8,
        r_qm_shell=0.0,
        r_drop=12.0,
        outer_solvent=None,
        classical_charge_map={"O": -0.834, "H": 0.417},
        classical_alpha_map={"O": 5.7494, "H": 2.7927},
    )
    pipe = SnapshotNMRPipeline(cfg)
    full_res = pipe.run_on_frames(frames, mol_ids=cl.mol_ids, qm_mol_ids=(0,))

    s0 = pipe.run_on_frames(frames, mol_ids=cl.mol_ids, qm_mol_ids=(0,),
                            shard_idx=0, num_shards=2, output_dir=tmp_path)
    s1 = pipe.run_on_frames(frames, mol_ids=cl.mol_ids, qm_mol_ids=(0,),
                            shard_idx=1, num_shards=2, output_dir=tmp_path)
    merged = SnapshotNMRPipeline.merge_shards(
        [tmp_path / "nmr_shard_0_of_2.json", tmp_path / "nmr_shard_1_of_2.json"]
    )
    # Warm-start vs cold-start SCF across sharded frames agrees to ~5e-5 ppm (1.5e-7 rel)
    np.testing.assert_allclose(merged["sigma_iso_mean"], full_res["sigma_iso_mean"], atol=1e-4)
    assert len(s0["frame_indices"]) == 2 and len(s1["frame_indices"]) == 2


@pytest.mark.skipif(not (_HAS_PYSCF and _HAS_SOLVATION and _HAS_ASE), reason="Requires PySCF + solvation + ASE")
@pytest.mark.parametrize("split", [False, True])
def test_physical_mm_gradient_fixed_multipoles(split):
    """Hold D, q and p fixed; the FF also supplies unrelated intrinsic solvent forces."""
    from loupdft.solvation import Embedding, nc_cloud_sigma_bohr, split_sites

    mol = get_molecule("water").build_pyscf_mol(basis="sto-3g")
    mf = mol.RHF().run()
    dm = mf.make_rdm1()
    x = np.array([[3.4, 0.4, -0.3], [4.1, 1.9, 0.0], [4.3, -1.0, 0.2]])
    species = ["O", "H", "H"]
    sigma = np.array([nc_cloud_sigma_bohr(s) for s in species])
    zv = np.array([6., 1., 1.])
    pol = PolarMacePolarizer(_AnalyticalMockPolarFF(), solvent_species=species,
                             solvent_positions_ang=x * BOHR_TO_ANG, mode="physical")
    emb = Embedding(x, polarizer=pol, split=(zv, sigma) if split else None, smearing_sigma=sigma,
                    freeze_polarizer=True)
    try:
        emb.bind(mf)
        energy, _ = emb.energy_vmat(dm, is_final=True)
        assert emb.freeze()
        q, p = pol.last_charges_e, pol.last_dipoles_e_bohr
        _, g_mm = emb.grad(mf, dm)
    finally:
        emb.close()
        pol.close()

    def fixed_energy(coords):
        if split:
            c, charges, dipoles, alpha = split_sites(coords, q, p, zv, cloud_sigma=sigma)
            fixed = Embedding(c, charges=charges, dipoles=dipoles, alphas=alpha)
        else:
            fixed = Embedding(coords, charges=q, dipoles=p, smearing_sigma=sigma)
        try:
            fixed.bind(mf)
            return fixed.energy_vmat(dm)[0]
        finally:
            fixed.close()

    assert energy == pytest.approx(fixed_energy(x), abs=1e-10)
    for site, axis in [(0, 0), (1, 1)]:
        dx = np.zeros_like(x)
        dx[site, axis] = 1e-4
        fd = (fixed_energy(x + dx) - fixed_energy(x - dx)) / (2 * dx[site, axis])
        assert g_mm[site, axis] == pytest.approx(fd, abs=1e-7)


@pytest.mark.skipif(not _HAS_ASE, reason="Requires ASE")
def test_periodic_solvent_neutrality():
    """No optional ion metadata: both static charges and the one-shot FF must close the cell."""
    cl = get_molecule("acetone_4h2o")
    atoms = cl.to_ase()
    drop = unwrap_and_carve_droplet(atoms.get_positions(), np.eye(3) * 25, atoms.get_chemical_symbols(),
                                    cl.mol_ids, (0,), 0., None)
    cfg = SnapshotNMRConfig.preset("periodic", level="2", charge=-1, projector=False, charge_split=False,
                                   classical_charge_map={"O": -0.834, "H": 0.417})
    with pytest.raises(ValueError, match="neutral"):
        SnapshotNMRPipeline(cfg)._build_solvent_and_embedding(drop)
    cfg = SnapshotNMRConfig.preset("periodic", level="2", charge=-1, projector=False)
    with pytest.raises(ValueError, match="neutral"):
        SnapshotNMRPipeline(cfg, polar_ff=_AnalyticalMockPolarFF())._build_solvent_and_embedding(drop)
    ff = _AnalyticalMockPolarFF(net_charge=1.0 + 1e-6)
    _, emb, _ = SnapshotNMRPipeline(cfg, polar_ff=ff)._build_solvent_and_embedding(drop)
    assert np.sum(emb.charges) == pytest.approx(1.0 + 1e-6, abs=1e-12)


@pytest.mark.skipif(not (_HAS_PYSCF and _HAS_SOLVATION and _HAS_ASE), reason="Requires PySCF + solvation + ASE")
def test_periodic_checks_actual_polarizer_charge_each_update():
    from loupdft.periodic_images import PeriodicImages
    from loupdft.solvation import Embedding

    mol = get_molecule("water").build_pyscf_mol(basis="sto-3g")
    mf = mol.RHF().run()
    dm = mf.make_rdm1()
    ff = _AnalyticalMockPolarFF(net_charge=1e-6)
    x = np.array([[5., 0., 0.], [6., 1.4, 0.], [6., -1.4, 0.]])
    pol = PolarMacePolarizer(ff, solvent_species=["O", "H", "H"],
                             solvent_positions_ang=x * BOHR_TO_ANG, mode="physical")
    emb = Embedding(x, polarizer=pol, images=PeriodicImages([40., 40., 40.]))
    try:
        emb.bind(mf)
        assert np.isfinite(emb.energy_vmat(dm)[0])
        ff.net_charge = 1.0
        with pytest.raises(ValueError, match="neutral"):
            emb.energy_vmat(dm)
    finally:
        emb.close()
        pol.close()


def test_outer_cavity_default():
    """The continuum starts at the droplet's edge by default; where that is unavailable the old cavity is used, loudly."""
    cl = get_molecule("acetone_4h2o")
    atoms = cl.to_ase()
    x, sym = atoms.get_positions(), atoms.get_chemical_symbols()
    far = x[-3:] + np.array([0.0, 0.0, 40.0])       # one water outside the droplet: the continuum is needed
    x, sym, ids = np.vstack([x, far]), list(sym) + list(sym[-3:]), list(cl.mol_ids) + [max(cl.mol_ids) + 1]*3
    kw = dict(basis="def2-svp", r_drop=8.0, classical_charge_map={"O": -0.834, "H": 0.417})

    def build(**over):
        cfg = SnapshotNMRConfig(**{**kw, "level": "2", **over})
        drop = unwrap_and_carve_droplet(x, None, sym, ids, (0,), cfg.r_qm_shell, cfg.r_drop)
        assert drop.needs_outer_continuum
        return SnapshotNMRPipeline(cfg)._build_solvent_and_embedding(drop)[0]

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solv = build()
    assert np.allclose(solv.cavity[1], (8.0 + 2.0) / 0.529177210903) and solv.embedding is not None
    for over, reason in ((dict(outer_method="ddcosmo"), "ddcosmo"), (dict(level="3b"), "Level 3B"),
                         (dict(outer_cavity="qm"), "droplet's edge")):
        with pytest.warns(UserWarning, match=reason):
            assert build(**over).cavity is None
    with pytest.raises(ValueError, match="outer_cavity"):
        build(outer_cavity="sphere")


def test_presets_and_run_frame():
    """preset(): overrides, unknown names; run_frame() equals carving by hand + evaluate_snapshot."""
    assert SnapshotNMRConfig.preset() == SnapshotNMRConfig.preset("full_mace")
    assert SnapshotNMRConfig.preset().outer_solvent is None
    assert SnapshotNMRConfig.preset("hybrid", basis="pcSseg-2").basis == "pcSseg-2"
    assert SnapshotNMRConfig.preset("hybrid").outer_cavity == "droplet"
    assert SnapshotNMRConfig.preset("periodic").r_drop is None
    with pytest.raises(ValueError, match="full_mace"):
        SnapshotNMRConfig.preset("nope")

    cl = get_molecule("acetone_4h2o")
    atoms = cl.to_ase()
    cfg = SnapshotNMRConfig.preset("full_mace", level="3b", charge_split=False, basis="def2-svp", grid_level=1,
                                   classical_charge_map={"O": -0.834, "H": 0.417},
                                   classical_alpha_map={"O": 5.7494, "H": 2.7927})
    pipe = SnapshotNMRPipeline(cfg)
    x, sym = atoms.get_positions(), atoms.get_chemical_symbols()
    res = pipe.run_frame(x, None, sym, cl.mol_ids)
    drop = unwrap_and_carve_droplet(x, None, sym, cl.mol_ids, (0,), cfg.r_qm_shell, cfg.r_drop)
    want, _ = pipe.evaluate_snapshot(drop)
    assert res["solute_symbols"] == [sym[i] for i in res["solute_indices"]]
    assert res["n_emb_atoms"] == 12
    np.testing.assert_allclose(res["sigma_iso"], want["sigma_iso"], atol=1e-4)


# =============================================================================
# 3. Cross-Engine LoupMD MACE-POLAR-1-M Integration Tests (Skipped without loupmd)
# =============================================================================

@pytest.mark.skipif(
    not (_HAS_LOUPMD and _HAS_PYSCF and _HAS_SOLVATION and _HAS_ASE),
    reason="Requires loupmd + PySCF + loupdft.solvation + ASE",
)
def test_polar_mace_track3a_giao_gauge_invariance(monkeypatch):
    """Live Track 3A bidirectional SCF <-> MACE-POLAR-1-M GIAO NMR & gauge-origin invariance."""
    import loupmd as lm

    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import giao_shielding
    from loupdft.solvation import Embedding

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    try:
        ff = lm.load("polar1-m")
    except Exception as exc:
        pytest.skip(f"polar1-m model unavailable: {exc}")

    cl = get_molecule("acetone_4h2o")
    sol_idx = list(cl.solute_indices)
    env_idx = [i for i in range(cl.natm) if i not in sol_idx]
    env_syms = [cl.symbols[i] for i in env_idx]
    env_pos0 = cl.coords_ang()[env_idx]
    env_pos1 = env_pos0 + np.asarray(GAUGE_SHIFT_BOHR) * BOHR_TO_ANG

    mol0 = cl.build_pyscf_mol(basis="def2-svp", atom_indices=sol_idx)
    mol1 = cl.build_pyscf_mol(basis="def2-svp", atom_indices=sol_idx, shift_bohr=GAUGE_SHIFT_BOHR)

    pol0 = PolarMacePolarizer(ff, solvent_species=env_syms, solvent_positions_ang=env_pos0, mode="physical")
    emb0 = Embedding(coords=env_pos0 * ANG_TO_BOHR, charges=np.zeros(len(env_idx)),
                     polarizer=pol0, smearing_sigma=POLAR_SIGMA_D_BOHR)
    mf0 = NativeRKS(mol0, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3,
                    conv_tol=1e-11, conv_tol_grad=1e-8, embedding=emb0)
    try:
        mf0.kernel()
        assert mf0.converged and pol0.n_calls > 0
        sig0 = giao_shielding(mf0, tol=1e-11)
    finally:
        pol0.close()
        mf0.close()

    pol1 = PolarMacePolarizer(ff, solvent_species=env_syms, solvent_positions_ang=env_pos1, mode="physical")
    emb1 = Embedding(coords=env_pos1 * ANG_TO_BOHR, charges=np.zeros(len(env_idx)),
                     polarizer=pol1, smearing_sigma=POLAR_SIGMA_D_BOHR)
    mf1 = NativeRKS(mol1, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3,
                    conv_tol=1e-11, conv_tol_grad=1e-8, embedding=emb1)
    try:
        mf1.kernel()
        assert mf1.converged
        sig1 = giao_shielding(mf1, tol=1e-11)
    finally:
        pol1.close()
        mf1.close()

    # MACE-POLAR-1-M GEMMs run FP32 SIMT (~1e-6 jitter on (q, p) across 178-Bohr shift -> < 5e-3 ppm)
    assert float(np.max(np.abs(sig1 - sig0))) < 5e-3


@pytest.mark.skipif(
    not (_HAS_LOUPMD and _HAS_PYSCF and _HAS_SOLVATION and _HAS_ASE),
    reason="Requires loupmd + PySCF + loupdft.solvation + ASE",
)
def test_mode_b_coupled_qmml_nve_drift_variational():
    """Mode B additive QM/MACE-POLAR-1-M variational NVE conserves energy (and BAOAB NVT runs cleanly)."""
    import loupmd as lm

    try:
        ff = lm.load("polar1-m")
    except Exception as exc:
        pytest.skip(f"polar1-m model unavailable: {exc}")

    # Small water + 2 surrounding waters for fast GPU integration test
    w0 = get_molecule("water")
    pos0 = w0.coords_ang()
    w1 = pos0 + np.array([3.0, 0.2, 0.1])
    w2 = pos0 + np.array([-3.0, -0.1, 0.2])
    syms = list(w0.symbols) * 3
    pos = np.vstack([pos0, w1, w2])

    cfg_nve = CoupledMDConfig(
        scheme="additive",
        integrator="nve",
        dt_fs=0.5,
        temperature_K=200.0,
        seed=7,
        xc="pbe",
        basis="def2-svp",
        auxbasis="def2-universal-jkfit",
        grid_level=3,
        conv_tol=1e-10,
        conv_tol_grad=1e-7,
        polarizer_mode="variational",
        use_lj=True,
    )
    md = CoupledQMMLMD(syms, pos, qm_indices=(0, 1, 2), config=cfg_nve, ff_env=ff)
    try:
        res = md.run(steps=10)
    finally:
        md.close()
    assert res.steps == 10
    assert np.all(np.isfinite(res.e_tot_ev))
    # Short 5 fs trajectory should exhibit small bounded total-energy fluctuation
    assert res.max_abs_drift_mev_per_atom < 1.0

    # BAOAB Langevin NVT smoke check
    cfg_nvt = CoupledMDConfig(
        scheme="additive",
        integrator="baoab",
        dt_fs=0.5,
        temperature_K=300.0,
        friction_per_fs=0.02,
        seed=9,
        xc="pbe",
        basis="def2-svp",
        auxbasis="def2-universal-jkfit",
        grid_level=3,
        conv_tol=1e-9,
        conv_tol_grad=1e-6,
        polarizer_mode="variational",
        use_lj=True,
    )
    md_nvt = CoupledQMMLMD(syms, pos, qm_indices=(0, 1, 2), config=cfg_nvt, ff_env=ff)
    try:
        res_nvt = md_nvt.run(steps=4)
    finally:
        md_nvt.close()
    assert res_nvt.steps == 4 and np.all(np.isfinite(res_nvt.temperature_K))
