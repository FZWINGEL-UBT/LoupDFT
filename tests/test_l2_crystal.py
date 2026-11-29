"""Numerics helpers and the crystal layer against the NumPy reference."""

import numpy as np
import pytest
from scipy import special

from loupdft import hooks
from loupdft.pyref import basis as rb
from loupdft.pyref.upf import read_upf
from loupdft.system import System

import util


def ties_in_miller_order(m, q2):
    """Plane waves of equal |q|^2 come in increasing (m1, m2, m3) order."""
    d = m[1:].astype(int) - m[:-1].astype(int)
    up = (d[:, 0] > 0) | ((d[:, 0] == 0) & ((d[:, 1] > 0) | ((d[:, 1] == 0) & (d[:, 2] > 0))))
    tie = np.diff(q2) == 0  # at k = 0 at least the pairs +-G
    return bool(np.all(up[tie]))


def test_spherical_bessel_functions_match_scipy():
    x = np.concatenate([[0.0, 1e-12, 1e-6, 1e-3], np.linspace(0.01, 6.0, 400), np.linspace(6.0, 80.0, 300)])
    _, _, jl = hooks.special(np.ones((len(x), 3)), x)
    for l in range(4):
        ref = special.spherical_jn(l, x)
        # relative to the envelope x^l / (2l+1)!! at small x
        scale = np.maximum(np.abs(ref), 1e-300)
        assert np.max(np.abs(jl[:, l] - ref) / np.maximum(scale, 1e-12 * (x > 1))) < 5e-13, l


def test_solid_harmonics_satisfy_the_addition_theorem_and_their_gradients_match_differences():
    rng = np.random.default_rng(7)
    a = rng.standard_normal((200, 3)) * rng.uniform(0.2, 3.0, (200, 1))
    b = rng.standard_normal((200, 3)) * rng.uniform(0.2, 3.0, (200, 1))
    ya, dya, _ = hooks.special(a, np.zeros(200))
    yb, _, _ = hooks.special(b, np.zeros(200))
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    cosg = (a * b).sum(1) / (na * nb)
    for l in range(4):
        sl = slice(l * l, (l + 1) * (l + 1))
        lhs = (ya[:, sl] * yb[:, sl]).sum(1) / (na * nb) ** l
        rhs = (2 * l + 1) / (4 * np.pi) * special.eval_legendre(l, cosg)
        assert np.abs(lhs - rhs).max() < 1e-13, l
    # agreement with SciPy-based real harmonics up to a rotation within each l: compare Gram matrices
    for l in range(4):
        sl = slice(l * l, (l + 1) * (l + 1))
        mine = ya[:, sl] / na[:, None] ** l
        ref = rb.real_ylm(l, a)
        assert np.abs(mine @ mine.T - ref @ ref.T).max() < 1e-12, l
    h = 1e-5
    for ax in range(3):
        e = np.zeros(3)
        e[ax] = h
        yp, _, _ = hooks.special(a + e, np.zeros(200))
        ym, _, _ = hooks.special(a - e, np.zeros(200))
        fd = (yp - ym) / (2 * h)
        assert np.abs(fd - dya[:, :, ax]).max() < 1e-8


@pytest.mark.parametrize("kfrac", [(0.0, 0.0, 0.0), (0.25, -0.125, 0.375)])
def test_plane_wave_spheres_and_fft_grid_match_the_reference(kfrac):
    st = util.triclinic_sio()
    ecut = 9.0
    with System(ecut=ecut, kpts=[kfrac], **st) as s:
        m_ref, q_ref, q2_ref = rb.sphere(st["cell"], np.array(kfrac), 2 * ecut)
        npw = s.npw(0)
        assert npw == len(m_ref)
        m = s.array("sphere_miller", np.int32, (npw, 3))
        q2 = s.array("sphere_q2", np.float64, (npw,))
        assert np.all(np.diff(q2) >= 0)
        assert ties_in_miller_order(m, q2)
        assert {tuple(x) for x in m} == {tuple(x) for x in m_ref}
        assert np.abs(np.sort(q2) - q2_ref).max() < 1e-12

        mr_ref, _, _ = rb.sphere(st["cell"], np.zeros(3), 8 * ecut)
        assert s.ng == len(mr_ref)
        assert s.fft_dims == rb.fft_dims(mr_ref)
        mr = s.array("rho_miller", np.int32, (s.ng, 3))
        qr2 = s.array("rho_q2", np.float64, (s.ng,))
        assert np.all(np.diff(qr2) >= 0) and ties_in_miller_order(mr, qr2)
        assert {tuple(x) for x in mr} == {tuple(x) for x in mr_ref}

        # device layout: padding and index map
        pad = s.npw_pad
        assert pad % 32 == 0 and pad >= npw
        idx = s.array("d_fft_index", np.int32, (1, pad))[0]
        kin = s.array("d_kin", np.float64, (1, pad))[0]
        kpg = s.array("d_kpg", np.float64, (1, pad, 3))[0]
        n1, n2, n3 = s.fft_dims
        expect = ((m[:, 0] % n1) * n2 + (m[:, 1] % n2)) * n3 + (m[:, 2] % n3)
        assert np.array_equal(idx[:npw], expect)
        assert np.all(idx[npw:] == -1) and np.all(kin[npw:] == 1e30) and np.all(kpg[npw:] == 0)
        assert len(set(idx[:npw])) == npw
        B = rb.reciprocal(st["cell"])
        assert np.abs(kpg[:npw] - (m + np.array(kfrac)) @ B).max() < 1e-12
        assert np.abs(kin[:npw] - 0.5 * q2).max() < 1e-12


def test_the_upf_reader_matches_the_reference_reader():
    st = util.lif()
    with System(ecut=8.0, **st) as s:
        for isp, path in enumerate(st["species"]):
            u = read_upf(path)
            mesh = s.get_i(f"mesh:{isp}")
            assert mesh == len(u.r)
            assert s.get_d(f"zval:{isp}") == u.zval
            assert s.get_i(f"msh:{isp}") == u.msh
            assert s.get_i(f"kkbeta:{isp}") == u.kkbeta
            assert s.get_i(f"nbeta:{isp}") == len(u.beta_l)
            for name, ref in (("sp_r", u.r), ("sp_rab", u.rab), ("sp_vloc", u.vloc), ("sp_rho_atom", u.rho_atom)):
                assert np.array_equal(s.array(name, np.float64, (mesh,), isp), ref), name
            if u.nlcc:
                assert np.array_equal(s.array("sp_rho_core", np.float64, (mesh,), isp), u.rho_core)
            nb = len(u.beta_l)
            assert np.array_equal(s.array("sp_dij", np.float64, (nb, nb), isp), u.dij)
            for ib in range(nb):
                assert s.get_i(f"beta_l:{isp}:{ib}") == u.beta_l[ib]
                assert np.array_equal(s.array(f"sp_rbeta:{ib}", np.float64, (mesh,), isp), u.rbeta[ib])


def test_radial_tables_interpolate_to_the_direct_quadrature():
    st = util.lif()
    ecut = 12.0
    with System(ecut=ecut, **st) as s:
        rng = np.random.default_rng(11)
        q_rho = np.concatenate([[0.0, 1e-7, 0.004, 0.0137], rng.uniform(0.0, np.sqrt(8 * ecut), 60)])
        q_wfc = np.concatenate([[0.0, 1e-7, 0.004, 0.0137], rng.uniform(0.0, np.sqrt(2 * ecut), 60)])
        h = 1e-4
        for isp, path in enumerate(st["species"]):
            u = read_upf(path)
            checks = [("vloc_sr", 0, q_rho, lambda q: rb.vloc_sr(u, q)),
                      ("rho_atom", 0, q_rho, lambda q: rb.rho_atom_of_q(u, q, 1.0))]
            if u.nlcc:
                checks.append(("rho_core", 0, q_rho, lambda q: rb.rho_core_of_q(u, q, 4 * np.pi)))
            for ib in range(len(u.beta_l)):
                checks.append(("beta", ib, q_wfc, lambda q, ib=ib: rb.beta_radial(u, ib, q)))
            for kind, ib, q, f in checks:
                val, der = hooks.table_eval(s, isp, kind, q, ib)
                ref = np.array([f(x) for x in q])
                scale = max(1.0, np.abs(ref).max())
                assert np.abs(val - ref).max() < 2e-11 * scale, (isp, kind, ib)
                qd = q[q > 2 * h]
                fd = np.array([(f(x + h) - f(x - h)) / (2 * h) for x in qd])
                assert np.abs(der[q > 2 * h] - fd).max() < 2e-7 * scale, (isp, kind, ib)
            assert abs(s.get_d(f"vloc_g0:{isp}") - rb.vloc_g0(u)) < 1e-12


def test_radial_tables_from_the_cache_are_those_built_anew():
    # A system of known species takes its radial tables from the process's cache: the tables of a larger
    # cutoff serve a smaller one by their leading nodes. They are the numbers a fresh build gives, bit for
    # bit, and so is a calculation with them.
    st = util.lif(displace=0.02)
    kpts = np.array([[0.11, -0.23, 0.31]])
    weights = np.array([1.0])
    rng = np.random.default_rng(23)
    tables, energy = {}, {}
    for label, ecut, cache in (("large", 20.0, 1), ("cached", 12.0, 1), ("again", 12.0, 1), ("fresh", 12.0, 0)):
        with System(ecut=ecut, kpts=kpts, weights=weights, nbands=8, table_cache=cache, **st) as s:
            q_rho = np.concatenate([[0.0, 0.004], np.linspace(0.0, np.sqrt(8 * 12.0), 400)])
            q_wfc = np.concatenate([[0.0, 0.004], np.linspace(0.0, np.sqrt(2 * 12.0), 400)])
            out = []
            for isp in range(2):
                for kind, q in (("vloc_sr", q_rho), ("rho_atom", q_rho), ("rho_core", q_rho), ("beta", q_wfc)):
                    out.append(np.concatenate(hooks.table_eval(s, isp, kind, q, 0)))
            tables[label] = np.concatenate(out)
            if ecut == 12.0:
                r = s.scf(scf_etol=1e-10, scf_rtol=1e-8)
                assert r["converged"]
                energy[label] = r["energy"]
    assert np.array_equal(tables["cached"], tables["fresh"]) and np.array_equal(tables["again"], tables["fresh"])
    assert energy["cached"] == energy["fresh"] == energy["again"]
    assert not np.array_equal(tables["large"][:10], np.zeros(10))
