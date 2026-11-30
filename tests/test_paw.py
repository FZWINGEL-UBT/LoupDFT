"""PAW data sets: the one-centre terms (operators/paw.hpp, Quantum ESPRESSO's paw_onecenter.f90) with the
JTH 1.1 silicon data set (PBE, two s and two p projectors), against Quantum ESPRESSO 7.6 with the same file."""

import numpy as np
import pytest

from loupdft import qe
from loupdft.pyref.ewald import strained
from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)
BUILD = dict(ecut=15.0, ecut_rho=60.0, xc="pbe_qe", nbands=8)


def si2(displaced=True):
    frac = np.array([[0.0, 0.0, 0.0], [0.27, 0.256, 0.246] if displaced else [0.25, 0.25, 0.25]])
    return dict(cell=util.fcc_primitive(10.26), species=[util.upf("Si_paw")], atom_species=[0, 0], frac=frac)


def onecentre(s, bec, op="paw_onecentre"):
    raw = s.op(op, bec, np.float64, (5 + bec.size,))
    return raw[:5], raw[5:].reshape(bec.shape)


# D1 is exact for LDA; for GGA, QE's potential takes the divergence of the gradient term after projecting it
# onto finitely many harmonics, which is not the discrete derivative of its energy (PawOneCentre::evaluate)
# (LDA: 1e-8 at the free atoms' becsum, 4e-7 at the perturbed one below)
@pytest.mark.parametrize("nspin,xc,tol", [(1, "lda_pw_qe", 1e-6), (2, "lda_pw_qe", 1e-6), (1, "pbe_qe", 1e-4),
                                          (2, "pbe_qe", 1e-4)])
def test_d1_is_the_derivative_of_the_one_centre_energy(nspin, xc, tol):
    k, w = util.monkhorst_pack(1, 1, 1)
    more = {"nspin": 2, "start_mag:0": 0.3} if nspin == 2 else {}
    build = dict(BUILD, xc=xc)
    with System(kpts=k, weights=w, symmetry=False, **build, **more, **si2()) as s:
        nm, nat, ns = (int(x) for x in s.op("paw_info", np.zeros(0), np.float64, (3,)))
        assert (nat, ns) == (2, nspin) and nm == 8
        mag = np.array([0.3 if nspin == 2 else 0.0])
        b0 = s.op("paw_starting_becsum", mag, np.float64, (ns, nat, nm, nm))
        # the free atom: 3s^2 3p^2 on the first s and p partial waves (PP_OCCUPATIONS 2, 0, 2, 0), spread over m
        tot = b0.sum(0)
        for a in range(nat):
            assert np.abs(tot[a] - np.diag([2, 0, 2 / 3, 2 / 3, 2 / 3, 0, 0, 0])).max() < 1e-14
        if nspin == 2:
            assert abs(b0[0].sum() - 1.3 / 0.7 * b0[1].sum()) < 1e-12
        # a becsum as wavefunctions make it: positive semidefinite, here with every pair coupled (small enough
        # that neither spin's density turns negative: the polarised functional clamps it there)
        rng = np.random.default_rng(7)
        a_ = rng.normal(scale=0.03, size=b0.shape)
        b = b0 + a_ @ a_.swapaxes(-1, -2)
        e, d = onecentre(s, b)
        total, h_ae, h_ps, xc_ae, xc_ps = e
        assert abs(total - (h_ae + xc_ae - h_ps - xc_ps)) < 1e-12
        assert h_ae > 0 and h_ps > 0 and xc_ae < -10.0 and xc_ps < 0
        assert np.abs(d - d.swapaxes(-1, -2)).max() < 1e-12
        # central differences along symmetric directions: dE = sum_ij D_ij dB_ij
        h = 1e-4
        for trial in range(3):
            step = rng.normal(size=b0.shape)
            step = 0.5 * (step + step.swapaxes(-1, -2))
            fd = (onecentre(s, b + h * step)[0][0] - onecentre(s, b - h * step)[0][0]) / (2 * h)
            an = (d * step).sum()
            assert abs(an) > 1e-2
            assert abs(fd - an) < tol * abs(an), (fd, an, (fd - an) / an)


@pytest.mark.parametrize("element,nspin", [("Si_paw", 1), ("Si_paw", 2), ("Fe_paw", 2)])
def test_one_centre_exchange_correlation_on_the_device_equals_the_host(element, nspin):
    # PawXcDevice against PawOneCentre::xc_part at a becsum with every pair coupled (PBE; Fe: l_max_rho = 4,
    # 120 directions). They differ in the order of the sums only (29 Nov 2026: 4e-14 Ha, D1 3e-15 relative)
    k, w = util.monkhorst_pack(1, 1, 1)
    more = {"nspin": 2, "start_mag:0": 0.3} if nspin == 2 else {}
    st = dict(cell=util.fcc_primitive(10.26 if element == "Si_paw" else 6.8), species=[util.upf(element)],
              atom_species=[0, 0], frac=np.array([[0.0, 0.0, 0.0], [0.27, 0.256, 0.246]]))
    # (all points on the device, and one atom each on the device and the host at the same time)
    out = []
    for device, share in ((0, -1.0), (1, 1.0), (1, 0.5)):
        with System(kpts=k, weights=w, symmetry=False, ecut=15.0, ecut_rho=60.0, xc="pbe_qe",
                    nbands=8 if element == "Si_paw" else 24, paw_device=device, paw_device_share=share, **more,
                    **st) as s:
            assert s.get_d("paw_device_share") == (share if device else 0.0)
            nm, nat, ns = (int(x) for x in s.op("paw_info", np.zeros(0), np.float64, (3,)))
            b0 = s.op("paw_starting_becsum", np.array([0.3 if nspin == 2 else 0.0]), np.float64, (ns, nat, nm, nm))
            rng = np.random.default_rng(7)
            a_ = rng.normal(scale=0.03, size=b0.shape)
            out.append(onecentre(s, b0 + a_ @ a_.swapaxes(-1, -2)))
    eh, dh = out[0]
    for ed, dd in out[1:]:
        assert np.abs(ed - eh).max() < 1e-12, ed - eh
        assert np.abs(dd - dh).max() < 1e-12 * np.abs(dh).max()
    # the split halves differ from all-device in the host atom's sums only
    assert np.abs(out[2][0] - out[1][0]).max() < 1e-12


@pytest.mark.parametrize("element,nspin,xc", [("Si_paw", 1, "pbe_qe"), ("Si_paw", 2, "pbe_qe"), ("Fe_paw", 2, "pbe_qe"),
                                              ("Si_paw", 1, "lda_pw_qe")])
def test_one_centre_exchange_correlation_in_single_precision_is_close_to_double(element, nspin, xc):
    # PawXcDevice in single precision (the single-precision SCF steps, paw_single) against double precision
    k, w = util.monkhorst_pack(1, 1, 1)
    more = {"nspin": 2, "start_mag:0": 0.3} if nspin == 2 else {}
    st = dict(cell=util.fcc_primitive(10.26 if element == "Si_paw" else 6.8), species=[util.upf(element)],
              atom_species=[0, 0], frac=np.array([[0.0, 0.0, 0.0], [0.27, 0.256, 0.246]]))
    with System(kpts=k, weights=w, symmetry=False, ecut=15.0, ecut_rho=60.0, xc=xc,
                nbands=8 if element == "Si_paw" else 24, paw_single=2, **more, **st) as s:
        assert s.get_i("paw_single") == 1
        nm, nat, ns = (int(x) for x in s.op("paw_info", np.zeros(0), np.float64, (3,)))
        b0 = s.op("paw_starting_becsum", np.array([0.3 if nspin == 2 else 0.0]), np.float64, (ns, nat, nm, nm))
        rng = np.random.default_rng(7)
        a_ = rng.normal(scale=0.03, size=b0.shape)
        b = b0 + a_ @ a_.swapaxes(-1, -2)
        (e64, d64), (e32, d32) = onecentre(s, b), onecentre(s, b, "paw_onecentre32")
    # the Hartree terms are the host's in both
    assert e32[1] == e64[1] and e32[2] == e64[2]
    for i in (3, 4):
        assert abs(e32[i] - e64[i]) < 2e-6 * abs(e64[i]), (i, e32[i] - e64[i], e64[i])
    assert np.abs(d32 - d64).max() < 2e-5 * np.abs(d64).max(), np.abs(d32 - d64).max() / np.abs(d64).max()
    assert np.abs(d32 - d64).max() > 0  # (it is the other precision)


def test_single_precision_one_centre_terms_leave_a_calculation_unchanged():
    # the single-precision SCF steps with the one-centre terms in single precision (paw_single = 2) against
    # double precision (0): the same converged energy, forces and stress
    out = {}
    for mode in (0, 2):
        with System(kmesh=(2, 2, 2), symmetry=False, precision="mixed", profile=1, paw_single=mode, **BUILD,
                    **si2()) as s:
            assert s.get_i("paw_single") == (1 if mode else 0)
            r = s.scf(**TIGHT)
            assert r["converged"] and r["fp32_iterations"] >= 3
            out[mode] = (r, s.forces_and_stress(), s.profile())
    (d, fd, pd), (m, fm, pm) = out[0], out[2]
    assert "PAW one-centre energy and D1 (single)" in pm and "PAW one-centre energy and D1 (single)" not in pd
    assert abs(d["energy"] - m["energy"]) < 1e-9, d["energy"] - m["energy"]
    assert abs(d["e_paw"] - m["e_paw"]) < 1e-8
    assert np.abs(fd["forces"] - fm["forces"]).max() < 1e-7
    assert np.abs(fd["stress"] - fm["stress"]).max() < 1e-9


def test_symmetrised_becsum_has_the_site_symmetry():
    # diamond: each site has the point group Td, under which s and p do not mix and a symmetric p-p block
    # is a multiple of the identity; the operations also exchange the two sites (those with a quarter
    # translation: the FFT grid must carry it)
    with System(kmesh=(2, 2, 2), symmetry=True, fft1=28, fft2=28, fft3=28, **BUILD, **si2(displaced=False)) as s:
        assert s.get_i("nsym") == 48
        nm, nat, ns = (int(x) for x in s.op("paw_info", np.zeros(0), np.float64, (3,)))
        b0 = s.op("paw_starting_becsum", np.zeros(0), np.float64, (ns, nat, nm, nm))
        sym = lambda m: s.op("paw_symmetrize", m, np.float64, m.shape)
        assert np.abs(sym(b0) - b0).max() < 1e-14
        rng = np.random.default_rng(3)
        x = rng.normal(size=b0.shape)
        x = x + x.swapaxes(-1, -2)
        y = sym(x)
        assert np.abs(sym(y) - y).max() < 1e-12
        assert np.abs(y[:, 0] - y[:, 1]).max() < 1e-12
        # projectors: s (0), s (1), p (2-4), p (5-7)
        s_idx, p_idx = [0, 1], [[2, 3, 4], [5, 6, 7]]
        for a in range(nat):
            m = y[0, a]
            for i in s_idx:
                for blk in p_idx:
                    assert np.abs(m[i, blk]).max() < 1e-12
            for b1 in p_idx:
                for b2 in p_idx:
                    blk = m[np.ix_(b1, b2)]
                    assert np.abs(blk - np.trace(blk) / 3 * np.eye(3)).max() < 1e-12
        # the trace of each block is the average over the sites
        assert abs(np.trace(y[0, 0]) - 0.5 * (np.trace(x[0, 0]) + np.trace(x[0, 1]))) < 1e-12


def test_paw_silicon_matches_quantum_espresso():
    st = si2()
    k, w = util.monkhorst_pack(2, 2, 2)

    def run(structure, forces=True, **more):
        with System(kpts=k, weights=w, symmetry=False, **BUILD, **more, **structure) as s:
            r = s.scf(**TIGHT)
            assert r["converged"]
            return r, (s.forces_and_stress() if forces else None), s.fft_dims

    r, f, fft = run(st)
    # cg: Davidson's reduced overlap loses definiteness with this data set (QE 7.5 and 7.6: "S matrix not
    # positive definite" in cdiaghg; the overlap itself has one eigenvalue near -4e-3 per atom)
    ref = qe.run(cell=st["cell"], species=st["species"], atom_species=st["atom_species"], frac=st["frac"],
                 ecut=BUILD["ecut"], ecut_rho=BUILD["ecut_rho"], kpts=k, weights=w, xc="pbe", nbnd=BUILD["nbands"],
                 fft=fft, forces=True, diagonalization="cg")
    assert ref["converged"] and tuple(ref["fft"]) == tuple(fft)
    report = {key: (r[key], ref[key], r[key] - ref[key]) for key in
              ("energy", "e_one", "e_hartree", "e_xc", "e_ewald", "e_paw", "e_paw_hartree_ae", "e_paw_hartree_ps",
               "e_paw_xc_ae", "e_paw_xc_ps")}
    print(report)
    assert abs(r["energy"] - ref["energy"]) < 2e-7, report["energy"]
    assert abs(r["e_ewald"] - ref["e_ewald"]) < 1e-7
    # The parts are not stationary one by one. QE prints the four from another becsum than its one-centre
    # energy (they sum to 1.6e-7 Ha off it): each moves by 5e-5 Ha, AE and PS together
    assert abs(r["e_paw"] - ref["e_paw"]) < 1e-6, report["e_paw"]
    for part in ("hartree", "xc"):
        d_mine = r[f"e_paw_{part}_ae"] - r[f"e_paw_{part}_ps"]
        d_ref = ref[f"e_paw_{part}_ae"] - ref[f"e_paw_{part}_ps"]
        assert abs(d_mine - d_ref) < 1e-6, (part, d_mine, d_ref)
    for key in ("e_paw_hartree_ae", "e_paw_hartree_ps", "e_paw_xc_ae", "e_paw_xc_ps"):
        assert abs(r[key] - ref[key]) < 2e-4, (key, report[key])
    mine = f["forces"] - f["forces"].mean(0)
    assert np.abs(ref["forces"]).max() > 1e-2
    assert np.abs(mine - ref["forces"]).max() < 2e-6, (mine, ref["forces"])
    sig = f["stress"]
    assert np.abs(sig - sig.T).max() < 1e-12
    assert np.abs(sig - ref["stress"]).max() < 2e-7, (sig, ref["stress"])
    # the force is the derivative of the energy (central difference, error of order h^2): D1 is in the
    # projectors' force through the screened D
    h = 0.01
    direction = np.array([0.6, -0.5, 0.62])
    direction /= np.linalg.norm(direction)
    e = []
    for sign in (1, -1):
        moved = si2()
        moved["frac"] = moved["frac"].copy()
        moved["frac"][1] += sign * h * direction @ np.linalg.inv(moved["cell"])
        e.append(run(moved, forces=False)[0]["energy"])
    fd = -(e[0] - e[1]) / (2 * h)
    assert abs(f["forces"][1] @ direction - fd) < 3e-5, (f["forces"][1] @ direction, fd)


def test_spin_polarised_paw_iron_matches_quantum_espresso():
    # ferromagnetic Fe2 in a sheared cubic cell (JTH 1.1 Fe: 3s 3p 3d 4s, 18 projectors, l_max_rho = 4), with
    # a wide smearing for a short SCF. Before pbe_qe's two-spin kernel took QE's rounded gamma (pbec_spin):
    # 8.3e-6 Ha (forces and stress agreed to 3e-8 already)
    cell = 5.3 * np.array([[1.0, 0.03, 0.0], [0.0, 1.0, 0.02], [0.01, 0.0, 1.04]])
    frac = np.array([[0.0, 0.0, 0.0], [0.53, 0.48, 0.51]])
    st = dict(cell=cell, species=[util.upf("Fe_paw")], atom_species=[0, 0], frac=frac)
    k, w = util.monkhorst_pack(2, 2, 2)
    with System(kpts=k, weights=w, symmetry=False, ecut=15.0, ecut_rho=60.0, xc="pbe_qe", nbands=24, nspin=2,
                smearing="gaussian", **st) as s:
        r = s.scf(**TIGHT, smearing_width=0.05, mix_alpha=0.5, **{"start_mag:0": 0.5})
        assert r["converged"]
        f = s.forces_and_stress()
        fft = s.fft_dims
    ref = qe.run(cell=cell, species=st["species"], atom_species=st["atom_species"], frac=frac, ecut=15.0,
                 ecut_rho=60.0, kpts=k, weights=w, xc="pbe", nbnd=24, fft=fft, nspin=2, start_mag=[0.5],
                 forces=True, smearing="gaussian", width=0.05, diagonalization="cg")
    assert ref["converged"] and tuple(ref["fft"]) == tuple(fft)
    assert abs(r["energy"] - ref["energy"]) < 1e-7, r["energy"] - ref["energy"]
    assert abs(r["e_paw"] - ref["e_paw"]) < 1e-6
    assert r["magnetization"] > 2.0 and abs(r["magnetization"] - ref["magnetization"]) < 6e-3  # two decimals
    mine = f["forces"] - f["forces"].mean(0)
    assert np.abs(ref["forces"]).max() > 5e-3
    assert np.abs(mine - ref["forces"]).max() < 2e-7, (mine, ref["forces"])
    assert np.abs(f["stress"] - ref["stress"]).max() < 2e-7, (f["stress"], ref["stress"])


@pytest.mark.parametrize("projectors", ["atomic", "ortho-atomic"])
def test_paw_dft_u_iron_matches_quantum_espresso(tmp_path, projectors):
    # Fe2 as above with U on 3d: the projectors S phi, the occupations mixed with the becsum (only they are
    # measured). JTH 1.1 names none of its wavefunctions (util.labelled_fe_paw), and its 3d is off norm 1 by
    # 1e-5, which QE corrects and so does the engine (29 Nov 2026: without it e_U was 2e-6 Ha apart; with it
    # energy 1.6e-8 Ha, forces 1.6e-8 Ha/Bohr, stress 5e-8 Ha/Bohr^3)
    U = 0.1
    fe = util.labelled_fe_paw(tmp_path)
    cell = 5.3 * np.array([[1.0, 0.03, 0.0], [0.0, 1.0, 0.02], [0.01, 0.0, 1.04]])
    frac = np.array([[0.0, 0.0, 0.0], [0.53, 0.48, 0.51]])
    k, w = util.monkhorst_pack(2, 2, 2)
    with System(kpts=k, weights=w, symmetry=False, ecut=15.0, ecut_rho=60.0, xc="pbe_qe", nbands=24, nspin=2,
                smearing="gaussian", cell=cell, species=[fe], atom_species=[0, 0], frac=frac,
                hubbard_projectors=projectors, **{"hubbard_u:0": U, "hubbard_shell:0": "3D"}) as s:
        r = s.scf(**TIGHT, smearing_width=0.05, mix_alpha=0.5, **{"start_mag:0": 0.5})
        assert r["converged"]
        f = s.forces_and_stress()
        fft = s.fft_dims
    ref = qe.run(cell=cell, species=[fe], atom_species=[0, 0], frac=frac, ecut=15.0, ecut_rho=60.0, kpts=k, weights=w,
                 xc="pbe", nbnd=24, fft=fft, nspin=2, start_mag=[0.5], forces=True, smearing="gaussian", width=0.05,
                 diagonalization="cg", hubbard={0: ("3d", U)},
                 **({} if projectors == "atomic" else dict(hubbard_projectors=projectors)))
    assert ref["converged"] and tuple(ref["fft"]) == tuple(fft)
    assert abs(r["energy"] - ref["energy"]) < 1e-7, r["energy"] - ref["energy"]
    assert r["e_hubbard"] > 0.05 and abs(r["e_hubbard"] - ref["e_hubbard"]) < 2e-8
    assert abs(r["magnetization"] - ref["magnetization"]) < 6e-3
    mine = f["forces"] - f["forces"].mean(0)
    assert np.abs(mine - ref["forces"]).max() < 2e-7, (mine, ref["forces"])
    assert np.abs(f["stress"] - ref["stress"]).max() < 2e-7, (f["stress"], ref["stress"])
    assert np.abs(f["forces_hubbard"]).max() > 1e-4 and np.abs(f["stress_hubbard"]).max() > 1e-3


def test_paw_mixed_precision_tail_matches_double_precision():
    # the mixed tail with the overlap operator (S X in double precision, S W, S P, S T in single) against the
    # double-precision solver throughout
    out = {}
    for precision in ("double", "mixed"):
        with System(kmesh=(2, 2, 2), symmetry=False, precision=precision, profile=1, **BUILD, **si2()) as s:
            r = s.scf(**TIGHT)
            assert r["converged"]
            out[precision] = (r, s.forces_and_stress(), s.profile())
    (d, fd, pd), (m, fm, pm) = out["double"], out["mixed"]
    assert d["fp32_iterations"] == 0 and m["fp32_iterations"] >= 3
    assert "tail: direct Gram and update" in pm and "tail: direct" not in pd
    assert abs(d["energy"] - m["energy"]) < 1e-9, d["energy"] - m["energy"]
    assert abs(d["e_paw"] - m["e_paw"]) < 1e-8
    assert np.abs(fd["forces"]).max() > 1e-3
    assert np.abs(fd["forces"] - fm["forces"]).max() < 1e-7
    assert np.abs(fd["stress"] - fm["stress"]).max() < 1e-9


@pytest.mark.parametrize("case", ["si8", "fe2_spin"])
def test_real_wavefunctions_at_gamma_equal_complex_ones(case):
    # the half sphere's real products for the projections, the overlap and becsum (29 Nov 2026: energy
    # 6e-14 Ha, forces 8e-10 Ha/Bohr, stress 2e-10 Ha/Bohr^3)
    rng = np.random.default_rng(5)
    if case == "si8":
        base = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]], float)
        build = dict(cell=10.26 * np.eye(3), species=[util.upf("Si_paw")], atom_species=[0] * 8,
                     frac=np.vstack([base, base + 0.25]) + rng.normal(0, 0.01, (8, 3)), ecut=15.0, ecut_rho=60.0,
                     xc="pbe_qe")
        run = {}
    else:
        build = dict(cell=5.3 * np.array([[1.0, 0.03, 0.0], [0.0, 1.0, 0.02], [0.01, 0.0, 1.04]]),
                     species=[util.upf("Fe_paw")], atom_species=[0, 0], frac=np.array([[0.0, 0.0, 0.0], [0.53, 0.48, 0.51]]),
                     ecut=15.0, ecut_rho=60.0, xc="pbe_qe", nbands=24, nspin=2, smearing="gaussian")
        run = dict(smearing_width=0.05, mix_alpha=0.5, **{"start_mag:0": 0.5})
    k, w = util.monkhorst_pack(1, 1, 1)
    out = {}
    for rg in (1, 0):
        with System(kpts=k, weights=w, symmetry=False, real_gamma=rg, **build) as s:
            assert s.get_i("real_gamma") == rg
            r = s.scf(**TIGHT, **run)
            assert r["converged"]
            out[rg] = (r, s.forces_and_stress())
    (r1, d1), (r0, d0) = out[1], out[0]
    assert abs(r1["energy"] - r0["energy"]) < 1e-10
    assert np.abs(d0["forces"]).max() > 1e-3
    assert np.abs(d1["forces"] - d0["forces"]).max() < 1e-8
    assert np.abs(d1["stress"] - d0["stress"]).max() < 1e-9


def test_first_order_step_energies_end_at_the_exact_energy():
    # paw_step_energy = 0 (default): E_PAW of a step's output becsum to first order from the input's
    # evaluation, exact at the end; 1: exact at every step. The same steps and the same converged energy;
    # the step energies differ at second order in B_out - B_in
    out = {}
    for mode in (0, 1):
        with System(kmesh=(2, 2, 2), symmetry=False, **BUILD, **si2()) as s:
            r = s.scf(**TIGHT, paw_step_energy=mode)
            assert r["converged"]
            out[mode] = (r, s.array("energy_history", np.float64, (r["iterations"],)))
    (r0, h0), (r1, h1) = out[0], out[1]
    assert r0["iterations"] == r1["iterations"] and r0["h_applications"] == r1["h_applications"]
    assert abs(r0["energy"] - r1["energy"]) < 1e-12 and abs(r0["e_paw"] - r1["e_paw"]) < 1e-12
    assert h0[-1] == r0["energy"]
    assert 0 < np.abs(h0[:-1] - h1[:-1]).max() < 1e-2
    assert abs(h0[-2] - h1[-2]) < 1e-9


def test_paw_stress_at_high_pressure_matches_quantum_espresso_and_the_energy():
    # The blueprint's silent failure 3: Si2 compressed to a = 9.0 Bohr (V / V0 = 0.68); the bond (3.90 Bohr)
    # leaves 0.08 Bohr between the augmentation spheres (r_c = 1.91 Bohr). The stress against QE 7.6 and
    # against the free energy's derivative at constant basis (the same plane waves). Measured 30 Nov 2026:
    # pressure 3.68e-3 Ha/Bohr^3 (108 GPa); against QE energy 2.4e-8 Ha, stress 3e-9; the difference 3.6e-9.
    st = si2()
    st["cell"] = util.fcc_primitive(9.0)
    k, w = util.monkhorst_pack(2, 2, 2)

    def run(structure, forces=True, basis_cell=None):
        with System(kpts=k, weights=w, symmetry=False, basis_cell=basis_cell, **BUILD, **structure) as s:
            r = s.scf(**TIGHT)
            assert r["converged"]
            return r, (s.forces_and_stress() if forces else None), s.fft_dims, s.get_d("volume")

    r, f, fft, vol = run(st)
    ref = qe.run(cell=st["cell"], species=st["species"], atom_species=st["atom_species"], frac=st["frac"],
                 ecut=BUILD["ecut"], ecut_rho=BUILD["ecut_rho"], kpts=k, weights=w, xc="pbe", nbnd=BUILD["nbands"],
                 fft=fft, forces=True, diagonalization="cg")
    assert ref["converged"] and tuple(ref["fft"]) == tuple(fft)
    sig = f["stress"]
    assert np.trace(sig) / 3 > 3e-3  # compressed: a positive pressure above 88 GPa
    assert abs(r["energy"] - ref["energy"]) < 1e-7, r["energy"] - ref["energy"]
    mine = f["forces"] - f["forces"].mean(0)
    assert np.abs(mine - ref["forces"]).max() < 2e-6, (mine, ref["forces"])
    assert np.abs(sig - ref["stress"]).max() < 5e-8, (sig, ref["stress"])
    rng = np.random.default_rng(7)
    e = rng.standard_normal((3, 3))
    e = 0.5 * (e + e.T) / np.abs(e).max()
    h = 1e-3
    ep = run({**st, "cell": strained(st["cell"], h * e)}, forces=False, basis_cell=st["cell"])[0]["energy"]
    em = run({**st, "cell": strained(st["cell"], -h * e)}, forces=False, basis_cell=st["cell"])[0]["energy"]
    de = (ep - em) / (2 * h)
    assert abs(de / vol + (sig * e).sum()) < 1e-7, (de / vol, -(sig * e).sum())


def test_paw_with_symmetry_reduced_k_points_equals_the_full_mesh():
    # becsum comes from the irreducible wavefunctions; its symmetrisation completes the one-centre terms
    st = si2(displaced=False)
    st["frac"] = st["frac"] + np.array([[0.0, 0.0, 0.0], [0.01, 0.01, 0.01]])  # along the 3-fold axis
    out = {}
    for sym in (True, False):
        with System(kmesh=(3, 3, 3), symmetry=sym, **BUILD, **st) as s:
            r = s.scf(**TIGHT)
            assert r["converged"]
            out[sym] = (r, s.forces_and_stress(), s.nk, s.get_i("nsym"))
    (r1, f1, nk1, nsym), (r0, f0, nk0, _) = out[True], out[False]
    assert nsym > 1 and nk1 < nk0
    assert abs(r1["energy"] - r0["energy"]) < 5e-9, r1["energy"] - r0["energy"]
    assert abs(r1["e_paw"] - r0["e_paw"]) < 1e-8
    assert np.abs(f0["forces"]).max() > 1e-3
    assert np.abs(f1["forces"] - f0["forces"]).max() < 2e-7
    assert np.abs(f1["stress"] - f0["stress"]).max() < 5e-8


def test_paw_restart_after_a_move_equals_a_new_system():
    # the moved atoms start from the last converged becsum (with the density carried along)
    st = si2()
    build = dict(kmesh=(2, 2, 2), symmetry=False, **BUILD)
    rng = np.random.default_rng(5)
    frac1 = st["frac"] + rng.uniform(-0.01, 0.01, st["frac"].shape)
    with System(**build, **st) as s:
        r0 = s.scf(**TIGHT)
        assert r0["converged"] and not r0["restarted"]
        s.set_positions(frac1)
        r = s.scf(**TIGHT)
        assert r["converged"] and r["restarted"]
        f = s.forces_and_stress()
    with System(**build, **{**st, "frac": frac1}) as s:
        rc = s.scf(**TIGHT)
        fc = s.forces_and_stress()
    assert abs(r["energy"] - rc["energy"]) < 5e-9, r["energy"] - rc["energy"]
    assert abs(r["e_paw"] - rc["e_paw"]) < 1e-7
    assert np.abs(f["forces"] - fc["forces"]).max() < 2e-6
    assert np.abs(f["stress"] - fc["stress"]).max() < 5e-8
    # after this random move (0.07 Bohr) the warm start may take more steps than the cold one (norm-conserving
    # Si 16 against 14; here 29 against 26 with the kinetic preconditioner and the double-precision tail, 21
    # against 22 since) but fewer Hamiltonian applications (5696 against 6848; before, 6976 against 8128)
    assert r["iterations"] <= rc["iterations"] + 4, (r["iterations"], rc["iterations"])
    assert r["h_applications"] < rc["h_applications"], (r["h_applications"], rc["h_applications"])
