"""DFT+U (Dudarev's form, atomic projectors).

* operator level: occupations and V_U against dense matrices of the NumPy reference;
* energies, forces and stress against Quantum ESPRESSO 7.6 (HUBBARD {atomic});
* forces and stress against finite differences of the free energy;
* the precision schedule.

Cases: ferromagnetic bcc Fe and a sheared two-atom Fe cell with U on 3d, LiF with U on F 2p.

On the choice of cases (measured 28 Nov 2026): with U = 0.15 Ha and a smearing of 0.01 Ha the two-atom Fe
cell needs 288 SCF iterations in Quantum ESPRESSO and more than 120 here (both arrive at the same energy
to 1e-8 Ha), and non-magnetic bcc Fe with that U converges in neither code within 300 iterations. Those are
properties of the self-consistency problem (partly filled, nearly degenerate d orbitals), not test cases.
With a smearing of 0.05 Ha the two-atom cell takes 38 iterations here and 26 in Quantum ESPRESSO.
"""

import numpy as np
import pytest

from loupdft import qe
from loupdft.pyref import hamiltonian as rh
from loupdft.pyref.ewald import strained
from loupdft.pyref.upf import read_upf
from loupdft.system import System

import util
from test_g4_hamiltonian import KPTS, WEIGHTS, random_waves, spheres_of

U = 0.15  # Ha (4.08 eV) on Fe 3d
HUB = {"hubbard_u:0": U, "hubbard_shell:0": "3D"}
TIGHT = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=300)


def bcc_fe():
    return dict(cell=util.bcc_primitive(5.2), species=[util.upf("Fe")], atom_species=[0], frac=np.zeros((1, 3)))


def fe2():
    """Two Fe atoms in a slightly sheared cubic cell, the second off the body centre."""
    cell = 5.3 * np.array([[1.0, 0.03, 0.0], [0.0, 1.0, 0.02], [0.01, 0.0, 1.04]])
    frac = np.array([[0.0, 0.0, 0.0], [0.53, 0.48, 0.51]])
    return dict(cell=cell, species=[util.upf("Fe")], atom_species=[0, 0], frac=frac)


CASES = {
    # name: structure, k-mesh, bands, cutoff, functional, nspin, engine parameters of U, the same for pw.x, smearing
    "fe_bcc": (bcc_fe, (3, 3, 3), 14, 25.0, "lda_pz", 2, HUB, {0: ("3d", U)}, 0.01),
    "fe2": (fe2, (2, 2, 2), 24, 20.0, "lda_pz", 2, HUB, {0: ("3d", U)}, 0.05),
    "lif": (lambda: util.lif(displace=0.03), (2, 2, 2), 10, 18.0, "pbe_qe", 1,
            {"hubbard_u:1": 0.2, "hubbard_shell:1": "2P"}, {1: ("2p", 0.2)}, 0.0),
}


def run(name, st=None, basis_cell=None, want_forces=False, hub=None, **extra):
    make, mesh, nb, ecut, xc, nspin, hub_default, _, width = CASES[name]
    st = make() if st is None else st
    hub = hub_default if hub is None else hub
    k, w = util.monkhorst_pack(*mesh)
    scf = dict(TIGHT)
    if width > 0.0:
        scf.update(smearing="gaussian", smearing_width=width, mix_alpha=0.5)
    if nspin == 2:
        scf["start_mag:0"] = 0.5
    build = {key: extra.pop(key) for key in ("precision",) if key in extra}  # fixed when the system is built
    with System(ecut=ecut, kpts=k, weights=w, xc=xc, nbands=nb, nspin=nspin, basis_cell=basis_cell, **build, **hub,
                **st) as s:
        r = s.scf(**scf, **extra)
        assert r["converged"], (r["iterations"], r["rho_err"], r["hubbard_err"])
        r["fft"] = s.fft_dims
        r["volume"] = s.get_d("volume")
        if hub:
            r["ns"] = s.hubbard_occupations()
        if want_forces:
            r.update(s.forces_and_stress())
        return r


def qe_run(name, fft, projectors="atomic"):
    make, mesh, nb, ecut, xc, nspin, _, qe_hub, width = CASES[name]
    st = make()
    k, w = util.monkhorst_pack(*mesh)
    extra = {} if projectors == "atomic" else dict(hubbard_projectors=projectors)
    return qe.run(cell=st["cell"], species=st["species"], atom_species=st["atom_species"], frac=st["frac"], ecut=ecut,
                  kpts=k, weights=w, xc=xc, nbnd=nb, fft=fft, nspin=nspin, start_mag=[0.5] if nspin == 2 else None,
                  forces=True, smearing="gaussian" if width > 0.0 else "none", width=width, hubbard=qe_hub, **extra)


ORTHO = {"hubbard_projectors": "ortho-atomic"}


def all_atomic_wavefunctions(cell, kfrac, miller, upfs, atom_species, frac):
    """Every atomic wavefunction of non-negative occupation (Quantum ESPRESSO's natomwfc) in the plane-wave
    basis: (Phi[npw, M], atom of each column, label of each column), grouped by label."""
    cols, owner, label = [], [], []
    for s, u in enumerate(upfs):
        for iw, lab in enumerate(u.wfc_label):
            if u.wfc_occ[iw] < 0.0:
                continue
            shells = [None] * len(upfs)
            shells[s] = lab
            phi, own = rh.hubbard_projectors(cell, kfrac, miller, upfs, atom_species, frac, shells)
            cols.append(phi)
            owner += list(own)
            label += [lab] * len(own)
    return np.hstack(cols), np.array(owner), np.array(label)


def ortho_projectors(phi, owner, label, shell):
    """Loewdin: phi~ = Phi O^{-1/2} with O = Phi^H Phi; the columns of the shell and their atoms."""
    lam, v = np.linalg.eigh(phi.conj().T @ phi)
    x = (v / np.sqrt(lam)) @ v.conj().T
    keep = label == shell
    return (phi @ x)[:, keep], owner[keep]


@pytest.mark.parametrize("nspin", [1, 2])
def test_hubbard_occupations_and_potential_match_the_reference(nspin):
    """Operator level: occupations of given wavefunctions and V_U applied to them, against dense matrices."""
    st = fe2()
    with System(ecut=8.0, kpts=KPTS, weights=WEIGHTS, nspin=nspin, xc="lda_pz", **HUB, **st) as s:
        rng = np.random.default_rng(53)
        nb, nat, nm = 9, 2, 5
        x = random_waves(s, nb, rng, nspin)
        x /= np.linalg.norm(x, axis=2, keepdims=True)
        occ = rng.uniform(0.0, 2.0 / nspin, (nspin * s.nk, nb))
        w = occ * np.tile(WEIGHTS, nspin)[:, None]
        inp = np.concatenate([w.ravel().view(np.uint8), x.ravel().view(np.uint8)])
        ns = s.op("hubbard_ns", inp, np.float64, (nspin, nat, nm, nm))
        upfs = [read_upf(p) for p in st["species"]]
        sph = spheres_of(s)
        phis = [rh.hubbard_projectors(st["cell"], KPTS[ik], sph[ik], upfs, st["atom_species"], st["frac"], ["3D"])
                for ik in range(s.nk)]
        ref = np.zeros((nspin, nat, nm, nm))
        for ks in range(nspin * s.nk):
            ik, spin = ks % s.nk, ks // s.nk
            phi, owner = phis[ik]
            p = x[ks, :, :len(sph[ik])] @ phi.conj()  # [band, projector] = <phi|psi>
            for a in range(nat):
                pa = p[:, owner == a]
                ref[spin, a] += np.einsum("n,nm,nk->mk", w[ks], pa, pa.conj()).real
        if nspin == 1:
            ref *= 0.5
        assert np.abs(ns - ref).max() < 1e-12 * max(1.0, np.abs(ref).max())
        assert np.abs(ns - ns.transpose(0, 1, 3, 2)).max() == 0.0
        # V_U x and E_U of these occupations
        buf = np.concatenate([ns.ravel().view(np.uint8), x.ravel().view(np.uint8)])
        out = s.op("hubbard_apply", buf, np.complex128, (x.size + 1,))
        vx, e_u = out[:-1].reshape(x.shape), out[-1].real
        e_ref = sum(0.5 * U * (np.trace(ns[sp, a]) - np.trace(ns[sp, a] @ ns[sp, a]))
                    for sp in range(nspin) for a in range(nat)) * (2 if nspin == 1 else 1)
        assert abs(e_u - e_ref) < 1e-13
        for ks in range(nspin * s.nk):
            ik, spin = ks % s.nk, ks // s.nk
            phi, owner = phis[ik]
            d = np.zeros((phi.shape[1], phi.shape[1]))
            for a in range(nat):
                idx = np.nonzero(owner == a)[0]
                d[np.ix_(idx, idx)] = U * (0.5 * np.eye(nm) - ns[spin, a].T)
            v = phi @ d @ phi.conj().T
            npw = len(sph[ik])
            want = x[ks, :, :npw] @ v.T
            # the engine interpolates chi(q) from a table (as for the pseudopotential projectors: 1e-10)
            assert np.abs(vx[ks, :, :npw] - want).max() < 1e-10 * np.abs(want).max()
            assert np.all(vx[ks, :, npw:] == 0)


@pytest.mark.parametrize("nspin", [1, 2])
def test_ortho_atomic_occupations_match_the_reference(nspin):
    """Operator level: the orthogonalised projectors phi~ = Phi O^{-1/2} over every atomic wavefunction (Fe:
    3d, 4s and 4p of both atoms) against dense matrices, and V_U on them."""
    st = fe2()
    with System(ecut=8.0, kpts=KPTS, weights=WEIGHTS, nspin=nspin, xc="lda_pz", **HUB, **ORTHO, **st) as s:
        rng = np.random.default_rng(54)
        nb, nat, nm = 9, 2, 5
        x = random_waves(s, nb, rng, nspin)
        x /= np.linalg.norm(x, axis=2, keepdims=True)
        occ = rng.uniform(0.0, 2.0 / nspin, (nspin * s.nk, nb))
        w = occ * np.tile(WEIGHTS, nspin)[:, None]
        inp = np.concatenate([w.ravel().view(np.uint8), x.ravel().view(np.uint8)])
        ns = s.op("hubbard_ns", inp, np.float64, (nspin, nat, nm, nm))
        upfs = [read_upf(p) for p in st["species"]]
        sph = spheres_of(s)
        proj = []
        for ik in range(s.nk):
            phi, owner, label = all_atomic_wavefunctions(st["cell"], KPTS[ik], sph[ik], upfs, st["atom_species"],
                                                         st["frac"])
            assert phi.shape[1] > 2 * nm  # more than the shells themselves
            proj.append(ortho_projectors(phi, owner, label, "3D"))
        ref = np.zeros((nspin, nat, nm, nm))
        atomic = np.zeros_like(ref)
        for ks in range(nspin * s.nk):
            ik, spin = ks % s.nk, ks // s.nk
            pt, own = proj[ik]
            phi0, own0 = rh.hubbard_projectors(st["cell"], KPTS[ik], sph[ik], upfs, st["atom_species"], st["frac"],
                                               ["3D"])
            for t, o, out in ((pt, own, ref), (phi0, own0, atomic)):
                p = x[ks, :, :len(sph[ik])] @ t.conj()
                for a in range(nat):
                    pa = p[:, o == a]
                    out[spin, a] += np.einsum("n,nm,nk->mk", w[ks], pa, pa.conj()).real
        if nspin == 1:
            ref *= 0.5
            atomic *= 0.5
        # (the engine interpolates chi(q) from tables, as for the atomic projectors)
        assert np.abs(ns - ref).max() < 1e-10 * max(1.0, np.abs(ref).max()), np.abs(ns - ref).max()
        assert np.abs(ns - atomic).max() > 1e-3  # the orthogonalisation is visible
        buf = np.concatenate([ns.ravel().view(np.uint8), x.ravel().view(np.uint8)])
        out = s.op("hubbard_apply", buf, np.complex128, (x.size + 1,))
        vx = out[:-1].reshape(x.shape)
        for ks in range(nspin * s.nk):
            ik, spin = ks % s.nk, ks // s.nk
            pt, own = proj[ik]
            d = np.zeros((pt.shape[1], pt.shape[1]))
            for a in range(nat):
                idx = np.nonzero(own == a)[0]
                d[np.ix_(idx, idx)] = U * (0.5 * np.eye(nm) - ns[spin, a].T)
            npw = len(sph[ik])
            want = x[ks, :, :npw] @ (pt @ d @ pt.conj().T).T
            # (relative to U: with two spins U (1/2 - n) nearly cancels, and V_U x is small)
            assert np.abs(vx[ks, :, :npw] - want).max() < 1e-10 * max(np.abs(want).max(), U)


@pytest.mark.qe
@pytest.mark.skipif(not qe.available(), reason="pw.x not found")
@pytest.mark.parametrize("name", sorted(CASES))
def test_ortho_atomic_dft_u_matches_quantum_espresso(name):
    """HUBBARD {ortho-atomic}: the energy, and the forces and stress with the derivatives of O^{-1/2}."""
    r = run(name, want_forces=True, hub={**CASES[name][6], **ORTHO})
    ref = qe_run(name, r["fft"], projectors="ortho-atomic")
    nat = len(r["forces"])
    assert abs(r["energy"] - ref["energy"]) < 1e-7 * nat, r["energy"] - ref["energy"]
    assert abs(r["e_hubbard"] - ref["e_hubbard"]) < 1e-7, r["e_hubbard"] - ref["e_hubbard"]
    mine = r["forces"] - r["forces"].mean(0)
    assert np.abs(mine - ref["forces"]).max() < 1e-6, np.abs(mine - ref["forces"]).max()
    assert np.abs(r["stress"] - ref["stress"]).max() < 1e-6, np.abs(r["stress"] - ref["stress"]).max()
    # not the atomic projectors' answer
    assert abs(ref["e_hubbard"] - qe_run(name, r["fft"])["e_hubbard"]) > 1e-4
    if name == "fe_bcc":
        assert abs(r["magnetization"] - ref["magnetization"]) < 6e-3
    else:
        assert np.abs(r["forces_hubbard"]).max() > 1e-4 and np.abs(r["stress_hubbard"]).max() > 5e-5


@pytest.mark.qe
@pytest.mark.skipif(not qe.available(), reason="pw.x not found")
@pytest.mark.parametrize("name", sorted(CASES))
def test_dft_u_energy_forces_and_stress_match_quantum_espresso(name):
    r = run(name, want_forces=True)
    ref = qe_run(name, r["fft"])
    nat = len(r["forces"])
    assert abs(r["energy"] - ref["energy"]) < 1e-7 * nat
    assert abs(r["e_hubbard"] - ref["e_hubbard"]) < 1e-7
    assert r["e_hubbard"] > 1e-3
    mine = r["forces"] - r["forces"].mean(0)
    assert np.abs(mine - ref["forces"]).max() < 1e-6, np.abs(mine - ref["forces"]).max()
    assert np.abs(r["stress"] - ref["stress"]).max() < 1e-6, np.abs(r["stress"] - ref["stress"]).max()
    if name == "fe_bcc":
        assert abs(r["magnetization"] - ref["magnetization"]) < 6e-3  # pw.x prints two decimals
        # the correction opens the d shell: more moment and a higher energy than without U
        r0 = run(name, hub={})
        assert r["energy"] > r0["energy"] and r0["e_hubbard"] == 0.0
        assert r["magnetization"] > r0["magnetization"] + 0.2
    else:
        # the Hubbard terms are a visible part of what is compared
        assert np.abs(r["forces_hubbard"]).max() > 1e-4 and np.abs(r["stress_hubbard"]).max() > 5e-5


def test_the_occupation_matrices_are_symmetric_with_eigenvalues_between_zero_and_one():
    r = run("fe_bcc")
    ns = r["ns"]
    assert ns.shape == (2, 1, 5, 5)
    for spin in range(2):
        n = ns[spin, 0]
        assert np.abs(n - n.T).max() == 0.0
        ev = np.linalg.eigvalsh(n)
        # non-orthogonalised atomic projectors: an eigenvalue may pass 1 slightly
        assert ev.min() > 0.0 and ev.max() < 1.05
    # majority nearly full; the 3d count is between 6 and 8
    assert np.trace(ns[0, 0]) > 4.8 and 6.0 < np.trace(ns[0, 0]) + np.trace(ns[1, 0]) < 8.0
    # E_U = U/2 sum Tr[n (1 - n)]
    e_u = sum(0.5 * U * (np.trace(ns[s, 0]) - np.trace(ns[s, 0] @ ns[s, 0])) for s in range(2))
    assert abs(e_u - r["e_hubbard"]) < 1e-12


@pytest.mark.parametrize("projectors", ["atomic", "ortho-atomic"])
def test_dft_u_forces_match_finite_differences(projectors):
    name = "lif"
    st = CASES[name][0]()
    hub = {**CASES[name][6], "hubbard_projectors": projectors}
    r = run(name, want_forces=True, hub=hub)
    f = r["forces"]
    rng = np.random.default_rng(3)
    inv = np.linalg.inv(st["cell"])
    d = rng.standard_normal(f.shape)
    d /= np.abs(d).max()

    def quotient(h):
        plus, minus = dict(st), dict(st)
        plus["frac"] = st["frac"] + h * d @ inv
        minus["frac"] = st["frac"] - h * d @ inv
        return (run(name, st=plus, hub=hub)["energy"] - run(name, st=minus, hub=hub)["energy"]) / (2 * h)

    de = (4.0 * quotient(1e-3) - quotient(2e-3)) / 3.0
    assert abs(de + (f * d).sum()) < 1e-7 * np.sqrt(d.size), (de, -(f * d).sum())


@pytest.mark.parametrize("projectors", ["atomic", "ortho-atomic"])
def test_dft_u_stress_matches_finite_differences_at_constant_basis(projectors):
    name = "lif"
    st = CASES[name][0]()
    hub = {**CASES[name][6], "hubbard_projectors": projectors}
    r = run(name, want_forces=True, hub=hub)
    sig, vol = r["stress"], r["volume"]
    rng = np.random.default_rng(5)
    h = 1e-3
    e = rng.standard_normal((3, 3))
    for e in (np.eye(3), 0.5 * (e + e.T) / np.abs(e).max()):
        plus, minus = dict(st), dict(st)
        plus["cell"] = strained(st["cell"], h * e)
        minus["cell"] = strained(st["cell"], -h * e)
        de = (run(name, st=plus, basis_cell=st["cell"], hub=hub)["energy"] -
              run(name, st=minus, basis_cell=st["cell"], hub=hub)["energy"]) / (2 * h)
        assert abs(de / vol + (sig * e).sum()) < 1e-6, (de / vol, -(sig * e).sum())


@pytest.mark.parametrize("name", ["fe_bcc", "lif"])
def test_dft_u_in_mixed_precision_matches_double_precision(name):
    d = run(name, want_forces=True, precision="double")
    m = run(name, want_forces=True, precision="mixed")
    assert d["fp32_iterations"] == 0 and m["fp32_iterations"] >= 3
    assert abs(d["energy"] - m["energy"]) < 1e-9
    assert np.abs(d["forces"] - m["forces"]).max() < 1e-7
    assert np.abs(d["stress"] - m["stress"]).max() < 1e-9
    assert np.abs(d["ns"] - m["ns"]).max() < 1e-7


def symmetric_case(name):
    if name.startswith("lif_111"):
        # F moved along [111]: the three-fold axis and its mirror planes remain
        st = util.lif()
        st["frac"] = st["frac"] + np.array([[0.0, 0.0, 0.0], [0.02, 0.02, 0.02]])
        proj = "ortho-atomic" if name.endswith("ortho") else "atomic"
        return st, dict(ecut=18.0, xc="pbe", nbands=10, hubbard_projectors=proj,
                        **{"hubbard_u:1": 0.2, "hubbard_shell:1": "2P"}), {}
    # body-centred tetragonal Fe: 16 operations, the d shell splits
    a, c = 5.2, 5.6
    cell = 0.5 * np.array([[-a, a, c], [a, -a, c], [a, a, -c]])
    st = dict(cell=cell, species=[util.upf("Fe")], atom_species=[0], frac=np.zeros((1, 3)))
    return st, dict(ecut=25.0, xc="lda_pz", nbands=14, nspin=2, smearing="gaussian", **HUB), dict(
        smearing_width=0.02, mix_alpha=0.5, **{"start_mag:0": 0.5})


@pytest.mark.parametrize("name", ["lif_111", "lif_111_ortho", "fe_tetragonal"])
def test_dft_u_with_symmetry_equals_the_calculation_without(name):
    """The occupations of the irreducible k-points are completed by the crystal's operations (rotation
    matrices of the real harmonics): energy, forces, stress and occupations of the full mesh come back."""
    st, build, scf = symmetric_case(name)
    out = {}
    for sym in (False, True):
        with System(kmesh=(3, 3, 3), symmetry=sym, **build, **st) as s:
            r = s.scf(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=300, **scf)
            assert r["converged"]
            out[sym] = (r, s.forces_and_stress(), s.hubbard_occupations(), s.nk, s.get_i("nsym"))
    (r0, f0, n0, nk0, _), (r1, f1, n1, nk1, nsym) = out[False], out[True]
    assert nsym >= 6 and nk1 < nk0
    nat = len(st["atom_species"])
    assert abs(r1["energy"] - r0["energy"]) < 1e-8 * nat
    assert abs(r1["e_hubbard"] - r0["e_hubbard"]) < 1e-8
    assert np.abs(n1 - n0).max() < 1e-7
    assert np.abs(f1["forces"] - f0["forces"]).max() < 1e-7
    assert np.abs(f1["stress"] - f0["stress"]).max() < 1e-8
    # the occupation matrix is not a multiple of the unit matrix: the rotation matrices mattered
    blk = n1[0, -1]
    deg = 3 if name.startswith("lif_111") else 5
    # (the orthogonalised F 2p splits less: 4.2e-6 against the agreement of 1e-7 above)
    split = 2e-6 if name.endswith("ortho") else 1e-5
    assert np.abs(blk[:deg, :deg] - np.eye(deg) * np.trace(blk) / deg).max() > split


def test_a_missing_shell_is_refused():
    st = bcc_fe()
    with pytest.raises(RuntimeError, match="no atomic wavefunction"):
        System(ecut=10.0, xc="lda_pz", nspin=2, **{"hubbard_u:0": U, "hubbard_shell:0": "5F"}, **st)


GAMMA_CASES = {
    # name: structure, bands, cutoff, functional, nspin, U parameters, smearing width
    # (mgga_core_tau=0: F's core tau needs some 30 Ha; below that the unresolved core tau sits under the tau
    # floor in places and the SCF slows; the case tests other things; 1 Dec 2026)
    "lif_r2scan": (lambda: util.lif(displace=0.03), 10, 18.0, "r2scan", 1,
                   {"hubbard_u:1": 0.2, "hubbard_shell:1": "2P", "mgga_core_tau": 0}, 0.0),
    "lif_pbe_double": (lambda: util.lif(displace=0.03), 10, 18.0, "pbe", 1, {"hubbard_u:1": 0.2, "hubbard_shell:1": "2P"}, 0.0),
    "fe2_spin": (fe2, 24, 20.0, "lda_pz", 2, HUB, 0.05),
    "lif_ortho": (lambda: util.lif(displace=0.03), 10, 18.0, "pbe", 1,
                  {"hubbard_u:1": 0.2, "hubbard_shell:1": "2P", **ORTHO}, 0.0),
}


@pytest.mark.parametrize("name", sorted(GAMMA_CASES))
def test_dft_u_with_real_wavefunctions_equals_the_complex_calculation(name):
    # At Gamma the Hubbard projectors (real pseudo-atomic orbitals) and the real symmetric occupation
    # matrices keep real wavefunctions real: the shells live on the half sphere with the solvers.
    make, nb, ecut, xc, nspin, hub, width = GAMMA_CASES[name]
    st = make()
    scf = dict(TIGHT)
    if width > 0.0:
        scf.update(smearing_width=width, mix_alpha=0.5)
    if nspin == 2:
        scf["start_mag:0"] = 0.5
    build = dict(ecut=ecut, xc=xc, nbands=nb, nspin=nspin, **hub)
    if width > 0.0:
        build["smearing"] = "gaussian"
    if name.endswith("double"):
        build["precision"] = "double"
    out = {}
    for real in (1, 0):
        with System(real_gamma=real, **build, **st) as s:
            assert s.get_i("real_gamma") == real
            r = s.scf(**scf)
            assert r["converged"], (real, r["iterations"], r["rho_err"], r["hubbard_err"])
            r["ns"] = s.hubbard_occupations()
            r.update(s.forces_and_stress())
            # the operators on full-sphere complex wavefunctions keep working (their own Hubbard object)
            rng = np.random.default_rng(3)
            x = rng.standard_normal((nspin, 6, s.npw_pad)) + 1j * rng.standard_normal((nspin, 6, s.npw_pad))
            x[:, :, s.npw(0):] = 0.0
            w = rng.uniform(0.0, 1.0, (nspin, 6))
            inp = np.concatenate([w.ravel().view(np.uint8), x.ravel().view(np.uint8)])
            r["op_ns"] = s.op("hubbard_ns", inp, np.float64, r["ns"].shape)
            out[real] = r
    a, b = out[1], out[0]
    assert abs(a["e_hubbard"]) > 1e-3
    assert abs(a["energy"] - b["energy"]) < 2e-9 and abs(a["e_hubbard"] - b["e_hubbard"]) < 2e-9
    assert np.abs(a["ns"] - b["ns"]).max() < 1e-7
    assert np.abs(a["forces"] - b["forces"]).max() < 2e-7
    assert np.abs(a["stress"] - b["stress"]).max() < 2e-8
    assert np.abs(a["forces_hubbard"] - b["forces_hubbard"]).max() < 2e-7
    assert np.abs(a["op_ns"] - b["op_ns"]).max() < 1e-12
    if nspin == 2:
        assert abs(a["magnetization"] - b["magnetization"]) < 1e-6
