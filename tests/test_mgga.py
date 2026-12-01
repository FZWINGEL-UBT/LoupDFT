"""Meta-GGA machinery and r2SCAN beyond the pointwise kernel (tests/test_g3_r2scan.py):

* the kinetic energy density and the operator -(1/2) div (v_tau grad) against the NumPy reference;
* r2SCAN energy and potentials on the grid against Libxc evaluated on the reference's grid;
* the self-consistent state: forces and stress against central finite differences of the free energy.
  The Hellmann-Feynman force equals the energy derivative only at a stationary point of the functional
  the Hamiltonian was derived from, so these tests cover the operator's sign and factors as well.

The local Quantum ESPRESSO build has no Libxc, hence no SCAN-family functional to compare with.
"""

import numpy as np
import pytest

from loupdft.pyref import basis as rb
from loupdft.pyref import fields as rf
from loupdft.pyref import hamiltonian as rh
from loupdft.pyref.ewald import strained
from loupdft.pyref.upf import read_upf
from loupdft.system import System

import util
from test_g4_hamiltonian import KPTS, WEIGHTS, random_waves, spheres_of

pytest.importorskip("pyscf.dft.libxc")

TIGHT = dict(scf_etol=1e-13, scf_rtol=1e-10, scf_max_iter=200)


def smooth_waves(s, st, nb, rng, nspin, kpts=KPTS):
    """Normalised random wavefunctions with coefficients that fall off with |k+G| (a smooth density)."""
    x = random_waves(s, nb, rng, nspin)
    sph = spheres_of(s)
    for ks in range(nspin * s.nk):
        ik = ks % s.nk
        q2 = (((sph[ik] + kpts[ik]) @ rb.reciprocal(st["cell"])) ** 2).sum(1)
        x[ks, :, :len(q2)] *= np.exp(-0.6 * q2)[None, :]
    return x / np.linalg.norm(x, axis=2, keepdims=True)


@pytest.mark.parametrize("nspin,gradient_form,batch", [(1, 0, 4), (2, 0, 4), (1, 1, 4), (2, 1, 4), (2, 0, 1),
                                                       (1, 0, 64)])
def test_the_kinetic_energy_density_matches_the_reference(nspin, gradient_form, batch):
    # both forms: from psi and T psi with the Laplacian of the density (two transforms per wavefunction),
    # and from the three gradients (four)
    st = util.triclinic_sio()
    with System(ecut=6.0, kpts=KPTS, weights=WEIGHTS, nspin=nspin, fft_batch=batch,
                tau_gradient_form=gradient_form, **st) as s:
        rng = np.random.default_rng(41)
        nb = 6
        x = random_waves(s, nb, rng, nspin)
        x /= np.linalg.norm(x, axis=2, keepdims=True)
        occ = rng.uniform(0.0, 2.0 / nspin, (nspin * s.nk, nb))
        w = occ * np.tile(WEIGHTS, nspin)[:, None]
        inp = np.concatenate([w.ravel().view(np.uint8), x.ravel().view(np.uint8)])
        out = s.op("density_tau", inp, np.float64, (2, nspin, s.nfft))
        rho, tau = out[0], out[1]
        # the density beside tau is the density (summed in other chunks in the paired form)
        plain = s.op("density", inp, np.float64, (nspin, s.nfft))
        assert np.abs(rho - plain).max() < 1e-14 * np.abs(plain).max()
        sph = spheres_of(s)
        dvol = s.get_d("volume") / s.nfft
        recip = rb.reciprocal(st["cell"])
        for spin in range(nspin):
            ks = [spin * s.nk + ik for ik in range(s.nk)]
            coeffs = [x[k][:, :len(sph[k % s.nk])] for k in ks]
            ref = rh.kinetic_density(st["cell"], s.fft_dims, KPTS, sph, coeffs, [w[k] for k in ks])
            assert np.abs(tau[spin] - ref).max() < 1e-12 * np.abs(ref).max()
            # its integral is the kinetic energy of the channel
            ekin = sum(w[k][n] * 0.5 * ((((sph[k % s.nk] + KPTS[k % s.nk]) @ recip) ** 2).sum(1) * np.abs(c[n]) ** 2).sum()
                       for k, c in zip(ks, coeffs) for n in range(nb))
            assert abs(tau[spin].sum() * dvol - ekin) < 1e-11 * ekin
        # von Weizsaecker bound: |grad rho|^2 <= 8 rho tau pointwise, spin by spin
        miller = s.array("rho_miller", np.int32, (s.ng, 3)).astype(int)
        G = miller @ recip
        for spin in range(nspin):
            fg = rf.from_grid(rho[spin], miller, s.fft_dims)
            grad = np.array([rf.to_grid(miller, 1j * G[:, a] * fg, s.fft_dims).real for a in range(3)])
            assert np.all((grad ** 2).sum(0) <= 8 * rho[spin] * tau[spin] * (1 + 1e-9) + 1e-14)


@pytest.mark.parametrize("nspin,gradient_form,batch", [(1, 0, 5), (2, 0, 5), (1, 1, 5), (2, 1, 5), (1, 0, 1),
                                                       (2, 0, 2), (1, 0, 64)])
def test_h_psi_with_the_tau_term_matches_the_dense_hamiltonian(nspin, gradient_form, batch):
    # Both forms of the operator against the dense matrix built from the gradients: the paired form
    # (two transform pairs, the Laplacian of v_tau in the multiplicative field) and the gradient form
    # (four pairs). The random v_tau has Fourier components on the whole grid, also outside the density
    # sphere, where the Laplacian is not taken: those do not reach a matrix element.
    st = util.triclinic_sio()
    with System(ecut=6.0, kpts=KPTS, weights=WEIGHTS, nspin=nspin, fft_batch=batch,
                tau_gradient_form=gradient_form, **st) as s:
        rng = np.random.default_rng(43)
        nb = 7
        veff = rng.standard_normal((nspin, s.nfft))
        vtau = rng.standard_normal((nspin, s.nfft))
        x = random_waves(s, nb, rng, nspin)
        inp = np.concatenate([veff.ravel().view(np.uint8), vtau.ravel().view(np.uint8), x.ravel().view(np.uint8)])
        hx = s.op("apply_h_tau", inp, np.complex128, x.shape)
        recip = rb.reciprocal(st["cell"])
        for ks in range(nspin * s.nk):
            ik, spin = ks % s.nk, ks // s.nk
            m = spheres_of(s)[ik]
            npw = len(m)
            q = (m + KPTS[ik]) @ recip
            h = (np.diag(0.5 * (q * q).sum(1)) + rh.local_matrix(m, s.fft_dims, veff[spin]) +
                 rh.tau_matrix(st["cell"], KPTS[ik], m, s.fft_dims, vtau[spin]))
            assert np.abs(h - h.conj().T).max() < 1e-12 * np.abs(h).max()
            ref = x[ks, :, :npw] @ h.T
            assert np.abs(hx[ks, :, :npw] - ref).max() < 1e-11 * np.abs(ref).max()
            assert np.all(hx[ks, :, npw:] == 0)
        # single precision agrees with double to single-precision rounding
        hx32 = s.op("apply_h_tau32", inp, np.complex64, x.shape)
        assert np.abs(hx32 - hx).max() < 2e-5 * np.abs(hx).max()
        # a change of the fields, applied as the mixed solver does between SCF steps (paired form only)
        if not gradient_form:
            dveff = 1e-2 * rng.standard_normal((nspin, s.nfft))
            dvtau = 1e-2 * rng.standard_normal((nspin, s.nfft))
            inp2 = np.concatenate([a.ravel().view(np.uint8) for a in (veff, vtau, veff + dveff, vtau + dvtau, x)])
            d32 = s.op("apply_dh_tau32", inp2, np.complex64, x.shape)
            hx2 = s.op("apply_h_tau", np.concatenate([a.ravel().view(np.uint8) for a in
                                                      (veff + dveff, vtau + dvtau, x)]), np.complex128, x.shape)
            assert np.abs(d32 - (hx2 - hx)).max() < 2e-5 * np.abs(hx2 - hx).max()


@pytest.mark.parametrize("nspin", [1, 2])
def test_r2scan_energy_and_potentials_on_the_grid_match_libxc(nspin):
    # density and tau of the same smooth wavefunctions: Libxc's clamp sigma <= 8 rho tau is not active
    st = util.silicon(displace=0.02)
    assert not any(read_upf(p).nlcc for p in st["species"])
    with System(ecut=9.0, kpts=KPTS, weights=WEIGHTS, nspin=nspin, xc="r2scan", **st) as s:
        rng = np.random.default_rng(47)
        nb = 6
        x = smooth_waves(s, st, nb, rng, nspin)
        occ = rng.uniform(0.3, 2.0 / nspin, (nspin * s.nk, nb))
        w = occ * np.tile(WEIGHTS, nspin)[:, None]
        inp = np.concatenate([w.ravel().view(np.uint8), x.ravel().view(np.uint8)])
        rho, tau = s.op("density_tau", inp, np.float64, (2, nspin, s.nfft))
        out = s.op("potential_tau", np.concatenate([rho.ravel(), tau.ravel()]), np.float64, (2 * nspin * s.nfft + 4,))
        veff, vtau = out[:-4].reshape(2, nspin, s.nfft)
        miller = s.array("rho_miller", np.int32, (s.ng, 3)).astype(int)
        vloc_g = s.array("vloc_g", np.complex128, (s.ng,))
        veff_ref, vtau_ref, en_ref = rf.potential("r2scan", st["cell"], miller, s.fft_dims, rho, vloc_g, None, tau)
        en = dict(hartree=out[-4], xc=out[-3], local=out[-2], veff_rho=out[-1])
        for k in en_ref:
            assert abs(en[k] - en_ref[k]) < 1e-10 * max(1.0, abs(en_ref[k])), (k, en[k], en_ref[k])
        assert np.abs(veff - veff_ref).max() < 1e-8 * np.abs(veff_ref).max()
        assert np.abs(vtau - vtau_ref).max() < 1e-8 * np.abs(vtau_ref).max()


CASES = {
    # name: (structure, bands, cutoff, k-mesh, nspin, extra)
    "si": (lambda: util.silicon(displace=0.03), 8, 12.0, (2, 2, 2), 1, {}),
    # F carries a core charge, and with it a core tau (mgga_core_tau). The cutoff resolves that tau (F.upf's
    # needs 29.6 Ha: .scratch/ctau_scan.py); at 20 Ha its Fourier series ripples below zero, the kernels' smooth
    # floor of tau takes it, and the extrapolated quotient met the forces to 6e-6 Ha/Bohr only (30 Nov 2026)
    "lif_nlcc": (lambda: util.lif(displace=0.03), 10, 30.0, (2, 2, 2), 1, {}),
    "triclinic_sio": (lambda: util.triclinic_sio(), 14, 12.0, (2, 1, 1), 1, {}),
    "li_spin_smearing": (lambda: dict(cell=util.bcc_primitive(6.5) @ np.array([[1.0, 0.03, 0.0], [0.0, 1.0, 0.02],
                                                                              [0.0, 0.0, 1.04]]),
                                      species=[util.upf("Li")], atom_species=[0], frac=np.zeros((1, 3))),
                         8, 16.0, (3, 3, 3), 2, dict(smearing="gaussian", smearing_width=0.02, mix_alpha=0.5,
                                                      **{"start_mag:0": 0.4})),
    # The blueprint's silent failure 1: spin-polarised meta-GGA forces and stress on an antiferromagnet
    # with unequal moments (distorted AFM-II FeO, a net moment of 0.006). Measured 30 Nov 2026: the
    # extrapolated force quotient 1.2e-10 Ha/Bohr, the stress quotient 1.9e-8 Ha/Bohr^3 from the analytic
    # values. Before tau was mixed with the density (mix_tau) its SCF did not converge.
    # (Without the core tau: Fe.pz-n-nc's would need 50 Ha to be resolved; this case is about the spins.)
    "feo_afm": (lambda: util.feo_afm(distort=True), 20, 20.0, (2, 2, 2), 2,
                dict(smearing="marzari-vanderbilt", smearing_width=0.01, mix_alpha=0.4, mgga_core_tau=0,
                     **{"start_mag:0": 0.5, "start_mag:1": -0.5})),
}


BUILD_KEYS = ("mgga_core_tau",)


def split(extra):
    return ({k: v for k, v in extra.items() if k in BUILD_KEYS}, {k: v for k, v in extra.items() if k not in BUILD_KEYS})


def energy(st, nb, ecut, mesh, nspin, extra, basis_cell=None):
    k, w = util.monkhorst_pack(*mesh)
    b, extra = split(extra)
    with System(ecut=ecut, kpts=k, weights=w, xc="r2scan", nbands=nb, nspin=nspin, basis_cell=basis_cell, **b,
                **st) as s:
        r = s.scf(**TIGHT, **extra)
        assert r["converged"]
        return r["energy"]


def ground_state(st, nb, ecut, mesh, nspin, extra):
    k, w = util.monkhorst_pack(*mesh)
    b, extra = split(extra)
    with System(ecut=ecut, kpts=k, weights=w, xc="r2scan", nbands=nb, nspin=nspin, **b, **st) as s:
        r = s.scf(**TIGHT, **extra)
        assert r["converged"]
        fs = s.forces_and_stress()
        fs["volume"] = s.get_d("volume")
        return r, fs


@pytest.mark.parametrize("name", ["si", "lif_nlcc", "triclinic_sio", "feo_afm"])
def test_r2scan_forces_match_finite_differences(name):
    make, nb, ecut, mesh, nspin, extra = CASES[name]
    st = make()
    _, fs = ground_state(st, nb, ecut, mesh, nspin, extra)
    f = fs["forces"]
    rng = np.random.default_rng(3)
    inv = np.linalg.inv(st["cell"])

    def quotient(d, h):
        plus, minus = dict(st), dict(st)
        plus["frac"] = st["frac"] + h * d @ inv
        minus["frac"] = st["frac"] - h * d @ inv
        return (energy(plus, nb, ecut, mesh, nspin, extra) - energy(minus, nb, ecut, mesh, nspin, extra)) / (2 * h)

    # The plain central difference has a truncation error of 3.5e-6 Ha/Bohr at h = 2e-3 for the Si2O2 cell
    # (measured: 1.4e-5, 3.5e-6, 8.7e-7 at h = 4e-3, 2e-3, 1e-3, exactly quadratic). One Richardson step
    # removes it; the extrapolated quotient met the analytic force to 6e-11 Ha/Bohr.
    for _ in range(2 if name == "si" else 1):
        d = rng.standard_normal(f.shape)
        d /= np.abs(d).max()
        de = (4.0 * quotient(d, 1e-3) - quotient(d, 2e-3)) / 3.0
        assert abs(de + (f * d).sum()) < 1e-7 * np.sqrt(d.size), (de, -(f * d).sum())


@pytest.mark.parametrize("name", sorted(CASES))
def test_r2scan_stress_matches_finite_differences_at_constant_basis(name):
    make, nb, ecut, mesh, nspin, extra = CASES[name]
    st = make()
    _, fs = ground_state(st, nb, ecut, mesh, nspin, extra)
    sig, vol = fs["stress"], fs["volume"]
    assert np.abs(sig - sig.T).max() < 1e-12
    rng = np.random.default_rng(5)
    h = 1e-3
    dirs = [np.eye(3)]
    for _ in range(2):
        e = rng.standard_normal((3, 3))
        dirs.append(0.5 * (e + e.T) / np.abs(e).max())
    for e in dirs:
        plus, minus = dict(st), dict(st)
        plus["cell"] = strained(st["cell"], h * e)
        minus["cell"] = strained(st["cell"], -h * e)
        de = (energy(plus, nb, ecut, mesh, nspin, extra, basis_cell=st["cell"]) -
              energy(minus, nb, ecut, mesh, nspin, extra, basis_cell=st["cell"])) / (2 * h)
        assert abs(de / vol + (sig * e).sum()) < 1e-6, (de / vol, -(sig * e).sum())


def test_r2scan_with_symmetry_and_in_mixed_precision_gives_the_same_state():
    # the second atom is moved along [111]: the three-fold axis and its mirror planes remain
    st = util.silicon()
    st["frac"] = st["frac"] + np.array([[0.0, 0.0, 0.0], [0.02, 0.02, 0.02]])
    out = {}
    for key, kw in (("plain", dict(symmetry=False, precision="double")),
                    ("symmetry", dict(symmetry=True, precision="double")),
                    ("mixed", dict(symmetry=False, precision="mixed"))):
        with System(ecut=12.0, kmesh=(2, 2, 2), xc="r2scan", nbands=8, **kw, **st) as s:
            r = s.scf(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=200)
            assert r["converged"]
            out[key] = (r, s.forces_and_stress(), s.get_i("nk"))
    (r0, f0, nk0) = out["plain"]
    assert out["symmetry"][2] < nk0 and out["mixed"][0]["fp32_iterations"] >= 3
    for key in ("symmetry", "mixed"):
        r, f, _ = out[key]
        assert abs(r["energy"] - r0["energy"]) < 2e-8, key
        assert np.abs(f["forces"] - f0["forces"]).max() < 1e-7, key
        assert np.abs(f["stress"] - f0["stress"]).max() < 1e-8, key


def test_antiferromagnetic_feo_with_symmetry_equals_without():
    # The blueprint's silent failure 4 on an antiferromagnet: the two Fe sublattices are different species,
    # so the group is AFM-II's 12 operations (the rock salt's 48 would map the up moments onto the down ones
    # and average the order away). Measured 30 Nov 2026: 4 k-points against 8; the energy 1.3e-13 Ha, the
    # forces 1.1e-10 Ha/Bohr, the stress 9e-13 Ha/Bohr^3 apart.
    st = util.feo_afm()
    run = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=200, smearing_width=0.01, mix_alpha=0.4,
               **{"start_mag:0": 0.5, "start_mag:1": -0.5})
    k, w = util.monkhorst_pack(2, 2, 2)
    out = {}
    for sym in (True, False):
        mesh = dict(kmesh=(2, 2, 2), symmetry=True) if sym else dict(kpts=k, weights=w, symmetry=False)
        with System(ecut=20.0, xc="r2scan", nbands=20, nspin=2, smearing="marzari-vanderbilt", **mesh, **st) as s:
            r = s.scf(**run)
            assert r["converged"]
            out[sym] = (r, s.forces_and_stress(), s.get_i("nk"), s.get_i("nsym"))
    (r1, f1, nk1, nsym1), (r0, f0, nk0, _) = out[True], out[False]
    assert nsym1 == 12 and nk1 < nk0
    # the order survives (net 1.0e-3 with the core tau; 30 Nov 2026)
    assert abs(r0["magnetization"]) < 2e-3 and r0["abs_magnetization"] > 6.0
    assert abs(r1["energy"] - r0["energy"]) < 1e-10
    assert abs(r1["abs_magnetization"] - r0["abs_magnetization"]) < 1e-8
    assert np.abs(f1["forces"] - f0["forces"]).max() < 1e-8
    assert np.abs(f1["stress"] - f0["stress"]).max() < 1e-10


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_r2scan_with_the_paired_operator_equals_the_gradient_form(precision):
    # the whole calculation with either form of the operator; in mixed precision the paired form also
    # carries H X from one SCF step to the next by the change of its two fields
    st = util.silicon(displace=0.03)
    out = {}
    for form in (0, 1):
        with System(ecut=10.0, kmesh=(2, 2, 2), symmetry=True, xc="r2scan", nbands=8, precision=precision,
                    tau_gradient_form=form, **st) as s:
            r = s.scf(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=120)
            assert r["converged"]
            out[form] = (r, s.forces_and_stress())
    (r0, f0), (r1, f1) = out[0], out[1]
    assert abs(r0["energy"] - r1["energy"]) < 2e-10
    assert np.abs(f0["forces"] - f1["forces"]).max() < 2e-8
    assert np.abs(f0["stress"] - f1["stress"]).max() < 2e-9
    # the paired form applies H to fewer wavefunctions in mixed precision (H X is updated, not recomputed)
    if precision == "mixed":
        assert r0["h_applications"] < r1["h_applications"]


def vacuum_cases():
    a, layers, vacuum = 6.5, 4, 16.0
    c = layers * a / 2 + vacuum
    frac = [[0.5 * (j % 2), 0.5 * (j % 2), (j * a / 2 + 0.5 * vacuum) / c] for j in range(layers)]
    slab = dict(cell=np.diag([a, a, c]), species=[util.upf("Li")], atom_species=[0] * layers, frac=np.array(frac))
    box = 12.0
    o2 = dict(cell=box * np.eye(3), species=[util.upf("O")], atom_species=[0, 0],
              frac=(np.array([[0, 0, -1.14], [0, 0, 1.14]]) + box / 2) / box)
    return {
        # a metal slab: the density falls by ten orders of magnitude into the vacuum
        "li_slab": (slab, dict(ecut=12.0, kmesh=(4, 4, 1), symmetry=True, smearing="gaussian"),
                    dict(smearing_width=0.01), 0.0),
        # a spin-polarised molecule in a box (the triplet of O2)
        "o2_triplet": (o2, dict(ecut=25.0, symmetry=False, nspin=2, smearing="gaussian", nbands=10),
                       {"smearing_width": 0.005, "start_mag:0": 0.5}, 2.0),
    }


@pytest.mark.parametrize("name", ["li_slab", "o2_triplet"])
def test_r2scan_with_vacuum_in_the_cell_is_the_same_with_either_form(name):
    # Where the density is small the kinetic energy density from psi and T psi is a difference of larger
    # terms, and v_tau is rough: the two-transform forms must not change the result there. Measured
    # (28 Nov 2026): energies within 5e-11 Ha, forces within 1e-8 Ha/Bohr, in mixed and double precision.
    st, build, run, mag = vacuum_cases()[name]
    out = {}
    for form in (0, 1):
        with System(xc="r2scan", tau_gradient_form=form, **build, **st) as s:
            r = s.scf(scf_etol=1e-10, scf_rtol=1e-8, scf_max_iter=120, **run)
            assert r["converged"], form
            out[form] = (r, s.forces_and_stress())
    (r0, f0), (r1, f1) = out[0], out[1]
    assert abs(r0["energy"] - r1["energy"]) < 2e-9
    assert np.abs(f0["forces"] - f1["forces"]).max() < 2e-7
    assert np.abs(f0["stress"] - f1["stress"]).max() < 2e-9
    assert abs(r0["iterations"] - r1["iterations"]) <= 3
    assert abs(r0.get("magnetization", 0.0) - mag) < 1e-6


def h2_box(box, bond=1.6):
    direction = np.array([1.0, 0.29, -0.17])
    direction /= np.linalg.norm(direction)
    frac = 0.5 + np.array([-1, 1])[:, None] * (bond / 2 / box) * direction
    return dict(cell=box * np.eye(3), species=[util.upf("H")], atom_species=[0, 0], frac=frac), direction


@pytest.mark.parametrize("precision", ["mixed", "double"])
def test_r2scan_keeps_the_hamiltonian_bounded_where_its_v_tau_diverges(precision):
    # H2 in a 16 Bohr box on a fine grid (second external review, 28 Nov 2026). Midway between the periodic
    # images the density is 1e-9, its gradient vanishes and one orbital dominates: r2SCAN's v_tau is -34
    # there, -(1/2) div ((1 + v_tau) grad) is negative, and without a bound the eigensolver found states at
    # -8 Ha: SCF energies of +40 Ha between steps and no convergence in 160 steps. With the bound
    # (mgga_vtau_floor = -0.9) the calculation converges like any other. Steps (30 Nov 2026): 15 in double
    # precision; in mixed precision 19 with each step's output tau taken whole, 20 (sm_120) to 29 (sm_89)
    # with tau mixed: where the floor acts the functional is not stationary, the energy moves by 5e-8 Ha at a
    # density error of 1e-7, and the single-precision noise walks the last steps about etol.
    st, direction = h2_box(16.0)
    build = dict(ecut=36.0, xc="r2scan", nbands=3, precision=precision)
    run = dict(scf_etol=1e-9, scf_rtol=1e-7, scf_max_iter=60, mix_alpha=0.35)
    with System(**build, **st) as s:
        r = s.scf(**run)
        assert r["converged"] and r["iterations"] <= (20 if precision == "double" else 40)
        history = s.array("energy_history", np.float64, (r["iterations"],))
        assert np.all(history[4:] < r["energy"] + 1e-3)  # no excursion to a state of high kinetic energy
        vtau = s.array("vtau", np.float64, (s.nfft,))
        rho = s.array("rho", np.float64, (s.nfft,))
        assert vtau.min() == -0.9 and rho[vtau == -0.9].max() < 1e-5  # the bound acts, at low density only
        f = s.forces()["forces"]
        energy = r["energy"]
    if precision == "mixed":
        return
    # the functional's own v_tau, without the bound, once the density has its tails. (Double precision only:
    # with one orbital and a vanishing gradient tau is near zero there, the kernels floor it smoothly at 1e-4 of
    # the uniform gas's, and in single precision the minimum after 12 steps was -1.06 on sm_89 and -0.17 on
    # sm_120; 1 Dec 2026)
    with System(mgga_vtau_floor=-1e30, **build, **st) as s:
        s.scf(scf_max_iter=12, mix_alpha=0.35)
        assert s.array("vtau", np.float64, (s.nfft,)).min() < -1.0
    # the bond force is still the derivative of the energy
    h = 0.01
    e = []
    for sign in (1, -1):
        moved, _ = h2_box(16.0, bond=1.6 + sign * h)
        with System(**build, **moved) as s:
            rr = s.scf(**{**run, "scf_etol": 1e-11, "scf_rtol": 1e-8, "scf_max_iter": 120})
            e.append(rr["energy"])
    fd = -(e[0] - e[1]) / (2 * h)
    bond_force = 0.5 * (f[1] - f[0]) @ direction
    assert abs(bond_force - fd) < 2e-5, (bond_force, fd, energy)


def test_r2scan_differs_from_pbe_by_a_plausible_amount():
    # no external reference for the total energy: a coarse sanity bound on the difference to PBE
    st = util.silicon()
    e = {}
    for xc in ("pbe", "r2scan"):
        with System(ecut=12.0, kmesh=(2, 2, 2), xc=xc, nbands=8, **st) as s:
            e[xc] = s.scf()["energy"]
    assert 1e-4 < abs(e["r2scan"] - e["pbe"]) < 0.05


def test_r2scan_molecules_converge_below_1e_9_in_mixed_precision():
    # A molecule with a meta-GGA leaves single precision after its first step (scf.cu): after eight steps
    # in single precision H2 wandered at density errors of 1e-7 and took 112 steps to 1e-9 (25 now; CH4 21;
    # 1 Dec 2026). The residual in the Hamiltonian of the output density follows.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from scorecard import methane
    for st, build, limit in ((h2_box(16.0)[0], dict(ecut=36.0, nbands=3), 40), (methane(), dict(ecut=40.0), 35)):
        with System(xc="r2scan", precision="mixed", **build, **st) as s:
            r = s.scf(scf_etol=1e-12, scf_rtol=1e-9, scf_max_iter=limit, mix_alpha=0.35)
            assert r["converged"] and r["fp32_iterations"] == 1, (r["iterations"], r["fp32_iterations"])
            assert r["final_residual"] < 1e-6
