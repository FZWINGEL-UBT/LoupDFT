"""r2SCAN with PAW data sets (JTH 1.1): the one-centre terms carry the kinetic energy density of the partial
waves and of the cores (PawOneCentre). No code at hand runs PAW with r2SCAN on these data sets, so the checks are
internal: D1 against the one-centre energy's differences, forces and stress against the SCF free energy's, and
the physics against the norm-conserving r2SCAN of the PseudoDojo table (a lattice constant)."""

import numpy as np
import pytest

from loupdft.pyref.ewald import strained
from loupdft.system import System

import util
from test_paw import onecentre, si2

TIGHT = dict(scf_etol=1e-13, scf_rtol=1e-10, scf_max_iter=200)


@pytest.mark.parametrize("nspin", [1, 2])
def test_d1_is_the_derivative_of_the_one_centre_r2scan_energy(nspin):
    k, w = util.monkhorst_pack(1, 1, 1)
    more = {"nspin": 2, "start_mag:0": 0.3} if nspin == 2 else {}
    with System(kpts=k, weights=w, symmetry=False, ecut=15.0, ecut_rho=60.0, xc="r2scan", nbands=8, **more,
                **si2()) as s:
        nm, nat, ns = (int(x) for x in s.op("paw_info", np.zeros(0), np.float64, (3,)))
        b0 = s.op("paw_starting_becsum", np.array([0.3 if nspin == 2 else 0.0]), np.float64, (ns, nat, nm, nm))
        rng = np.random.default_rng(7)
        a_ = rng.normal(scale=0.03, size=b0.shape)
        b = b0 + a_ @ a_.swapaxes(-1, -2)
        e, d = onecentre(s, b)
        total, h_ae, h_ps, xc_ae, xc_ps = e
        assert abs(total - (h_ae + xc_ae - h_ps - xc_ps)) < 1e-12
        assert xc_ae < -10.0 and xc_ps < 0
        assert np.abs(d - d.swapaxes(-1, -2)).max() < 1e-12
        h = 1e-4
        for _ in range(3):
            step = rng.normal(size=b0.shape)
            step = 0.5 * (step + step.swapaxes(-1, -2))
            fd = (onecentre(s, b + h * step)[0][0] - onecentre(s, b - h * step)[0][0]) / (2 * h)
            an = (d * step).sum()
            assert abs(an) > 1e-2
            # (as for the GGA: the potential's projection onto finitely many harmonics)
            assert abs(fd - an) < 1e-4 * abs(an), (fd, an, (fd - an) / an)


def fe2():
    cell = 5.3 * np.array([[1.0, 0.03, 0.0], [0.0, 1.0, 0.02], [0.01, 0.0, 1.04]])
    frac = np.array([[0.0, 0.0, 0.0], [0.53, 0.48, 0.51]])
    return dict(cell=cell, species=[util.upf("Fe_paw")], atom_species=[0, 0], frac=frac)


CASES = {
    "si2": (si2, dict(ecut=15.0, ecut_rho=60.0, nbands=8, mesh=(2, 2, 2)), {}),
    "fe2_spin": (fe2, dict(ecut=15.0, ecut_rho=60.0, nbands=24, nspin=2, smearing="gaussian", mesh=(2, 2, 2)),
                 dict(smearing_width=0.05, mix_alpha=0.5, **{"start_mag:0": 0.5})),
}


def build_of(b):
    b = dict(b)
    k, w = util.monkhorst_pack(*b.pop("mesh"))
    return dict(b, kpts=k, weights=w, xc="r2scan", symmetry=False)


def scf_energy(st, build, args, basis_cell=None):
    with System(basis_cell=basis_cell, **build, **st) as s:
        r = s.scf(**TIGHT, **args)
        assert r["converged"]
        return r["energy"]


@pytest.mark.parametrize("name", sorted(CASES))
def test_paw_r2scan_forces_and_stress_match_finite_differences(name):
    make, b, args = CASES[name]
    st, build = make(), build_of(b)
    with System(**build, **st) as s:
        r = s.scf(**TIGHT, **args)
        assert r["converged"]
        fs = s.forces_and_stress()
        f, sig, vol = fs["forces"], fs["stress"], s.get_d("volume")
    rng = np.random.default_rng(3)
    d = rng.standard_normal(f.shape)
    d /= np.abs(d).max()
    inv = np.linalg.inv(st["cell"])

    def quotient(h):
        plus, minus = dict(st), dict(st)
        plus["frac"] = st["frac"] + h * d @ inv
        minus["frac"] = st["frac"] - h * d @ inv
        return (scf_energy(plus, build, args) - scf_energy(minus, build, args)) / (2 * h)

    de = (4.0 * quotient(1e-3) - quotient(2e-3)) / 3.0
    assert abs(de + (f * d).sum()) < 1e-5, (de, -(f * d).sum())
    e = rng.standard_normal((3, 3))
    e = 0.5 * (e + e.T) / np.abs(e).max()
    h = 1e-3
    plus, minus = dict(st), dict(st)
    plus["cell"] = strained(st["cell"], h * e)
    minus["cell"] = strained(st["cell"], -h * e)
    ds = (scf_energy(plus, build, args, st["cell"]) - scf_energy(minus, build, args, st["cell"])) / (2 * h)
    assert abs(ds / vol + (sig * e).sum()) < 5e-6, (ds / vol, -(sig * e).sum())


def test_paw_r2scan_lattice_constant_of_silicon_agrees_with_norm_conserving():
    # E(a) at five lattice constants, a parabola's minimum: JTH PAW against PseudoDojo NC, both with r2SCAN
    # (r2SCAN's silicon: 5.43 to 5.44 A in the literature, 10.26 to 10.28 Bohr)
    k, w = util.monkhorst_pack(4, 4, 4)
    frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    a_s = np.linspace(10.0, 10.5, 5)
    mins = {}
    for name, sp, cut in (("paw", util.upf("Si_paw"), dict(ecut=20.0, ecut_rho=80.0)),
                          ("nc", util.dojo("Si"), dict(ecut=24.0))):
        es = []
        for a in a_s:
            with System(cell=util.fcc_primitive(a), species=[sp], atom_species=[0, 0], frac=frac, kpts=k, weights=w,
                        xc="r2scan", nbands=8, **cut) as s:
                r = s.scf(scf_etol=1e-10, scf_rtol=1e-8)
                assert r["converged"]
                es.append(r["energy"])
        c = np.polyfit(a_s, es, 2)
        mins[name] = -c[1] / (2 * c[0])
    assert 10.1 < mins["nc"] < 10.4, mins
    assert abs(mins["paw"] - mins["nc"]) < 0.01 * mins["nc"], mins
