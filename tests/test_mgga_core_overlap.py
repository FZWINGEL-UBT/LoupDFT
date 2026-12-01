"""r2SCAN with the core's kinetic energy density and with ultrasoft data sets.

* The core convention (PLAN.md section 5, decided 30 Nov 2026): wherever a model core charge adds to rho and
  its gradient, the core's von Weizsaecker kinetic energy density adds to tau (`mgga_core_tau`, default 1).
  The finite-difference tests of tests/test_mgga.py (LiF with F's core charge, FeO) cover its forces and
  stress; here the switch itself.
* Ultrasoft data sets: tau is the smooth wavefunctions' (as in Quantum ESPRESSO), the augmentation charges
  add to rho only. Forces and stress against central finite differences of the free energy on the Au pair of
  tests/test_ultrasoft.py, on its dual grid (ecut_rho = 8 ecut).
"""

import numpy as np
import pytest

from loupdft.pyref.ewald import strained
from loupdft.system import System

import util
from test_ultrasoft import gold_pair

TIGHT = dict(scf_etol=1e-13, scf_rtol=1e-10, scf_max_iter=200)


def scf(st, build, args, basis_cell=None):
    with System(basis_cell=basis_cell, **build, **st) as s:
        r = s.scf(**TIGHT, **args)
        assert r["converged"]
        return r["energy"]


def test_the_core_tau_changes_the_energy_and_only_with_a_core_charge():
    k, w = util.monkhorst_pack(2, 2, 2)
    base = dict(ecut=20.0, kpts=k, weights=w, xc="r2scan", nbands=10)
    lif = util.lif(displace=0.03)
    e_on = scf(lif, dict(base, mgga_core_tau=1), {})
    e_off = scf(lif, dict(base, mgga_core_tau=0), {})
    # F's core charge: tau_W of the core lowers alpha's error near the F nucleus by an amount of the order of
    # mHa per atom (measured 1 Dec 2026)
    assert abs(e_on - e_off) > 1e-4, (e_on, e_off)
    # without a core charge the switch does nothing
    si = util.silicon(displace=0.03)
    base_si = dict(ecut=12.0, kpts=k, weights=w, xc="r2scan", nbands=8)
    assert abs(scf(si, dict(base_si, mgga_core_tau=1), {}) - scf(si, dict(base_si, mgga_core_tau=0), {})) < 1e-11
    # nor for a functional without tau
    e1 = scf(lif, dict(base, xc="pbe", mgga_core_tau=1), {})
    e0 = scf(lif, dict(base, xc="pbe", mgga_core_tau=0), {})
    assert abs(e1 - e0) < 1e-11


GOLD = dict(ecut=12.5, ecut_rho=100.0, xc="r2scan", nbands=18, smearing="marzari-vanderbilt", symmetry=False)
GOLD_SCF = dict(smearing_width=0.02, mix_alpha=0.5)


def gold_build():
    k, w = util.monkhorst_pack(1, 2, 2)
    return dict(GOLD, kpts=k, weights=w)


def test_r2scan_with_an_ultrasoft_data_set_forces_match_finite_differences():
    st = gold_pair()
    build = gold_build()
    with System(**build, **st) as s:
        r = s.scf(**TIGHT, **GOLD_SCF)
        assert r["converged"]
        f = s.forces()["forces"]
    inv = np.linalg.inv(st["cell"])
    rng = np.random.default_rng(11)
    d = rng.standard_normal(f.shape)
    d /= np.abs(d).max()

    def quotient(h):
        plus, minus = dict(st), dict(st)
        plus["frac"] = st["frac"] + h * d @ inv
        minus["frac"] = st["frac"] - h * d @ inv
        return (scf(plus, build, GOLD_SCF) - scf(minus, build, GOLD_SCF)) / (2 * h)

    de = (4.0 * quotient(1e-3) - quotient(2e-3)) / 3.0
    assert abs(de + (f * d).sum()) < 1e-6, (de, -(f * d).sum())


def test_r2scan_with_an_ultrasoft_data_set_stress_matches_finite_differences():
    st = gold_pair()
    build = gold_build()
    with System(**build, **st) as s:
        r = s.scf(**TIGHT, **GOLD_SCF)
        assert r["converged"]
        fs = s.forces_and_stress()
        sig, vol = fs["stress"], s.get_d("volume")
    rng = np.random.default_rng(5)
    e = rng.standard_normal((3, 3))
    h = 1e-3
    for e in (np.eye(3), 0.5 * (e + e.T) / np.abs(e).max()):
        plus, minus = dict(st), dict(st)
        plus["cell"] = strained(st["cell"], h * e)
        minus["cell"] = strained(st["cell"], -h * e)
        de = (scf(plus, build, GOLD_SCF, basis_cell=st["cell"]) - scf(minus, build, GOLD_SCF, basis_cell=st["cell"])) / (2 * h)
        assert abs(de / vol + (sig * e).sum()) < 2e-6, (de / vol, -(sig * e).sum())
