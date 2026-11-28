"""Double-precision matrix products through cuBLAS's fixed-point emulation, chosen per product
(gemm_emulation = 3, the default): a product is emulated from a number of multiplications on that is measured
on the device, so the systems of this suite never reach it. Forcing every product through the emulation
(gemm_emulation_work = 1) has to reproduce the native results."""

import numpy as np
import pytest

from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, eig_tol_floor=1e-10)
KPTS = np.array([[0.11, -0.23, 0.31], [0.40, 0.17, -0.05]])


@pytest.mark.parametrize("case", ["gamma_real", "kpoints", "double"])
def test_emulated_double_precision_products_reproduce_the_native_ones(case):
    st = util.triclinic_sio()
    kw = dict(ecut=12.0, xc="pbe", nbands=12)
    if case == "kpoints":
        kw.update(kpts=KPTS, weights=np.array([0.5, 0.5]))
    if case == "double":
        kw.update(precision="double")
    out = {}
    for name, emu in (("native", dict(gemm_emulation=0)), ("emulated", dict(gemm_emulation=3, gemm_emulation_work=1.0))):
        with System(**kw, **emu, **st) as s:
            r = s.scf(**TIGHT)
            assert r["converged"]
            assert s.get_d("gemm_emulation_work") == (1.0 if name == "emulated" else 1e300)
            out[name] = (r, s.forces_and_stress())
    (r, f), (r0, f0) = out["emulated"], out["native"]
    assert abs(r["energy"] - r0["energy"]) < 2e-9
    assert np.abs(f["forces"] - f0["forces"]).max() < 2e-7 and np.abs(f["stress"] - f0["stress"]).max() < 2e-8
    assert abs(r["iterations"] - r0["iterations"]) <= 3


def test_the_crossover_is_measured_for_large_products_only():
    st = util.triclinic_sio()
    with System(ecut=12.0, xc="pbe", nbands=12, **st) as s:  # 12 x 12 x a few thousand: far below any crossover
        assert s.get_d("gemm_emulation_work") == 1e300
    # many bands on a larger sphere: the device is asked; whatever it answers, small products stay native
    with System(ecut=30.0, xc="pbe", nbands=200, **st) as s:
        work = s.get_d("gemm_emulation_work")
        assert work >= 1e6
    with System(ecut=30.0, xc="pbe", nbands=200, **st) as s:  # known to the process now
        assert s.get_d("gemm_emulation_work") == work
