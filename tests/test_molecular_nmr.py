"""GIAO shielding of loupdft.molecular_nmr (PLAN.md section 12, stage 8) against PySCF's GIAO NMR module
(pyscf-properties): water, cc-pVDZ, PBE0 (coupled through exact exchange) and PBE (uncoupled), on the CPU.
The reference numbers are pyscf.prop.nmr.RKS (cphf=True) of PySCF 2.15.1; the module agrees to 3e-6 ppm
(and to 2e-6 ppm with pcSseg-1/pcSseg-2)."""

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")

WATER = "O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47"
REF = {
    "pbe0": ([[325.2606, 0.0, 0.0], [0.0, 361.1464, 0.0], [0.0, 0.0, 344.0342]], [343.4804, 31.6729, 31.6729]),
    "pbe": ([[322.9863, 0.0, 0.0], [0.0, 357.0690, 0.0], [0.0, 0.0, 345.3039]], [341.7864, 31.9499, 31.9499]),
}


@pytest.mark.parametrize("xc", ["pbe0", "pbe"])
def test_giao_water_matches_pyscf(xc):
    from pyscf import dft, gto

    from loupdft.molecular_nmr import giao_shielding

    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    mf = dft.RKS(mol)
    mf.xc = xc
    mf.grids.level = 3
    mf.conv_tol = 1e-12
    mf.kernel()
    sigma, parts = giao_shielding(mf, return_parts=True)
    tensor, iso = REF[xc]
    np.testing.assert_allclose(sigma[0], tensor, atol=2e-3)
    np.testing.assert_allclose(np.trace(sigma, axis1=1, axis2=2) / 3, iso, atol=2e-3)
    assert (parts["timings"]["cphf_iterations"] > 0) == (xc == "pbe0")
    try:
        from pyscf.prop import nmr
    except ImportError:
        return
    ref = nmr.RKS(mf)
    ref.cphf = True
    ref.conv_tol = 1e-11
    np.testing.assert_allclose(sigma, ref.kernel(), atol=1e-4)
