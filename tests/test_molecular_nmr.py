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


def test_giao_density_fitted_two_electron_terms():
    """giao_2e="df" (the GIAO derivative J and K from three-centre integrals over the raised basis) against the
    exact four-centre libcint terms: methanol-like CH3OH, cc-pVDZ / cc-pVDZ-jkfit, PBE0."""
    from pyscf import dft, gto

    from loupdft.molecular_nmr import giao_shielding, jk_giao, jk_giao_df

    mol = gto.M(atom="C -0.047 0.663 0; O -0.047 -0.758 0; H -1.086 0.976 0; H 0.437 1.084 0.889; "
                     "H 0.437 1.084 -0.889; H 0.873 -1.049 0", basis="cc-pvdz", verbose=0)
    mf = dft.RKS(mol).density_fit(auxbasis="cc-pvdz-jkfit")
    mf.xc = "pbe0"
    mf.grids.level = 3
    mf.conv_tol = 1e-11
    mf.kernel()
    dm = mf.make_rdm1()
    vj, vk = jk_giao(mol, dm)
    vjd, vkd = jk_giao_df(mol, mf.with_df.auxmol, dm, mf.mo_coeff[:, mf.mo_occ > 0])
    assert np.abs(vjd - vj).max() < 1e-3 * np.abs(vj).max()
    assert np.abs(vkd - vk).max() < 5e-3 * np.abs(vk).max()
    iso = lambda t: np.trace(t, axis1=1, axis2=2) / 3
    exact = giao_shielding(mf, giao_2e="exact", tol=1e-9)
    fitted = giao_shielding(mf, tol=1e-9)  # default for a density-fitted mean field: "df"
    np.testing.assert_allclose(iso(fitted), iso(exact), atol=0.05)
