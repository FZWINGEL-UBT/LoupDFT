"""Gate G3, part 2: the generated XC kernels pointwise against Libxc (through PySCF's interface).

The same error measures as in part 1 (test_g3_xc_points.py): the energy density by its relative error,
a derivative by the energy it stands for.

Libxc switches a functional off below its density threshold and screens a spin channel below it
(1e-12 electrons per Bohr^3 for PBE correlation; measured: all 23 of 200000 samples that differed by
more than 1e-11, up to 4e-7, had a minority density below 1e-12). The samples stay above 1e-6 electrons
per Bohr^3 in total, and points with less than 1e-11 in a spin channel are left out.
"""

import numpy as np
import pytest

from loupdft import hooks
from loupdft.pyref import xc as rxc

libxc = pytest.importorskip("pyscf.dft.libxc")

# engine functional -> Libxc exchange, correlation
LIBXC = {
    "lda_pz": "LDA_X,LDA_C_PZ",
    "lda_pw": "LDA_X,LDA_C_PW_MOD",
    "lda_pw_qe": "LDA_X,LDA_C_PW",
    "pbe": "GGA_X_PBE,GGA_C_PBE",
}


def samples(n, seed, polarised):
    rng = np.random.default_rng(seed)
    rt = 10.0 ** rng.uniform(-6, 3.5, n)
    zeta = rng.uniform(-1, 1, n) if polarised else np.zeros(n)
    if polarised:
        edge = rng.random(n) < 0.1
        sign = np.where(rng.random(edge.sum()) < 0.5, 1.0, -1.0)
        zeta[edge] = sign * (1 - 10.0 ** rng.uniform(-6, -2, edge.sum()))
    ra, rb = 0.5 * rt * (1 + zeta), 0.5 * rt * (1 - zeta)
    kf = (3 * np.pi ** 2 * rt) ** (1 / 3)
    ga = 10.0 ** rng.uniform(-4, 1.5, n) * 2 * kf * ra
    gb = 10.0 ** rng.uniform(-4, 1.5, n) * 2 * kf * rb
    cosab = rng.uniform(-1, 1, n)
    return ra, rb, ga, gb, cosab


def libxc_spin(code, ra, rb, ga, gb, cosab, gga):
    """e per volume and its derivatives (ra, rb, saa, sab, sbb) from Libxc's spin-polarised interface."""
    n = len(ra)
    if gga:
        z = np.zeros(n)
        rho_a = np.array([ra, ga, z, z])
        rho_b = np.array([rb, gb * cosab, gb * np.sqrt(1 - cosab ** 2), z])
    else:
        rho_a, rho_b = ra, rb
    exc, vxc = libxc.eval_xc(code, (rho_a, rho_b), spin=1, deriv=1)[:2]
    out = [exc * (ra + rb), vxc[0][:, 0], vxc[0][:, 1]]
    if gga:
        out += [vxc[1][:, 0], vxc[1][:, 1], vxc[1][:, 2]]
    else:
        out += [np.zeros(n)] * 3
    return out


@pytest.mark.parametrize("func", sorted(LIBXC))
@pytest.mark.parametrize("polarised", [False, True])
def test_generated_kernels_match_libxc(func, polarised):
    ra, rb, ga, gb, cosab = samples(200_000, 11, polarised)
    saa, sab, sbb = ga * ga, ga * gb * cosab, gb * gb
    gga = func == "pbe"
    got = hooks.xc_points(rxc.FUNCTIONALS[func], ra, rb, saa, sab, sbb)
    ref = libxc_spin(LIBXC[func], ra, rb, ga, gb, cosab, gga)
    keep = np.minimum(ra, rb) > 1e-11
    if func == "lda_pz":
        # the two branches meet at rs = 1 with a kink; a point within rounding of it may take either
        rs = (3 / (4 * np.pi * (ra + rb))) ** (1 / 3)
        keep &= np.abs(rs - 1) > 1e-12
    e_ref = np.abs(ref[0])
    assert np.max(np.abs(got[keep, 0] - ref[0][keep]) / e_ref[keep]) < 1e-11
    conj = [ra, rb, saa, np.abs(sab), sbb]
    interior = keep & (np.abs((ra - rb) / (ra + rb)) < 0.999)
    for k, name in enumerate(["vra", "vrb", "vsaa", "vsab", "vsbb"]):
        d = np.abs(got[:, k + 1] - ref[k + 1])
        weighted = d * conj[k] / e_ref
        assert np.max(weighted[keep]) < 1e-11, (name, float(np.max(weighted[keep])))
        rel = d[interior] / np.maximum(np.abs(ref[k + 1][interior]), 1e-300)
        assert np.quantile(rel, 0.999) < 1e-9, (name, float(np.quantile(rel, 0.999)))


def test_the_reference_formulas_match_libxc_too():
    # the hand-written NumPy formulas of part 1 against Libxc: the two oracles agree with each other
    ra, rb, ga, gb, cosab = samples(50_000, 3, True)
    saa, sab, sbb = ga * ga, ga * gb * cosab, gb * gb
    with np.errstate(all="ignore"):
        mine = rxc.evaluate("pbe", ra, rb, saa, sab, sbb)
    ref = libxc_spin(LIBXC["pbe"], ra, rb, ga, gb, cosab, True)
    keep = np.minimum(ra, rb) > 1e-11
    assert np.max(np.abs(mine[0] - ref[0])[keep] / np.abs(ref[0])[keep]) < 1e-11
