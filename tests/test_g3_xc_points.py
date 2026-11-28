"""Gate G3, part 1: the generated XC kernels pointwise against hand-written NumPy formulas.

The Libxc comparison of the blueprint is added once Libxc is available (see PLAN.md, section 6).

Error measure. The energy density is compared by its relative error. A derivative d e / d x is compared
by the energy it stands for, |delta v| x / |e|: near full polarisation the potential of the empty spin
channel is the difference of terms that grow like (1 - |zeta|)^(-1/3), so its own relative error is
limited by cancellation while its weight in any energy vanishes. Away from |zeta| = 1 the plain relative
error is checked as well.
"""

import numpy as np
import pytest

from loupdft import hooks
from loupdft.pyref import xc as rxc


def samples(n, seed, polarised=True):
    rng = np.random.default_rng(seed)
    rt = 10.0 ** rng.uniform(-12, 3.5, n)
    zeta = rng.uniform(-1, 1, n) if polarised else np.zeros(n)
    if polarised:
        edge = rng.random(n) < 0.1
        sign = np.where(rng.random(edge.sum()) < 0.5, 1.0, -1.0)
        zeta[edge] = sign * (1 - 10.0 ** rng.uniform(-9, -2, edge.sum()))
    ra, rb = 0.5 * rt * (1 + zeta), 0.5 * rt * (1 - zeta)
    # reduced gradients s from 1e-4 to 30
    kf = (3 * np.pi ** 2 * rt) ** (1 / 3)
    ga = 10.0 ** rng.uniform(-4, 1.5, n) * 2 * kf * ra
    gb = 10.0 ** rng.uniform(-4, 1.5, n) * 2 * kf * rb
    cosab = rng.uniform(-1, 1, n)
    return ra, rb, ga * ga, ga * gb * cosab, gb * gb


@pytest.mark.parametrize("func", ["lda_pz", "lda_pw", "pbe", "lda_pw_qe", "pbe_qe"])
@pytest.mark.parametrize("polarised", [False, True])
def test_generated_kernels_match_the_hand_written_formulas(func, polarised):
    ra, rb, saa, sab, sbb = samples(200_000, 5, polarised)
    got = hooks.xc_points(rxc.FUNCTIONALS[func], ra, rb, saa, sab, sbb)
    with np.errstate(all="ignore"):
        ref = rxc.evaluate(func, ra, rb, saa, sab, sbb)
    assert np.all(np.isfinite(got))
    if func == "lda_pz":
        # the two branches meet at rs = 1 with a kink; a point within rounding of it may take either
        rs = (3 / (4 * np.pi * (ra + rb))) ** (1 / 3)
        keep = np.abs(rs - 1) > 1e-12
    else:
        keep = np.ones(len(ra), bool)
    e_ref = np.abs(ref[0])
    assert np.max(np.abs(got[keep, 0] - ref[0][keep]) / e_ref[keep]) < 1e-11
    conj = [ra, rb, saa, np.abs(sab), sbb]
    interior = keep & (np.abs((ra - rb) / (ra + rb)) < 0.999)
    for k, name in enumerate(["vra", "vrb", "vsaa", "vsab", "vsbb"]):
        d = np.abs(got[:, k + 1] - ref[k + 1])
        weighted = d * conj[k] / e_ref
        assert np.max(weighted[keep]) < 1e-11, (name, float(np.max(weighted[keep])))
        rel = d[interior] / np.maximum(np.abs(ref[k + 1][interior]), 1e-300)
        # cancellation between exchange and correlation limits the plain relative error of a derivative
        assert np.quantile(rel, 0.999) < 1e-9, (name, float(np.quantile(rel, 0.999)))
        assert np.max(rel) < 1e-6, (name, float(np.max(rel)))


def test_uniform_gas_and_pbe_limits():
    # unpolarised uniform gas at rs = 2: exchange energy per electron -0.458165293 / rs
    rs = 2.0
    rho = 3 / (4 * np.pi * rs ** 3)
    z = np.zeros(1)
    out = hooks.xc_points(rxc.FUNCTIONALS["lda_pw"], [rho / 2], [rho / 2], z, z, z)[0]
    ex = -0.4581652932831429 / rs
    ec = out[0] / rho - ex
    assert -0.0450 < ec < -0.0445  # Perdew-Wang 1992 at rs = 2
    # PBE reduces to the LDA at zero gradient; its correlation lies between zero and the LDA's
    pbe0 = hooks.xc_points(rxc.FUNCTIONALS["pbe"], [rho / 2], [rho / 2], z, z, z)[0]
    assert abs(pbe0[0] - out[0]) < 1e-15
    kf = (3 * np.pi ** 2 * rho) ** (1 / 3)
    sig = (2 * kf * rho) ** 2  # s = 1
    pbe1 = hooks.xc_points(rxc.FUNCTIONALS["pbe"], [rho / 2], [rho / 2], [sig / 4], [sig / 4], [sig / 4])[0]
    mu = 0.06672455060314922 * np.pi ** 2 / 3
    fx = 1.804 - 0.804 / (1 + mu / 0.804)
    ex1 = ex * rho * fx
    lda_c = out[0] - ex * rho
    assert pbe1[0] < ex1 + 1e-12 and pbe1[0] > ex1 + lda_c - 1e-12
    # the gradient correction to correlation cancels the LDA correlation at large reduced gradients
    big = hooks.xc_points(rxc.FUNCTIONALS["pbe"], [rho / 2], [rho / 2], [sig * 1e6], [sig * 1e6], [sig * 1e6])[0]
    kappa_limit = ex * rho * 1.804
    assert abs(big[0] - kappa_limit) < 1e-6 * abs(kappa_limit)


def test_vacuum_points_give_zero():
    z = np.zeros(4)
    tiny = np.array([0.0, 1e-30, 0.0, 1e-27])
    out = hooks.xc_points(rxc.FUNCTIONALS["pbe"], tiny, z, z + 1.0, z, z)
    assert np.all(out == 0.0)
