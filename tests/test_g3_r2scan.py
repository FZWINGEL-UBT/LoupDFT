"""Gate G3, part 3: the generated r2SCAN kernels pointwise against Libxc (through PySCF's interface).

Error measures as in parts 1 and 2: the energy density by its relative error, a derivative by the energy
it stands for (|delta v| x / |e|).

Libxc clamps sigma_ss to 8 rho_s tau_s (the Fermi-hole curvature condition), so its switching function
is never evaluated at negative alpha_bar. Samples for the Libxc comparison obey tau_s >= tau_W,s; the
negative piece, which the engine does reach where a core charge adds to the density but not to tau, is
checked by finite differences and by continuity.
"""

import numpy as np
import pytest

from loupdft import hooks
from loupdft.pyref import xc as rxc

libxc = pytest.importorskip("pyscf.dft.libxc")

R2SCAN = rxc.FUNCTIONALS["r2scan"]


def tau_unif_spin(r):
    """Kinetic energy density of one spin channel of the uniform gas."""
    return 0.3 * (6 * np.pi ** 2) ** (2 / 3) * r ** (5 / 3)


def samples(n, seed, polarised, alpha_lo=-4.0, s_hi=1.2):
    rng = np.random.default_rng(seed)
    rt = 10.0 ** rng.uniform(-6, 3.5, n)
    zeta = rng.uniform(-1, 1, n) if polarised else np.zeros(n)
    if polarised:
        edge = rng.random(n) < 0.1
        sign = np.where(rng.random(edge.sum()) < 0.5, 1.0, -1.0)
        zeta[edge] = sign * (1 - 10.0 ** rng.uniform(-3, -1, edge.sum()))
    ra, rb = 0.5 * rt * (1 + zeta), 0.5 * rt * (1 - zeta)
    ga = 10.0 ** rng.uniform(-4, s_hi, n) * 2 * (6 * np.pi ** 2 * ra) ** (1 / 3) * ra
    gb = 10.0 ** rng.uniform(-4, s_hi, n) * 2 * (6 * np.pi ** 2 * rb) ** (1 / 3) * rb
    if not polarised:
        gb = ga
    cosab = rng.uniform(-1, 1, n) if polarised else np.ones(n)
    aa = 10.0 ** rng.uniform(alpha_lo, 1.7, n)
    ab = 10.0 ** rng.uniform(alpha_lo, 1.7, n) if polarised else aa
    ta = ga * ga / (8 * ra) + aa * tau_unif_spin(ra)
    tb = gb * gb / (8 * rb) + ab * tau_unif_spin(rb)
    return ra, rb, ga, gb, cosab, ta, tb


def libxc_r2scan(ra, rb, ga, gb, cosab, ta, tb):
    n = len(ra)
    z = np.zeros(n)
    rho_a = np.array([ra, ga, z, z, z, ta])
    rho_b = np.array([rb, gb * cosab, gb * np.sqrt(np.maximum(1 - cosab ** 2, 0.0)), z, z, tb])
    exc, vxc = libxc.eval_xc(rxc.LIBXC_NAMES["r2scan"], (rho_a, rho_b), spin=1, deriv=1)[:2]
    return [exc * (ra + rb), vxc[0][:, 0], vxc[0][:, 1], vxc[1][:, 0], vxc[1][:, 1], vxc[1][:, 2],
            vxc[3][:, 0], vxc[3][:, 1]]


@pytest.mark.parametrize("polarised", [False, True])
def test_r2scan_matches_libxc(polarised):
    ra, rb, ga, gb, cosab, ta, tb = samples(200_000, 17, polarised)
    saa, sab, sbb = ga * ga, ga * gb * cosab, gb * gb
    got = hooks.xc_points_tau(R2SCAN, ra, rb, saa, sab, sbb, ta, tb)
    ref = libxc_r2scan(ra, rb, ga, gb, cosab, ta, tb)
    assert np.all(np.isfinite(got))
    # Libxc screens a spin channel below its density threshold
    keep = np.minimum(ra, rb) > 1e-8
    e_ref = np.abs(ref[0])
    assert np.max(np.abs(got[keep, 0] - ref[0][keep]) / e_ref[keep]) < 1e-10
    conj = [ra, rb, saa, np.abs(sab), sbb, ta, tb]
    names = ["vra", "vrb", "vsaa", "vsab", "vsbb", "vta", "vtb"]
    for k, name in enumerate(names):
        d = np.abs(got[:, k + 1] - ref[k + 1])
        weighted = d * conj[k] / e_ref
        assert np.max(weighted[keep]) < 1e-9, (name, float(np.max(weighted[keep])))
        assert np.quantile(weighted[keep], 0.999) < 1e-11, (name, float(np.quantile(weighted[keep], 0.999)))


def test_r2scan_derivatives_are_those_of_its_energy_on_every_switching_piece():
    # Central differences of the energy, including tau below the von Weizsaecker bound (alpha_bar < 0).
    # Reduced gradients stay below 2: at s = 15, tau_W is 375 tau_unif, a relative step h in the density
    # moves alpha_bar by 270 h, and the truncation error of the difference quotient (measured: it scales
    # with h^2, 1e-2 at h = 1e-4 and 1e-6 at h = 1e-6) hides the kernel's own error.
    rng = np.random.default_rng(23)
    n = 60_000
    ra, rb, ga, gb, cosab, ta, tb = samples(n, 29, True, alpha_lo=-2.0, s_hi=0.3)
    saa, sab, sbb = ga * ga, ga * gb * cosab, gb * gb
    below = rng.random(n) < 0.3
    ta = np.where(below, ta * rng.uniform(0.05, 0.9, n) * (saa / (8 * ra)) / ta, ta)
    tb = np.where(below, tb * rng.uniform(0.05, 0.9, n) * (sbb / (8 * rb)) / tb, tb)
    args = [ra, rb, saa, sab, sbb, ta, tb]
    base = hooks.xc_points_tau(R2SCAN, *args)
    assert np.all(np.isfinite(base))
    # alpha_bar of the exchange channels and of the correlation: stay off the switching points
    def alphas(a):
        ra, rb, saa, sab, sbb, ta, tb = a
        ax = (ta - saa / (8 * ra)) / (tau_unif_spin(ra) + 0.001 * saa / (8 * ra))
        bx = (tb - sbb / (8 * rb)) / (tau_unif_spin(rb) + 0.001 * sbb / (8 * rb))
        rt, st = ra + rb, saa + 2 * sab + sbb
        z = (ra - rb) / rt
        ds = 0.5 * ((1 + z) ** (5 / 3) + (1 - z) ** (5 / 3))
        tw = st / (8 * rt)
        c = (ta + tb - tw) / (0.3 * (3 * np.pi ** 2) ** (2 / 3) * rt ** (5 / 3) * ds + 0.001 * tw)
        return np.array([ax, bx, c])
    al = alphas(args)
    assert (al < 0).any(axis=0).sum() > 5000 and (al > 2.5).any(axis=0).sum() > 5000
    clear = np.all((np.abs(al) > 1e-3) & (np.abs(al - 2.5) > 1e-3), axis=0) & (np.minimum(ra, rb) > 1e-8)
    h = 1e-6
    for k in range(7):
        up, dn = [a.copy() for a in args], [a.copy() for a in args]
        up[k] = args[k] * (1 + h)
        dn[k] = args[k] * (1 - h)
        fd = (hooks.xc_points_tau(R2SCAN, *up)[:, 0] - hooks.xc_points_tau(R2SCAN, *dn)[:, 0]) / (2 * h * args[k])
        weighted = np.abs(fd - base[:, k + 1]) * np.abs(args[k]) / np.abs(base[:, 0])
        assert np.quantile(weighted[clear], 0.999) < 1e-8, (k, float(np.quantile(weighted[clear], 0.999)))
        assert np.max(weighted[clear]) < 1e-6, (k, float(np.max(weighted[clear])))


def test_r2scan_is_continuous_across_the_switching_points():
    rt = 10.0 ** np.linspace(-3, 2, 400)
    ra = rb = 0.5 * rt
    g = 0.7 * 2 * (6 * np.pi ** 2 * ra) ** (1 / 3) * ra
    saa = g * g
    tw, tu = saa / (8 * ra), tau_unif_spin(ra)
    for alpha in (0.0, 2.5):
        e = []
        for d in (-1e-9, 1e-9):
            t = tw + (alpha + d) * (tu + 0.001 * tw)
            e.append(hooks.xc_points_tau(R2SCAN, ra, rb, saa, saa, saa, t, t)[:, 0])
        assert np.max(np.abs(e[0] - e[1]) / np.abs(e[0])) < 1e-8


def test_r2scan_limits():
    # uniform gas (alpha_bar = 1, no gradient): the LDA with Perdew-Wang correlation
    rt = 10.0 ** np.linspace(-4, 2, 50)
    z = np.zeros(50)
    t = tau_unif_spin(rt / 2)
    r2 = hooks.xc_points_tau(R2SCAN, rt / 2, rt / 2, z, z, z, t, t)
    lda = hooks.xc_points(rxc.FUNCTIONALS["lda_pw"], rt / 2, rt / 2, z, z, z)
    assert np.max(np.abs(r2[:, 0] - lda[:, 0]) / np.abs(lda[:, 0])) < 1e-12
    # vacuum
    tiny = np.array([0.0, 1e-30, 0.0, 1e-27])
    z = np.zeros(4)
    out = hooks.xc_points_tau(R2SCAN, tiny, z, z + 1.0, z, z, z + 1.0, z)
    assert np.all(out == 0.0)
