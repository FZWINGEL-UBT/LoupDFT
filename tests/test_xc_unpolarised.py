"""The unpolarised point kernel (xc_point_unpolarised, used at nspin = 1) against the general one at equal
spin densities and against Libxc. Its correlation kernels are generated at zero polarisation."""

import numpy as np
import pytest

from loupdft import hooks
from loupdft.pyref import xc as rxc

R2SCAN = rxc.FUNCTIONALS["r2scan"]


def samples(n, seed, alpha_lo=-4.0):
    """Total density, sigma and tau over nine decades of density, reduced gradients to 11 and alpha from
    1e-4 to 50; a sixth of the points below the von Weizsaecker bound (alpha_bar < 0)."""
    rng = np.random.default_rng(seed)
    rho = 10.0 ** rng.uniform(-6, 3, n)
    kf = np.cbrt(3 * np.pi ** 2 * rho)
    s = 10.0 ** rng.uniform(-3, 1.05, n)
    sigma = (2 * rho * kf * s) ** 2
    tw, tu = sigma / (8 * rho), 0.3 * rho * kf ** 2
    tau = tw + 10.0 ** rng.uniform(alpha_lo, 1.7, n) * (tu + 0.001 * tw)
    neg = rng.random(n) < 1 / 6
    tau[neg] = tw[neg] * rng.uniform(0.1, 0.85, neg.sum())
    return rho, sigma, tau


def general(fid, rho, sigma, tau):
    return hooks.xc_points_tau(fid, rho / 2, rho / 2, sigma / 4, sigma / 4, sigma / 4, tau / 2, tau / 2)


def weighted(diff, ref_e, rho, sigma, tau):
    """Differences of the derivatives times their arguments, relative to the energy density."""
    scale = np.abs(ref_e) + 1e-300
    w = np.stack([rho / 2, rho / 2, sigma / 4, sigma / 4, sigma / 4, tau / 2, tau / 2], axis=1)
    return np.abs(diff[:, 1:] * w).max(axis=1) / scale


def test_pbe_qe_rounds_gamma_in_its_two_spin_kernel_only():
    # Quantum ESPRESSO's pbec_spin has gamma = 0.031091, its pbec the exact (1 - ln 2) / pi^2; pbe_qe's general
    # kernel (nspin = 2) and its unpolarised one (nspin = 1) follow, so at equal spin densities they differ by
    # that rounding, 1e-5 of the gradient correction
    fid = rxc.FUNCTIONALS["pbe_qe"]
    rho, sigma, tau = samples(50_000, 6)
    unp = hooks.xc_points_unpolarised(fid, rho, sigma, tau)
    gen = general(fid, rho, sigma, tau)
    q = sigma / 4
    with np.errstate(all="ignore"):
        for got, pol in ((unp, False), (gen, True)):
            ref = rxc.evaluate("pbe_qe", rho / 2, rho / 2, q, q, q, polarised=pol)
            assert (np.abs(got[:, 0] - ref[0]) / np.abs(ref[0])).max() < 1e-11, pol
    rel = np.abs(unp[:, 0] - gen[:, 0]) / np.abs(gen[:, 0])
    assert 1e-9 < rel.max() < 1e-6


@pytest.mark.parametrize("name", ["lda_pz", "lda_pw", "pbe", "lda_pw_qe", "r2scan"])
def test_the_unpolarised_kernel_equals_the_general_one_at_equal_spin_densities(name):
    fid = rxc.FUNCTIONALS[name]
    rho, sigma, tau = samples(200_000, 5)
    got = hooks.xc_points_unpolarised(fid, rho, sigma, tau)
    ref = general(fid, rho, sigma, tau)
    assert np.abs(got[:, 0] - ref[:, 0]).max() <= 1e-12 * np.abs(ref[:, 0]).max()
    assert (np.abs(got[:, 0] - ref[:, 0]) / np.abs(ref[:, 0])).max() < 1e-11
    assert weighted(got - ref, ref[:, 0], rho, sigma, tau).max() < 1e-9
    # the two spins' derivatives are equal, and the layout is the general kernel's
    assert np.array_equal(got[:, 1], got[:, 2]) and np.array_equal(got[:, 3], got[:, 5])
    assert np.array_equal(got[:, 6], got[:, 7])


def test_the_unpolarised_r2scan_kernel_matches_libxc():
    pytest.importorskip("pyscf.dft.libxc")
    rho, sigma, tau = samples(200_000, 9)
    got = hooks.xc_points_unpolarised(R2SCAN, rho, sigma, tau)
    ref = np.stack(rxc.evaluate_mgga("r2scan", rho / 2, rho / 2, sigma / 4, sigma / 4, sigma / 4, tau / 2, tau / 2),
                   axis=1)
    ok = tau >= sigma / (8 * rho)  # Libxc enforces the von Weizsaecker bound
    assert (np.abs(got[ok, 0] - ref[ok, 0]) / np.abs(ref[ok, 0])).max() < 1e-10
    assert weighted((got - ref)[ok], ref[ok, 0], rho[ok], sigma[ok], tau[ok]).max() < 1e-9


@pytest.mark.parametrize("name", ["pbe", "r2scan"])
def test_the_unpolarised_kernel_at_vacuum_and_at_the_switching_points(name):
    fid = rxc.FUNCTIONALS[name]
    # densities down to the vacuum thresholds, zero gradients, and tau at alpha_bar = 0 and 2.5 exactly
    rho = np.concatenate([10.0 ** np.linspace(-26, -3, 400), np.full(200, 0.3)])
    kf = np.cbrt(3 * np.pi ** 2 * rho)
    sigma = np.concatenate([np.zeros(200), (2 * rho[200:400] * kf[200:400] * 0.5) ** 2, np.linspace(0, 2.0, 200)])
    tw, tu = sigma / (8 * rho), 0.3 * rho * kf ** 2
    alpha = np.concatenate([np.ones(400), np.tile([0.0, 2.5, 1.0, 1e-9], 50)])
    tau = tw + alpha * (tu + 0.001 * tw)
    got = hooks.xc_points_unpolarised(fid, rho, sigma, tau)
    ref = general(fid, rho, sigma, tau)
    assert np.all(np.isfinite(got))
    assert np.array_equal(got[:, 0] == 0.0, ref[:, 0] == 0.0)  # the same points count as vacuum
    live = ref[:, 0] != 0.0
    assert (np.abs(got[live, 0] - ref[live, 0]) / np.abs(ref[live, 0])).max() < 1e-9
    assert weighted((got - ref)[live], ref[live, 0], rho[live], sigma[live], tau[live]).max() < 1e-8
    # negative inputs are clamped like the general kernel's
    out = hooks.xc_points_unpolarised(fid, np.array([-1.0, 0.2]), np.array([0.1, -0.3]), np.array([0.1, -0.2]))
    assert np.all(out[0] == 0.0) and np.all(np.isfinite(out[1]))
