"""Gate G0: the orthonormalisation ladder (solvers/subspace.hpp; blueprint, Track 4 and silent failure 8) on
synthetic sets of prescribed condition number: tier 0 Cholesky QR twice, tier 1 MRCQR (randomised sketch,
numerics/sketch.hpp), tier 2 shifted Cholesky QR. Orthogonality ||1 - Q^H Q||_F and the span (X = Q Q^H X)
against the bounds of double and single precision, for complex sets and real ones on the half sphere."""

import numpy as np
import pytest

from loupdft import hooks


def conditioned(npw, nb, kappa, rng, real=False, nks=1):
    """x[nks, nb, npw] = (U diag(s) V^H)^T with log-spaced singular values from 1 to 1/kappa. real: the
    columns as real vectors of 2 npw components (the real inner product of the complex coefficients)."""
    out = []
    for _ in range(nks):
        s = np.logspace(0.0, -np.log10(kappa), nb)
        if real:
            u, _ = np.linalg.qr(rng.standard_normal((2 * npw, nb)))
            v, _ = np.linalg.qr(rng.standard_normal((nb, nb)))
            a = (u * s) @ v.T
            out.append(a.T.copy().view(np.complex128))  # (nb, npw): interleaved re, im
        else:
            u, _ = np.linalg.qr(rng.standard_normal((npw, nb)) + 1j * rng.standard_normal((npw, nb)))
            v, _ = np.linalg.qr(rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb)))
            out.append(((u * s) @ v.conj().T).T.copy())
    return np.array(out)


def gram(q, real):
    g = q.conj() @ q.transpose(0, 2, 1)  # [ks][i][j] = <q_i, q_j>
    return g.real if real else g


def errors(x, q, real):
    nb = x.shape[1]
    orth = max(np.linalg.norm(gram(q[k:k + 1], real)[0] - np.eye(nb)) for k in range(len(q)))
    span = 0.0
    for k in range(len(q)):
        qa, xa = q[k].T, x[k].T  # (npw, nb)
        if real:
            qa = np.vstack([qa.real, qa.imag])
            xa = np.vstack([xa.real, xa.imag])
        span = max(span, np.linalg.norm(xa - qa @ (qa.conj().T @ xa)) / np.linalg.norm(xa))
    return orth, span


def numpy_cholqr2(x):
    a = x[0].T.copy()
    for _ in range(2):
        r = np.linalg.cholesky(a.conj().T @ a).conj().T
        a = np.linalg.solve(r.T, a.T).T
    return np.linalg.norm(a.conj().T @ a - np.eye(a.shape[1]))


@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("kappa, tier", [(1e2, 0), (1e6, None), (1e10, 1), (1e14, 1)])
def test_the_ladder_keeps_double_precision_orthogonality_up_to_kappa_1e14(real, kappa, tier):
    rng = np.random.default_rng(7)
    x = conditioned(600, 40, kappa, rng, real=real)
    q, used = hooks.orthonormalize(x, real=real)
    if tier is not None:
        assert used == tier
    orth, span = errors(x, q, real)
    assert orth < 1e-12, (used, orth)
    assert span < 1e-12, (used, span)


def test_where_plain_cholesky_qr2_breaks_down_the_ladder_orthonormalises():
    # silent failure 8 on these sets: LAPACK's CholQR2 stays orthogonal up to its factorisation's breakdown
    # (3e-15 at kappa 1e8; not positive definite at 1e9; measured 30 Nov 2026), the ladder goes on
    rng = np.random.default_rng(11)
    assert numpy_cholqr2(conditioned(600, 40, 1e8, rng)) < 1e-13
    x = conditioned(600, 40, 1e9, rng)
    with pytest.raises(np.linalg.LinAlgError):
        numpy_cholqr2(x)
    q, used = hooks.orthonormalize(x)
    assert used == 1
    assert errors(x, q, False)[0] < 1e-12


def test_one_ill_conditioned_channel_takes_the_others_along():
    rng = np.random.default_rng(3)
    x = np.concatenate([conditioned(500, 32, 1e1, rng, nks=2), conditioned(500, 32, 1e12, rng)])
    q, used = hooks.orthonormalize(x)
    assert used == 1
    orth, span = errors(x, q, False)
    assert orth < 1e-12 and span < 1e-12


def test_a_sketch_of_all_rows_when_three_times_the_columns_exceed_them():
    rng = np.random.default_rng(5)
    x = conditioned(100, 40, 1e11, rng)  # 3 nb = 120 > npw: the transform without subsampling
    q, used = hooks.orthonormalize(x)
    assert used == 1
    orth, span = errors(x, q, False)
    assert orth < 1e-12 and span < 1e-12


@pytest.mark.parametrize("real", [False, True])
def test_nearly_dependent_columns_become_orthonormal_within_the_rows_they_occupy(real):
    # beyond 1/u (and a repeated column): the directions of the rounding are completed, padded rows stay zero
    # (the tiers combine columns row by row)
    rng = np.random.default_rng(9)
    x = conditioned(600, 40, 1e18, rng, real=real)
    x[0, 7] = x[0, 3]
    x[0, :, 550:] = 0.0  # padded slots
    q, used = hooks.orthonormalize(x, real=real)
    assert used == 1
    orth, span = errors(x, q, real)
    assert orth < 1e-12 and span < 1e-12
    assert not np.any(q[0, :, 550:])


@pytest.mark.parametrize("kappa, tier", [(1e1, 0), (1e5, 1)])
def test_the_single_precision_ladder(kappa, tier):
    rng = np.random.default_rng(13)
    x = conditioned(600, 40, kappa, rng)
    q, used = hooks.orthonormalize(x, single=True)
    assert used == tier
    orth, span = errors(x.astype(np.complex64).astype(np.complex128), q, False)
    assert orth < 1e-4, orth
    assert span < 1e-5, span


def test_the_ladder_is_reproducible_bit_for_bit():
    rng = np.random.default_rng(17)
    x = conditioned(600, 40, 1e12, rng, nks=2)
    a, ta = hooks.orthonormalize(x)
    b, tb = hooks.orthonormalize(x)
    assert ta == tb == 1 and np.array_equal(a, b)
