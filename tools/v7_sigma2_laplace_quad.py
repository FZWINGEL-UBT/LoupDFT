"""Test exact O(N^3)/O(N^4) Laplace exponential quadrature for sigma^2-regularized OS-MP2:
  K_{sigma^2}(D) = (1 - exp(-sigma^2 * D^2)) / D  on D in [0, 100] Ha (sigma^2 = 4.0)
Compares:
  1. Pure real decaying exponentials sum_m w_m exp(-t_m D) (t_m > 0, w_m real)
  2. Exact complex-exponential sum: (minimax real 1/D) - (Prony/contour complex sum for exp(-s2 D^2)/D)
     OR direct Beylkin-Monzon / Hankel-SVD Prony on K_{sigma^2}(D)!
  3. Direct frequency-domain cosine-damped integral:
     Check exact Fourier/imaginary-frequency identity!
"""
import math
import numpy as np
from numpy.polynomial.legendre import leggauss


def target_k(D, s2=4.0):
    D = np.asarray(D, dtype=np.float64)
    return np.where(D < 1e-5, s2 * D * (1.0 - 0.5 * s2 * D * D), -np.expm1(-s2 * D * D) / np.maximum(D, 1e-30))


def test_real_exp_fit(s2=4.0, n_terms=16, Dmax=60.0):
    """Regularized least-squares fit of K_{s2}(D) using real exponentials exp(-t_m D) on [0, Dmax]."""
    D = np.unique(np.concatenate([
        np.linspace(0.0, 2.5, 400),
        np.geomspace(2.5, Dmax, 300),
    ]))
    y = target_k(D, s2)
    # Log-spaced exponents t_m in [0.02, 40.0]
    t = np.geomspace(0.015, 25.0, n_terms)
    A = np.exp(-D[:, None] * t[None, :])
    # Solve Tikhonov regularized LS to keep ||w||_1 small (no catastrophic cancellation!)
    for lam in [1e-12, 1e-9, 1e-7, 1e-5]:
        w = np.linalg.solve(A.T @ A + lam * np.eye(n_terms), A.T @ y)
        err = np.abs(A @ w - y)
        print(f"  Real exp (N={n_terms:2d}, lam={lam:.0e}): max_abs={err.max():.2e} | "
              f"max_rel(D>0.05)={(err[D>0.05]/y[D>0.05]).max():.2e} | ||w||_1={np.sum(np.abs(w)):.2f}")


def test_prony_complex(s2=4.0, n_nodes=10, Dmax=60.0):
    """Exact Hankel-SVD (Beylkin-Monzon 2005 / AAK) complex-exponential decomposition of K_{s2}(D)
    on [0, D_cut] + real minimax tail, OR direct on K_{s2}(D) via equispaced samples on [0, 3.0]!"""
    # Exact decomposition:
    #   K_{s2}(D) = f_short(D) + f_tail(D)
    # Wait: even simpler! Fit K_{s2}(D) DIRECTLY on D in [0, 3.0] via Beylkin-Monzon con-eigenvalues,
    # OR fit g(D) = (1 - exp(-s2 D^2))/D - sum_m w_m exp(-t_m D) where the tail is standard 1/D Laplace!
    # Let's do direct Beylkin-Monzon on K_{s2}(D) on [0, 12.0] with N=201 samples:
    M = 120
    h = 12.0 / (2 * M)
    j = np.arange(2 * M + 1)
    f = target_k(j * h, s2)
    H = np.empty((M + 1, M + 1))
    for r in range(M + 1):
        H[r, :] = f[r:r + M + 1]
    # Symmetric Hankel -> Takagi / eigendecomposition; use SVD
    U, S, Vt = np.linalg.svd(H)
    for k in [4, 6, 8, 10, 12]:
        # Standard matrix pencil / ESPRIT on first k singular vectors of H
        Uk = U[:, :k]
        # Shift invariance: Uk[:-1] * Z = Uk[1:]
        Z, _, _, _ = np.linalg.lstsq(Uk[:-1], Uk[1:], rcond=None)
        gammas = np.linalg.eigvals(Z)
        # Keep stable decaying roots |gamma| < 1
        gammas = gammas[np.abs(gammas) < 1.0 - 1e-12]
        z_exps = -np.log(gammas) / h  # Re(z) > 0!
        # Fit weights on D in [0, Dmax]
        D = np.unique(np.concatenate([np.linspace(0.0, 4.0, 500), np.geomspace(4.0, Dmax, 300)]))
        y = target_k(D, s2)
        A = np.exp(-D[:, None] * z_exps[None, :])
        w, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        pred = (A @ w).real
        err = np.abs(pred - y)
        # Count real nodes and complex conjugate pairs
        n_real = int(np.sum(np.abs(z_exps.imag) < 1e-8))
        n_cplx_pairs = (len(z_exps) - n_real) // 2
        eff_cost = n_real + 2 * n_cplx_pairs  # 1 complex pair costs ~2 real GEMMs (or 1 complex symmetric)
        print(f"  Beylkin-Monzon (k={k:2d}, real={n_real}, cplx_pairs={n_cplx_pairs}, ||w||_1={np.sum(np.abs(w)):.2f}): "
              f"max_abs(0..{Dmax:.0f})={err.max():.2e} | max_abs(0..12)={err[D<=12].max():.2e} | "
              f"max_rel(D>0.05)={(err[D>0.05]/y[D>0.05]).max():.2e}")


def test_split_minimax_plus_prony(s2=4.0, Dmax=100.0):
    """Best of both worlds:
    For D in [0, 100], split K_{s2}(D) = [1/(D+a) tail via real exponentials] + [compact smooth residual on [0, 4] via Prony]!
    Actually, just add 4 real long-range exponents for [12, 100] directly to the Beylkin-Monzon basis!"""
    M = 120
    h = 10.0 / (2 * M)
    f = target_k(np.arange(2 * M + 1) * h, s2)
    H = np.array([f[r:r + M + 1] for r in range(M + 1)])
    U, _, _ = np.linalg.svd(H)
    for k in [6, 8, 10]:
        Uk = U[:, :k]
        Z, _, _, _ = np.linalg.lstsq(Uk[:-1], Uk[1:], rcond=None)
        gammas = np.linalg.eigvals(Z)
        gammas = gammas[np.abs(gammas) < 1.0 - 1e-12]
        z_prony = -np.log(gammas) / h
        # Add 3 real high-D exponents for D in [10, 100]
        z_tail = np.array([0.015, 0.05, 0.15], dtype=np.complex128)
        z_all = np.concatenate([z_prony, z_tail])
        D = np.unique(np.concatenate([np.linspace(0.0, 5.0, 500), np.geomspace(5.0, Dmax, 400)]))
        y = target_k(D, s2)
        A = np.exp(-D[:, None] * z_all[None, :])
        w, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        pred = (A @ w).real
        err = np.abs(pred - y)
        n_real = int(np.sum(np.abs(z_all.imag) < 1e-8))
        n_cplx_pairs = (len(z_all) - n_real) // 2
        print(f"  Hybrid BM+tail (k={k:2d}+3, real={n_real}, cplx_pairs={n_cplx_pairs}, ||w||_1={np.sum(np.abs(w)):.2f}): "
              f"max_abs(0..{Dmax:.0f})={err.max():.2e} | max_rel(D>0.05)={(err[D>0.05]/y[D>0.05]).max():.2e}")


def test_varpro(s2=4.0, Dmax=120.0):
    """Variable-projection optimization of nr real + nc complex-conjugate exponential nodes for (1-exp(-s2 D^2))/D.
    Note: Re[(u+iv) exp(-(a+ib)(d1+d2))] = u*(C1 C2 - S1 S2) - v*(C1 S2 + S1 C2), where
      C_pq = sum_ia B_p,ia e^{-a d_ia} cos(b d_ia) B_q,ia,  S_pq = sum_ia B_p,ia e^{-a d_ia} sin(b d_ia) B_q,ia!
    So 1 complex pair costs literally 2 real GEMMs (same as 2 real nodes) — strict O(N^3)/O(N^4), ZERO complex BLAS!
    """
    from scipy.optimize import least_squares
    D = np.unique(np.concatenate([np.linspace(0.0, 3.0, 300), np.geomspace(3.0, Dmax, 300)]))
    y = target_k(D, s2)
    for nr, nc in [(6, 2), (6, 3), (8, 3), (8, 4), (10, 4)]:
        def build_A(p):
            ar = np.exp(p[:nr])
            ac = np.exp(p[nr:nr + nc])
            bc = p[nr + nc:nr + 2 * nc]
            cols = [np.exp(-D[:, None] * ar[None, :])]
            for a, b in zip(ac, bc):
                e = np.exp(-a * D)
                cols.append((e * np.cos(b * D))[:, None])
                cols.append((e * np.sin(b * D))[:, None])
            return np.hstack(cols)

        def res(p):
            A = build_A(p)
            w, *_ = np.linalg.lstsq(A, y, rcond=None)
            return (A @ w - y) / np.maximum(y, 0.05)

        p0 = np.concatenate([
            np.log(np.geomspace(0.015, 3.0, nr)),
            np.log(np.linspace(1.2, 3.5, nc)),
            np.linspace(1.0, 5.0, nc),
        ])
        r = least_squares(res, p0, max_nfev=2500)
        A = build_A(r.x)
        w, *_ = np.linalg.lstsq(A, y, rcond=None)
        err = np.abs(A @ w - y)
        rel = (err[D > 0.02] / y[D > 0.02]).max()
        print(f"  VarPro (nr={nr:2d}, nc={nc}, GEMMs={nr+2*nc:2d}): max_abs={err.max():.2e} | "
              f"max_rel(D>0.02)={rel:.2e} | ||w||_1={np.sum(np.abs(w)):.2f}", flush=True)
        if nr == 8 and nc == 3:
            ar = np.exp(r.x[:nr])
            ac = np.exp(r.x[nr:nr + nc])
            bc = r.x[nr + nc:nr + 2 * nc]
            print("    -> real (t, w):", [(round(float(a), 8), round(float(wi), 8)) for a, wi in zip(ar, w[:nr])])
            print("    -> cplx (a, b, u, v):", [
                (round(float(ac[k]), 8), round(float(bc[k]), 8), round(float(w[nr + 2 * k]), 8), round(float(w[nr + 2 * k + 1]), 8))
                for k in range(nc)
            ])


if __name__ == "__main__":
    print("=== Variable-Projection Real+Cos/Sin Laplace Quadrature for (1 - exp(-4 D^2)) / D ===")
    test_varpro(s2=4.0, Dmax=120.0)
