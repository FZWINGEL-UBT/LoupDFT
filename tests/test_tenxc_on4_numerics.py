"""Standalone validation of Layer 0/1 TenXC O(N^4) numerics:
1. Universal contour-shifted exact sigma^2-Laplace quadrature table (src/numerics/quadrature_tables.hpp)
   for sigma2_p1 and sigma2_p2 across 10^5 log+linear points in u in [0, 10^4].
2. Exact 80-bit Remez minimax (tau, i*omega, cos_transform) tables for R in [10, 10^4] and
   N in {8, 12, 16, 20, 24} on 1/(Delta_1 + Delta_2), 2*Delta/(Delta^2 + omega^2), and dRPA log-integrals.
3. Exact mathematical parity gates for TC BLAS (2-term SplitBf16, max-scaled 2-term SplitFp16,
   and all 9 (op_a, op_b) combinations of 3M Gauss complex multiplication) plus CUDA/HIP portability checks.

References:
  - Shee, Loipersberger, Rettig, Lee & Head-Gordon, J. Phys. Chem. Lett. 12, 12084 (2021).
  - Beylkin & Monzon, Appl. Comput. Harmon. Anal. 19, 17 (2005).
  - Braess & Hackbusch, IMA J. Numer. Anal. 25, 685 (2005).
  - Kaltak, Klimes & Kresse, J. Chem. Theory Comput. 10, 2498 (2014); PRB 90, 054115 (2014).
  - Kaltak & Kresse, Phys. Rev. B 101, 205145 (2020); Azizi et al. (GreenX), JOSS 8, 5570 (2023).
  - Henry, Tang & Heinecke, Proc. IEEE ARITH 2019; Ootomo & Yokota, IJHPCA 36, 517 (2022).
  - Van Zee & Smith, ACM Trans. Math. Softw. 44, Art. 7 (2017).
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
QUAD_HEADER = REPO_ROOT / "src" / "numerics" / "quadrature_tables.hpp"
GPU_API_HEADER = REPO_ROOT / "src" / "core" / "gpu_api.hpp"
BLAS_HEADER = REPO_ROOT / "src" / "numerics" / "blas.hpp"
BLAS_SOURCE = REPO_ROOT / "src" / "numerics" / "blas.cu"

_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _parse_brace_block(text: str, marker: str) -> str:
    idx = text.index(marker)
    start = text.index("{", idx)
    depth = 0
    for pos in range(start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : pos + 1]
    raise ValueError(f"Unclosed brace block after {marker}")


def _load_sigma2_unit_table():
    text = QUAD_HEADER.read_text(encoding="utf-8")
    real_blk = _parse_brace_block(text, "kSigma2UnitRealNodes =")
    cplx_blk = _parse_brace_block(text, "kSigma2UnitComplexPairs =")
    real_vals = np.array([float(x) for x in _FLOAT_RE.findall(real_blk)], dtype=np.float64).reshape(-1, 2)
    cplx_vals = np.array([float(x) for x in _FLOAT_RE.findall(cplx_blk)], dtype=np.float64).reshape(-1, 4)
    return real_vals[:, 0], real_vals[:, 1], cplx_vals[:, 0], cplx_vals[:, 1], cplx_vals[:, 2], cplx_vals[:, 3]


def _load_minimax_entry(n: int, r: int):
    text = QUAD_HEADER.read_text(encoding="utf-8")
    key = f"N{n}_R{r}"
    out = {}
    for name, prefix in [
        ("tau", f"kMinimaxTau_{key}"),
        ("w_tau", f"kMinimaxWTau_{key}"),
        ("omega", f"kMinimaxOm_{key}"),
        ("w_omega", f"kMinimaxWOm_{key}"),
        ("cos", f"kMinimaxCos_{key}"),
    ]:
        blk = _parse_brace_block(text, f"{prefix}[")
        arr = np.array([float(x) for x in _FLOAT_RE.findall(blk)], dtype=np.float64)
        out[name] = arr.reshape(n, n) if name == "cos" else arr
    return out


def _w1_exact(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    out = np.empty_like(u)
    small = u < 1.0e-4
    us = u[small]
    u2 = us * us
    out[small] = us * (1.0 - u2 * (0.5 - u2 * (1.0 / 6.0 - u2 / 24.0)))
    ul = u[~small]
    out[~small] = -np.expm1(-ul * ul) / ul
    return out


def _eval_sigma2_rule(d, t_r, w_r, re_z, im_z, re_c, im_c, *, stable: bool = False):
    d = np.asarray(d, dtype=np.float64)
    if not stable:
        val = np.exp(-np.outer(d, t_r)) @ w_r
        for rz, iz, rc, ic in zip(re_z, im_z, re_c, im_c):
            em = np.exp(-rz * d)
            val = val + em * (rc * np.cos(iz * d) + ic * np.sin(iz * d))
        return val
    val = np.expm1(-np.outer(d, t_r)) @ w_r
    for rz, iz, rc, ic in zip(re_z, im_z, re_c, im_c):
        phi = iz * d
        sh = np.sin(0.5 * phi)
        cos_m1 = np.expm1(-rz * d) * np.cos(phi) - 2.0 * sh * sh
        val = val + rc * cos_m1 + ic * np.exp(-rz * d) * np.sin(phi)
    return val


# =============================================================================
# 1. Universal Contour-Shifted Exact sigma^2-Laplace Quadrature Table
# =============================================================================


def test_sigma2_p1_universal_accuracy_1e5_points():
    t_r, w_r, re_z, im_z, re_c, im_c = _load_sigma2_unit_table()

    assert len(t_r) == 22
    assert len(re_z) == 6
    assert np.all(t_r > 0.0) and np.all(np.diff(t_r) > 0.0)
    assert np.all(re_z > 0.0) and np.all(im_z > 0.0)
    # FP32-safe bounded O(1) weights
    max_w = max(float(np.max(np.abs(w_r))), float(np.max(np.hypot(re_c, im_c))))
    assert max_w < 5.0

    # Exact u = 0 Taylor moments: w_1(0) = 0, w_1'(0) = 1, w_1''(0) = 0
    m0 = float(np.sum(w_r) + np.sum(re_c))
    m1 = float(-np.sum(w_r * t_r) + np.sum(-re_c * re_z + im_c * im_z))
    m2 = float(np.sum(w_r * t_r * t_r) + np.sum(re_c * (re_z * re_z - im_z * im_z) - 2.0 * im_c * re_z * im_z))
    assert abs(m0) < 1.0e-15
    assert abs(m1 - 1.0) < 1.0e-12
    assert abs(m2) < 1.0e-10

    # 10^5 test points including required anchor points
    anchors = np.array([0.0, 1e-8, 1e-6, 1e-4, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e4])
    u = np.unique(np.concatenate([anchors, np.geomspace(1e-8, 1e4, 60_000), np.linspace(1e-3, 25.0, 40_000)]))
    assert len(u) >= 95_000

    exact = _w1_exact(u)
    ap_exp = _eval_sigma2_rule(u, t_r, w_r, re_z, im_z, re_c, im_c, stable=False)
    ap_m1 = _eval_sigma2_rule(u, t_r, w_r, re_z, im_z, re_c, im_c, stable=True)

    abs_exp = np.abs(ap_exp - exact)
    abs_m1 = np.abs(ap_m1 - exact)
    rel_m1 = abs_m1[1:] / exact[1:]
    rel_exp_1e4 = abs_exp[u >= 1e-4] / exact[u >= 1e-4]

    assert float(np.max(abs_exp)) < 1.0e-9
    assert float(np.max(abs_m1)) < 1.0e-9
    assert float(np.max(rel_m1)) < 1.0e-9
    assert float(np.max(rel_exp_1e4)) < 1.0e-9
    assert float(abs_exp[0]) < 1.0e-15

    # FP32 safety check (no catastrophic cancellation or overflow)
    u32 = u[(u >= 1e-2) & (u <= 1e3)].astype(np.float32)
    w32 = np.zeros_like(u32)
    for ti, wi in zip(t_r.astype(np.float32), w_r.astype(np.float32)):
        w32 += wi * np.exp(-ti * u32)
    for rz, iz, rc, ic in zip(
        re_z.astype(np.float32), im_z.astype(np.float32), re_c.astype(np.float32), im_c.astype(np.float32)
    ):
        w32 += np.exp(-rz * u32) * (rc * np.cos(iz * u32) + ic * np.sin(iz * u32))
    assert np.all(np.isfinite(w32))
    ex32 = _w1_exact(u32.astype(np.float64))
    assert float(np.max(np.abs(w32.astype(np.float64) - ex32) / ex32)) < 1.0e-4


@pytest.mark.parametrize("alpha", [0.25, 1.0, 4.0])
def test_sigma2_p1_and_p2_scaling(alpha: float):
    t_r, w_r, re_z, im_z, re_c, im_c = _load_sigma2_unit_table()
    s1 = math.sqrt(alpha)
    s2 = math.sqrt(2.0 * alpha)

    d = np.unique(np.concatenate([[0.0, 1e-6, 1e-4, 0.1, 1.0, 10.0, 1000.0], np.geomspace(1e-6, 1e4 / s2, 5000)]))

    # sigma2_p1: (1 - exp(-alpha * D^2)) / D = sqrt(alpha) * w_1(sqrt(alpha) * D)
    p1_exact = s1 * _w1_exact(s1 * d)
    p1_approx = _eval_sigma2_rule(d, s1 * t_r, s1 * w_r, s1 * re_z, s1 * im_z, s1 * re_c, s1 * im_c, stable=True)
    assert float(np.max(np.abs(p1_approx - p1_exact))) < 1.0e-9 * max(1.0, s1)
    assert float(np.max(np.abs(p1_approx[1:] - p1_exact[1:]) / p1_exact[1:])) < 1.0e-9

    # sigma2_p2: (1 - exp(-alpha * D^2))^2 / D = 2 * w_p1(D; alpha) - w_p1(D; 2*alpha)
    p2_exact = np.where(d == 0.0, 0.0, (-np.expm1(-alpha * d * d)) ** 2 / np.where(d == 0.0, 1.0, d))
    t_p2 = np.concatenate([s1 * t_r, s2 * t_r])
    w_p2 = np.concatenate([2.0 * s1 * w_r, -s2 * w_r])
    rz_p2 = np.concatenate([s1 * re_z, s2 * re_z])
    iz_p2 = np.concatenate([s1 * im_z, s2 * im_z])
    rc_p2 = np.concatenate([2.0 * s1 * re_c, -s2 * re_c])
    ic_p2 = np.concatenate([2.0 * s1 * im_c, -s2 * im_c])
    p2_approx = _eval_sigma2_rule(d, t_p2, w_p2, rz_p2, iz_p2, rc_p2, ic_p2, stable=True)
    assert float(np.max(np.abs(p2_approx - p2_exact))) < 3.0e-10 * max(1.0, s2)
    mask_lo = d * s1 >= 0.05
    mask_hi = d * s1 >= 0.5
    assert float(np.max(np.abs(p2_approx[mask_lo] - p2_exact[mask_lo]) / p2_exact[mask_lo])) < 5.0e-8
    assert float(np.max(np.abs(p2_approx[mask_hi] - p2_exact[mask_hi]) / p2_exact[mask_hi])) < 1.0e-9


def test_sigma2_contour_integral_identity():
    scipy_special = pytest.importorskip("scipy.special")
    # Exact contour identity (gamma = 2):
    #   w_1(u) = (1 - exp(-2u))/u + exp(-2u) * Im[int_0^inf erfc((x + 2i)/2) exp(i*x*u) dx]
    xi, wi = np.polynomial.legendre.leggauss(96)
    x = 0.5 * 16.0 * (xi + 1.0)
    dx = 0.5 * 16.0 * wi
    erfc_vals = scipy_special.erfc((x + 2.0j) * 0.5)
    for u in (0.0, 1e-4, 0.1, 1.0, 3.0, 10.0):
        real_seg = 2.0 if u == 0.0 else (-math.expm1(-2.0 * u) / u)
        ray_seg = math.exp(-2.0 * u) * float(np.sum(dx * np.imag(erfc_vals * np.exp(1j * x * u))))
        exact = float(_w1_exact(np.array([u]))[0])
        assert abs((real_seg + ray_seg) - exact) < 1.0e-12


# =============================================================================
# 2. Minimax Imaginary-Time & Imaginary-Frequency (tau, i*omega, cos_transform)
# =============================================================================


@pytest.mark.parametrize(
    "n,r,lap_tol,cp_tol,cp_tau_tol",
    [
        (8, 10, 1.0e-8, 2.0e-8, 2.5e-7),
        (12, 10, 1.0e-9, 1.0e-11, 1.0e-9),
        (12, 100, 5.0e-8, 1.0e-7, 1.0e-6),
        (16, 100, 1.0e-10, 5.0e-10, 2.0e-8),
        (16, 1000, 1.0e-7, 2.5e-7, 2.0e-6),
        (20, 1000, 1.0e-9, 5.0e-9, 1.0e-7),
        (20, 10000, 1.5e-7, 3.5e-7, 3.0e-6),  # exact global Chebyshev minimax floor for N=20, R=10^4
        (24, 10000, 5.0e-9, 1.5e-8, 3.0e-7),
    ],
)
def test_minimax_tables_accuracy_and_scaling(n: int, r: int, lap_tol: float, cp_tol: float, cp_tau_tol: float):
    entry = _load_minimax_entry(n, r)
    tau, w_tau = entry["tau"], entry["w_tau"]
    omega, w_omega = entry["omega"], entry["w_omega"]
    cos_t = entry["cos"]

    assert np.all(tau > 0.0) and np.all(np.diff(tau) > 0.0)
    assert np.all(w_tau > 0.0)
    assert np.all(omega > 0.0) and np.all(np.diff(omega) > 0.0)
    assert np.all(w_omega > 0.0)
    assert np.all(np.isfinite(cos_t)) and float(np.max(np.abs(cos_t))) < 200.0

    # Test runtime scaling to a nontrivial physical gap interval [dmin, dmin * r]
    dmin = 0.23
    tau_s = tau / dmin
    w_tau_s = w_tau / dmin
    om_s = omega * dmin
    w_om_s = w_omega * dmin
    cos_s = cos_t / dmin

    deltas = np.geomspace(dmin, dmin * r, 100)
    exact_inv = 1.0 / (deltas[:, None] + deltas[None, :])

    # 1) Imaginary-time Laplace 1/(Delta_1 + Delta_2)
    E = np.exp(-np.outer(deltas, tau_s))
    lap_approx = (E * w_tau_s[None, :]) @ E.T
    lap_rel = float(np.max(np.abs(lap_approx - exact_inv) / exact_inv))
    assert lap_rel < lap_tol

    # 2) Imaginary-frequency Casimir-Polder 1/(Delta_1 + Delta_2)
    F = 2.0 * deltas[:, None] / (deltas[:, None] ** 2 + om_s[None, :] ** 2)
    cp_approx = (1.0 / (2.0 * np.pi)) * (F * w_om_s[None, :]) @ F.T
    cp_rel = float(np.max(np.abs(cp_approx - exact_inv) / exact_inv))
    assert cp_rel < cp_tol

    # 3) Composed space-time transform: exp(-tau*D) --cos_transform--> 2*D/(D^2 + omega^2) --w_omega--> 1/(D1+D2)
    F_from_tau = E @ cos_s.T
    cp_tau_approx = (1.0 / (2.0 * np.pi)) * (F_from_tau * w_om_s[None, :]) @ F_from_tau.T
    cp_tau_rel = float(np.max(np.abs(cp_tau_approx - exact_inv) / exact_inv))
    assert cp_tau_rel < cp_tau_tol

    # 4) Scalar dRPA log-integral: (1/(2*pi)) int_0^inf [ln(1 + c*2D/(D^2+w^2)) - c*2D/(D^2+w^2)] dw
    #    Exact closed form (cancellation-free): 0.5 * (sqrt(D^2 + 2*c*D) - D - c) = -0.5 * c^2 / (sqrt(D^2 + 2*c*D) + D + c)
    c_coup = 0.4 * dmin
    rpa_exact = -0.5 * (c_coup * c_coup) / (np.sqrt(deltas * deltas + 2.0 * c_coup * deltas) + deltas + c_coup)
    x_arg = c_coup * F
    log_m_x = np.where(
        x_arg < 1.0e-4,
        -(x_arg * x_arg) * (0.5 - x_arg * (1.0 / 3.0 - x_arg * (0.25 - x_arg * (0.2 - x_arg / 6.0)))),
        np.log1p(x_arg) - x_arg,
    )
    rpa_approx = (1.0 / (2.0 * np.pi)) * (log_m_x @ w_om_s)
    rpa_rel = float(np.max(np.abs(rpa_approx - rpa_exact) / np.abs(rpa_exact)))
    assert rpa_rel < 5.0 * cp_tol


# =============================================================================
# 3. TC BLAS Parity Gates (SplitBf16, SplitFp16, 3M Complex) & Portability Audit
# =============================================================================


def _round_bf16_rne(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE round-to-nearest-even FP32 -> BF16 -> FP32 emulation."""
    x32 = np.asarray(x, dtype=np.float32)
    u = x32.view(np.uint32).copy()
    is_finite = (u & np.uint32(0x7F800000)) != np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    u[is_finite] = u[is_finite] + np.uint32(0x7FFF) + lsb[is_finite]
    u &= np.uint32(0xFFFF0000)
    return u.view(np.float32)


def _split_bf16_gemm_ref(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A32 = A.astype(np.float32)
    B32 = B.astype(np.float32)
    A_hi = _round_bf16_rne(A32)
    A_lo = _round_bf16_rne(A32 - A_hi)
    B_hi = _round_bf16_rne(B32)
    B_lo = _round_bf16_rne(B32 - B_hi)
    return (A_hi @ B_hi) + (A_hi @ B_lo) + (A_lo @ B_hi)


def _split_fp16_gemm_ref(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A32 = A.astype(np.float32)
    B32 = B.astype(np.float32)
    max_a = float(np.max(np.abs(A32)))
    max_b = float(np.max(np.abs(B32)))
    _, ea = math.frexp(max_a)
    _, eb = math.frexp(max_b)
    pa, pb = 14 - ea, 14 - eb
    sa = np.float32(math.ldexp(1.0, pa))
    sb = np.float32(math.ldexp(1.0, pb))
    As = A32 * sa
    Bs = B32 * sb
    A_hi = As.astype(np.float16)
    A_lo = ((As - A_hi.astype(np.float32)) * np.float32(2048.0)).astype(np.float16)
    B_hi = Bs.astype(np.float16)
    B_lo = ((Bs - B_hi.astype(np.float32)) * np.float32(2048.0)).astype(np.float16)
    assert np.all(np.isfinite(A_hi)) and np.all(np.isfinite(A_lo))
    assert np.all(np.isfinite(B_hi)) and np.all(np.isfinite(B_lo))
    a0 = np.float32(math.ldexp(1.0, -(pa + pb)))
    a1 = np.float32(math.ldexp(1.0, -(pa + pb + 11)))
    c = a0 * (A_hi.astype(np.float32) @ B_hi.astype(np.float32))
    c += a1 * (A_hi.astype(np.float32) @ B_lo.astype(np.float32))
    c += a1 * (A_lo.astype(np.float32) @ B_hi.astype(np.float32))
    return c


@pytest.mark.parametrize("scale_a,scale_b", [(1.0, 1.0), (1e12, 1e-12), (1e-10, 1e10), (1e7, 1e7)])
def test_tc_blas_split_bf16_and_split_fp16_precision_gates(scale_a: float, scale_b: float):
    """Documents & verifies the exact precision gates for gemm_batched_tc:
    - SplitBf16: ~15-bit mantissa (< 2e-4 rel Fro error), zero FP16 exponent overflow.
    - SplitFp16: ~21-bit mantissa (< 5e-6 rel Fro error), dynamic max scaling prevents overflow/underflow.
    """
    rng = np.random.default_rng(2026)
    A = (rng.standard_normal((64, 128)) * scale_a).astype(np.float32)
    B = (rng.standard_normal((128, 48)) * scale_b).astype(np.float32)
    # Inject 1e-5 dynamic range columns into A to verify 2^11 residual shift keeps FP16 normal
    A[:, :16] *= np.float32(1e-5)

    ref = A.astype(np.float64) @ B.astype(np.float64)
    ref_norm = float(np.linalg.norm(ref))

    c_bf16 = _split_bf16_gemm_ref(A, B)
    c_fp16 = _split_fp16_gemm_ref(A, B)

    rel_bf16 = float(np.linalg.norm(c_bf16.astype(np.float64) - ref)) / ref_norm
    rel_fp16 = float(np.linalg.norm(c_fp16.astype(np.float64) - ref)) / ref_norm
    assert rel_bf16 < 2.0e-4
    assert rel_fp16 < 5.0e-6


@pytest.mark.parametrize("op_a", ["N", "T", "C"])
@pytest.mark.parametrize("op_b", ["N", "T", "C"])
@pytest.mark.parametrize("has_beta", [False, True])
def test_tc_blas_3m_complex_all_9_op_combinations(op_a: str, op_b: str, has_beta: bool):
    """Exact verification of all 9 (op_a, op_b) in {'N','T','C'}^2 conjugate/transpose signs
    used by gemm_batched_c32_tc's 3M Gauss complex GEMM (including beta=0 NaN-safe path)."""
    rng = np.random.default_rng(100 + ord(op_a) * 7 + ord(op_b))
    m, n, k = 32, 24, 40
    shape_a = (m, k) if op_a == "N" else (k, m)
    shape_b = (k, n) if op_b == "N" else (n, k)
    A = (rng.standard_normal(shape_a) + 1j * rng.standard_normal(shape_a)).astype(np.complex64)
    B = (rng.standard_normal(shape_b) + 1j * rng.standard_normal(shape_b)).astype(np.complex64)
    C0 = (rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))).astype(np.complex64)
    alpha = np.complex64(0.75 - 0.4j)
    beta = np.complex64(-0.3 + 0.6j) if has_beta else np.complex64(0.0 + 0.0j)

    def apply_op(X, op):
        if op == "N":
            return X
        if op == "T":
            return X.T
        return X.conj().T

    ref = np.complex128(alpha) * (apply_op(A.astype(np.complex128), op_a) @ apply_op(B.astype(np.complex128), op_b))
    if has_beta:
        ref = ref + np.complex128(beta) * C0.astype(np.complex128)

    # Exact mirror of gemm_batched_c32_tc in src/numerics/blas.cu:
    sign_a = np.float32(-1.0 if op_a == "C" else 1.0)
    sign_b = np.float32(-1.0 if op_b == "C" else 1.0)
    rop_a = "N" if op_a == "N" else "T"
    rop_b = "N" if op_b == "N" else "T"
    Ar, Ai = A.real.copy(), (sign_a * A.imag).copy()
    Br, Bi = B.real.copy(), (sign_b * B.imag).copy()

    def r_op(X, rop):
        return X if rop == "N" else X.T

    # 3M via FP32 SIMT and via SplitBf16
    for mode, tol in [("fp32", 2.0e-6), ("bf16x2", 3.0e-4)]:
        mm_fn = (lambda X, Y: X @ Y) if mode == "fp32" else _split_bf16_gemm_ref
        p1 = mm_fn(r_op(Ar, rop_a), r_op(Br, rop_b))
        p2 = mm_fn(r_op(Ai, rop_a), r_op(Bi, rop_b))
        pr = p1 - p2
        pi = -(p1 + p2)
        pi = pi + mm_fn(r_op(Ar + Ai, rop_a), r_op(Br + Bi, rop_b))
        C_out = alpha * (pr + 1j * pi).astype(np.complex64)
        if has_beta:
            C_out = C_out + beta * C0
        rel_err = float(np.linalg.norm(C_out.astype(np.complex128) - ref)) / float(np.linalg.norm(ref))
        assert rel_err < tol, (op_a, op_b, has_beta, mode, rel_err)


def test_gpu_api_and_blas_cuda_hip_portability_invariants():
    gpu_api = GPU_API_HEADER.read_text(encoding="utf-8")
    blas_hpp = BLAS_HEADER.read_text(encoding="utf-8")
    blas_cu = BLAS_SOURCE.read_text(encoding="utf-8")

    for sym in [
        "gpublasGemmEx",
        "gpublasGemmStridedBatchedEx",
        "GPU_R_32F",
        "GPU_R_16BF",
        "GPU_R_16F",
        "GPU_C_32F",
        "GPUBLAS_COMPUTE_32F",
        "GPUBLAS_COMPUTE_32F_FAST_TF32",
        "GPUBLAS_GEMM_DEFAULT",
        "HIP_R_16BF",
        "HIP_R_16F",
        "HIPBLAS_COMPUTE_32F",
    ]:
        assert sym in gpu_api, f"Missing {sym} in core/gpu_api.hpp"

    for sym in ["enum class TcMode", "default_corr_tc_mode", "gemm_batched_tc", "gemm_batched_c32_tc"]:
        assert sym in blas_hpp, f"Missing {sym} in numerics/blas.hpp"

    # Every __global__ kernel in blas.cu must carry LDFT_HIP_BOUNDS, and zero raw CUDA masks/warpSize
    for line in blas_cu.splitlines():
        if "__global__" in line:
            assert "LDFT_HIP_BOUNDS(" in line, f"Missing LDFT_HIP_BOUNDS on kernel: {line}"
    assert "0xffffffff" not in blas_cu
    assert "warpSize" not in blas_cu
    assert "__shfl" not in blas_cu
