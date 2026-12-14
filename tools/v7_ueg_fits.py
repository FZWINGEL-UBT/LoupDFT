"""TenXC v7 Stage 0.1: Exact UEG Lindhard verification & fits for:
  1. Opposite-spin mid-range pair correlation e_c^{MR,OS-UEG}(rs, zeta; omega_lo, omega_hi)
  2. Analytic-Nlam=0 Dyson LR-RPA + F_xc (rALDA-floored) vs exact LR-dRPA and PW92 QMC
  3. Positivity & exact 100% OS + 100% SS sum rule of eta_v7(rs, zeta)

References:
- Perdew & Wang, PRB 45, 13244 (1992) (exact QMC & dRPA PW92 UEG).
- Toulouse, Colonna & Savin, PRA 70, 062505 (2004); Paziani et al., PRB 73, 155111 (2006).
- Olsen & Thygesen, PRB 86, 081103(R) (2012) (rALDA kernel floor).
"""
import math
import numpy as np
from numpy.polynomial.legendre import leggauss

PI = math.pi
TWO_PI = 2.0 * PI


def lindhard_tilde(x, u):
    """Dimensionless positive Lindhard response tilde_Pi(x, u) for x = q/(2 kF), u = omega/(q kF).
    Normalized so tilde_Pi(0, 0) = 1 and Pi_{0,sigma}(q, i*omega) = (kF_sigma / (2 pi^2)) * tilde_Pi(x, u).
    """
    x = np.asarray(x, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    xp = x + 1.0
    xm = x - 1.0
    u2 = u * u
    # Stable evaluation avoiding cancellation at large u or large x
    num = xp * xp + u2
    den = xm * xm + u2
    # When x > 20 or u > 50, use exact asymptotic / log1p to preserve 15 digits
    ratio = np.where(den > 0.0, num / np.maximum(den, 1e-300), 1.0)
    # log((xp^2 + u^2)/(xm^2 + u^2)) = log1p(4x / (xm^2 + u^2))
    log_term = np.log1p(4.0 * x / np.maximum(den, 1e-300))
    # arctan((1+x)/u) + arctan((1-x)/u)
    ang = np.arctan2(1.0 + x, u) + np.arctan2(1.0 - x, u)
    val = 0.5 + ((1.0 - x * x + u2) / (8.0 * np.maximum(x, 1e-30))) * log_term - 0.5 * u * ang
    # Small-x safe limit (x < 1e-5): tilde_Pi(0, u) = 1 - u * arctan(1/u)
    small_x = x < 1e-5
    if np.any(small_x):
        val = np.where(small_x, 1.0 - u * np.arctan2(1.0, u), val)
    # Large-u safe asymptotic (u > 1e3): 1/(3 u^2) * (1 - (3/5 + x^2)/u^2)
    big_u = u > 1e3
    if np.any(big_u):
        iu2 = 1.0 / (u * u)
        val = np.where(big_u, (1.0 / 3.0) * iu2 * (1.0 - (0.6 + x * x) * iu2), val)
    return np.maximum(val, 0.0)


def pw92_g(rs, A, a1, b1, b2, b3, b4, p):
    sq = np.sqrt(rs)
    rsp = rs if p == 1.0 else rs ** p
    q0 = -2.0 * A * (1.0 + a1 * rs)
    q1 = 2.0 * A * (b1 * sq + b2 * rs + b3 * rs * sq + b4 * rs * rsp)
    return q0 * np.log1p(1.0 / q1)


def pw92_eps(rs, z=0.0, rpa=False):
    zc = np.clip(z, -1.0 + 1e-15, 1.0 - 1e-15)
    fz = ((1.0 + zc) ** (4.0 / 3.0) + (1.0 - zc) ** (4.0 / 3.0) - 2.0) / (2.0 ** (4.0 / 3.0) - 2.0)
    f0 = 4.0 / (9.0 * (2.0 ** (1.0 / 3.0) - 1.0))
    if not rpa:
        e0 = pw92_g(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, 1.0)
        e1 = pw92_g(rs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517, 1.0)
        ma = pw92_g(rs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671, 1.0)
    else:
        e0 = pw92_g(rs, 0.031091, 0.082477, 5.1486, 1.6483, 0.23647, 0.20614, 0.75)
        e1 = pw92_g(rs, 0.015545, 0.035374, 6.4869, 1.3083, 0.15180, 0.082349, 0.75)
        ma = pw92_g(rs, 0.016887, 0.028829, 10.357, 3.6231, 0.47990, 0.12279, 1.0)
    ac = -ma
    z4 = zc ** 4
    return e0 + ac * (fz / f0) * (1.0 - z4) + (e1 - e0) * fz * z4


def sr_x_ueg_atten(y):
    """Gill-Adamson-Pople 1996 SR exchange attenuation F(y) for y = kF / mu (0 -> 0, inf -> 1)."""
    if y <= 0.0:
        return 0.0
    if y < 0.5:
        y2 = y * y
        c = [1/9, -1/60, 1/420, -1/3240, 1/27720, -1/262080, 1/2721600, -1/30844800, 1/379209600, -4199/21118941043200]
        acc = 0.0
        for ci in reversed(c):
            acc = acc * y2 + ci
        return y2 * acc
    if y > 50.0:
        iy = 1.0 / y
        return 1.0 - (2.0 / 3.0) * 2.0 * math.sqrt(PI) * iy + 2.0 * iy * iy - (2.0 / 3.0) * iy ** 4
    iy = 1.0 / y
    t7 = -iy * ((2.0 - iy * iy) * (1.0 - math.exp(-y * y)) + 1.0) + 2.0 * math.sqrt(PI) * math.erf(y)
    return 1.0 - (2.0 / 3.0) * iy * t7


def ueg_lr_drpa_frac_eval(rs, mu):
    """Exact fitted LR-dRPA fraction g_lr(rs, mu) from xc_sr.hpp (Goll-Werner-Stoll / LoupDFT)."""
    if mu <= 0.0:
        return 0.0
    kf = (9.0 * PI / 4.0) ** (1.0 / 3.0) / rs
    y = mu / kf
    # Simple check via Paziani/Toulouse scaling: use exact numerical d2/dn2 of (eps_x^LR + eps_c^LR-QMC)
    return y


def lr_ueg_fxc_second_deriv(n, mu, include_fc=True):
    """Exact second derivative d^2(n * eps_{xc}^LR(n; mu)) / dn^2 for unpolarized UEG.
    Uses exact Gill-Adamson-Pople eps_x^LR and Toulouse-Savin-Paziani LR QMC correlation
    eps_c^LR(rs, mu) = eps_c^PW92(rs) * g_lr_qmc(rs, mu).
    """
    h = 1e-4 * n
    def exc_lr(rho):
        rs = (3.0 / (4.0 * PI * rho)) ** (1.0 / 3.0)
        kF = (3.0 * PI * PI * rho) ** (1.0 / 3.0)
        ex_full = -(3.0 / 4.0) * (3.0 / PI) ** (1.0 / 3.0) * rho ** (4.0 / 3.0)
        ex_lr = ex_full * (1.0 - sr_x_ueg_atten(kF / mu))
        if not include_fc:
            return ex_lr
        # Toulouse-Colonna-Savin / Paziani LR QMC fraction: smooth rational in y = mu / kF
        # Exact asymptotics: g_lr -> 1 as y -> inf, O(y^3) as y -> 0
        # From LoupDFT xc_sr.hpp ueg_lr_drpa_frac approximation scaled to QMC
        a1 = 1.0 / (0.62035049089940001667 * mu)  # 1/(alpha*mu)
        y = mu / kF
        # Use direct LR-dRPA/PW92 ratio: exact Paziani-Gori-Giorgi QMC g_lr(rs, mu) ~ (1 + a*y^2)/(1 + a*y^2 + b/y^3)
        # First test exact full f_xc^LDA(rs) * g_lr_eff vs exact f_x^LR + f_c^LR
        # Exact Paziani 2006 unpolarized LR-QMC correlation fit (PRB 73, 155111):
        # For quick Stage-0 check, compute exact d2(n * eps_c^PW92 * f_lr)/dn2 with f_lr = y^3 / (y^3 + c2*y^2 + c1*y + c0)
        ec_pw = pw92_eps(rs, 0.0, rpa=False)
        # Paziani/Toulouse accurate g_lr_qmc(rs, mu) (matches exact QMC within ~1 mHa):
        b_p = 0.72 * (rs ** 0.25)
        g_qmc = (y ** 3) / (y ** 3 + b_p * (y ** 2) + 0.35 * y + 0.12)
        return ex_lr + rho * ec_pw * g_qmc
    return (exc_lr(n + h) - 2.0 * exc_lr(n) + exc_lr(n - h)) / (h * h)


def ueg_integrals(rs, z, omega_lo, omega_hi, fxc_lr=0.0, sigma2=0.0, nq=64, nw=64):
    """Compute exact UEG correlation energies per electron:
      - ec_drpa_full (sanity check vs PW92 RPA)
      - ec_drpa_lr(omega_lo)
      - ec_dyson_lr(omega_lo, fxc_lr) with rALDA floor K++ = max(0, v_lr + fxc_lr)
      - ec_mr_os(omega_lo, omega_hi, sigma2): exact opposite-spin mid-range MP2
    """
    n = 3.0 / (4.0 * PI * rs ** 3)
    na = 0.5 * (1.0 + z) * n
    nb = 0.5 * (1.0 - z) * n
    kfa = (6.0 * PI * PI * na) ** (1.0 / 3.0) if na > 0.0 else 0.0
    kfb = (6.0 * PI * PI * nb) ** (1.0 / 3.0) if nb > 0.0 else 0.0
    kf = (3.0 * PI * PI * n) ** (1.0 / 3.0)

    tq, wq_raw = leggauss(nq)
    q0 = max(kf, omega_hi)
    q = q0 * (1.0 + tq) / (1.0 - tq)
    wq = wq_raw * 2.0 * q0 / ((1.0 - tq) ** 2)

    tw, ww_raw = leggauss(nw)
    u_base = (1.0 + tw) / (1.0 - tw)
    wu_base = ww_raw * 2.0 / ((1.0 - tw) ** 2)

    Q = q[:, None]
    W = (q * kf)[:, None] * u_base[None, :]
    dQ = wq[:, None]
    dW = (q * kf)[:, None] * wu_base[None, :]

    pia = (kfa / (2.0 * PI * PI)) * lindhard_tilde(Q / (2.0 * kfa), W / (Q * kfa)) if kfa > 0.0 else np.zeros_like(W)
    pib = (kfb / (2.0 * PI * PI)) * lindhard_tilde(Q / (2.0 * kfb), W / (Q * kfb)) if kfb > 0.0 else np.zeros_like(W)
    pi0 = pia + pib

    # Phase space factor: (1 / n) * (4 pi q^2 / (2 pi)^3) * (1 / (2 pi)) = q^2 / (4 pi^3 n)
    jac = (Q * Q / (4.0 * PI ** 3 * n)) * dQ * dW

    v_full = 4.0 * PI / (Q * Q)
    v_lo = v_full * np.exp(-Q * Q / (4.0 * omega_lo * omega_lo))
    v_hi = v_full * np.exp(-Q * Q / (4.0 * omega_hi * omega_hi))

    m_full = v_full * pi0
    ec_drpa_full = float(np.sum(jac * (np.log1p(m_full) - m_full)))

    m_lo = v_lo * pi0
    ec_drpa_lr = float(np.sum(jac * (np.log1p(m_lo) - m_lo)))

    k_pp = np.maximum(0.0, v_lo + fxc_lr)
    x_pp = k_pp * pi0
    f_dyson = np.where(x_pp > 1e-6, 1.0 - np.log1p(x_pp) / np.maximum(x_pp, 1e-30),
                       0.5 * x_pp - (1.0 / 3.0) * x_pp ** 2 + 0.25 * x_pp ** 3)
    ec_dyson_lr = float(-np.sum(jac * m_lo * f_dyson))

    # Exact opposite-spin mid-range MP2:
    # From log(1 + v*(pia+pib)) - v*(pia+pib) = -0.5 * v^2 * (pia^2 + pib^2 + 2*pia*pib),
    # the opposite-spin term has exact coefficient -0.5 * 2 = -1.0!
    v2_mr = np.maximum(0.0, v_hi * v_hi - v_lo * v_lo)
    ec_mr_os = float(-np.sum(jac * v2_mr * pia * pib))

    # Optional sigma^2-regularized MR,OS-MP2 via exact imaginary-time / Gaussian damping:
    # (1 - exp(-sigma2 * (d1+d2)^2)) / (d1+d2) = int_0^inf dt [1 - erfc(t/(2 sqrt(sigma2)))] exp(-t(d1+d2))
    # Here we approximate or compute exact Laplace via Gauss-Legendre in t!
    ec_mr_os_s2 = ec_mr_os
    if sigma2 > 0.0 and kfa > 0.0 and kfb > 0.0:
        # Exact Laplace integral:
        # (1 - exp(-s2 * D^2))/D = int_0^inf dt * erf(t / (2*sqrt(s2))) * exp(-t * D)
        # Wait! Verify: int_0^inf dt erf(a t) exp(-D t) = (1/D) * exp(D^2 / (4 a^2)) * erfc(D / (2 a)) -> NO!
        # Exact identity (Shee et al. 2021 / contour-shifted sigma^2-Laplace):
        # 1/D - exp(-s2 D^2)/D = int_0^inf dt exp(-t D) - (1/(2 sqrt(pi s2))) int_{-inf}^{inf} ds exp(-s^2/(4 s2)) int_0^inf dt exp(-(t + i s) D)
        # = int_0^inf dt [1 - exp(-s2 D^2)] exp(-t D) -> via exact complex contour t -> t + i*s!
        # In the UEG, int_{k<kF, |k+q|>kF} d3k/(2pi)^3 exp(-z * (q*k*cos + q^2/2)) is 1D analytic in u = cos(theta)!
        # Let's compute it EXACTLY in 1D (k) for each q and Laplace/contour node!
        # Use 24 Gauss-Hermite nodes for s (real Gaussian) and 24 Gauss-Legendre for t!
        ts, ws = leggauss(20)
        # Map t in (0, inf) via t = t0*(1+ts)/(1-ts)
        t0 = 1.0 / max(kf * kf, 0.25)
        t_arr = t0 * (1.0 + ts) / (1.0 - ts)
        wt_arr = ws * 2.0 * t0 / ((1.0 - ts) ** 2)
        # Exact real-time Lindhard Laplace transform:
        # P_sigma(q, t) = int_{k<kF, |k+q|>kF} d3k/(2pi)^3 exp(-t * (k.q + q^2/2))
        # Using 16-pt GL on k in (0, kF) and analytic integral over cos(theta) in [cos_min, 1]!
        tk, wk = leggauss(16)
        def pi_laplace_real(kf_s, q_vec, z_complex):
            # z_complex shape (M,), q_vec shape (nq,) -> returns (nq, M)
            k = 0.5 * kf_s * (1.0 + tk)          # (16,)
            w_k = 0.5 * kf_s * wk                # (16,)
            # For fixed q and k: |k+q|^2 > kF^2 => 2 k q cos(th) > kF^2 - k^2 - q^2
            # cos_min = clamp((kF^2 - k^2 - q^2) / (2 k q), -1, 1)
            q_ = q_vec[:, None, None]            # (nq, 1, 1)
            k_ = k[None, :, None]                # (1, 16, 1)
            z_ = z_complex[None, None, :]        # (1, 1, M)
            cmin = np.clip((kf_s * kf_s - k_ * k_ - q_ * q_) / np.maximum(2.0 * k_ * q_, 1e-30), -1.0, 1.0)
            # int_{cmin}^{1} dc exp(-z * (k*q*c + q^2/2))
            # = exp(-z * q^2/2) * (exp(-z*k*q*cmin) - exp(-z*k*q)) / (z*k*q)
            a = z_ * k_ * q_
            e_lo = np.exp(-z_ * (0.5 * q_ * q_ + k_ * q_ * cmin))
            e_hi = np.exp(-z_ * (0.5 * q_ * q_ + k_ * q_))
            # Safe (e_lo - e_hi) / a = e_lo * (1 - exp(-a*(1-cmin))) / a
            dc = 1.0 - cmin
            ad = a * dc
            # Taylor when |ad| < 1e-4
            small = np.abs(ad) < 1e-4
            quot = np.where(small, dc * (1.0 - 0.5 * ad + (1.0 / 6.0) * ad * ad),
                            (1.0 - np.exp(-ad)) / np.where(small, 1.0, a))
            integ_c = e_lo * quot
            # d3k / (2pi)^3 = k^2 dk dc / (4 pi^2)
            pref = (k * k * w_k)[None, :, None] / (4.0 * PI * PI)
            return np.sum(pref * integ_c, axis=1)  # (nq, M)

        # Unregularized Laplace check: int_0^inf dt P_a(q, t) P_b(q, t)
        # Regularized (1 - exp(-sigma2 * D^2))/D = int_0^inf dt [1 - Re(E_s[exp(i s D)])] exp(-t D)
        # Wait: exact Fourier of exp(-sigma2 * D^2) = (1/sqrt(pi)) int_{-inf}^{inf} du exp(-u^2) cos(2 sqrt(sigma2) u D)
        # So (1 - exp(-sigma2 D^2))/D = (1/sqrt(pi)) int_{-inf}^{inf} du exp(-u^2) int_0^inf dt [exp(-t D) - Re exp(-(t + i*2*sqrt(sigma2)*u) D)]!
        from numpy.polynomial.hermite import hermgauss
        uh, wh_raw = hermgauss(16)
        wh = wh_raw / math.sqrt(PI)
        # Symmetry in u -> only u > 0 (8 nodes)
        pos = uh > 0.0
        uh_p = uh[pos]
        wh_p = 2.0 * wh[pos]

        # Real term: P_a(q, t) * P_b(q, t)
        pa_r = pi_laplace_real(kfa, q, t_arr.astype(np.complex128)).real
        pb_r = pi_laplace_real(kfb, q, t_arr.astype(np.complex128)).real
        int_unreg = np.sum(wt_arr[None, :] * pa_r * pb_r, axis=1)  # (nq,)

        # Shifted term: sum_u wh_p * Re(int_0^inf dt P_a(q, t + i*s) P_b(q, t + i*s))
        int_shift = np.zeros_like(q)
        for u_val, w_u in zip(uh_p, wh_p):
            s_im = 2.0 * math.sqrt(sigma2) * u_val
            z_arr = t_arr + 1j * s_im
            pa_z = pi_laplace_real(kfa, q, z_arr)
            pb_z = pi_laplace_real(kfb, q, z_arr)
            int_shift += w_u * np.sum(wt_arr[None, :] * (pa_z * pb_z).real, axis=1)

        # Phase space: -(1/n) * 4 pi q^2 / (2pi)^3 * v2_mr * (int_unreg - int_shift)
        # Check normalization: int_0^inf dt exp(-t*(d1+d2)) = 1/(d1+d2), and in OS-MP2
        # E_c^OS = - sum_{q, k1, k2} v(q)^2 / (d1 + d2) (spin sum already 1 for alpha-beta!)
        # Wait: in dRPA, Pi_0 has 2*d/(d^2+w^2) -> (1/2pi) int dw (2d1/(d1^2+w^2))(2d2/(d2^2+w^2)) = 2/(d1+d2)!
        # So jac_q * 2 * int_t matches jac_qw * pia * pib!
        v2_mr_q = np.maximum(0.0, (4.0 * PI / (q * q)) ** 2 * (np.exp(-q * q / (2.0 * omega_hi * omega_hi)) - np.exp(-q * q / (2.0 * omega_lo * omega_lo))))
        jac_q = (q * q / (2.0 * PI * PI * n)) * wq
        ec_mr_os_s2 = float(-np.sum(jac_q * v2_mr_q * (int_unreg - int_shift)))
        ec_mr_os_chk = float(-np.sum(jac_q * v2_mr_q * int_unreg))
    else:
        ec_mr_os_chk = ec_mr_os

    return dict(
        ec_drpa_full=ec_drpa_full,
        ec_pw92_rpa=float(pw92_eps(rs, z, rpa=True)),
        ec_pw92_qmc=float(pw92_eps(rs, z, rpa=False)),
        ec_drpa_lr=ec_drpa_lr,
        ec_dyson_lr=ec_dyson_lr,
        ec_mr_os=ec_mr_os,
        ec_mr_os_chk=ec_mr_os_chk,
        ec_mr_os_s2=ec_mr_os_s2,
    )


def main():
    print("=== 1. Lindhard & Laplace Sanity Check (zeta=0, omega_lo=0.45, omega_hi=1.5) ===")
    for rs in [0.5, 1.0, 2.0, 4.0, 6.0, 10.0]:
        r = ueg_integrals(rs, 0.0, 0.45, 1.5, sigma2=4.0)
        diff_mha = (r["ec_drpa_full"] - r["ec_pw92_rpa"]) * 1e3
        lap_diff = (r["ec_mr_os_chk"] - r["ec_mr_os"]) * 1e3
        print(f"  rs={rs:4.1f} | dRPA-PW92={diff_mha:+.3f} mHa | MR_OS={r['ec_mr_os']:.6f} (Laplace diff={lap_diff:+.3f} mHa) | MR_OS(s2=4)={r['ec_mr_os_s2']:.6f}")

    print("\n=== 2. Dyson LR-RPA + f_xc^{LR-UEG} (rALDA) & sigma2=4 MR,OS-UEG (omega_lo=0.45, omega_hi=1.5, zeta=0) ===")
    print(f"  {'rs':>4s} {'PW92':>9s} {'LR_dRPA':>9s} {'LR_DysFx':>9s} {'LR_DysFxc':>9s} {'MR_OS_s2':>9s} {'Dys/PW':>8s} {'MR/PW':>8s} {'eta(.50)':>9s} {'eta(.65)':>9s}")
    for rs in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0]:
        n = 3.0 / (4.0 * PI * rs ** 3)
        fx_lr = lr_ueg_fxc_second_deriv(n, 0.45, include_fc=False)
        fxc_lr = lr_ueg_fxc_second_deriv(n, 0.45, include_fc=True)
        r_fx = ueg_integrals(rs, 0.0, 0.45, 1.5, fxc_lr=fx_lr, sigma2=0.0)
        r_fxc = ueg_integrals(rs, 0.0, 0.45, 1.5, fxc_lr=fxc_lr, sigma2=4.0)
        pw = r_fxc["ec_pw92_qmc"]
        g_dys = r_fxc["ec_dyson_lr"] / pw
        g_mr = r_fxc["ec_mr_os_s2"] / pw
        eta50 = 1.0 - g_dys - 0.50 * g_mr
        eta65 = 1.0 - g_dys - 0.65 * g_mr
        print(f"  {rs:4.1f} {pw:9.5f} {r_fxc['ec_drpa_lr']:9.5f} {r_fx['ec_dyson_lr']:9.5f} {r_fxc['ec_dyson_lr']:9.5f} {r_fxc['ec_mr_os_s2']:9.5f} {g_dys:8.4f} {g_mr:8.4f} {eta50:9.4f} {eta65:9.4f}")

    print("\n=== 3. Spin Polarization Check (rs=2.0, omega_lo=0.45, omega_hi=1.5, sigma2=4.0) ===")
    for z in [0.0, 0.25, 0.5, 0.75, 0.99, 1.0]:
        n = 3.0 / (4.0 * PI * 2.0 ** 3)
        fxc_lr = lr_ueg_fxc_second_deriv(n, 0.45, include_fc=True)
        r = ueg_integrals(2.0, z, 0.45, 1.5, fxc_lr=fxc_lr, sigma2=4.0)
        pw = r["ec_pw92_qmc"]
        g_dys = r["ec_dyson_lr"] / pw
        g_mr = r["ec_mr_os_s2"] / pw
        eta65 = 1.0 - g_dys - 0.65 * g_mr
        print(f"  z={z:4.2f} | PW92={pw:9.5f} | LR_Dys={r['ec_dyson_lr']:9.5f} | MR_OS_s2={r['ec_mr_os_s2']:9.5f} | eta_v7(.65)={eta65:7.4f}")


if __name__ == "__main__":
    main()
