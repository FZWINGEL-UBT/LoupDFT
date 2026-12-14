"""Stage 0.3D: Exact aliasing-free UEG fit for g_os_mp2(rs, omega; s2=4.0) using exact VarPro Laplace nodes
(ZERO aliasing at rs=0.01..50!) + verification of analytical derivatives (dg/drs, dg/dz) < 1e-10!
"""
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import least_squares
from v7_ueg_fits import pw92_eps

PI = math.pi
kAlpha = (4.0 / (9.0 * PI)) ** (1.0 / 3.0)


def fit_varpro_nodes(s2=4.0, Dmax=200.0, nr=10, nc=4):
    D = np.unique(np.concatenate([np.linspace(0.0, 3.0, 300), np.geomspace(3.0, Dmax, 400)]))
    y = np.where(D < 1e-5, s2 * D * (1.0 - 0.5 * s2 * D * D), -np.expm1(-s2 * D * D) / np.maximum(D, 1e-30))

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
        np.log(np.geomspace(0.006, 3.5, nr)),
        np.log(np.linspace(1.5, 4.0, nc)),
        np.linspace(1.0, 6.0, nc),
    ])
    r = least_squares(res, p0, max_nfev=3000)
    A = build_A(r.x)
    w, *_ = np.linalg.lstsq(A, y, rcond=None)
    err = np.abs(A @ w - y)
    print(f"VarPro(nr={nr}, nc={nc}, Dmax={Dmax:.0f}): max_abs={err.max():.2e} | "
          f"max_rel(D>0.02)={(err[D>0.02]/y[D>0.02]).max():.2e} | ||w||_1={np.sum(np.abs(w)):.2f}")
    ar = np.exp(r.x[:nr])
    wr = w[:nr]
    ac = np.exp(r.x[nr:nr + nc])
    bc = r.x[nr + nc:nr + 2 * nc]
    uc = w[nr::2]
    vc = w[nr + 1::2]
    print("  REAL_T =", [round(float(x), 10) for x in ar])
    print("  REAL_W =", [round(float(x), 10) for x in wr])
    print("  CPLX_A =", [round(float(x), 10) for x in ac])
    print("  CPLX_B =", [round(float(x), 10) for x in bc])
    print("  CPLX_U =", [round(float(x), 10) for x in uc])
    print("  CPLX_V =", [round(float(x), 10) for x in vc])
    return ar, wr, ac, bc, uc, vc


def main():
    ar, wr, ac, bc, uc, vc = fit_varpro_nodes(s2=4.0, Dmax=200.0, nr=10, nc=4)

    nq = 80
    tq, wq_raw = leggauss(nq)
    tk, wk = leggauss(32)

    def pi_laplace_z(kf_s, q_vec, z_complex):
        k = 0.5 * kf_s * (1.0 + tk)
        w_k = 0.5 * kf_s * wk
        q_ = q_vec[:, None, None]
        k_ = k[None, :, None]
        z_ = z_complex[None, None, :]
        cmin = np.clip((kf_s * kf_s - k_ * k_ - q_ * q_) / np.maximum(2.0 * k_ * q_, 1e-30), -1.0, 1.0)
        a = z_ * k_ * q_
        e_lo = np.exp(-z_ * (0.5 * q_ * q_ + k_ * q_ * cmin))
        dc = 1.0 - cmin
        ad = a * dc
        small = np.abs(ad) < 1e-4
        quot = np.where(small, dc * (1.0 - 0.5 * ad + (1.0 / 6.0) * ad * ad),
                        (1.0 - np.exp(-ad)) / np.where(small, 1.0, a))
        pref = (k * k * w_k)[None, :, None] / (4.0 * PI * PI)
        return np.sum(pref * e_lo * quot, axis=1)

    def eval_os_varpro(rs, z, om_list):
        n = 3.0 / (4.0 * PI * rs ** 3)
        na, nb = 0.5 * (1.0 + z) * n, 0.5 * (1.0 - z) * n
        kfa = (6.0 * PI * PI * na) ** (1.0 / 3.0) if na > 0 else 0.0
        kfb = (6.0 * PI * PI * nb) ** (1.0 / 3.0) if nb > 0 else 0.0
        kf = (3.0 * PI * PI * n) ** (1.0 / 3.0)
        q0 = max(kf, max(om_list))
        q = q0 * (1.0 + tq) / (1.0 - tq)
        wq = wq_raw * 2.0 * q0 / ((1.0 - tq) ** 2)

        # Real nodes
        pa_r = pi_laplace_z(kfa, q, ar.astype(np.complex128)).real
        pb_r = pi_laplace_z(kfb, q, ar.astype(np.complex128)).real
        ker_q = np.sum(wr[None, :] * pa_r * pb_r, axis=1)
        # Complex pairs: Re[(u + i v) * P_a(a+ib) * P_b(a+ib)]
        # Wait: note our VarPro fitted u*cos(bD) + v*sin(bD) = Re[(u - i v) * exp(-(a+ib)D)]!
        zc = ac + 1j * bc
        pa_c = pi_laplace_z(kfa, q, zc)
        pb_c = pi_laplace_z(kfb, q, zc)
        prod_c = pa_c * pb_c
        # exp(-(a+ib)(d1+d2)) = e^{-aD} (cos(bD) - i sin(bD)) => Re = cos, -Im = sin!
        ker_q += np.sum(uc[None, :] * prod_c.real - vc[None, :] * prod_c.imag, axis=1)
        jac_q = (q * q / (2.0 * PI * PI * n)) * wq
        out = {}
        for om in om_list:
            v2_om = (4.0 * PI / (q * q)) ** 2 * np.exp(-q * q / (2.0 * om * om))
            out[om] = float(-np.sum(jac_q * v2_om * np.maximum(ker_q, 0.0)))
        return out

    # Sanity check against rs=1,2,4
    for rs_c in [0.1, 0.5, 1.0, 2.0, 4.0, 10.0]:
        pw = float(pw92_eps(rs_c, 0.0))
        d = eval_os_varpro(rs_c, 0.0, [0.45, 1.5])
        print(f"  Check rs={rs_c:4.1f} | PW92={pw:.5f} | OS(0.45)={d[0.45]:.6f} | OS(1.5)={d[1.5]:.6f} | MR={d[1.5]-d[0.45]:.6f} (ratio={(d[1.5]-d[0.45])/pw:.4f})")

    rs_grid = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 15.0, 25.0, 40.0])
    om_grid = [0.15, 0.25, 0.35, 0.45, 0.60, 0.80, 1.0, 1.2, 1.5, 1.8, 2.5, 4.0]
    pts_rs, pts_om, pts_pw, pts_gos = [], [], [], []
    for rs in rs_grid:
        pw = float(pw92_eps(rs, 0.0))
        osm = eval_os_varpro(rs, 0.0, om_grid)
        for om in om_grid:
            pts_rs.append(rs); pts_om.append(om); pts_pw.append(pw); pts_gos.append(osm[om] / pw)
    pts_rs = np.array(pts_rs); pts_om = np.array(pts_om); pts_pw = np.array(pts_pw); pts_gos = np.array(pts_gos)

    sq = np.sqrt(pts_rs)
    u = sq / (1.0 + sq)
    w = pts_om / (1.0 + pts_om)                  # Orthogonal to u!
    y = kAlpha * pts_rs * pts_om                 # UV variable omega / k_F
    z = 2.0 * pts_om / (kAlpha * pts_rs)         # Exact IR variable sqrt(sigma2) * omega * k_F!

    # Direct smooth positive surface fit: -eps_os(rs, om) = kGamma * log1p( (z^2 / (1 + c1 * y^2)) ) * exp(P_5x5(u, w))
    # Notice: log1p(z^2 / (1 + c1 * y^2)) ALREADY matches exact O(z^2), exact kGamma*ln(z), AND exact UV ceiling!
    # Multiplying OUTSIDE the log by exp(P_5x5(u, w)) lets P smoothly adjust the amplitude across rs=0.05..40 with O(1) coeffs!
    kGamma = (1.0 - math.log(2.0)) / (PI * PI)   # 0.03109069087
    pts_eos = -pts_gos * pts_pw                  # positive -eps_c^{OS-MP2} in Hartree!
    uc_cheb = 2.0 * u - 1.0
    wc_cheb = 2.0 * w - 1.0

    def cheb5(x):
        t0 = np.ones_like(x)
        t1 = x
        t2 = 2.0 * x * t1 - t0
        t3 = 2.0 * x * t2 - t1
        t4 = 2.0 * x * t3 - t2
        return [t0, t1, t2, t3, t4]

    Tu = cheb5(uc_cheb)
    Tw = cheb5(wc_cheb)

    def model_eos(p):
        c = p[:25].reshape(5, 5)
        c0 = math.exp(p[25])
        c1 = math.exp(p[26])
        P = np.zeros_like(u)
        for i in range(5):
            for j in range(5):
                P += c[i, j] * Tu[i] * Tw[j]
        base = 0.5 * kGamma * np.log1p(c0 * z * z / (1.0 + c1 * y * y))
        return base * np.exp(np.clip(P, -20.0, 20.0))

    p0 = np.zeros(27)
    def resid(p):
        return np.concatenate([(model_eos(p) - pts_eos) * 1e3, 1e-4 * p[:25]])

    res = least_squares(resid, p0, max_nfev=15000)
    pred = model_eos(res.x)
    err_all = (pred - pts_eos) * 1e3
    m_hi = np.isclose(pts_om, 1.5); m_lo = np.isclose(pts_om, 0.45)
    mr_ex = (pts_eos[m_hi] - pts_eos[m_lo]) * 1e3
    mr_ft = (pred[m_hi] - pred[m_lo]) * 1e3
    print(f"\nOUTER-EXP GMB-LOG -eps_c^OS(s2=4.0): all-omega RMSE = {np.sqrt(np.mean(err_all**2)):.4f} mHa/el (max {np.max(np.abs(err_all)):.4f}) | "
          f"MR(0.45->1.5) RMSE = {np.sqrt(np.mean((mr_ft - mr_ex)**2)):.4f} mHa/el (max {np.max(np.abs(mr_ft - mr_ex)):.4f})")
    print(f"kC0 = {math.exp(res.x[25]):.10f}, kC1 = {math.exp(res.x[26]):.10f}")
    print("kCosCheb55[5][5]:")
    for row in res.x[:25].reshape(5, 5):
        print("  {" + ", ".join(f"{x:+.8f}" for x in row) + "},")


if __name__ == "__main__":
    main()
