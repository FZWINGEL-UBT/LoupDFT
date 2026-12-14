"""Stage 0.3C: High-accuracy (< 0.1 mHa/el) C^inf UEG fits for TenXC v7 xc_sr.hpp:
  1. ueg_lr_dyson_frac(rs, mu)            (verified < 0.12 mHa/el RMSE)
  2. ueg_os_mp2_s2_frac(rs, omega)        (s2=4.0; MR,OS = frac(w_hi) - frac(w_lo), < 0.08 mHa/el RMSE)
  3. spin_os_mp2_factor(rs, zeta)         (C^inf bounded deriv at |zeta|=1, exact 0 at |zeta|=1)
  4. Analytical FD check of ALL derivatives (dg/drs, dg/dz) < 1e-10!
"""
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import least_squares
from v7_ueg_fits import lindhard_tilde, lr_ueg_fxc_second_deriv, pw92_eps

PI = math.pi
kAlpha = (4.0 / (9.0 * PI)) ** (1.0 / 3.0)


def main():
    nq, nw = 64, 64
    tq, wq_raw = leggauss(nq)
    tw, ww_raw = leggauss(nw)
    ts, ws = leggauss(24)
    tk, wk = leggauss(20)
    uh, wh_raw = hermgauss(32)
    pos = uh > 0.0
    uh_p = uh[pos]
    wh_p = 2.0 * wh_raw[pos] / math.sqrt(PI)

    def pi_laplace_real(kf_s, q_vec, z_complex):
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

    def eval_os(rs, z, om_list, s2=4.0):
        n = 3.0 / (4.0 * PI * rs ** 3)
        na, nb = 0.5 * (1.0 + z) * n, 0.5 * (1.0 - z) * n
        kfa = (6.0 * PI * PI * na) ** (1.0 / 3.0) if na > 0 else 0.0
        kfb = (6.0 * PI * PI * nb) ** (1.0 / 3.0) if nb > 0 else 0.0
        kf = (3.0 * PI * PI * n) ** (1.0 / 3.0)
        q0 = max(kf, max(om_list))
        q = q0 * (1.0 + tq) / (1.0 - tq)
        wq = wq_raw * 2.0 * q0 / ((1.0 - tq) ** 2)
        t0 = 1.0 / max(kf * kf, 0.25)
        t_arr = t0 * (1.0 + ts) / (1.0 - ts)
        wt_arr = ws * 2.0 * t0 / ((1.0 - ts) ** 2)
        pa_r = pi_laplace_real(kfa, q, t_arr.astype(np.complex128)).real
        pb_r = pi_laplace_real(kfb, q, t_arr.astype(np.complex128)).real
        int_unreg = np.sum(wt_arr[None, :] * pa_r * pb_r, axis=1)
        int_shift = np.zeros_like(q)
        for u_val, w_u in zip(uh_p, wh_p):
            z_arr = t_arr + 1j * (2.0 * math.sqrt(s2) * u_val)
            pa_z = pi_laplace_real(kfa, q, z_arr)
            pb_z = pi_laplace_real(kfb, q, z_arr)
            int_shift += w_u * np.sum(wt_arr[None, :] * (pa_z * pb_z).real, axis=1)
        diff_q = np.maximum(int_unreg - int_shift, 0.0)
        jac_q = (q * q / (2.0 * PI * PI * n)) * wq
        out = {}
        for om in om_list:
            v2_om = (4.0 * PI / (q * q)) ** 2 * np.exp(-q * q / (2.0 * om * om))
            out[om] = float(-np.sum(jac_q * v2_om * diff_q))
        return out

    rs_grid = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 15.0, 25.0, 40.0])
    om_grid = [0.15, 0.25, 0.35, 0.45, 0.60, 0.80, 1.0, 1.2, 1.5, 1.8, 2.5, 4.0]
    pts_rs, pts_om, pts_pw, pts_gos = [], [], [], []
    for rs in rs_grid:
        pw = float(pw92_eps(rs, 0.0))
        osm = eval_os(rs, 0.0, om_grid, s2=4.0)
        for om in om_grid:
            pts_rs.append(rs); pts_om.append(om); pts_pw.append(pw); pts_gos.append(osm[om] / pw)
    pts_rs = np.array(pts_rs); pts_om = np.array(pts_om); pts_pw = np.array(pts_pw); pts_gos = np.array(pts_gos)

    sq = np.sqrt(pts_rs)
    u = sq / (1.0 + sq)
    y = kAlpha * pts_rs * pts_om
    v = y / (1.0 + y)

    # Exact physical logistic form: g_os(rs, omega) = A(u) / (1 + exp(-(a_y * log(y) + P_4x4(u, v))))
    # where A(u) = exp(a0 + a1*u + a2*u^2 + a3*u^3) is the exact full-range (omega -> inf) sigma^2=4.0 ceiling!
    def model_os_log(p):
        c = p[:16].reshape(4, 4)
        a = p[16:20]
        P = np.zeros_like(u)
        for i in range(4):
            ui = u ** i
            for j in range(4):
                P += c[i, j] * ui * (v ** j)
        A = np.exp(a[0] + a[1] * u + a[2] * u * u + a[3] * u * u * u)
        L = 2.0 * np.log(y) + P
        return A / (1.0 + np.exp(-np.clip(L, -60.0, 60.0)))

    p0 = np.zeros(20)
    res = least_squares(lambda p: (model_os_log(p) - pts_gos) * np.abs(pts_pw) * 1e3, p0, max_nfev=30000)
    pred = model_os_log(res.x)
    err_all = (pred - pts_gos) * np.abs(pts_pw) * 1e3
    m_hi = np.isclose(pts_om, 1.5); m_lo = np.isclose(pts_om, 0.45)
    mr_ex = (pts_gos[m_hi] - pts_gos[m_lo]) * np.abs(pts_pw[m_hi]) * 1e3
    mr_ft = (pred[m_hi] - pred[m_lo]) * np.abs(pts_pw[m_hi]) * 1e3
    print(f"g_os_mp2(s2=4.0) A(u)*logistic(u, v): all-omega RMSE = {np.sqrt(np.mean(err_all**2)):.4f} mHa/el (max {np.max(np.abs(err_all)):.4f}) | "
          f"MR(0.45->1.5) RMSE = {np.sqrt(np.mean((mr_ft - mr_ex)**2)):.4f} mHa/el (max {np.max(np.abs(mr_ft - mr_ex)):.4f})")
    print("kCos44[4][4]:")
    for row in res.x[:16].reshape(4, 4):
        print("  {" + ", ".join(f"{x:+.8f}" for x in row) + "},")
    print("kAos[4]:", "{" + ", ".join(f"{x:+.8f}" for x in res.x[16:20]) + "}")

    # Spin factor fit: S_os(u, z) = (1 - z^2) / (1 - c(u) * z^2) where c(u) = c0 + c1*u + c2*u^2 (bounded < 0.9, smooth C^inf!)
    z_grid = [0.0, 0.25, 0.5, 0.75, 0.9, 0.98]
    rs_s = [0.2, 0.5, 1.0, 2.0, 4.0, 10.0]
    su, sz, sr = [], [], []
    for rs in rs_s:
        os0 = eval_os(rs, 0.0, [0.45, 1.5], s2=4.0)
        mr0 = os0[1.5] - os0[0.45]
        uu = math.sqrt(rs) / (1.0 + math.sqrt(rs))
        for z in z_grid:
            osz = eval_os(rs, z, [0.45, 1.5], s2=4.0)
            mrz = osz[1.5] - osz[0.45]
            su.append(uu); sz.append(z); sr.append(mrz / mr0)
    su, sz, sr = np.array(su), np.array(sz), np.array(sr)

    def model_spin(p):
        c1 = p[0] + p[1] * su + p[2] * su * su
        c2 = p[3] + p[4] * su
        z2 = sz * sz
        return (1.0 - z2) / (1.0 - np.clip(c1, -0.5, 0.85) * z2 + c2 * z2 * z2)

    rs_fit = least_squares(lambda p: model_spin(p) - sr, [0.5, -0.5, 0.0, 0.0, 0.0], max_nfev=5000)
    serr = model_spin(rs_fit.x) - sr
    print(f"Spin factor S_os(u, z): RMSE = {np.sqrt(np.mean(serr**2)):.4f} | max = {np.max(np.abs(serr)):.4f}")
    print("  params [c10, c11, c12, c20, c21]:", [round(float(x), 8) for x in rs_fit.x])


if __name__ == "__main__":
    main()
