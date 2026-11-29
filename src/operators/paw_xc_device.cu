#include "operators/paw_xc_device.hpp"

#include <algorithm>
#include <optional>
#include <type_traits>

#include "core/parallel_for.cuh"
#include "operators/paw_xc_point.hpp"

namespace ldft {

PawXcDevice::PawXcDevice(Device& dev, const std::vector<PawOneCentre::SpeciesData>& data, int nspin, int xc,
                         int xc_lda)
    : dev_(&dev), ns_(nspin), xc_(xc), xc_lda_(xc_lda), gga_(xc_is_gga(xc)) {
  Arena& ar = dev.arena();
  auto put = [&](const std::vector<double>& h) {
    double* p = ar.alloc<double>(static_cast<i64>(h.size()));
    dev.upload(p, h.data(), h.size() * sizeof(double));
    return p;
  };
  auto putf = [&](const std::vector<double>& h) {
    const std::vector<float> s(h.begin(), h.end());
    float* p = ar.alloc<float>(static_cast<i64>(s.size()));
    dev.upload(p, s.data(), s.size() * sizeof(float));
    return p;
  };
  // every table in both precisions
  auto both = [&](const std::vector<double>& h, const double*& d, const float*& f) {
    d = put(h);
    f = putf(h);
  };
  t_.resize(data.size());
  for (std::size_t s = 0; s < data.size(); ++s) {
    const PawOneCentre::SpeciesData& P = data[s];
    if (!P.paw) continue;
    Tables& T = t_[s];
    const int l1 = P.l1, l2 = P.l2, nx = P.nx;
    T.mesh = P.mesh;
    T.l1 = l1;
    T.nx = nx;
    T.kx = P.xc_end;
    T.kd = P.kkbeta;
    T.tail_ae = P.tail_ae;
    T.tail_ps = P.tail_ps;
    LDFT_REQUIRE(T.kd < T.kx || T.kx == P.mesh, "PawXcDevice: the evaluated points must cover the D1 window");
    const int M = P.mesh;
    LDFT_REQUIRE(M >= 4, "PawXcDevice: radial mesh too short");
    std::vector<double> ir2(M), ir3(M), cs_ae(M), cs_ps(M), sm(M, 0.0), s0(M, 0.0), sp(M, 0.0);
    const std::vector<double>& r = P.r;
    for (int k = 0; k < M; ++k) {
      ir2[k] = 1.0 / P.r2[k];
      ir3[k] = 1.0 / (P.r2[k] * r[k]);
      cs_ae[k] = P.core_ae[k] / nspin;
      cs_ps[k] = P.core_ps[k] / nspin;
    }
    for (int k = 1; k < M - 1; ++k) {
      const double ap = r[k + 1] - r[k], bm = r[k - 1] - r[k], den = ap * bm * (r[k + 1] - r[k - 1]);
      sm[k] = ap * ap / den;
      sp[k] = -bm * bm / den;
      s0[k] = (bm * bm - ap * ap) / den;
    }
    const double t0 = (r[0] - r[1]) / (r[2] - r[1]);  // g_0 = g_1 + (g_2 - g_1) t0
    const std::vector<double> e0 = {(1.0 - t0) * sm[1], (1.0 - t0) * s0[1] + t0 * sm[2],
                                    (1.0 - t0) * sp[1] + t0 * s0[2], t0 * sp[2]};
    both(P.r2, T.d.r2, T.f.r2);
    both(ir2, T.d.ir2, T.f.ir2);
    both(ir3, T.d.ir3, T.f.ir3);
    both(P.sw_mesh, T.d.sw, T.f.sw);
    both(cs_ae, T.d.cs_ae, T.f.cs_ae);
    both(cs_ps, T.d.cs_ps, T.f.cs_ps);
    both(sm, T.d.sm, T.f.sm);
    both(s0, T.d.s0, T.f.s0);
    both(sp, T.d.sp, T.f.sp);
    both(e0, T.d.e0, T.f.e0);
    T.ww = P.ww;
    std::vector<double> ist(nx), y(static_cast<std::size_t>(nx) * l1), dp(y.size()), dt(y.size()), w(y.size());
    std::vector<double> bp(y.size(), 0.0), bt(y.size(), 0.0);
    for (int ix = 0; ix < nx; ++ix) {
      ist[ix] = 1.0 / P.sin_th[ix];
      for (int L = 0; L < l1; ++L) {
        const std::size_t h = static_cast<std::size_t>(ix) * l2 + L, o = static_cast<std::size_t>(ix) * l1 + L;
        y[o] = P.ylm[h];
        dp[o] = P.dylmp[h];
        dt[o] = P.dylmt[h];
        w[static_cast<std::size_t>(L) * nx + ix] = P.ww[ix] * P.ylm[h];
      }
    }
    if (gga_) {
      // A_c[ix][jx] = sum_{LM < l2} D_c(ix, LM) w(jx) Y_LM(jx), with D_phi = (dY/dphi) / sin theta and
      // D_theta = (dY/dtheta) sin theta + 2 Y cos theta (PawOneCentre::xc_part's angular divergence);
      // B_c[L][jx] = sum_ix w(ix) Y_L(ix) A_c[ix][jx]
      std::vector<double> ap(static_cast<std::size_t>(nx) * nx), at(ap.size());
      for (int ix = 0; ix < nx; ++ix)
        for (int jx = 0; jx < nx; ++jx) {
          double sp = 0.0, st = 0.0;
          for (int LM = 0; LM < l2; ++LM) {
            const std::size_t hi = static_cast<std::size_t>(ix) * l2 + LM, hj = static_cast<std::size_t>(jx) * l2 + LM;
            const double yj = P.ww[jx] * P.ylm[hj];
            sp += P.dylmp[hi] * yj;
            st += (P.dylmt[hi] * P.sin_th[ix] + 2.0 * P.ylm[hi] * P.cos_th[ix]) * yj;
          }
          ap[static_cast<std::size_t>(ix) * nx + jx] = sp;
          at[static_cast<std::size_t>(ix) * nx + jx] = st;
        }
      for (int L = 0; L < l1; ++L)
        for (int jx = 0; jx < nx; ++jx) {
          double sp = 0.0, st = 0.0;
          for (int ix = 0; ix < nx; ++ix) {
            const double wl = w[static_cast<std::size_t>(L) * nx + ix];
            sp += wl * ap[static_cast<std::size_t>(ix) * nx + jx];
            st += wl * at[static_cast<std::size_t>(ix) * nx + jx];
          }
          bp[static_cast<std::size_t>(L) * nx + jx] = sp;
          bt[static_cast<std::size_t>(L) * nx + jx] = st;
        }
    }
    both(ist, T.d.ist, T.f.ist);
    both(y, T.d.y, T.f.y);
    both(dp, T.d.dp, T.f.dp);
    both(dt, T.d.dt, T.f.dt);
    both(w, T.d.w, T.f.w);
    both(bp, T.d.bp, T.f.bp);
    both(bt, T.d.bt, T.f.bt);
  }
}

void PawXcDevice::run(int sp, bool ae, int nc, const double* rho, double* exc, double* vxc, bool single) const {
  LDFT_REQUIRE(sp >= 0 && sp < static_cast<int>(t_.size()) && t_[sp].mesh > 0, "PawXcDevice: no PAW data");
  if (nc <= 0) return;
  const Tables& T = t_[sp];
  if (single) run_as<float>(T, T.f, ae, nc, rho, exc, vxc);
  else run_as<double>(T, T.d, ae, nc, rho, exc, vxc);
}

template <class R>
void PawXcDevice::run_as(const Tables& T, const Ptrs<R>& p, bool ae, int nc, const double* rho, double* exc,
                         double* vxc) const {
  constexpr bool dbl = std::is_same_v<R, double>;
  const int M = T.mesh, K = T.kx, KD = T.kd, l1 = T.l1, nx = T.nx, ns = ns_, xc = xc_, xl = xc_lda_;
  const bool gga = gga_, want = vxc != nullptr;
  Device& dev = *dev_;
  Arena& ar = dev.arena();
  ArenaScope scope(ar);
  // per part: the densities and the energy per point; with the potential, v1 and h (one and three values a point
  // and spin) and the harmonics with h's two projections. The parts in chunks of at most half the free arena
  // (and 256 MiB).
  const i64 n_rho = static_cast<i64>(ns) * l1 * M, n_pt = static_cast<i64>(nx) * M;
  i64 per = n_rho + n_pt + nx;
  if (want) per += static_cast<i64>(ns) * (gga ? 4 : 1) * n_pt + (gga ? 3 : 1) * n_rho;
  const std::size_t free_bytes = ar.capacity() - ar.used();
  const std::size_t per_bytes = static_cast<std::size_t>(per) * sizeof(double) + 2048;
  const int chunk = static_cast<int>(std::clamp<std::size_t>(std::min<std::size_t>(free_bytes / 2, 256u << 20) / per_bytes,
                                                             1, static_cast<std::size_t>(nc)));
  double* d_rho = ar.alloc<double>(chunk * n_rho);
  // (single precision: the densities converted on the device)
  R* d_rho_r = dbl ? nullptr : ar.alloc<R>(chunk * n_rho);
  double* d_ew = ar.alloc<double>(chunk * n_pt);
  double* d_eix = ar.alloc<double>(static_cast<i64>(chunk) * nx);
  R *d_v1 = nullptr, *d_hv = nullptr, *d_h0 = nullptr, *d_dv = nullptr;
  double* d_out = nullptr;
  if (want) {
    d_v1 = ar.alloc<R>(chunk * ns * n_pt);
    d_out = ar.alloc<double>(chunk * n_rho);
    if (gga) {
      d_hv = ar.alloc<R>(chunk * ns * 3 * n_pt);
      d_h0 = ar.alloc<R>(chunk * n_rho);
      d_dv = ar.alloc<R>(chunk * n_rho);
    }
  }
  std::vector<double> eix(static_cast<std::size_t>(chunk) * nx);
  const R *r2 = p.r2, *ir2 = p.ir2, *ir3 = p.ir3, *sw = p.sw, *cs = ae ? p.cs_ae : p.cs_ps, *ist = p.ist;
  const R *gsm = p.sm, *gs0 = p.s0, *gsp = p.sp, *e0 = p.e0;
  const R *y = p.y, *dp = p.dp, *dt = p.dt, *w = p.w, *bp = p.bp, *bt = p.bt;
  for (int c0 = 0; c0 < nc; c0 += chunk) {
    const int m = std::min(chunk, nc - c0);
    {
      ScopedTimer timer(dev, "PAW XC (device): transfers");
      dev.upload(d_rho, rho + c0 * n_rho, static_cast<std::size_t>(m * n_rho) * sizeof(double));
    }
    std::optional<ScopedTimer> tm;
    tm.emplace(dev, dbl ? "PAW XC (device): points" : "PAW XC (device): points (single)");
    // (no device lambda may capture inside an if constexpr: plain branches, the other precision's never taken)
    const R* rh = dbl ? reinterpret_cast<const R*>(d_rho) : d_rho_r;
    if (!dbl) {
      R* to = d_rho_r;
      const double* from = d_rho;
      parallel_for(dev, static_cast<i64>(m) * n_rho, [=] __device__(i64 i) { to[i] = static_cast<R>(from[i]); });
    }
    double* ew = d_ew;
    R *v1 = d_v1, *hv = d_hv;
    // the functional at every point below K of every part (PawOneCentre::xc_part), arrays strided by M
    parallel_for(dev, static_cast<i64>(m) * nx * K, [=] __device__(i64 j) {
      const int k = static_cast<int>(j % K);
      const i64 q = j / K, i = q * M + k;
      const int ix = static_cast<int>(q % nx), c = static_cast<int>(q / nx);
      const R* yx = y + static_cast<i64>(ix) * l1;
      R n[2], g[6], v[2], h[6];
      for (int s = 0; s < ns; ++s) {
        const R* rc = rh + (static_cast<i64>(c) * ns + s) * l1 * M;
        auto rad = [&](int kp) {
          R t = R(0);
          for (int L = 0; L < l1; ++L) t += yx[L] * rc[static_cast<i64>(L) * M + kp];
          return t;
        };
        // the spin's density with its share of the core
        auto a = [&](int kp) { return rad(kp) * ir2[kp] + cs[kp]; };
        const R a0 = a(k);
        n[s] = a0;
        if (gga) {
          // its radial gradient (QE's radial_gradient)
          R gr;
          if (k == M - 1) gr = R(0);
          else if (k == 0) gr = e0[0] * a0 + e0[1] * a(1) + e0[2] * a(2) + e0[3] * a(3);
          else gr = gsm[k] * a(k - 1) + gs0[k] * a0 + gsp[k] * a(k + 1);
          R gp = R(0), gt = R(0);
          for (int L = 1; L < l1; ++L) {
            const R x = rc[static_cast<i64>(L) * M + k];
            gp += dp[static_cast<i64>(ix) * l1 + L] * x;
            gt += dt[static_cast<i64>(ix) * l1 + L] * x;
          }
          g[3 * s] = gr;
          g[3 * s + 1] = gp * ir3[k];
          g[3 * s + 2] = gt * ir3[k];
        }
      }
      const R e = paw_xc_point(ns, gga, xc, xl, n, g, r2[k], ist[ix], v, h);
      ew[i] = static_cast<double>(sw[k] * e * r2[k]);
      if (!want) return;
      for (int s = 0; s < ns; ++s) {
        const i64 cs = static_cast<i64>(c) * ns + s;
        v1[(cs * nx + ix) * M + k] = v[s];
        if (gga)
          for (int cc = 0; cc < 3; ++cc) hv[((cs * 3 + cc) * nx + ix) * M + k] = h[3 * s + cc];
      }
    });
    // E_xc = sum_ix w(ix) sum_k (Simpson) e r^2
    reduce_rows(dev, static_cast<i64>(m) * nx, K, [=] __device__(i64 row, i64 k) { return ew[row * M + k]; }, d_eix);
    dev.download(eix.data(), d_eix, static_cast<std::size_t>(m) * nx * sizeof(double));
    for (int j = 0; j < m; ++j) {
      double e = 0.0;
      for (int ix = 0; ix < nx; ++ix) e += T.ww[ix] * eix[static_cast<std::size_t>(j) * nx + ix];
      exc[c0 + j] = e + (ae ? T.tail_ae : T.tail_ps);
    }
    if (!want) continue;
    tm.reset();
    tm.emplace(dev, "PAW XC (device): harmonics");
    // the potential's harmonics: v_LM = sum_ix w Y_LM v1 - (div h)_LM, the divergence as the host's
    // (1 / r^2) d/dr (r^2 h_r)_LM + (angular part)_LM / r^3 with h_r's harmonics differentiated on the mesh
    double* out = d_out;
    R *h0 = d_h0, *dv = d_dv;
    parallel_for(dev, static_cast<i64>(m) * ns * l1 * M, [=] __device__(i64 i) {
      const int k = static_cast<int>(i % M);
      const i64 q = i / M;
      const int L = static_cast<int>(q % l1);
      const i64 cs = q / l1;
      if (k >= K) {  // not evaluated (and outside the D1 window)
        out[i] = 0.0;
        if (gga) h0[i] = dv[i] = R(0);
        return;
      }
      const R* wl = w + static_cast<i64>(L) * nx;
      const R* vv = v1 + cs * nx * M + k;
      R a0 = R(0);
      for (int ix = 0; ix < nx; ++ix) a0 += wl[ix] * vv[static_cast<i64>(ix) * M];
      out[i] = gga || k < KD ? static_cast<double>(a0) : 0.0;
      if (!gga) return;
      const R* hb = hv + cs * 3 * nx * M + k;
      const R *bpl = bp + static_cast<i64>(L) * nx, *btl = bt + static_cast<i64>(L) * nx;
      R a1 = R(0), a2 = R(0);
      for (int ix = 0; ix < nx; ++ix) {
        a1 += wl[ix] * hb[static_cast<i64>(ix) * M];
        a2 += bpl[ix] * hb[static_cast<i64>(nx + ix) * M] + btl[ix] * hb[static_cast<i64>(2 * nx + ix) * M];
      }
      h0[i] = a1;
      dv[i] = a2;
    });
    if (gga) {
      parallel_for(dev, static_cast<i64>(m) * ns * l1 * M, [=] __device__(i64 i) {
        const int k = static_cast<int>(i % M);
        if (k >= KD) {  // the potential on the D1 window only (h0 is zero from K on)
          out[i] = 0.0;
          return;
        }
        const R* f = h0 + (i - k);
        R gk;
        if (k == M - 1) gk = R(0);
        else if (k == 0) gk = e0[0] * f[0] + e0[1] * f[1] + e0[2] * f[2] + e0[3] * f[3];
        else gk = gsm[k] * f[k - 1] + gs0[k] * f[k] + gsp[k] * f[k + 1];
        const R corr = dv[i] * ir3[k] + gk * ir2[k];
        out[i] = static_cast<double>(static_cast<R>(out[i]) - corr);
      });
    }
    tm.reset();
    tm.emplace(dev, "PAW XC (device): transfers");
    dev.download(vxc + c0 * n_rho, d_out, static_cast<std::size_t>(m * n_rho) * sizeof(double));
  }
}

template void PawXcDevice::run_as<double>(const Tables&, const Ptrs<double>&, bool, int, const double*, double*,
                                          double*) const;
template void PawXcDevice::run_as<float>(const Tables&, const Ptrs<float>&, bool, int, const double*, double*,
                                         double*) const;

}  // namespace ldft
