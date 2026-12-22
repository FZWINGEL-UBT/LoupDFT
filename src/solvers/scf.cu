#include "solvers/scf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <tuple>

#include "core/gpu_api.hpp"

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "operators/ewald.hpp"
#include "solvers/start_guess.hpp"
#include "solvers/subspace.hpp"

namespace ldft {

ScfDriver::ScfDriver(Device& dev, RhoGrid& grid, IonicFields& ions, EffectivePotential& potential, Hamiltonian& ham,
                     DensityBuilder& density, Eigensolver& davidson, const AtomList& atoms, const SpeciesTables& tables,
                     double nelec, DensitySymmetrizer* symmetrizer, EigensolverT<float>* solver32,
                     std::function<void()> promote, HubbardU* hubbard, Augmentation* augmentation,
                     NonlocalProjectors* nonlocal, std::function<void()> demote, PawOneCentre* paw)
    : dev_(dev),
      grid_(grid),
      ions_(ions),
      potential_(potential),
      ham_(ham),
      density_(density),
      davidson_(davidson),
      atoms_(atoms),
      tables_(tables),
      nelec_(nelec),
      symmetrizer_(symmetrizer),
      solver32_(solver32),
      promote_(std::move(promote)),
      demote_(std::move(demote)),
      hubbard_(hubbard),
      aug_(augmentation),
      nonlocal_(nonlocal),
      nspin_(potential.nspin()) {
  LDFT_REQUIRE(!aug_ || nonlocal_, "the augmentation charges need the projectors they screen");
  // (Meta-GGAs with ultrasoft data sets: tau is that of the smooth wavefunctions, as in Quantum ESPRESSO; the
  // augmentation charges add to rho only. PAW data sets need meta-GGA one-centre terms: refused by PawAtoms.)
  paw_ = paw;
  LDFT_REQUIRE(!paw_ || aug_, "the PAW one-centre terms need the augmentation charges");
  // (Symmetry-reduced k-points: becsum of the irreducible wavefunctions is not symmetrised by itself. Its
  // augmentation density is added before the density is completed by the crystal's operations, and
  // everything else made from it -- the augmentation charge, forces and stress -- is linear in it and
  // invariant or symmetrised afterwards; the screened D comes from the symmetric potential.)
  Arena& ar = dev.arena();
  const i64 n = grid.nfft();
  rho_in_ = ar.alloc_zero<double>(nspin_ * n);
  rho_out_ = ar.alloc_zero<double>(nspin_ * n);
  veff_ = ar.alloc_zero<double>(nspin_ * n);
  channels_ = dynamic_cast<ChannelDriver*>(&davidson);
  // A streamed Hamiltonian sees one channel, but a rank retains the weights of every physical spin and k.
  const int local_channels = channels_ ? nspin_ * grid.basis().nk() : ham.nks();
  d_weight_ = ar.alloc_zero<double>(static_cast<i64>(local_channels) * davidson.nband());
  if (potential.xc().needs_tau()) {
    tau_in_ = ar.alloc_zero<double>(nspin_ * n);
    tau_out_ = ar.alloc_zero<double>(nspin_ * n);
    vtau_ = ar.alloc_zero<double>(nspin_ * n);
  }
  for (int h = 0; h < kHistory; ++h) drho_hist_[h] = ar.alloc_zero<double>(nspin_ * n);
  if (tau_out_)
    for (int h = 0; h < kHistory; ++h) tau_hist_[h] = ar.alloc_zero<double>(nspin_ * n);
}

void ScfDriver::atomic_superposition(double* r) {
  // the ionic fields hold the superposition of the current positions (IonicFields::update, run whenever the
  // atoms move: before_move sees the old positions' fields, after_move the new ones'), the same sums as
  // atomic_density with unit weights
  grid_.g_to_r(ions_.rho_atom_g(), r);
  dev_.sync();
}

ScfDriver::~ScfDriver() {
  if (wave_mem_) gpuFree(wave_mem_);
  if (xl_mem_) gpuFree(xl_mem_);
}

namespace {

// Niklasson et al., J. Chem. Phys. 130, 214109 (2009), table I: kappa, alpha and c_0 .. c_K of the
// dissipation for the orders K = 3 .. 7 (each set's c sum to zero: the electrons stay as they are)
struct XlCoefficients {
  double kappa, alpha;
  double c[ScfDriver::kXlMaxOrder + 1];
};
constexpr XlCoefficients kXlTable[5] = {
    {1.69, 0.150, {-2, 3, 0, -1}},
    {1.75, 0.057, {-3, 6, -2, -2, 1}},
    {1.82, 0.018, {-6, 14, -8, -3, 4, -1}},
    {1.84, 0.0055, {-14, 36, -27, -2, 12, -6, 1}},
    {1.86, 0.0016, {-36, 99, -88, 11, 32, -25, 8, -1}},
};

struct XlTerms {
  const double* h[ScfDriver::kXlMaxOrder + 1];
  double w[ScfDriver::kXlMaxOrder + 1];
};

}  // namespace

void ScfDriver::xl_update(int order, const double* sup) {
  LDFT_REQUIRE(order >= 3 && order <= kXlMaxOrder, "restart_xl must be 0 or an order from 3 to " << kXlMaxOrder);
  const i64 len = static_cast<i64>(nspin_) * grid_.nfft();
  if (!xl_mem_) {
    LDFT_CUDA(gpuMalloc(&xl_mem_, static_cast<std::size_t>(kXlMaxOrder + 2) * len * sizeof(double)));
    for (int h = 0; h < kXlMaxOrder + 2; ++h) xl_[h] = xl_mem_ + h * len;
  }
  if (order != xl_order_) {
    nxl_ = 0;
    xl_pending_ = false;
    xl_order_ = order;
  }
  // n into the spare slot past the history, which then becomes its first (the oldest one the spare)
  auto push = [&] {
    double* spare = xl_[order + 1];
    for (int h = order + 1; h > 0; --h) xl_[h] = xl_[h - 1];
    xl_[0] = spare;
    nxl_ = std::min(nxl_ + 1, order + 1);
  };
  // d[n_k]: this geometry's SCF result beyond the superposition: the output density of a converged run,
  // the last mixed input of one that ended by its step budget (the preconditioned step: the raw output of
  // one solve over-responds at long wavelengths, and the integration is then unstable)
  const i64 n = grid_.nfft();
  const double share = 1.0 / nspin_;
  const double* src = xl_mixed_ ? rho_in_ : rho_out_;
  ArenaScope scope(dev_.arena());
  double* d = dev_.arena().alloc<double>(len);
  parallel_for(dev_, len, [=] __device__(i64 i) { d[i] = src[i] - share * sup[i % n]; });
  if (!xl_pending_) {
    // the run did not start from a propagated density: its result is the auxiliary density
    dev_.copy(xl_[order + 1], d, static_cast<std::size_t>(len) * sizeof(double));
    push();
  }
  xl_next_ = false;
  if (nxl_ < order + 1) return;
  // n_k+1 = (2 - kappa) n_k - n_k-1 + kappa d + alpha sum_m c_m n_k-m
  const XlCoefficients& co = kXlTable[order - 3];
  XlTerms t{};
  for (int m = 0; m <= order; ++m) {
    t.h[m] = xl_[m];
    t.w[m] = co.alpha * co.c[m];
  }
  t.w[0] += 2.0 - co.kappa;
  t.w[1] -= 1.0;
  const double kappa = co.kappa;
  const int nterm = order + 1;
  double* out = xl_[order + 1];
  parallel_for(dev_, len, [=] __device__(i64 i) {
    double s = kappa * d[i];
    for (int m = 0; m < nterm; ++m) s += t.w[m] * t.h[m][i];
    out[i] = s;
  });
  push();
  xl_next_ = true;
}

void ScfDriver::push_waves() {
  // X_n: the converged wavefunctions of the current positions (the double-precision solver holds them
  // after run()), into the slot of the oldest
  const i64 n = static_cast<i64>(ham_.nks()) * davidson_.nband() * ham_.basis().npw_pad();
  if (!wave_mem_ && !wave_mem_failed_) {
    bool failed = gpuMalloc(&wave_mem_, static_cast<std::size_t>(kHistory) * n * sizeof(c32)) != gpuSuccess;
    if (failed) gpuGetLastError();
    if (comm_ && comm_->any(failed) && !failed) {  // (several GPUs: all ranks alike)
      LDFT_CUDA(gpuFree(wave_mem_));
      failed = true;
    }
    if (failed) {
      // no room on the device: the wavefunctions are carried along as they are
      wave_mem_ = nullptr;
      wave_mem_failed_ = true;
    } else {
      for (int h = 0; h < kHistory; ++h) wave_hist_[h] = static_cast<c32*>(wave_mem_) + h * n;
    }
  }
  if (!wave_mem_) {
    nwave_ = 0;
    return;
  }
  c32* oldest = wave_hist_[kHistory - 1];
  for (int h = kHistory - 1; h > 0; --h) wave_hist_[h] = wave_hist_[h - 1];
  wave_hist_[0] = oldest;
  demote(dev_, davidson_.psi(), wave_hist_[0], n);
  nwave_ = std::min(nwave_ + 1, kHistory);
}

void ScfDriver::extrapolate_waves(double a, double b, int nuse) {
  const int nks = ham_.nks(), nb = davidson_.nband(), npw = ham_.basis().npw_pad();
  const bool real = ham_.basis().gamma_half();
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb, n = nks * sx;
  const c64 one{1, 0}, zero{0, 0};
  const c32 one_s{1, 0}, zero_s{0, 0};
  ScopedTimer timer(dev_, "wavefunction extrapolation");
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  c32* t = ar.alloc<c32>(n);
  c32* ms = ar.alloc<c32>(nks * sg);
  c64* q = ar.alloc<c64>(nks * sg);
  c64* v = ar.alloc<c64>(nks * sg);
  c64* p = ar.alloc<c64>(nks * sg);
  double* lam = ar.alloc<double>(static_cast<i64>(nks) * nb);
  // w <- w U with U the unitary closest to M = w^H ref: M = W S Z^H, U = W Z^H = M Z S^-1 Z^H, with Z and
  // S^2 the eigenpairs of M^H M. Directions in which w and ref share next to nothing (S below 1e-2: a band
  // that left the block) are not scaled up beyond that; the orthonormalisation at the end evens them out.
  auto align = [&](c32* w, const c32* ref) {
    wave_gemm(dev_, real, 'C', 'N', nb, nb, npw, one_s, w, npw, sx, ref, npw, sx, zero_s, ms, nb, sg, nks);
    c64* m = promoted(dev_, ms, nks * sg);
    gemm_batched(dev_, 'C', 'N', nb, nb, nb, one, m, nb, sg, m, nb, sg, zero, q, nb, sg, nks);
    heev_batched(dev_, q, nb, lam, nks, real);
    const c64* qq = q;
    const double* ll = lam;
    const int nbb = nb;
    parallel_for(dev_, nks * sg, [=] __device__(i64 i) {
      const i64 k = i / sg;
      const int col = static_cast<int>((i % sg) / nbb);
      v[i] = qq[i] * (1.0 / sqrt(fmax(ll[k * nbb + col], 1e-4)));
    });
    gemm_batched(dev_, 'N', 'C', nb, nb, nb, one, v, nb, sg, q, nb, sg, zero, p, nb, sg, nks);  // Z S^-1 Z^H
    gemm_batched(dev_, 'N', 'N', nb, nb, nb, one, m, nb, sg, p, nb, sg, zero, v, nb, sg, nks);  // U
    demote(dev_, v, ms, nks * sg);
    wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one_s, w, npw, sx, ms, nb, sg, zero_s, t, npw, sx, nks);
    dev_.copy(w, t, static_cast<std::size_t>(n) * sizeof(c32));
  };
  align(wave_hist_[1], wave_hist_[0]);
  const bool second = nuse >= 3 && b != 0.0;
  if (second) align(wave_hist_[2], wave_hist_[1]);
  c64* x = davidson_.psi();
  const c32 *w1 = wave_hist_[1], *w2 = wave_hist_[2];
  if (second) {
    parallel_for(dev_, n, [=] __device__(i64 i) {
      const double r1 = w1[i].re, i1 = w1[i].im, r2 = w2[i].re, i2 = w2[i].im;
      x[i].re += a * (x[i].re - r1) + b * (r1 - r2);
      x[i].im += a * (x[i].im - i1) + b * (i1 - i2);
    });
  } else {
    parallel_for(dev_, n, [=] __device__(i64 i) {
      x[i].re += a * (x[i].re - static_cast<double>(w1[i].re));
      x[i].im += a * (x[i].im - static_cast<double>(w1[i].im));
    });
  }
  // (the solver that takes them next makes them orthonormal, in its own precision: a run that starts in
  // single precision does not pay for a double-precision orthonormalisation here, 13 of the extrapolation's
  // 17 ms on Si64)
  if (!davidson_.vectors_changed()) orthonormalize(dev_, x, nks, nb, npw, real);
  dev_.sync();
}

void ScfDriver::before_move(bool waves, int xl) {
  if (!have_state_) return;  // rho_out_ is not the converged density of the current positions
  double *oldest = drho_hist_[kHistory - 1], *oldest_tau = tau_hist_[kHistory - 1];
  for (int h = kHistory - 1; h > 0; --h) {
    drho_hist_[h] = drho_hist_[h - 1];
    tau_hist_[h] = tau_hist_[h - 1];
    frac_hist_[h] = frac_hist_[h - 1];
  }
  drho_hist_[0] = oldest;
  tau_hist_[0] = oldest_tau;
  frac_hist_[0] = atoms_.frac();
  nhist_ = std::min(nhist_ + 1, kHistory);
  const i64 n = grid_.nfft();
  const int nspin = nspin_;
  ArenaScope scope(dev_.arena());
  double* r = dev_.arena().alloc<double>(n);
  atomic_superposition(r);
  double* d = drho_hist_[0];
  const double* rho = rho_out_;
  const double share = 1.0 / nspin;
  parallel_for(dev_, nspin * n, [=] __device__(i64 i) { d[i] = rho[i] - share * r[i % n]; });
  if (tau_out_) dev_.copy(tau_hist_[0], tau_out_, static_cast<std::size_t>(nspin) * n * sizeof(double));
  if (waves) push_waves();
  else nwave_ = 0;
  if (xl > 0) {
    xl_update(xl, r);
  } else {
    nxl_ = 0;
    xl_next_ = xl_pending_ = false;
  }
  dev_.sync();
  have_state_ = false;
}

void ScfDriver::after_move(int history, bool waves) {
  waves_extrapolated_ = false;
  if (nhist_ == 0) return;
  const int nuse = std::max(1, std::min(nhist_, history));
  // displacements between the geometries (nearest images), Cartesian
  const Lattice& lat = grid_.basis().lattice();
  const int natoms = atoms_.natoms();
  auto step = [&](const std::vector<Vec3>& to, const std::vector<Vec3>& from) {
    std::vector<double> d(3 * static_cast<std::size_t>(natoms));
    for (int a = 0; a < natoms; ++a) {
      Vec3 df;
      for (int c = 0; c < 3; ++c) {
        df[c] = to[a][c] - from[a][c];
        df[c] -= std::round(df[c]);
      }
      const Vec3 dc = lat.frac_to_cart(df);
      for (int c = 0; c < 3; ++c) d[3 * a + c] = dc[c];
    }
    return d;
  };
  auto dot = [](const std::vector<double>& x, const std::vector<double>& y) {
    double s = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) s += x[i] * y[i];
    return s;
  };
  double a = 0.0, b = 0.0;
  if (nuse >= 2) {
    const std::vector<double> d1 = step(atoms_.frac(), frac_hist_[0]), d0 = step(frac_hist_[0], frac_hist_[1]);
    const double s00 = dot(d0, d0), s10 = dot(d1, d0);
    if (s00 > 1e-20) a = s10 / s00;
    if (nuse >= 3) {
      const std::vector<double> dm = step(frac_hist_[1], frac_hist_[2]);
      const double smm = dot(dm, dm), s0m = dot(d0, dm), s1m = dot(d1, dm);
      const double det = s00 * smm - s0m * s0m;
      // two independent earlier steps: fit with both
      if (det > 1e-8 * s00 * smm && s00 > 1e-20 && smm > 1e-20) {
        a = (s10 * smm - s1m * s0m) / det;
        b = (s1m * s00 - s10 * s0m) / det;
      }
    }
    // a step far outside what the earlier ones span is not extrapolated
    if (std::fabs(a) > 3.0 || std::fabs(b) > 3.0) a = b = 0.0;
  }
  move_a_ = a;
  move_b_ = b;
  const i64 n = grid_.nfft();
  const int nspin = nspin_;
  ArenaScope scope(dev_.arena());
  double* r = dev_.arena().alloc<double>(n);
  atomic_superposition(r);
  double* rho = rho_out_;
  const double *d0 = drho_hist_[0], *d1 = drho_hist_[1], *d2 = drho_hist_[2];
  const double share = 1.0 / nspin;
  xl_pending_ = xl_next_;
  if (xl_next_) {
    // the propagated auxiliary density on the new positions' superposition
    const double* x = xl_[0];
    parallel_for(dev_, nspin * n, [=] __device__(i64 i) { rho[i] = share * r[i % n] + x[i]; });
  } else {
    parallel_for(dev_, nspin * n, [=] __device__(i64 i) {
      rho[i] = share * r[i % n] + d0[i] + a * (d0[i] - d1[i]) + b * (d1[i] - d2[i]);
    });
  }
  if (tau_out_) {
    // the kinetic energy density follows the same fit of the steps (to first order in them; it has no
    // atomic reference to carry along), kept non-negative
    double* tau = tau_out_;
    const double *t0 = tau_hist_[0], *t1 = tau_hist_[1], *t2 = tau_hist_[2];
    parallel_for(dev_, nspin * n, [=] __device__(i64 i) {
      const double t = t0[i] + a * (t0[i] - t1[i]) + b * (t1[i] - t2[i]);
      tau[i] = t > 0.0 ? t : 0.0;
    });
  }
  // the wavefunctions with the same coefficients, from as many geometries as the density (the history
  // holds them for the same geometries: both are pushed by before_move)
  const int nw = std::min(nwave_, nuse);
  if (waves && nw >= 2 && (a != 0.0 || b != 0.0)) {
    extrapolate_waves(a, b, nw);
    waves_extrapolated_ = true;
  }
  dev_.sync();
  moved_ = true;
}

void ScfDriver::restart_density() {
  // the moved output density, without the small negative values the shift can leave, with all electrons
  const i64 n = grid_.nfft();
  const int nspin = nspin_;
  double* rin = rho_in_;
  const double* rout = rho_out_;
  const auto sum = reduce_sum<1>(dev_, nspin * n, [=] __device__(i64 i, double* acc) {
    rin[i] = rout[i] > 0.0 ? rout[i] : 0.0;
    acc[0] += rin[i];
  });
  const double dvol = grid_.basis().lattice().volume() / static_cast<double>(n);
  LDFT_REQUIRE(sum[0] > 0.0, "restart density is empty");
  const double scale = nelec_ / (sum[0] * dvol);
  parallel_for(dev_, nspin * n, [=] __device__(i64 i) { rin[i] *= scale; });
}

void ScfDriver::starting_density(const ScfOptions& opt) {
  // superposition of atomic densities, split between the spin channels by the species' starting
  // magnetisation and scaled to the electron count
  const i64 n = grid_.nfft();
  const int ng = grid_.ng(), nsp = tables_.nspecies(), nspin = nspin_;
  ArenaScope scope(dev_.arena());
  c64* g = dev_.arena().alloc<c64>(ng);
  double total = 0.0;
  for (int s = 0; s < nspin; ++s) {
    std::vector<double> w(nsp, 1.0);
    if (nspin == 2)
      for (int i = 0; i < nsp; ++i) {
        const double m = i < static_cast<int>(opt.start_mag.size()) ? opt.start_mag[i] : 0.0;
        w[i] = 0.5 * (1.0 + (s == 0 ? m : -m));
      }
    ions_.atomic_density(atoms_, w, g);
    double* r = rho_in_ + s * n;
    grid_.g_to_r(g, r);
    // atomic tables can ring slightly negative on coarse grids
    const auto sum = reduce_sum<1>(dev_, n, [=] __device__(i64 i, double* acc) {
      if (r[i] < 0.0) r[i] = 0.0;
      acc[0] += r[i];
    });
    total += sum[0];
  }
  const double dvol = grid_.basis().lattice().volume() / static_cast<double>(n);
  LDFT_REQUIRE(total > 0.0, "starting density is empty");
  const double scale = nelec_ / (total * dvol);
  double* rho = rho_in_;
  parallel_for(dev_, nspin * n, [=] __device__(i64 i) { rho[i] *= scale; });
}

void ScfDriver::seed_from_waves(const std::vector<double>& weight) {
  LDFT_REQUIRE(!have_waves_ && solver32_ && !aug_, "seeding needs a fresh mixed-precision solver without overlap");
  const int nb = davidson_.nband();
  LDFT_REQUIRE(weight.size() == static_cast<std::size_t>(ham_.nks()) * nb, "seed_from_waves: wrong number of weights");
  dev_.upload(d_weight_, weight.data(), weight.size() * sizeof(double));
  orthonormalize(dev_, solver32_->psi(), ham_.nks(), nb, ham_.basis().npw_pad(), ham_.basis().gamma_half());
  density_.build(solver32_->psi(), d_weight_, nb, rho_out_, tau_out_);
  if (hubbard_) {  // DFT+U: the Hubbard occupations of the seeded wavefunctions start the potential
    std::vector<double> ns;
    hubbard_->occupations(solver32_->psi(), d_weight_, nb, ns);
    hubbard_->symmetrize(ns);
    ns_last_ = ns;
  }
  moved_ = true;
  have_waves_ = true;
  waves_single_ = true;
  dev_.sync();
}

ScfResult ScfDriver::run(const ScfOptions& opt_in) {
  ScopedTimer total_timer(dev_, "SCF total");
  // direct minimisation (ScfOptions::direct_min) after the SCF's steps; with 2 they are only its start
  const bool direct_ok = opt_in.direct_min != 0 && !kw_ && !channels_ && !comm_ && !(aug_ && hubbard_);
  LDFT_REQUIRE(opt_in.direct_min != 2 || direct_ok,
               "direct_min = 2: not built with k-point windows or several GPUs, nor for DFT+U with ultrasoft or PAW "
               "data sets");
  ScfOptions opt = opt_in;
  if (direct_ok && opt_in.direct_min == 2) opt.max_iter = std::max(1, std::min(opt.max_iter, opt.direct_min_start));
  const i64 n = grid_.nfft();
  const int ng = grid_.ng(), nspin = nspin_;
  // (k-point windows: all k-points, not the window's the Hamiltonian stands at)
  // (several GPUs: all k-points; the solvers and the density builder hold this rank's)
  const int nk = slice_ ? slice_->nk_all : grid_.basis().nk(), nks = nspin * nk, nb = davidson_.nband();
  const std::vector<double>& kweight = slice_ ? kweight_all_ : grid_.basis().kweight();
  LDFT_REQUIRE(!kw_ || (!aug_ && !hubbard_ && !solver32_ && opt_in.restart_xl_steps >= 0),
               "k-point windows: norm-conserving data sets in double precision, without DFT+U");
  const double vol = grid_.basis().lattice().volume();
  const double dvol = vol / static_cast<double>(n);
  const int natoms = atoms_.natoms();
  ScfResult res;

  res.e_ewald = ions_.ewald(atoms_).energy;

  // After a move of the atoms the last state is the start; otherwise the atoms' densities are.
  const bool restart = moved_ && have_waves_;
  if (restart) restart_density();
  else starting_density(opt);
  moved_ = false;
  restarted_ = restart;
  if (!restart) waves_extrapolated_ = false;
  // XL-BOMD: a start from the propagated density (with a step budget in the precision restart_xl_fp32 sets)
  xl_propagated_ = restart && xl_pending_;
  if (!restart) {
    nxl_ = 0;
    xl_pending_ = xl_next_ = false;
  }
  int xl_budget = xl_propagated_ ? std::max(0, opt.restart_xl_steps) : 0;
  const int xl_fp32 = opt.restart_xl_fp32 >= 0 ? opt.restart_xl_fp32 : opt.smearing == Smearing::None ? 1 : 0;
  res.xl_propagated = xl_propagated_;
  // Precision schedule: single-precision wavefunctions while the density is far from self-consistent,
  // double precision for the rest. Convergence is only ever declared in double precision.
  bool single = solver32_ != nullptr && opt.mixed_precision;
  bool cold = false;  // the wavefunctions are this call's random start
  if (!have_waves_) {
    if (single) solver32_->randomize(opt.seed);
    else davidson_.randomize(opt.seed);
    have_waves_ = true;
    waves_single_ = single;
    cold = true;
  } else if (single && !waves_single_) {
    // (a budgeted XL-BOMD run by restart_xl_fp32: 1 its steps before the last, 2 all of them)
    const bool xl_single = xl_fp32 == 2 || (xl_fp32 == 1 && xl_budget > 1);
    if (restart && demote_ && (xl_budget == 0 ? opt.restart_fp32 : xl_single)) {
      // the atoms moved: the first steps run in single precision again
      demote_();
      waves_single_ = true;
    } else {
      single = false;  // vectors of an earlier run are already in double precision
    }
  }

  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  // the automatic mixing parameters: the Kerker filter for bulk cells with fixed occupations (MixerOptions)
  MixerOptions mix_opt = opt.mixer;
  // A meta-GGA in a cell with no material across it (a molecule) leaves single precision after its first
  // step: H2 with r2SCAN wandered at density errors of 1e-7 for 50 to 100 steps after eight single-precision
  // steps (63 steps at rtol 1e-7, 112 at 1e-9; 17 and 25 from the first step on, 15 and 22 in double
  // precision), where v_tau is large at low density. Slabs keep the schedule (H-Si(111) and LiF(001) with
  // r2SCAN: within two steps either way; 1 Dec 2026).
  bool molecule = false;
  bool slab_metal = false;  // (opt.eig_iter_slab)
  const bool mgga_cell = tau_out_ != nullptr;
  {
    const std::vector<double>& q2 = grid_.basis().rho_sphere().q2;
    const double gmin = q2.size() > 1 ? std::sqrt(q2[1]) : 1e300;
    double vacuum = 0.0;
    if (mix_opt.kerker_q0 < 0 || mix_opt.diel_eps < 0 || (mix_opt.diel_eps > 1.0 && mix_opt.diel_local < 0) ||
        (mgga_cell && single)) {
      const double* r = rho_in_;
      const double thr = mix_opt.vacuum_rho;
      const bool two = nspin == 2;
      const auto s = reduce_sum<1>(dev_, n, [=] __device__(i64 i, double* acc) {
        acc[0] += (two ? r[i] + r[n + i] : r[i]) < thr ? 1.0 : 0.0;
      });
      vacuum = s[0] / static_cast<double>(n);
    }
    // whether material spans the cell along some axis (a slab, a wire): along such an axis every lattice
    // plane of the grid holds a fair share of the electrons (at least a quarter of the mean plane's); the
    // planes far from a molecule hold next to none
    auto spans_cell = [&]() {
      std::vector<double> h(static_cast<std::size_t>(nspin) * n);
      dev_.download(h.data(), rho_in_, h.size() * sizeof(double));
      const std::array<int, 3> d = grid_.basis().fft_dims();
      std::vector<double> psum[3] = {std::vector<double>(d[0], 0.0), std::vector<double>(d[1], 0.0),
                                     std::vector<double>(d[2], 0.0)};
      double total = 0.0;
      for (int i1 = 0; i1 < d[0]; ++i1)
        for (int i2 = 0; i2 < d[1]; ++i2)
          for (int i3 = 0; i3 < d[2]; ++i3) {
            const i64 i = (static_cast<i64>(i1) * d[1] + i2) * d[2] + i3;
            const double v = nspin == 2 ? h[i] + h[n + i] : h[i];
            psum[0][i1] += v;
            psum[1][i2] += v;
            psum[2][i3] += v;
            total += v;
          }
      bool spans = false;
      for (int a = 0; a < 3; ++a)
        spans = spans || *std::min_element(psum[a].begin(), psum[a].end()) >= 0.25 * total / d[a];
      return spans;
    };
    const bool vac = vacuum >= mix_opt.vacuum_fraction;
    const bool diel_test = mix_opt.diel_eps < 0 && vac && opt.smearing == Smearing::None && gmin < mix_opt.kerker_gmin;
    // (the density is read on the host: only where the answer is used)
    const bool spans = vac && (diel_test || (mgga_cell && single)) ? spans_cell() : true;
    molecule = vac && !spans;
    slab_metal = opt.eig_iter_slab > 0 && vac && opt.smearing != Smearing::None &&
                 ((diel_test || (mgga_cell && single)) ? spans : spans_cell());
    // the automatic dielectric model wants material that spans the cell along some axis: an isolated
    // molecule has no long waves inside it to screen, and the solve costs it some 20% (water)
    if (diel_test && !spans) mix_opt.diel_eps = 0.0;
    mix_opt = resolve_mixer(mix_opt, gmin, opt.smearing == Smearing::None, vacuum);
  }
  // the automatic dielectric model takes its permittivity from each step's band gap
  const bool diel_auto = opt.mixer.diel_eps < 0 && mix_opt.diel_eps > 1.0;
  double step_gap = 0.0;
  // the becsum is mixed, not measured (QE's rho_ddot); with DFT+U the Hubbard occupations are, and come first
  if (paw_ && hubbard_) mix_opt.aux_measured = static_cast<long>(hubbard_->size());
  else if (paw_) mix_opt.aux_weight = 0.0;
  res.mix_kerker_q0 = mix_opt.kerker_q0;
  res.mix_alpha = mix_opt.alpha;
  res.mix_diel_local = mix_opt.diel_eps > 1.0 ? mix_opt.diel_local : -1;
  res.mix_diel_eps = mix_opt.diel_eps > 1.0 ? mix_opt.diel_eps : 0.0;
  // meta-GGA: tau rides along with the density's Anderson coefficients (opt.mix_tau; blueprint, Track 4).
  // Taken whole from the output wavefunctions instead, a step's potential pairs the mixed density with the
  // last output's tau, which overshoots where the d states move: AFM-II FeO with r2SCAN oscillated with
  // period two and did not converge in 300 steps (PBE: 28); mixed, 27 steps (31 in mixed precision). The
  // other r2SCAN cells of the tests are within a step either way but H2 in a 10 Bohr box at tight
  // tolerances in mixed precision (23 -> 36; in double 44 -> 42). Measuring tau's residual in the mixer's
  // inner products as well (weights 0.1 to 10 against the density's coefficients) gained nothing.
  const bool mix_tau = tau_out_ != nullptr && opt.mix_tau != 0;
  Mixer mixer(dev_, grid_.basis(), nspin, mix_opt, mix_tau ? static_cast<i64>(nspin) * n : 0);
  if (potential_.coulomb_2d()) mixer.set_coulomb_2d(potential_.coulomb_2d()->f2d());
  // the dielectric model's localisation, from each step's input density
  double* diel_l = mix_opt.diel_eps > 1.0 && mix_opt.diel_local == 1 ? ar.alloc<double>(n) : nullptr;
  if (diel_l) mixer.set_dielectric(&grid_, diel_l);
  c64* x_in = ar.alloc<c64>(static_cast<i64>(nspin) * ng);
  c64* x_out = ar.alloc<c64>(static_cast<i64>(nspin) * ng);
  double* tmp = ar.alloc<double>(2 * n);
  double *rho_in = rho_in_, *rho_out = rho_out_, *veff = veff_;
  const bool mgga = tau_out_ != nullptr;
  // a solve's H X made in single precision (EigenOptions::single_refresh): its eigenvalues are 1e-7 |H x|
  // off, so the band energy is taken from the wavefunctions instead (Hamiltonian::kinetic_nonlocal_energy)
  bool hx_single = false;
  const bool slow_fp64 = dev_.fp64_ratio() <= 0 || dev_.fp64_ratio() > 4;
  double *tau_in = tau_in_, *tau_out = tau_out_, *vtau = vtau_;
  c64* x_tau = mgga ? ar.alloc<c64>(static_cast<i64>(nspin) * ng) : nullptr;
  bool have_tau = false;  // tau_in holds the kinetic energy density of wavefunctions
  if (restart && mgga) {
    dev_.copy(tau_in, tau_out, static_cast<std::size_t>(nspin) * n * sizeof(double));
    have_tau = true;
  }
  // LDOS preconditioning of the mixing: the local density of states at the Fermi level, every step
  bool ldos = opt.mixer.ldos == 1;
  if (opt.mixer.ldos < 0) {
    // automatic: only cells with long wavelengths can slosh (the sphere is sorted: entry 1 is the shortest G)
    const std::vector<double>& q2 = grid_.basis().rho_sphere().q2;
    ldos = q2.size() > 1 && std::sqrt(q2[1]) < opt.mixer.ldos_gmin;
  }
  ldos = ldos && opt.smearing != Smearing::None;
  double* ldos_spin = ldos ? ar.alloc<double>(static_cast<i64>(nspin) * n) : nullptr;
  double* d_wdos = ldos && !kw_ ? ar.alloc<double>(static_cast<i64>(nspin) * grid_.basis().nk() * nb) : nullptr;
  std::vector<double> wdos(ldos ? static_cast<std::size_t>(nks) * nb : 0);
  // DFT+U: the occupations the Hubbard potential is made from, and those of the output wavefunctions
  std::vector<double> ns_in, ns_out;
  if (hubbard_) {
    ns_in = hubbard_->starting_occupations(opt.start_mag);
    if (restart && ns_last_.size() == ns_in.size()) ns_in = ns_last_;
  }
  // PAW: the becsum the one-centre D1 is made from (mixed with the density), D1 itself, and the
  // symmetrised becsum of the output wavefunctions with its one-centre energy
  std::vector<double> pb_in, pb_out, pd1;
  PawEnergy pe_in, pe_out;
  double d1_in = 0.0, paw_part = 0.0;  // D1(B_in) . B_in; the PAW part of the step's energy
  bool d1_single = false;              // pd1 (and pe_in) were evaluated in single precision
  if (paw_) {
    pb_in = paw_->starting_becsum(opt.start_mag);
    if (restart && paw_out_.size() == pb_in.size()) pb_in = paw_out_;
  }

  // (charge, magnetisation) on the sphere from spin densities on the grid, and back
  auto to_components = [&](const double* rho, c64* x) {
    if (nspin == 1) {
      grid_.r_to_g(rho, x);
      return;
    }
    parallel_for(dev_, n, [=] __device__(i64 i) {
      tmp[i] = rho[i] + rho[n + i];
      tmp[n + i] = rho[i] - rho[n + i];
    });
    grid_.r_to_g(tmp, x);
    grid_.r_to_g(tmp + n, x + ng);
  };
  auto from_components = [&](const c64* x, double* rho) {
    if (nspin == 1) {
      grid_.g_to_r(x, rho);
      return;
    }
    grid_.g_to_r(x, tmp);
    grid_.g_to_r(x + ng, tmp + n);
    parallel_for(dev_, n, [=] __device__(i64 i) {
      rho[i] = 0.5 * (tmp[i] + tmp[n + i]);
      rho[n + i] = 0.5 * (tmp[i] - tmp[n + i]);
    });
  };

  const double g = 2.0 / nspin;
  // convergence weights of the eigensolver: the bands' occupations (relative), once they are known
  int nconv = std::min(nb, static_cast<int>(std::ceil(nelec_ / 2.0)) + 1);
  std::vector<double> eig_weight;
  bool fractional = false;  // ... and whether any of them is partly filled (ScfOptions::precond)
  if (restart && last_eig_weight_.size() == static_cast<std::size_t>(nks) * nb) {
    // after a move the last geometry's occupations are the best guess for the first solve
    eig_weight = last_eig_weight_;
    fractional = last_fractional_;
    nconv = last_nconv_;
  }
  // (a restart begins near self-consistency: its first eigensolve is asked for more than a cold start's)
  // (a propagated start with a step budget is near self-consistency: its first solve is asked for 1e-5, its
  // density error being of the order of 1e-4)
  double e_prev = 0.0, rho_err = restart ? (xl_budget > 0 ? 1e-4 : 1e-2) : 1.0, rho_err_prev = 1.0, rho_err_prev2 = 1.0;
  std::vector<double> weights(static_cast<std::size_t>(nks) * nb);
  std::vector<double> eig_weight_own, eps_all;  // (several GPUs: this rank's convergence weights; all eigenvalues)
  const i64 napply0 = ham_.napply();
  ham_.set_graphs(opt.cuda_graphs != 0);
  const i64 replays0 = ham_.graph_replays();

  bool repeat = false;  // this step repeats the last one at the same potential (eig_noise_ratio)
  double stall_best = 1e300;  // ScfOptions::mix_stall_reset
  int stall_since = 0;
  int repeats = 0;      // ... and how many such steps came in a row
  // A predictor only, never on a restart, a fixed-budget trajectory, a
  // generalized eigenproblem or a graph that could replay it in the tail.
  bool predict = false;
  const char* compact = std::getenv("LOUPDFT_PW_COMPACT_RITZ");
  const bool compact_ritz = cold && single && !restart && !xl_budget && !opt.cuda_graphs && !hubbard_ &&
                            !ham_.has_overlap() && ham_.basis().gamma_half() && nk == 1 && nspin == 1 &&
                            opt.smearing == Smearing::None && opt.shrink == 1 &&
                            (compact && *compact ? *compact == '1' : nb >= 128);
#if !defined(LDFT_HIP)
  const char* tc = std::getenv("LOUPDFT_PW_TF32");
  // Narrow band panels save too little to pay for even one extra
  // iteration. Decide identically on every rank, including uneven
  // band/k-point splits: minimum panel width and global k-point count.
  const int width = ham_.band_split() ? nb / ham_.band_split()->size() : nb;
  const bool large = width >= 256 || (width >= 128 && nk >= 4);
  predict = large && cold && single && !restart && !xl_budget && !ham_.has_overlap() && !hubbard_ && !opt.cuda_graphs &&
            nspin == 1 && opt.smearing == Smearing::None && dev_.compute_capability() >= 80 &&
            (!tc || *tc != '0');
#endif
  for (int it = 1; it <= opt.max_iter; ++it) {
    if (!repeat) {
      potential_.compute(rho_in, veff, have_tau ? tau_in : nullptr, vtau);
      if (channels_) channels_->set_potential(veff);
      else ham_.set_potential(veff, vtau);
      if (hubbard_) hubbard_->set_potential(ns_in);
      if (aug_) {
        // D_ij = D0_ij + int V_eff Q_ij with the input potential
        aug_->screened_d(veff, dmat_);
        if (paw_) {
          // (in single precision for a single-precision solve, where the device's double precision is slow;
          // a repeated step that leaves single precision takes it again in double, below)
          d1_single = single && paw_->single_ok();
          ScopedTimer paw_timer(dev_, d1_single ? "PAW one-centre energy and D1 (single)" : "PAW one-centre energy and D1");
          pe_in = paw_->evaluate(pb_in, &pd1, d1_single);
          paw_->symmetrize(pd1);
          d1_in = paw_->dot(pd1, pb_in);
          for (std::size_t i = 0; i < dmat_.size(); ++i) dmat_[i] += pd1[i];
        }
        nonlocal_->set_dmat(dmat_);
      }
    }

    // the starting guess needs the first Hamiltonian (its Ritz step applies it)
    if (it == 1 && cold && single && opt.start_guess != 0)
      res.start_guess = static_cast<int>(start_guess(dev_, ham_, atoms_, tables_, nb, opt.seed,
                                                     static_cast<StartGuess>(opt.start_guess), solver32_->psi()));
    EigenOptions dopt;
    dopt.nconv = nconv;
    if (!eig_weight.empty()) dopt.weights = &eig_weight;
    if (slice_ && !eig_weight.empty()) {
      eig_weight_own = own_channels(eig_weight, nb);
      dopt.weights = &eig_weight_own;
    }
    dopt.comm = comm_;
    const bool dblock = opt.precond == 1 && opt.precond_dblock && opt.smearing != Smearing::None;
    if (opt.precond == 2 || dblock || (opt.precond == 1 && !eig_weight.empty() && !fractional))
      dopt.precond_eta = opt.precond_eta;
    // RMM-DIIS for a budget's single-precision steps (restart_xl_rmm): only before a last step in double
    // precision (restart_xl_fp32 = 1) and from extrapolated wavefunctions. It needs a start near the
    // eigenvectors, and it lets the empty bands drift, which that step's LOBPCG then searches along as well
    // (no shrink). Si64 NVE, 2 fs: with two LOBPCG iterations in the last step and the shrink, the residual
    // went 2e-5 -> 1e-4 over 450 frames, +15 meV/atom/ps (flat at 1e-5 without the shrink); in every step of
    // restart_xl_fp32 = 2, whose wavefunctions are not extrapolated, it heated to 5700 K. Opt-in: with
    // these guards SiO2 at 1160 K still drifted +22.8 meV/atom/ps (LOBPCG +0.9).
    const bool rmm_budget =
        xl_budget > 0 && xl_fp32 == 1 && opt.restart_xl_rmm > 0 && waves_extrapolated_ && !ham_.has_overlap();
    dopt.shrink = !eig_weight.empty() && !fractional && (opt.shrink == 2 || (opt.shrink == 1 && !single && !rmm_budget));
    // Keep the predictor and the entire loose phase unchanged: narrowing
    // them on Si216 cost two SCF iterations on a pair of A100s.
    dopt.compact_ritz = compact_ritz && dopt.shrink && !repeat;
    const int eig_iter = xl_budget > 0 && opt.restart_xl_eig > 0 ? opt.restart_xl_eig
                         : slab_metal                             ? std::max(opt.eig_iter, opt.eig_iter_slab)
                                                                  : opt.eig_iter;
    res.eig_iter_used = eig_iter;
    dopt.max_iter = it == 1 ? 2 * eig_iter : eig_iter;
    if (xl_budget > 1 && it == xl_budget && opt.restart_xl_eig_last > 0) dopt.max_iter = opt.restart_xl_eig_last;
    dopt.tol = it == 1 && !restart ? 1e-2 : std::min(1e-2, std::max(opt.eig_tol_floor, opt.eig_tol_factor * rho_err));
    if (single)
      dopt.tol = std::max({dopt.tol, opt.fp32_eig_floor, opt.fp32_eig_floor_per_ecut * ham_.basis().ecut()});
    if (single && rmm_budget && it < xl_budget) dopt.rmm = opt.restart_xl_rmm;
    // a budget's double-precision steps: H X of the moved wavefunctions in single precision where double is
    // slow (norm-conserving, no meta-GGA or Hubbard term: kinetic_nonlocal_energy covers the band energy)
    dopt.single_refresh = xl_budget > 0 && !single && !mgga && !hubbard_ && !ham_.has_overlap() &&
                          (opt.restart_xl_h_fp32 > 0 || (opt.restart_xl_h_fp32 < 0 && slow_fp64));
    if (dopt.single_refresh) hx_single = true;
    auto eig_solve = [&] {
      EigenResult r;
      if (predict && single && it <= 3 && dopt.tol >= 1e-3) {
        ScopedTimer timer(dev_, "SCF: TF32 predictor");
        Device::Predictor guard(dev_);
        r = solver32_->solve(dopt);
      } else {
        r = single ? solver32_->solve(dopt) : davidson_.solve(dopt);
      }
      if (comm_) {
        double status[] = {r.max_residual, static_cast<double>(r.iterations), r.converged ? 0.0 : 1.0};
        comm_->allreduce(status, 3, Comm::Op::Max);
        r.max_residual = status[0];
        r.iterations = static_cast<int>(status[1]);
        r.converged = status[2] == 0;
      }
      if (r.max_residual > 0.1) predict = false;
      return r;
    };
    EigenResult dres = eig_solve();
    // The first density is not built from wavefunctions with a residual above 0.1 (ten times what the first
    // solve is asked for; a random start ends near 5e-3). A start far from the eigenvectors does that:
    // low plane waves for a molecule in a box ended the first solve at 0.3, and the SCF built on that
    // density stayed 13 mHa above the ground state without converging.
    for (int more = 0; it == 1 && cold && more < 6 && dres.max_residual > 0.1; ++more)
      dres = eig_solve();
    const std::vector<double>& eps_own = single ? solver32_->eigenvalues() : davidson_.eigenvalues();
    if (slice_) eps_all = gather_channels(eps_own, nb);
    const std::vector<double>& eps = slice_ ? eps_all : eps_own;

    const Occupations occ =
        compute_occupations(eps, kweight, nspin, nb, nelec_, opt.smearing, opt.width, opt.fixed_moment);
    int top = 0;
    eig_weight.assign(static_cast<std::size_t>(nks) * nb, 0.0);
    fractional = false;
    for (int ks = 0; ks < nks; ++ks)
      for (int b = 0; b < nb; ++b) {
        weights[static_cast<std::size_t>(ks) * nb + b] = kweight[ks % nk] * occ.occ[ks * nb + b];
        // a band enters the density with its occupation: its residual counts in that proportion
        const double filled = std::min(1.0, std::fabs(occ.occ[ks * nb + b]) / g);
        eig_weight[static_cast<std::size_t>(ks) * nb + b] = filled;
        fractional = fractional || (filled > 1e-3 && filled < 1.0 - 1e-3);
        if (occ.occ[ks * nb + b] > 1e-9 * g) top = std::max(top, b + 1);
      }
    nconv = top;
    if (diel_auto) {
      // fixed occupations: the lowest empty band's eigenvalue less the highest filled one's, per spin (with
      // a fixed moment the spins fill to their own levels), the smaller of the two
      double vbm[2] = {-1e300, -1e300}, cbm[2] = {1e300, 1e300};
      for (int ks = 0; ks < nks; ++ks)
        for (int b = 0; b < nb; ++b) {
          const double e = eps[static_cast<std::size_t>(ks) * nb + b];
          const int sp = ks / nk;
          if (occ.occ[ks * nb + b] > 0.5 * g) vbm[sp] = std::max(vbm[sp], e);
          else cbm[sp] = std::min(cbm[sp], e);
        }
      step_gap = 0.0;
      bool any = false;
      for (int sp = 0; sp < nspin; ++sp)
        if (cbm[sp] < 1e299 && vbm[sp] > -1e299) {
          step_gap = any ? std::min(step_gap, cbm[sp] - vbm[sp]) : cbm[sp] - vbm[sp];
          any = true;
        }
    }
    last_eig_weight_ = eig_weight;
    last_fractional_ = fractional;
    last_nconv_ = top;
    res.top_occupation = 0.0;
    for (int ks = 0; ks < nks; ++ks)  // Methfessel-Paxton tails are negative: the size counts
      res.top_occupation = std::max(res.top_occupation, std::fabs(occ.occ[ks * nb + nb - 1]) / g);
    // Stage both sets before loading orbitals: streamed density, LDOS and +U share the same pass.
    auto stage_weights = [&](double* dst, const std::vector<double>& src) {
      if (kw_) return;  // KWindows stages each window itself
      if (slice_) {
        const std::vector<double> own = own_channels(src, nb);
        dev_.upload(dst, own.data(), own.size() * sizeof(double));
      } else {
        dev_.upload(dst, src.data(), src.size() * sizeof(double));
      }
    };
    stage_weights(d_weight_, weights);
    if (ldos) {
      for (int ks = 0; ks < nks; ++ks)
        for (int b = 0; b < nb; ++b)
          wdos[static_cast<std::size_t>(ks) * nb + b] = kweight[ks % nk] * occ.dos_weight[ks * nb + b];
      stage_weights(d_wdos, wdos);
    }
    // bands whose weight is exactly zero in every channel add nothing to the density (the empty bands of
    // an insulator; a smearing's small signed weights are not zero and stay)
    int nused = 0;
    for (int ks = 0; ks < nks; ++ks)
      for (int b = nused; b < nb; ++b)
        if (weights[static_cast<std::size_t>(ks) * nb + b] != 0.0) nused = b + 1;
    if (channels_) channels_->build_density(d_weight_, rho_out, d_wdos, ldos_spin, ns_out);
    else if (kw_) kw_->build_density(weights, rho_out, tau_out);
    else if (single) density_.build(solver32_->psi(), d_weight_, nb, rho_out, tau_out, nused);
    else density_.build(davidson_.psi(), d_weight_, nb, rho_out, tau_out, nused);
    if (comm_) {  // (the group's sum over all k-points)
      comm_->allreduce_device(rho_out, static_cast<i64>(nspin) * n);
      if (tau_out) comm_->allreduce_device(tau_out, static_cast<i64>(nspin) * n);
    }
    if (aug_) {
      if (single) aug_->becsum(solver32_->psi(), d_weight_, nb, bec_);
      else aug_->becsum(davidson_.psi(), d_weight_, nb, bec_);
      if (slice_) comm_->allreduce(bec_);  // (band split: every rank's becsum is whole)
      aug_->add_density(bec_, rho_out);
      res.aug_charge = aug_->charge(bec_);
      if (paw_) {
        pb_out = bec_;
        paw_->symmetrize(pb_out);  // (the irreducible k-points' becsum completed by the operations)
        if (opt.paw_step_energy) {
          ScopedTimer paw_timer(dev_, "PAW one-centre energy");
          pe_out = paw_->evaluate(pb_out, nullptr);
        }
      }
    }
    if (ldos) {
      if (kw_) kw_->build_density(wdos, ldos_spin, nullptr);
      else if (single) density_.build(solver32_->psi(), d_wdos, nb, ldos_spin);
      else if (!channels_) density_.build(davidson_.psi(), d_wdos, nb, ldos_spin);
      if (comm_) comm_->allreduce_device(ldos_spin, static_cast<i64>(nspin) * n);
      if (nspin == 2) parallel_for(dev_, n, [=] __device__(i64 r) { ldos_spin[r] += ldos_spin[n + r]; });
      if (opt.mixer.ldos_model == 2) {
        const auto tot = reduce_sum<1>(dev_, n, [=] __device__(i64 r, double* acc) { acc[0] += ldos_spin[r]; });
        const double mean = tot[0] / static_cast<double>(n);
        parallel_for(dev_, n, [=] __device__(i64 r) { ldos_spin[r] = mean; });
      }
      mixer.set_ldos(&grid_, ldos_spin);
    }
    double e_u = 0.0, vu_n = 0.0, ns_err = 0.0;
    if (hubbard_) {
      if (single) hubbard_->occupations(solver32_->psi(), d_weight_, nb, ns_out);
      else if (!channels_) hubbard_->occupations(davidson_.psi(), d_weight_, nb, ns_out);
      if (slice_) comm_->allreduce(ns_out);
      hubbard_->symmetrize(ns_out);
      e_u = hubbard_->energy(ns_out);
      vu_n = hubbard_->potential_dot(ns_in, ns_out);
      for (std::size_t i = 0; i < ns_out.size(); ++i) ns_err = std::max(ns_err, std::fabs(ns_out[i] - ns_in[i]));
    }
    const bool symmetrize = symmetrizer_ && !symmetrizer_->trivial();
    if (symmetrize) {
      // the density of the irreducible k-points is completed by the crystal's operations
      to_components(rho_out, x_out);
      symmetrizer_->apply(x_out, nspin);
      from_components(x_out, rho_out);
      if (mgga) {
        to_components(tau_out, x_tau);
        symmetrizer_->apply(x_tau, nspin);
        from_components(x_tau, tau_out);
      }
    }

    // (with tau mixed: its own residual, relative, for the convergence test)
    const bool tau_mixed = mix_tau && have_tau;
    auto sums = reduce_sum<5>(dev_, nspin * n, [=] __device__(i64 i, double* acc) {
      acc[0] += veff[i] * rho_out[i];
      acc[1] += fabs(rho_out[i] - rho_in[i]);
      if (mgga) acc[2] += vtau[i] * tau_out[i];
      if (tau_mixed) {
        acc[3] += fabs(tau_out[i] - tau_in[i]);
        acc[4] += tau_out[i];
      }
    });
    // (several GPUs: rank 0's, so that every rank takes the same branches below even where GPUs of different
    // models round the replicated fields differently)
    if (comm_) comm_->broadcast(sums.data(), sizeof(sums));
    const double vin_rho_out = (sums[0] + sums[2]) * dvol;
    rho_err_prev2 = rho_err_prev;
    rho_err_prev = rho_err;
    rho_err = sums[1] * dvol / nelec_;
    const double tau_err = tau_mixed && sums[4] > 0.0 ? sums[3] / sums[4] : 0.0;
    // The single-precision steps before the last of an XL-BOMD budget: nothing reads their energy (no
    // convergence test, the state accepted is the last step's), so the output density's Hartree, local and
    // XC terms are not evaluated (2.2 ms a step on Si64; the energy NaN in the history). A start that goes
    // astray (restart_xl_reset, below) converges instead and has them.
    const bool astray = it == 1 && xl_propagated_ && opt.restart_xl_reset > 0.0 && rho_err > opt.restart_xl_reset;
    const bool no_energy = xl_budget > 0 && single && it < xl_budget && it < opt.max_iter && !astray;
    const PotentialEnergies en = no_energy ? PotentialEnergies{} : potential_.energies(rho_out, tau_out);

    res.e_band = occ.band_energy;
    res.e_hartree = en.hartree;
    res.e_xc = en.xc;
    res.e_local = en.local;
    res.e_dipole = en.dipole;
    res.e_one = occ.band_energy - vin_rho_out - vu_n + en.local;
    // After a single-precision H X: sum w eps = <T + V_nl> + int veff rho_out for the output density of the
    // same vectors and weights, from the wavefunctions. For the state a budget accepts (its last step, or a
    // step that converges, below); the steps before keep the eigenvalues' sum (one projection less a step:
    // Li54, whose steps are all in double precision, 0.299 -> 0.279 s a frame).
    const bool exact_band = hx_single && !single && !no_energy;
    auto band_from_waves = [&] {
      const double kn = ham_.kinetic_nonlocal_energy(davidson_.psi(), d_weight_, nb);
      return (slice_ ? comm_->allreduce(kn) : kn) + en.local;
    };
    if (exact_band && (xl_budget == 0 || it >= xl_budget)) res.e_one = band_from_waves();
    res.smearing_term = occ.smearing_term;
    res.e_hubbard = e_u;
    res.hubbard_err = ns_err;
    res.hubbard_ns = ns_out;
    res.energy = res.e_one + en.hartree + en.xc + en.dipole + en.environment + res.e_ewald + occ.smearing_term + e_u;
    if (paw_) {
      // the band energy holds sum D1(B_in) B_out: replaced by E_PAW(B_out) (QE's deband and epaw). Between
      // the steps (paw_step_energy = 0) E_PAW(B_out) is taken to first order from the input's evaluation,
      // E_PAW(B_in) + D1(B_in) (B_out - B_in), as in QE's iterations; the last step's exactly (below)
      const double dc = paw_->dot(pd1, pb_out);
      res.e_one -= dc;
      if (opt.paw_step_energy) {
        paw_part = pe_out.total - dc;
        res.e_paw = pe_out.total;
        res.paw = pe_out;
      } else {
        paw_part = pe_in.total - d1_in;
        res.e_paw = pe_in.total + dc - d1_in;
        res.paw = pe_in;
      }
      res.energy += paw_part;
    }
    if (no_energy) res.energy = res.e_hartree = res.e_xc = res.e_local = res.e_dipole = res.e_one = std::nan("");
    res.fermi = occ.fermi;
    res.fermi_spin = occ.fermi_spin;
    res.rho_err = rho_err;
    res.tau_err = tau_err;
    if (it == 1) res.rho_err_first = rho_err;
    if (astray) {
      // the propagated start is far off: this geometry converges, and the history starts from its density
      xl_budget = 0;
      res.xl_reset = true;
    }
    res.de = it > 1 ? res.energy - e_prev : 0.0;
    res.eig_residual = dres.max_residual;
    res.iterations = it;
    res.eigenvalues = eps;
    res.occupations = occ.occ;
    res.energy_history.push_back(res.energy);
    if (single) ++res.fp32_iterations;
    if (nspin == 2) {
      const auto ms = reduce_sum<2>(dev_, n, [=] __device__(i64 i, double* acc) {
        acc[0] += rho_out[i] - rho_out[n + i];
        acc[1] += fabs(rho_out[i] - rho_out[n + i]);
      });
      res.magnetization = ms[0] * dvol;
      res.abs_magnetization = ms[1] * dvol;
    }
    if (opt.verbose) {
      std::printf("scf %3d  F = %.12f  dE = %9.2e  drho = %8.2e  eig = %8.2e (%d it)  nconv = %d  %s", it, res.energy,
                  res.de, rho_err, dres.max_residual, dres.iterations, nconv, single ? "single" : "double");
      if (tau_mixed) std::printf("  dtau = %8.2e", tau_err);
      std::printf("\n");
    }

    // The energy is second order in the eigenvector error, the density and the forces first order: the
    // residual must come down with the density tolerance, not only with the energy tolerance.
    const double eig_needed = std::max(opt.eig_tol_floor, std::min(0.1 * std::sqrt(opt.etol), opt.rtol));
    if (!single && it > 1 && std::fabs(res.de) < opt.etol * natoms && rho_err < opt.rtol &&
        ns_err < 10.0 * opt.rtol && tau_err < 10.0 * opt.rtol && dres.max_residual < eig_needed) {
      if (exact_band && xl_budget > 0 && it < xl_budget) {  // (a budget's step before the last converged)
        const double e1 = band_from_waves();
        res.energy += e1 - res.e_one;
        res.e_one = e1;
        res.energy_history.back() = res.energy;
      }
      res.converged = true;
      break;
    }
    // XL-BOMD with a step budget: the last step is still mixed (below), and the mixed density, the SCF's
    // preconditioned estimate, is what the propagation takes; the state is that of this step's solve
    const bool xl_stop = xl_budget > 0 && it >= xl_budget && (!single || xl_fp32 == 2);
    e_prev = res.energy;

    // the density error is the eigenvectors': solve further at this potential before anything is mixed
    // (in single precision also a density error within reach of that precision's residual floor: 1.0e-5
    // after a restart of a silicon cell, where the same step in double precision gives the true 8e-6 and
    // the mixed noise cost six steps)
    // A repeated step is solved in double precision: a density error below the eigenvectors' noise is
    // where single precision has done its part, and its solver cannot be relied on there (spin-polarised
    // Fe on 27 k-points: one solve whose residual rose from 3e-4 to 1.4e-3 was repeated in single
    // precision at the same potential, rose further, and never left the loop). No more than three such
    // steps in a row: after that the step is mixed as it is.
    repeat = opt.eig_noise_ratio > 0.0 && it < opt.max_iter && repeats < 3 && xl_budget == 0 &&
             dres.max_residual > opt.eig_tol_floor &&
             (dres.max_residual > opt.eig_noise_ratio * rho_err || (single && rho_err < 1.5 * opt.fp32_eig_floor));
    if (repeat) {
      ++res.repeated_steps;
      ++repeats;
      if (single) {
        promote_();
        single = false;
        waves_single_ = false;
        if (opt.fp32_mix_reset == 2 || (opt.fp32_mix_reset == 3 && opt.smearing == Smearing::None)) mixer.reset(true);
        if (d1_single) {
          // the double-precision solve at this potential takes the one-centre D1 in double precision
          ScopedTimer paw_timer(dev_, "PAW one-centre energy and D1");
          for (std::size_t i = 0; i < dmat_.size(); ++i) dmat_[i] -= pd1[i];
          pe_in = paw_->evaluate(pb_in, &pd1);
          paw_->symmetrize(pd1);
          d1_in = paw_->dot(pd1, pb_in);
          for (std::size_t i = 0; i < dmat_.size(); ++i) dmat_[i] += pd1[i];
          nonlocal_->set_dmat(dmat_);
          d1_single = false;
        }
      }
      continue;
    }
    repeats = 0;
    if (!single && opt.mix_stall_reset > 0) {
      if (rho_err < 0.7 * stall_best) {
        stall_best = rho_err;
        stall_since = it;
      } else if (it - stall_since >= opt.mix_stall_reset) {
        mixer.reset(false);
        stall_best = rho_err;
        stall_since = it;
        ++res.mix_resets;
      }
    }

    to_components(rho_in, x_in);
    if (!symmetrize) to_components(rho_out, x_out);
    {
      ScopedTimer mix_timer(dev_, "mixing");
      if (diel_auto) {
        mixer.set_diel_eps(diel_eps_from_gap(mix_opt, step_gap));
        res.mix_diel_eps = mixer.diel_eps();
      }
      if (mix_tau) {
        // before the first wavefunctions' tau (a cold start's first potential has none) tau starts from this
        // step's output, its residual zero
        if (!have_tau) dev_.copy(tau_in, tau_out, static_cast<std::size_t>(nspin) * n * sizeof(double));
        mixer.set_passenger(tau_in, tau_out, tau_in);
      }
      if (diel_l) {
        const double* r = rho_in;
        const double r0 = mix_opt.diel_rho0;
        const bool two = nspin == 2;
        parallel_for(dev_, n, [=] __device__(i64 i) {
          const double t = fmax(two ? r[i] + r[n + i] : r[i], 0.0);
          diel_l[i] = t / (t + r0);
        });
      }
      if (hubbard_ && paw_) {
        // one auxiliary vector: the occupations, then the becsum
        std::vector<double> a_in(ns_in), a_out(ns_out);
        a_in.insert(a_in.end(), pb_in.begin(), pb_in.end());
        a_out.insert(a_out.end(), pb_out.begin(), pb_out.end());
        mixer.mix(x_in, x_out, x_in, &a_in, &a_out, &a_in);
        std::copy(a_in.begin(), a_in.begin() + ns_in.size(), ns_in.begin());
        std::copy(a_in.begin() + ns_in.size(), a_in.end(), pb_in.begin());
      } else if (hubbard_) {
        mixer.mix(x_in, x_out, x_in, &ns_in, &ns_out, &ns_in);
      } else if (paw_) {
        mixer.mix(x_in, x_out, x_in, &pb_in, &pb_out, &pb_in);
      } else {
        mixer.mix(x_in, x_out, x_in);
      }
    }
    if (opt.verbose && ldos) {
      double dos = 0.0;
      for (double v : wdos) dos += v;
      std::printf("         LDOS preconditioner: %d GMRES iterations (residual %.1e), density of states at the Fermi "
                  "level %.3f / Ha\n", mixer.last_solve_iterations(), mixer.last_solve_residual(), dos);
    } else if (opt.verbose && diel_l) {
      std::printf("         dielectric preconditioner: %d GMRES iterations (residual %.1e)\n", mixer.last_solve_iterations(),
                  mixer.last_solve_residual());
    }
    from_components(x_in, rho_in);
    if (mgga) {
      if (!mix_tau) dev_.copy(tau_in, tau_out, static_cast<std::size_t>(nspin) * n * sizeof(double));
      have_tau = true;
    }
    if (xl_stop) {
      res.xl_accepted = true;
      break;
    }

    if (single) {
      // leave single precision once the density error is in the range of its rounding, or when it
      // stops improving there
      const bool stalled = it >= 4 && rho_err > 0.7 * rho_err_prev2;
      // A budgeted XL-BOMD run in single precision (restart_xl_fp32) keeps its fixed schedule: 1 the last
      // step in double precision, 2 none. Its propagated start is already below fp32_until (Si2: 4e-5 after
      // the first step), which would otherwise leave single precision after one step.
      const bool xl_fixed = xl_budget > 0 && xl_fp32 > 0;
      const bool leave = xl_fixed ? xl_fp32 == 1 && it + 1 >= xl_budget
                                  : rho_err < opt.fp32_until || stalled || (molecule && mgga_cell);
      if (leave || it == opt.max_iter) {
        promote_();
        single = false;
        waves_single_ = false;
        const bool noisy = stalled && rho_err >= opt.fp32_until;
        if (opt.fp32_mix_reset == 2 || (opt.fp32_mix_reset == 1 && noisy) ||
            (opt.fp32_mix_reset == 3 && noisy && opt.smearing == Smearing::None))
          mixer.reset(true);
      }
    }
  }
  if (single) {
    promote_();
    waves_single_ = false;
  }
  bool direct_ran = false;  // (its PAW energy is exact already)
  bool direct_called = false;
  if (direct_ok && !res.converged && xl_budget == 0 && !res.xl_accepted) {
    if (opt_in.smearing == Smearing::None && !aug_) {
      direct_minimize(opt_in, res);
    } else {
      direct_minimize_ensemble(opt_in, res, pb_out);
      direct_ran = paw_ != nullptr;
    }
    direct_called = true;
    if (hubbard_) ns_out = res.hubbard_ns;
  }
  if (paw_ && !opt.paw_step_energy && !pb_out.empty() && !direct_ran) {
    // the last output becsum's E_PAW exactly in place of its first-order value (QE: PAW_potential of the
    // output becsum once converged)
    ScopedTimer paw_timer(dev_, "PAW one-centre energy");
    pe_out = paw_->evaluate(pb_out, nullptr);
    const double corr = pe_out.total - paw_->dot(pd1, pb_out) - paw_part;
    res.energy += corr;
    if (!res.energy_history.empty()) res.energy_history.back() += corr;
    res.e_paw = pe_out.total;
    res.paw = pe_out;
  }
  // The streamed residual and forces use the same derivative of E_U at the output occupations.
  if (channels_ && hubbard_) hubbard_->set_potential(ns_out);
  if (opt.final_residual && res.converged && xl_budget == 0 && !res.xl_accepted && !kw_) {
    if (channels_) {
      ArenaScope check_scope(ar);
      double* out = ar.alloc<double>(static_cast<i64>(nspin) * n);
      potential_.compute(rho_out_, out);
      std::tie(res.final_residual, res.final_orthonormality) =
          channels_->output_residual(slice_ ? own_channels(res.occupations, nb) : res.occupations, out);
    } else {
      std::tie(res.final_residual, res.final_orthonormality) =
          output_residual(slice_ ? own_channels(res.occupations, nb) : res.occupations, pb_out, ns_out);
    }
    if (comm_) {
      double errors[] = {res.final_residual, res.final_orthonormality};
      comm_->allreduce(errors, 2, Comm::Op::Max);
      res.final_residual = errors[0];
      res.final_orthonormality = errors[1];
    }
  }
  res.h_applications = ham_.napply() - napply0;
  res.graph_replays = ham_.graph_replays() - replays0;
  if (comm_) {
    i64 counts[] = {res.h_applications, res.graph_replays};
    comm_->allreduce(counts, 2);
    res.h_applications = counts[0];
    res.graph_replays = counts[1];
  }
  ham_.set_potential(veff_, vtau_);
  have_state_ = true;
  xl_mixed_ = res.xl_accepted;  // rho_in_ holds the last mixed density
  if (res.xl_reset) {
    nxl_ = 0;
    xl_pending_ = false;
  }
  ns_last_ = res.hubbard_ns;
  paw_out_ = pb_out;
  LDFT_REQUIRE(opt.smearing == Smearing::None || res.top_occupation <= opt.max_top_occupation,
               "too few bands: the highest of " << nb << " bands is filled to " << res.top_occupation
                   << " of its capacity at a k-point, so states above it would hold electrons as well and the "
                      "energy is wrong. Set nbands higher (or max_top_occupation, to accept it).");
  // forces and stress take the Hubbard potential of the output occupations (the derivative of E_U)
  if (!channels_ && hubbard_) hubbard_->set_potential(ns_out);
  if (!direct_called) finalize_slab_outputs(rho_out_, res);
  return res;
}

void ScfDriver::finalize_slab_outputs(const double* rho, ScfResult& res) {
  const DipoleCorrection* dip = potential_.dipole();
  const Coulomb2D* c2d = potential_.coulomb_2d();
  if (!dip && !c2d) return;

  const i64 n = grid_.nfft();
  const int nspin = nspin_;
  const Lattice& lat = grid_.basis().lattice();

  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  double* v_elstat = ar.alloc<double>(n);
  potential_.electrostatic_potential(rho, v_elstat);
  DipoleCorrection::planar_average_z(dev_, grid_, v_elstat, 1, false, res.v_elstat_planar);
  DipoleCorrection::planar_average_z(dev_, grid_, rho, nspin, true, res.rho_planar);

  if (dip != nullptr) {
    const double* rtot = rho;
    if (nspin == 2) {
      double* rtot_buf = ar.alloc<double>(n);
      parallel_for(dev_, n, [=] __device__(i64 r) { rtot_buf[r] = rho[r] + rho[n + r]; });
      rtot = rtot_buf;
    }
    const DipoleState ds = dip->evaluate(rtot);
    res.dipole = ds.dipole;
    res.dipole_el = ds.dipole_el;
    res.dipole_ion = ds.dipole_ion;
    res.dipole_field = ds.dipole_field;
    res.dipole_jump_charge = ds.jump_charge;
    res.dipole_countercharge = ds.dipole_countercharge;
  } else {
    const auto* env = potential_.environment();
    const DipoleState ds = DipoleCorrection::compute_2d_dipole(lat, atoms_, tables_, res.rho_planar,
                                                               env ? env->sheet() : 0.0, env ? env->charge() : 0.0);
    res.dipole_countercharge = ds.dipole_countercharge;
    res.dipole = ds.dipole;
    res.dipole_el = ds.dipole_el;
    res.dipole_ion = ds.dipole_ion;
    res.dipole_field = 0.0;
    res.dipole_jump_charge = 0.0;
  }
  VacuumLevels vl;
  if (const auto* env = potential_.environment()) {
    const auto st = env->evaluate(res.rho_planar);
    res.e_countercharge = st.countercharge;
    res.e_solvation = st.solvation;
    // At fixed N the sheet is external. Across charge states q=Z-N, hence
    // dF/dN = mu_KS - (partial E / partial q)_rho, including the sawtooth.
    // compute_occupations already averages both multipliers at fixed moment.
    if (env->side()) {
      res.v_reference = st.reference;
      if (dip) {
        const double u = dip->d_perp() * DipoleCorrection::saw(dip->emaxpos_used(), dip->options().eopreg,
                                                               env->sheet());
        res.v_reference += (dip->options().eamp - res.dipole_field) * u;
      }
    } else {
      res.v_reference = std::nan("");
    }
    vl = env->vacuum(res.fermi, res.v_elstat_planar, res.rho_planar);
  } else if (c2d) {
    vl = DipoleCorrection::extract_vacuum_2d(lat, atoms_, dip ? dip->options().eamp : 0.0, res.fermi,
                                            res.v_elstat_planar, res.rho_planar);
  } else {
    vl = DipoleCorrection::extract_vacuum_dipole(lat, dip->emaxpos_used(), dip->options().eopreg,
                                                dip->options().eamp, res.fermi,
                                                res.v_elstat_planar, res.rho_planar);
  }
  res.v_vac_low = vl.v_vac_low;
  res.v_vac_high = vl.v_vac_high;
  res.work_function_low = vl.work_function_low;
  res.work_function_high = vl.work_function_high;
  res.vacuum_slope = vl.vacuum_slope;
}

void ScfDriver::set_band_comm(Comm* comm) {
  LDFT_REQUIRE(!kw_ && ham_.basis().nk() == 1, "several GPUs splitting the bands: one k-point, no k-point windows");
  comm_ = comm;
  slice_ = nullptr;
  density_.set_band_split(comm);
}

void ScfDriver::set_comm(Comm* comm, const KSlice* slice, std::vector<double> kweight_all) {
  LDFT_REQUIRE(!comm || (slice && !kw_ && static_cast<int>(kweight_all.size()) == slice->nk_all &&
                         slice->nk_all >= comm->size()),
               "several GPUs: a k-point slice, at least one k-point per GPU, no k-point windows");
  comm_ = comm;
  slice_ = slice;
  kweight_all_ = std::move(kweight_all);
}

std::vector<double> ScfDriver::gather_channels(const std::vector<double>& mine, int per) const {
  const int nall = slice_->nk_all, g = comm_->size();
  std::vector<double> parts = comm_->allgather(mine);  // rank by rank: [nspin][nk_q][per]
  LDFT_REQUIRE(parts.size() == static_cast<std::size_t>(nspin_) * nall * per,
               "several GPUs: the ranks' k-point slices do not add up");
  if (nspin_ == 1) return parts;
  std::vector<double> out(parts.size());
  std::size_t at = 0;
  for (int q = 0; q < g; ++q) {
    const int k0 = static_cast<int>(static_cast<long long>(nall) * q / g);
    const int nq = static_cast<int>(static_cast<long long>(nall) * (q + 1) / g) - k0;
    for (int s = 0; s < nspin_; ++s)
      std::copy_n(parts.begin() + at + s * nq * per, nq * per,
                  out.begin() + (static_cast<std::size_t>(s) * nall + k0) * per);
    at += static_cast<std::size_t>(nspin_) * nq * per;
  }
  return out;
}

std::vector<double> ScfDriver::own_channels(const std::vector<double>& all, int per) const {
  const int nall = slice_->nk_all, nk = grid_.basis().nk();
  std::vector<double> out(static_cast<std::size_t>(nspin_) * nk * per);
  for (int s = 0; s < nspin_; ++s)
    std::copy(all.begin() + (static_cast<std::size_t>(s) * nall + slice_->k_first) * per,
              all.begin() + (static_cast<std::size_t>(s) * nall + slice_->k_first + nk) * per,
              out.begin() + static_cast<std::size_t>(s) * nk * per);
  return out;
}

}  // namespace ldft
