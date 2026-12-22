#include "solvers/kwindows.hpp"

#include <algorithm>

#include "core/parallel_for.cuh"

namespace ldft {

KWindows::KWindows(Device& dev, const PwBasis& all, PwBasis& window, NonlocalProjectors& nl, const AtomList& atoms,
                   Hamiltonian& ham, DensityBuilder& density, Eigensolver& inner, int nspin)
    : dev_(dev), all_(all), window_(window), nl_(nl), atoms_(atoms), ham_(ham), density_(density), inner_(inner),
      nspin_(nspin), nkw_(window.nk()), nb_(inner.nband()), npw_(all.npw_pad()) {
  LDFT_REQUIRE(nkw_ >= 1 && nkw_ <= all.nk() && ham.nks() == nspin * nkw_ && window.npw_pad() == npw_,
               "k-point windows: the window's objects do not fit the basis");
  nwin_ = (all.nk() + nkw_ - 1) / nkw_;
  const std::size_t nks = static_cast<std::size_t>(nspin) * all.nk();
  host_.assign(nks * nb_ * npw_, c64{0.0, 0.0});
  eps_.assign(nks * nb_, 0.0);
  Arena& ar = dev.arena();
  w_.resize(static_cast<std::size_t>(nspin) * nkw_ * nb_);
  d_w_ = ar.alloc<double>(w_.size());
  d_rho_ = ar.alloc_zero<double>(static_cast<i64>(nspin) * all.nfft());
  d_tau_ = ar.alloc_zero<double>(static_cast<i64>(nspin) * all.nfft());
  at_ = 0;  // (the objects were built at the view's first position)
}

c64* KWindows::psi() {
  LDFT_FAIL("k_window: the wavefunctions of all k-points are not resident on the device");
  return nullptr;
}

void KWindows::randomize(unsigned seed) {
  seed_ = seed;
  random_ = true;
}

void KWindows::move(int j) {
  if (j == at_) return;
  window_.move_window(all_, start(j));
  nl_.rebuild(atoms_);
  inner_.hamiltonian_changed();
  at_ = j;
}

void KWindows::upload(int j) {
  const std::size_t sx = static_cast<std::size_t>(nb_) * npw_;
  const int nk = all_.nk(), k0 = start(j);
  for (int s = 0; s < nspin_; ++s)
    dev_.upload(inner_.psi() + static_cast<std::size_t>(s) * nkw_ * sx,
                host_.data() + (static_cast<std::size_t>(s) * nk + k0) * sx, nkw_ * sx * sizeof(c64));
}

void KWindows::download(int j) {
  const std::size_t sx = static_cast<std::size_t>(nb_) * npw_;
  const int nk = all_.nk(), k0 = start(j);
  dev_.sync();
  const std::vector<double>& e = inner_.eigenvalues();
  for (int s = 0; s < nspin_; ++s) {
    dev_.download(host_.data() + (static_cast<std::size_t>(s) * nk + k0) * sx,
                  inner_.psi() + static_cast<std::size_t>(s) * nkw_ * sx, nkw_ * sx * sizeof(c64));
    std::copy(e.begin() + static_cast<std::size_t>(s) * nkw_ * nb_, e.begin() + static_cast<std::size_t>(s + 1) * nkw_ * nb_,
              eps_.begin() + (static_cast<std::size_t>(s) * nk + k0) * nb_);
  }
}

EigenResult KWindows::solve(const EigenOptions& opt) {
  EigenResult res;
  res.converged = true;
  const int nk = all_.nk();
  for (int j = 0; j < nwin_; ++j) {
    move(j);
    if (random_) inner_.randomize(seed_ + 7919u * static_cast<unsigned>(j));
    else upload(j);
    EigenOptions o = opt;
    if (opt.weights) {
      for (int s = 0; s < nspin_; ++s)
        std::copy_n(opt.weights->begin() + (static_cast<std::size_t>(s) * nk + start(j)) * nb_,
                    static_cast<std::size_t>(nkw_) * nb_, w_.begin() + static_cast<std::size_t>(s) * nkw_ * nb_);
      o.weights = &w_;
    }
    const EigenResult r = inner_.solve(o);
    download(j);
    res.iterations = std::max(res.iterations, r.iterations);
    res.max_residual = std::max(res.max_residual, r.max_residual);
    res.converged = res.converged && r.converged;
  }
  random_ = false;
  return res;
}

KWindows::Window KWindows::load(int j, const std::vector<double>& values, const double* kweight) {
  LDFT_REQUIRE(values.size() == eps_.size(), "k-point windows: wrong number of weights");
  LDFT_REQUIRE(!random_, "k-point windows: no wavefunctions yet");
  move(j);
  upload(j);
  // Only the last window can overlap. Zero its repeated prefix separately for each spin.
  const int k0 = start(j), skip = j * nkw_ - k0;
  for (int s = 0; s < nspin_; ++s) {
    double* w = w_.data() + static_cast<std::size_t>(s) * nkw_ * nb_;
    const double* src = values.data() + (static_cast<std::size_t>(s) * all_.nk() + k0) * nb_;
    std::fill_n(w, static_cast<std::size_t>(skip) * nb_, 0.0);
    if (kweight) {
      for (int i = skip; i < nkw_; ++i)
        for (int b = 0; b < nb_; ++b) {
          const std::size_t ib = static_cast<std::size_t>(i) * nb_ + b;
          w[ib] = kweight[k0 + i] * src[ib];
        }
    } else {
      // Density and LDOS already include their k-point weights.
      std::copy(src + static_cast<std::size_t>(skip) * nb_, src + static_cast<std::size_t>(nkw_) * nb_,
                w + static_cast<std::size_t>(skip) * nb_);
    }
  }
  dev_.upload(d_w_, w_.data(), w_.size() * sizeof(double));
  return {inner_.psi(), d_w_};
}

void KWindows::build_density(const std::vector<double>& weight, double* rho, double* tau) {
  const i64 n = static_cast<i64>(nspin_) * all_.nfft();
  dev_.zero(rho, static_cast<std::size_t>(n) * sizeof(double));
  if (tau) dev_.zero(tau, static_cast<std::size_t>(n) * sizeof(double));
  for (int j = 0; j < nwin_; ++j) {
    const Window w = load(j, weight, nullptr);
    density_.build(w.psi, w.weight, nb_, d_rho_, tau ? d_tau_ : nullptr);
    const double* dr = d_rho_;
    const double* dt = d_tau_;
    parallel_for(dev_, n, [=] __device__(i64 i) {
      rho[i] += dr[i];
      if (tau) tau[i] += dt[i];
    });
  }
  dev_.sync();
}

}  // namespace ldft
