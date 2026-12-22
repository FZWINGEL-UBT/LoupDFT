#include "solvers/channel_driver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"

namespace ldft {

ChannelDriver::ChannelDriver(Device& dev, const PwBasis& all, PwBasis& view, NonlocalProjectors& nl,
                             const AtomList& atoms, Hamiltonian& ham, DensityBuilder& density, HubbardU* hubbard,
                             int nspin, int nb, int tile, int degree)
    : dev_(dev), all_(all), view_(view), nl_(nl), atoms_(atoms), ham_(ham), density_(density), hubbard_(hubbard),
      inner_(dev, ham, nb, tile, degree), nspin_(nspin), nks_(all.nk() * nspin), tile_(std::min(tile, nb)),
      stride_(static_cast<std::size_t>(nb) * all.npw_pad()), eps_(static_cast<std::size_t>(nks_) * nb), weights_(nb) {
  LDFT_REQUIRE(eps_.size() <= std::numeric_limits<i64>::max() / sizeof(c64) / all.npw_pad(),
               "streamed: orbital storage exceeds the host address range");
  // Deliberately default-initialise, not value-initialise: these can be tens of GiB.
  // Each solved channel is written before it can ever be reloaded.
  orbitals_.reset(new (std::nothrow) c64[nks_ * stride_]);
  LDFT_REQUIRE(orbitals_, "streamed: cannot allocate " << host_bytes() << " bytes of host RAM for this rank's "
                            << nks_ << " orbital channels");
}

c64* ChannelDriver::psi() {
  LDFT_FAIL("streamed: the full set of wavefunctions is not resident on the device");
}

void ChannelDriver::randomize(unsigned seed) {
  seed_ = seed;
  cold_ = true;
  dirty_ = false;
  resident_ = -1;
}

void ChannelDriver::save() {
  if (!dirty_) return;
  dev_.download(orbitals_.get() + resident_ * stride_, inner_.psi(), stride_ * sizeof(c64));
  dirty_ = false;
}

void ChannelDriver::select(int ks) {
  if (resident_ == ks) return;
  save();
  const int k = ks % all_.nk(), spin = ks / all_.nk();
  if (k != k_) {
    view_.move_window(all_, k);
    nl_.rebuild(atoms_);
    if (hubbard_) hubbard_->projectors().rebuild(atoms_);
    k_ = k;
  }
  ham_.set_active_spin(spin);
  if (cold_) {
    const int global = kslice_ ? spin * kslice_->nk_all + kslice_->k_first + k : ks;
    inner_.randomize(seed_ + 0x9e3779b9u * static_cast<unsigned>(global));
  } else {
    dev_.upload(inner_.psi(), orbitals_.get() + ks * stride_, stride_ * sizeof(c64));
    inner_.vectors_changed();
  }
  resident_ = ks;
}

EigenResult ChannelDriver::solve(const EigenOptions& opt) {
  EigenResult out;
  out.converged = true;
  EigenOptions one = opt;
  // The number of channels and their iteration counts may differ by rank.
  // Only the enclosing SCF exchanges residuals, eigenvalues and densities.
  one.comm = nullptr;
  const int nb = nband();
  const bool reverse = resident_ == nks_ - 1;
  for (int j = 0; j < nks_; ++j) {
    const int ks = channel(j, reverse), spin = ks / all_.nk();
    select(ks);
    ham_.set_potential(veff_ + spin * all_.nfft());
    inner_.hamiltonian_changed();
    const std::size_t offset = static_cast<std::size_t>(ks) * nb;
    if (opt.weights) {
      std::copy_n(opt.weights->data() + offset, nb, weights_.data());
      one.weights = &weights_;
    }
    const EigenResult r = inner_.solve(one);
    dirty_ = true;
    std::copy_n(inner_.eigenvalues().data(), nb, eps_.data() + offset);
    out.iterations = std::max(out.iterations, r.iterations);
    out.max_residual = std::max(out.max_residual, r.max_residual);
    out.converged = out.converged && r.converged;
  }
  cold_ = false;
  return out;
}

namespace {

void add_grid(Device& dev, i64 n, const double* from, double* to) {
  parallel_for(dev, n, [=] __device__(i64 i) { to[i] += from[i]; });
}

// R = (1 - X X^H) H_out X, as in ScfDriver::output_residual. X is the
// complete orthonormal basis of bands, even though all tall operands are tiled.
double residual(Device& dev, Hamiltonian& ham, const c64* x, int nb, int tile, const double* occ, double capacity) {
  ArenaScope scope(dev.arena());
  const int npw = ham.basis().npw_pad();
  c64* r = dev.arena().alloc<c64>(static_cast<i64>(tile) * npw);
  c64* gram = dev.arena().alloc<c64>(static_cast<i64>(nb) * tile);
  double* norms = dev.arena().alloc<double>(nb);
  for (int b = 0; b < nb; b += tile) {
    const int m = std::min(tile, nb - b);
    ham.apply(x + static_cast<i64>(b) * npw, r, m);
    // Also panel X on the left: passing all bands as one BLAS operand would
    // cross the signed 32-bit byte limit on the slabs this solver targets.
    for (int i = 0; i < nb; i += tile) {
      const int width = std::min(tile, nb - i);
      gemm_batched(dev, 'C', 'N', width, m, npw, c64{1, 0}, x + static_cast<i64>(i) * npw, npw, 0,
                   r, npw, 0, c64{0, 0}, gram + i, nb, 0, 1);
    }
    for (int i = 0; i < nb; i += tile) {
      const int width = std::min(tile, nb - i);
      gemm_batched(dev, 'N', 'N', npw, m, width, c64{-1, 0}, x + static_cast<i64>(i) * npw, npw, 0,
                   gram + i, nb, 0, c64{1, 0}, r, npw, 0, 1);
    }
    reduce_rows_tiled_k<1>(dev, m, npw, [=] __device__(i64 v, i64 q, double* acc) {
      acc[0] += norm2(r[v * npw + q]);
    }, norms + b);
  }
  std::vector<double> h(nb);
  dev.download(h.data(), norms, nb * sizeof(double));
  double worst = 0.0;
  for (int b = 0; b < nb; ++b) {
    LDFT_REQUIRE(std::isfinite(h[b]), "streamed: nonfinite residual in the output Hamiltonian");
    worst = std::max(worst, std::min(1.0, std::fabs(occ[b]) / capacity) * std::sqrt(h[b]));
  }
  return worst;
}

}  // namespace

void ChannelDriver::build_density(const double* weights, double* rho, const double* dos_weights, double* ldos,
                                  std::vector<double>& ns) {
  ArenaScope scope(dev_.arena());
  const i64 n = all_.nfft();
  const int nb = nband();
  double* tmp = dev_.arena().alloc<double>(n);
  dev_.zero(rho, nspin_ * n * sizeof(double));
  if (ldos) dev_.zero(ldos, nspin_ * n * sizeof(double));
  if (hubbard_) ns.assign(hubbard_->size(), 0.0);
  visit([&](int ks, int spin, const c64* x) {
    const i64 offset = static_cast<i64>(ks) * nb;
    for (int b = 0; b < nb; b += tile_) {
      const int m = std::min(tile_, nb - b);
      const c64* xb = x + static_cast<i64>(b) * all_.npw_pad();
      density_.build(xb, weights + offset + b, m, tmp);
      add_grid(dev_, n, tmp, rho + spin * n);
      if (ldos) {
        density_.build(xb, dos_weights + offset + b, m, tmp);
        add_grid(dev_, n, tmp, ldos + spin * n);
      }
    }
    if (hubbard_) hubbard_->add_channel(ns, x, weights + offset, nb, spin, tile_);
  });
}

std::pair<double, double> ChannelDriver::output_residual(const std::vector<double>& occupations, const double* veff) {
  const int nb = nband();
  double worst = 0.0, orth = 0.0;
  visit([&](int ks, int spin, const c64* x) {
    ham_.set_potential(veff + spin * all_.nfft());
    // Use the device X as disposable scratch, never overwrite the orbitals
    // which generated the density and which the force pass must see.
    save();
    resident_ = -1;
    double error = 0.0;
    inner_.orthonormalize(&error);
    LDFT_REQUIRE(std::isfinite(error), "streamed: nonfinite orbital overlap");
    orth = std::max(orth, error);
    worst = std::max(worst, residual(dev_, ham_, x, nb, tile_, occupations.data() + static_cast<i64>(ks) * nb,
                                     2.0 / nspin_));
  });
  ham_.set_potential(veff_);
  return {worst, orth};
}

}  // namespace ldft
