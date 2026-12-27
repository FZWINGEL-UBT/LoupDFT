// Layer 3: device-resident restricted SCF for one or more Gaussian ranks.
#pragma once

#include "core/gpu_api.hpp"
#include "operators/gto_mgpu.hpp"
#include "operators/gto_scf_diis.hpp"

namespace ldft::gto {

class GtoScf {
 public:
  enum Mode { Full, Single, Reference, Increment };
  struct Thresholds {
    double energy, residual, grid, single;
  };
  // Grid owners are borrowed, not the current grids: either can be replaced during a solve.
  struct Operators {
    GtoMgpu* group;
    GtoDf* df;
    const std::unique_ptr<GtoGrid>& grid;
    const std::unique_ptr<GtoSnK>& snk;
    void set_single(bool on) const;
    void set_xc_mode(int mode) const;
    void exchange(const double* x, int m, Mode mode, double* k, bool tf32) const;
  };
  GtoScf(Operators fit, int nocc, int history, GtoXc xc, double hybrid, bool cosx, double enuc,
         Thresholds thresholds, const double* h, const double* s);
  static bool fits(Operators fit, int nocc, int history, bool exchange, bool xc);
  void guess(const double* initial, int columns, bool single);
  // Only scalar energy, residual norm, electron count and decision bits leave the GPU.
  void evaluate(Mode mode, bool coarse, double* metrics);
  void advance(bool restart, bool extrapolate, double damping, double shift);
  // Replace the core Hamiltonian during a solve (external potential that follows the density).
  void set_core(const double* h) { dev_.upload(h_, h, nn_ * sizeof(double)); }
  void occupied(double* c) const { dev_.download(c, c_, no_ * sizeof(double)); }
  void canonicalize();
  // F C of the last evaluate. Valid until advance, which reuses the buffer.
  void occupied_fock(double* fc) const { dev_.download(fc, x_, no_ * sizeof(double)); }
  void finish(double* eps, double* c, double* k_time);
  // Internal diagonalization helper; nvcc requires public device-lambda owners.
  const double* recycled_occupied(bool refresh);

 private:
  void fock(const double* x, int columns, Mode mode, bool coarse);
  void diagonalize(int columns, double step = 1.0, bool refresh = false);
  void account_exchange();

  Operators fit_;
  Device& dev_;
  const int n_, occ_;
  const i64 nn_, no_;
  const GtoXc xc_;
  const double hybrid_, enuc_;
  const bool cosx_;
  const Thresholds thresholds_;
  const int recycle_;
  int predictor_steps_ = 0;
  enum class Startup { None, Guess, Damped };
  Startup startup_ = Startup::None;
  // Before the incremental reference, an idle reference matrix can hold
  // J across a phase switch. Only an unchanged density may reuse it.
  double* j_buffer_ = nullptr;
  bool reuse_j_ = false;
  bool canonical_ = false;
  double* basis_ = nullptr;  // orthonormal frame for the full Fock, including every virtual
  double residual_, recycle_below_ = 1e-1;
  int attempts_ = 0, accepted_ = 0;
  // Grid changes and the B Y cache allocate in dev_.arena() *during* a solve.
  // A separate stack lets us free all SCF storage before starting the response.
  Arena storage_;
  ScfDiis diis_;
  // The density, DIIS residual and Fock-transform scratch have disjoint lifetimes.
  double *h_, *s_, *orth_, *c_, *eps_, *f_, *scratch_, *k_, *v_, *kref_, *vref_;
  double *x_, *sx_, *xref_, *delta_, *sum_, *xc_energy_, *metrics_;
  struct Event {
    gpuEvent_t handle{};
    Event() { LDFT_CUDA(gpuEventCreateWithFlags(&handle, 0)); }
    ~Event() { (void)gpuEventDestroy(handle); }
  } k_start_, k_end_;
  double k_time_ = 0;
};

}  // namespace ldft::gto
