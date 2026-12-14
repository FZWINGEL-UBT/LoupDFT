// Layer 3 (operators): seminumerical exact exchange (COSX / sn-K) over a Gaussian basis on the GPU.
//
// References:
//   - Neese, Wennmohs, Hansen, Becker, Chem. Phys. 356, 98 (2009) (chain-of-spheres exchange, COSX).
//   - Izsak & Neese, J. Chem. Phys. 135, 144105 (2011) (overlap-fitted COSX, Q = S S_num^-1).
//   - Helmich-Paris, de Souza, Neese, Izsak, J. Chem. Phys. 155, 104109 (2021) (COSX grids and screening).
//   - Laqua, Thompson, Kussmann, Ochsenfeld, J. Chem. Theory Comput. 16, 2046 (2020) (GPU sn-K screening).
//   - Gill & Adamson, Chem. Phys. Lett. 261, 105 (1996); Ahlrichs, Phys. Chem. Chem. Phys. 8, 3072 (2006)
//     (exact Rys quadrature modification for long-range erf(omega * r) / r).
//   - Parrish, Hohenstein, Martinez & Sherrill, J. Chem. Phys. 137, 224106 (2012) (LS-THC AO collocation).
//
// For a density D = X Y^T (with X, Y nao x ncol column-major):
//   K_raw[X, Y]_mn = sum_g w_g phi_m(g) sum_s A_ns(g) F_gs,
//   F_gs = sum_l phi_l(g) D_ls = sum_i (Phi X)_gi Y_si,
//   A_ns(g) = int phi_n(r) phi_s(r) / |r - g| dr.
// Computing A in the Cartesian basis avoids per-integral cart2sph transforms:
//   Y_cart = C Y,  F_cart = (Phi X) Y_cart^T,  G_cart = A_cart F_cart,
//   K_half = sum_c Phi_c^T (W_c G_cart,c),  K_raw = K_half C,  M = Q K_raw
// with overlap-fitting matrix Q = S S_num^-1 (S_num = Phi^T W Phi).
// Form both terms of D before quadrature, then project M[D] onto its symmetric/antisymmetric part.
// Finite-grid M[X Y^T] is not generally M[Y X^T]^T.
#pragma once

#include <vector>

#include "core/device.hpp"
#include "core/types.hpp"
#include "numerics/gto_coulomb.hpp"

namespace ldft::gto {

class GtoDf;

constexpr int kSnkMaxCart = 28;     // Cartesian functions per shell (l <= 6)
constexpr int kSnkFastMaxL = 3;     // compile-time specialised (la, lb) kernels for la, lb <= 3
constexpr int kSnkFastClasses = 10; // (0,0),(1,0),(1,1),(2,0),(2,1),(2,2),(3,0),(3,1),(3,2),(3,3)

template <class Real>
struct SnkPrimPairT {
  Real p, pref;
  Real P[3], PA[3];
  Real bound;
};

template <class Real>
struct SnkShellPairT {
  int a, b;
  int ca, cb;
  int p0, np;
  int same;
  Real AB[3];
  Real center[3], radius, p_min, bound;
};

struct SnkPairGroup {
  int a, ca;
  int b0, nb;
};

class GtoSnK {
 public:
  // shells: Cartesian offsets set; c2s: fit's device ncart x nao column-major; points: npoints x 4 [x, y, z, w] (Bohr);
  // block: grid points per spatial chunk (0: default 1024);
  // omega: 0.0 for full 1/r Coulomb, > 0.0 for long-range erf(omega * r) / r (Gill & Adamson 1996; Ahlrichs 2006).
  GtoSnK(Device& dev, const std::vector<Shell>& shells, const std::vector<double>& exps,
         const std::vector<double>& coefs, const double* c2s, int nao,
         const std::vector<double>& points, int block = 0, double omega = 0.0);
  ~GtoSnK();
  GtoSnK(const GtoSnK&) = delete;
  GtoSnK& operator=(const GtoSnK&) = delete;

  int nao() const { return nao_; }
  int ncart() const { return ncart_; }
  int npoints() const { return npoints_; }
  double omega() const { return omega_; }

  // Numerical overlap matrix S_num = Phi^T W Phi (nao x nao, column-major, host).
  std::vector<double> numerical_overlap();
  // Sets the overlap-fitting matrix Q = S S_num^-1 (nao x nao, column-major, host).
  void set_q(const std::vector<double>& q);

  // FP32 execution for F, A_cart contraction, and chunk K_half GEMMs (accumulated in FP64).
  void set_single(bool on) { single_ = on; }

  // K of D = X Y^T (x, y: device nao x ncol column-major; y == x symmetrises 0.5*(M + M^T)).
  // k: device nao x nao, overwritten.
  void exchange(const double* x, const double* y, int ncol, double* k, bool update);

  // Caches Y_cart = C Y and Y (y: device nao x ncol column-major) for exchange_right.
  void set_right(const double* y, int ncol);
  int right_cols() const { return right_cols_; }
  // For nset left factors X_s (x: device nao x (ncol * nset), column-major):
  // k_s = Q K_raw[X_s, Y] (or skew(M[X_s Y^T - Y X_s^T]) when anti = true).
  // k: device nao x nao x nset, overwritten.
  void exchange_right(const double* x, int nset, double* k, bool anti);

  // Public for device lambdas (nvcc forbids extended __device__ lambdas in private methods).
  void eval_ao(int c, double* phi);
  const double* ao(int c, double* scratch);
  const float* ao_f32(int c, double* phi_scr_d, float* scratch_f);
  void gather_rows(int c, const double* x, int ncol, double* xsub);
  void scatter_add_half(int c, const double* sub, int nset, double* khalf);
  void scatter_add_half_f32(int c, const float* sub, int nset, double* khalf);
  void scatter_add_sym(int c, const double* sub, double* acc);

 private:
  void compute(const double* x, int nset, const double* ycart, int ncol, double* k_out, bool sym, bool anti,
               const double* reverse_y);
  template <class Real>
  void run_chunks(const double* x, int nset, const double* ycart, int ncol, double* khalf,
                  const double* reverse_y, double sign);

  Device& dev_;
  int nshell_ = 0, ncart_ = 0, nao_ = 0, npoints_ = 0, block_ = 0;
  bool cartesian_ = false, single_ = false, has_q_ = false;
  double omega_ = 0.0;         // range-separation parameter (0: 1/r, > 0: erf(omega * r) / r)
  double thr_ = 1e-11;         // chunk/pair screening threshold (LOUPDFT_COSX_THR)
  double hybrid_thr_ = 1e-4;   // FP64 vs FP32 pair-bound split in FP64 mode (LOUPDFT_COSX_HYBRID_THR, 0 disables)

  Shell* shells_ = nullptr;
  int* sph_ = nullptr;
  int* shell_cart_ = nullptr;   // per shell: first Cartesian index
  int* shell_ncart_ = nullptr;  // per shell: Cartesian function count
  double *exps_ = nullptr, *coefs_ = nullptr;
  const double* c2s_ = nullptr;
  double* q_ = nullptr;  // nao x nao column-major overlap fitting matrix Q = S S_num^-1
  double* rys64_ = nullptr;      // full table (nr <= 12) for general l > 3 fallback
  double* rys64_fast_ = nullptr; // compact degree-11 Chebyshev table on [0, 52) for nr = 1..4
  float* rys32_ = nullptr;       // compact degree-7 Chebyshev table on [0, 36) for nr = 1..4

  // Right-factor cache: Cartesian followed by spherical Y, separately resizable from the arena.
  double* ycart_cache_ = nullptr;
  int right_cols_ = 0, right_cap_ = 0;

  struct Chunk {
    int p0, n;
    int s0, ns;
    int a0, na;
    double lo[3], hi[3];
    double sum_wphi_max;  // max_{mu in act} sum_{g in chunk} |w_g phi_mu(g)|
  };
  std::vector<Chunk> chunks_;
  int nact_max_ = 0;
  int *act_shell_ = nullptr, *act_col_ = nullptr, *act_ao_ = nullptr;
  double *px_ = nullptr, *py_ = nullptr, *pz_ = nullptr, *pw_ = nullptr;
  float *pxf_ = nullptr, *pyf_ = nullptr, *pzf_ = nullptr, *pwf_ = nullptr;

  // Value-only AO cache (n x na per chunk; own gpuMalloc outside arena)
  double* phi_cache_ = nullptr;
  float* phi_cache_f32_ = nullptr;
  std::vector<i64> phi_off_;
  std::vector<char> phi_ok_;
  std::vector<char> phi_f32_ok_;
  bool phi_tried_ = false;
  bool phi_f32_tried_ = false;

  // Screened primitive & shell pairs, grouped by (la, lb) class
  SnkPrimPairT<double>* prims64_ = nullptr;
  SnkShellPairT<double>* pairs64_ = nullptr;
  SnkPrimPairT<float>* prims32_ = nullptr;
  SnkShellPairT<float>* pairs32_ = nullptr;
  SnkPairGroup* groups_ = nullptr;
  int class_g0_[kSnkFastClasses + 1] = {};  // group offset per class (last: general fallback la > 3)
  int class_ng_[kSnkFastClasses + 1] = {};  // group count per class
};

// Lightweight GPU AO evaluator reusing GtoSnK's shell evaluation logic on df's orbital basis (l <= 6,
// spherical or Cartesian). Evaluates d_x_ao[alpha + nao * g] = (weight_quarter_root ? w_g^{1/4} : 1) * chi_alpha(r_g)
// (column-major nao x npoints on device) for points[npoints * 4] = [x, y, z, w] (Bohr).
// Reference: Parrish, Hohenstein, Martinez & Sherrill, J. Chem. Phys. 137, 224106 (2012).
void eval_ao_on_points(Device& dev, const GtoDf& df, const std::vector<double>& points, double* d_x_ao,
                       bool weight_quarter_root = true);

}  // namespace ldft::gto
