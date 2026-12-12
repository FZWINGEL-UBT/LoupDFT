// Layer 3 (operators): local density fitting (sparse three-centre tensor) over a Gaussian basis.
//
// Fits each significant orbital atom-pair (A, B) onto a local auxiliary domain D_AB consisting of atoms A, B
// and their neighbours within radius rdom (default 1.8 Angstrom = 3.4015 Bohr):
//   C_{P, mn} = sum_{Q in D_AB} (M_{D_AB}^-1)_{PQ} (Q | m n),   P in D_AB (zero outside D_AB).
// Refs:
//   - P. Merlot et al., J. Comput. Chem. 34, 1486 (2013) (PARI-K)
//   - S. Manzer, E. Epifanovsky, M. Head-Gordon, J. Chem. Theory Comput. 11, 518 (2015) (PARI-K)
//   - L. N. Wirz, S. S. Reine, T. B. Pedersen, J. Chem. Theory Comput. 13, 4897 (2017) (local DF domains)
//   - B. I. Dunlap, J. W. D. Connolly, J. R. Sabin, J. Chem. Phys. 71, 3396 (1979);
//     O. Vahtras, J. Almlof, M. W. Feyereisen, Chem. Phys. Lett. 213, 514 (1993) (global DF-J)
//
// Memory scaling:
//   - Sparse local fitting tensor C: O(N) non-zero atom pairs x O(1) domain aux = O(N) storage.
//   - Global auxiliary Coulomb metric M_{PQ} = (P|Q) and fitting matrix W (W^T W = M^-1): O(N^2) storage.
//   - Total stored fit bytes scale as O(N^2) instead of O(N^3) dense B.
//
// Operators:
//   - Coulomb J[D]: exact global DF-J via fused screened 3c contractions (zero 3c storage; incremental J when
//     close to the previous density), avoiding the variational collapse of non-robust local J.
//   - Exchange K[X, Y]: K = G(X)^T M H(Y) with G_{P, i, m} = sum_l C_{P, ml} X_{li} (symmetric C and M give
//     exact antisymmetric K[X Y^T - Y X^T] = K[X, Y] - K[X, Y]^T for CPHF).
//   - GIAO J^(1), K^(1): exact c_fit = M^-1 (P|D) and local BC' = H(Co) = C Co streamed against coulomb_3c_r.
#pragma once

#include <cstddef>
#include <vector>

#include "core/device.hpp"
#include "operators/gto_df.hpp"

namespace ldft::gto {

class GtoLdf {
 public:
  static constexpr double kDefaultRdomBohr = 1.8 / 0.529177210903;  // 1.8 Angstrom
  static constexpr double kDefaultPairCut = 1e-10;
  static constexpr double kDefaultLindep = 1e-9;

  GtoLdf(Device& dev, HostBasis orb, HostBasis aux, double rdom_bohr = kDefaultRdomBohr,
         double pair_cut = kDefaultPairCut, double lindep = kDefaultLindep);
  ~GtoLdf();
  GtoLdf(const GtoLdf&) = delete;
  GtoLdf& operator=(const GtoLdf&) = delete;

  int nao() const { return orb_.nsph; }
  int naux() const { return aux_.nsph; }

  // Exact stored bytes of the sparse local fit (C + M + W + index metadata) vs dense packed B.
  std::size_t sparse_bytes() const { return sparse_bytes_; }
  std::size_t dense_bytes() const {
    return static_cast<std::size_t>(orb_.nsph) * (orb_.nsph + 1) / 2 * aux_.nsph * sizeof(double);
  }

  void set_exchange_single(bool on) { k_single_ = on; }
  void set_j_mode(int mode) { j_mode_ = mode; }
  void set_work_host(bool on) { work_host_ = on; work_fixed_ = true; }
  bool work_host() const { return work_host_; }

  std::vector<double> metric();
  // Builds sparse local C blocks and uploads global M and W (W^T W = M^-1, row-major W = col-major W^T).
  void build(const std::vector<double>& w, const std::vector<double>& m);

  // Exact global DF-J[D] (d, j: device nao x nao column-major).
  void coulomb(const double* d, double* j);
  // Sparse local DF-K: k += K[X, Y] (x, y: device nao x ncol column-major; k: device nao x nao).
  void exchange(const double* x, const double* y, int ncol, double* k);

  // Cached right factor tilde_H(Y) = M H(Y) for exchange_right (CPHF and incremental SCF).
  void reserve_exchange_right(int ncol);
  void set_exchange_right(const double* y, int ncol);
  void exchange_right(const double* x, int nset, double* k, bool anti);
  int exchange_right_cols() const { return hy_cols_; }

  // GIAO J^(1) and K^(1) of D = 2 Co Co^T (exact c_fit, local BC' = H(Co)); optional c_ext_far subtracted from c_fit.
  void giao_jk(const double* co, int nocc, const double* d, const std::vector<double>& centres, double* vj, double* vk,
               const double* c_ext_far = nullptr);

  // Public helpers for device lambdas (nvcc forbids __device__ lambdas inside private members).
  void sph_axis(const GtoDf::DevBasis& b, int j0, int nj, int cbase, i64 na, i64 nouter, const double* in, i64 is_j,
                i64 is_o, double* out, i64 os_j, i64 os_o);
  void orb_to_sph(const double* cart, double* tmp, double* out, int cb);
  void coulomb_fit_vec(const double* d, double* c_fit, double f32_cut = 0, double skip_cut = 1e-13);
  void coulomb_build_vec(const double* c_fit, double* j, double f32_cut, double skip_cut);
  void coulomb_direct(const double* d, double* j, double f32_cut, double skip_cut);
  void contract_c_x_f64(const double* x, int nc, double* g) const;
  void contract_c_x_f32(const float* xf, int nc, float* gf) const;

 private:
  struct PairBlock {
    int atm_a = 0, atm_b = 0;
    int na = 0, nb = 0, ndom = 0;
    int dom_id = 0;
    int ao_a_off = 0, ao_b_off = 0, p_off = 0;
    i64 c_off = 0;  // offset in doubles inside c_data_
    std::vector<int> sh_a, sh_b;
    std::vector<std::pair<int, int>> sh_pairs;  // local indices into sh_a, sh_b
  };

  GtoDf::DevBasis upload(HostBasis& h);
  const float* ensure_c_f32() const;
  int max_block_shells(int cmax) const;
  int block_triples(int s0, int s1, std::vector<Triple>& tr, int lmax, bool two_center_only = false) const;

  Device& dev_;
  HostBasis orb_h_, aux_h_;
  GtoDf::DevBasis orb_, aux_;
  std::vector<Shell> all_h_;  // orbital + auxiliary + unit shells (host copy)
  double rdom_bohr_ = kDefaultRdomBohr;
  double pair_cut_ = kDefaultPairCut;
  double lindep_ = kDefaultLindep;

  double* rys_ = nullptr;
  float* rys_f32_ = nullptr;
  double* m_dev_ = nullptr;     // global metric M (naux x naux)
  float* m_f32_ = nullptr;      // global metric M in FP32
  double* w_dev_ = nullptr;     // fitting matrix W (W^T W = M^-1, col-major W^T)

  // Persistent sparse local C tensor (allocated via gpuMalloc so arena stays compact).
  double* c_data_ = nullptr;
  i64 c_elems_ = 0;
  mutable float* c_f32_ = nullptr;
  mutable bool c_f32_tried_ = false;

  int* d_ao_a_ = nullptr;
  int* d_ao_b_ = nullptr;
  int* d_p_idx_ = nullptr;
  std::vector<PairBlock> pblocks_;
  int max_na_ = 0, max_nb_ = 0, max_ndom_ = 0;
  std::size_t sparse_bytes_ = 0;

  // Shell-pair list and bounds for exact global DF-J and GIAO 3c passes.
  std::vector<std::pair<int, int>> j_pairs_;  // sorted by l_a + l_b (threshold 1e-15 * 0.5)
  int pair_upto_[(kSmallL > kSmallLR ? kSmallL : kSmallLR) + 1] = {};
  std::vector<double> q_pair_;  // conservative upper bound per j_pairs_ entry
  std::vector<double> q_aux_;   // sqrt(max diagonal of Cartesian M) per aux shell
  double q_aux_max_ = 1.0;
  int* d_jp_a0_ = nullptr;  // per j_pair: cart start & count of shell a, b (for D_sh_max)
  int* d_jp_na_ = nullptr;
  int* d_jp_b0_ = nullptr;
  int* d_jp_nb_ = nullptr;

  // Incremental exact DF-J state (2 x nao^2 doubles).
  int* d_jp_a_ = nullptr;
  int* d_jp_b_ = nullptr;
  double* d_q_pair_ = nullptr;
  double* d_q_aux_ = nullptr;
  double* d_last_ = nullptr;
  double* j_last_ = nullptr;
  bool have_j_ref_ = false;

  // Cached right factor tilde_H(Y) = M H(Y): [P + naux * (i + ncol * m)], device or pinned host.
  double* hy_ = nullptr;
  bool hy_host_ = false;
  bool work_host_ = false;
  bool work_fixed_ = false;
  bool k_single_ = false;
  int j_mode_ = 0;  // 0: FP64, 1: store FP64 J_ref, 2: mixed delta from J_ref, 3: early mixed J
  int hy_cols_ = 0, hy_cap_ = 0;
};

}  // namespace ldft::gto
