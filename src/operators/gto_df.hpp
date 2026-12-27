// Layer 3 (operators): density-fitted Coulomb and exchange over a Gaussian basis (PLAN.md section 14).
//
// B_P,mn = sum_Q W_PQ (Q | m n) with W = M^(-1/2) (or its pseudo-inverse) of the auxiliary metric
// M_PQ = (P|Q), all in real spherical functions (cart2sph matrices from the caller). Then
//   J[D]_mn = sum_P B_P,mn sum_kl B_P,kl D_kl,
//   K[X, Y]_mn = sum_P (B_P X)_mi (B_P Y)_ni   (K of the density D = X Y^T; any X, Y with the same columns).
// B stores m >= n, in lower-column order. In-core fits may omit rows screened out before integration,
// keeping a triangular inverse map. J is two products with B. K unpacks blocks of pblk auxiliary
// functions to u[m + p nao + n nao pblk] (p local); then B_P X for the block is one product (nao pblk x ncol)
// and K one more with the contraction over (p, column).
// London orbitals (GIAO): the imaginary parts of the field derivatives of J and K,
//   (g_x mn | P) = -1/2 [(R_m - R_n) x (m r n | P)]_x,  (m r_d n|P) = (m (r - R_n)_d n|P) + R_n,d (m n|P),
// both from one Rys pass per m >= n shell pair (coulomb_3c_r: the b tables to l_b + 1; r_d is symmetric in
// m, n), streamed over auxiliary blocks against c_fit = M^-1 (P|D) and BC'_P = sum_Q (M^-1)_PQ (Q|m n) Co_n,o:
//   vj_x = sum_P (g_x|P) c_fit,P,  vk_x = 2 sum_P (g_x,P Co)(BC'_P)^T - transpose (as molecular_nmr's jk_giao_df
//   before its final sign).
#pragma once

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/device.hpp"
#include "numerics/gto_coulomb.hpp"

namespace ldft {
class PhaseTimer;
}

namespace ldft::gto {

struct NuclearShielding;

struct HostBasis {
  std::vector<Shell> shells;  // cart: offsets filled by the constructor
  std::vector<double> exps, coefs;
  // Cartesian spans followed by CSC pointers and rows, in the device upload layout.
  std::vector<int> meta;
  std::vector<double> val;
  int nsph = 0;

  void set_transform(const double* c2s, int n, bool angular_blocks);
  const int* offsets() const { return meta.data() + 2 * nsph; }
  const int* rows() const { return offsets() + nsph + 1; }
};

// Screen once per basis, not once per rank. Sorted by total orbital l first.
std::vector<std::pair<int, int>> screened_pairs(const HostBasis& orb, const HostBasis& aux);

// Upload the surviving pairs once per integral pass. Expand on the device in
// stable small-L-first order instead of transferring a cubic list per pass.
struct TripleBlocks {
  TripleBlocks(Device& dev, const HostBasis& orb, const HostBasis& aux,
               const std::vector<std::pair<int, int>>& sorted, int lmax, bool skip_one_center,
               double omega = 0.0);
  std::pair<int, int> expand(Device& dev, int norb, int s0, int s1, Triple* tr) const;
  // Expand only shell pairs with column shell b in [b_sh0, b_sh1) for AO-pair-blocked GIAO streaming.
  std::pair<int, int> expand_bchunk(Device& dev, int norb, int s0, int s1, int b_sh0, int b_sh1, Triple* tr) const;
  int count_bchunk_pairs(int b_sh0, int b_sh1) const;
  // After allocating all panels, use spare scratch for this pass only.
  ProductCache products(Device& dev, const Shell* shells, const double* exps, const double* coefs) const;

  struct Pair { int a, b; };  // CUDA extended lambdas require a public capture type.
  int np;
  bool compact = true;

 private:
  Pair* pairs;
  std::vector<Pair> kept_h_;
  std::vector<int> orb_l_;
  std::vector<int> aux_l_;
  int lmax_ = 0;
  std::vector<int> starts;
  i64 pair_slots = 0;
  std::vector<i64> prefix;
  i64* offsets;
  // Exact spatial shell-triple screening for short-range erfc(|omega| r)/r (omega < 0.0).
  bool erfc_screened_ = false;
  std::vector<std::vector<Pair>> erfc_small_;
  std::vector<std::vector<Pair>> erfc_large_;
};

// A cache of unpacked B shared by the one-device and sharded exchange
// paths. The working panel is always sufficient if neither cache fits.
class ExchangeCache32 {
 public:
  bool owns_storage() const { return owned_ != nullptr; }
  // After the predictors the SCF caches B Y and unpacks a full FP64
  // panel. Don't fill a second cache in the space this will reclaim.
  std::size_t scf_floor(const Arena& ar, int n, int nocc, int nloc, int width, bool has_by) const {
    if (!ar.valid(tail_)) return 0;
    const i64 right = has_by ? 0 : i64(nloc) * nocc;
    return ar.used() + sizeof(double) * n * (right + i64(width) * n);
  }
  void release() noexcept;  // while the rank's device is current

  template <class Unpack>
  const float* block(Device& dev, int n, int naux, int width, int p0, float* scratch,
                     bool allow_external, Unpack unpack) {
    float* base = owned_;
    if (!base && !disabled_) {
      if (!dev.arena().valid(tail_)) reserve(dev, n, naux, width, allow_external);
      base = owned_ ? owned_ : static_cast<float*>(tail_.data);
    }
    if (!base) {
      unpack(scratch);
      return scratch;
    }
    float* dst = base + i64(p0) * n * n;
    char& ok = ready_[p0 / width];
    if (!ok) {
      unpack(dst);
      ok = 1;
    }
    return dst;
  }

 private:
  void reserve(Device& dev, int n, int naux, int width, bool allow_external);
  Arena::Tail tail_;
  float* owned_ = nullptr;
  bool disabled_ = false;
  std::vector<char> ready_;
};

class GtoDf {
 public:
  // omega == 0: standard 1/r Coulomb; omega > 0: long-range erf(omega * r) / r.
  GtoDf(Device& dev, HostBasis orb, HostBasis aux, double omega = 0.0);
  ~GtoDf();
  GtoDf(const GtoDf&) = delete;
  GtoDf& operator=(const GtoDf&) = delete;
  // At most ndev auxiliary columns of B in the device arena, the rest in pinned host memory (read by the GPU
  // over the bus); -1: all on the device, 0: all on the host. Before build().
  void set_b_device_cols(int ndev) { ndev_req_ = ndev; }
  int b_device_cols() const { return nd_; }
  // Work arrays in pinned host memory, streamed over the bus: the B Y cache of exchange_right (per block, one
  // block ahead on the copy stream) and the GIAO BC' (built in occupied chunks, fetched per auxiliary block).
  // Before reserve_exchange_right / the first set_exchange_right.
  void set_work_host(bool on) { work_host_ = on; }
  bool work_host() const { return work_host_; }
  // Direct mode (before build): B is not stored; every product with it recomputes the three-centre integrals
  // (raw_pass) and applies M^-1 = W^T W to the half-transformed integrals (B X = W (Q|mn) X), the occupied
  // columns in chunks that fit. For molecules whose B fits neither the GPU nor pinned host memory.
  void set_direct(bool on) { direct_ = on; }
  bool direct() const { return direct_; }

  int nao() const { return orb_.nsph; }
  int naux() const { return naux_eff_; }
  int naux_raw() const { return aux_.nsph; }
  int unpack_columns() const { return pblk_; }
  const double* window_scale() const { return window_scale_; }
  double omega() const { return omega_; }
  Device& device() { return dev_; }
  const double* orbital_c2s() const { return orb_.c2s; }
  // Half-transformed MO-pair tensor B_{P,ia} (column-major naux x (nocc * nvirt), index P + naux * (a + nvirt * i))
  // on the device for occupied block co (nao x nocc) and virtual block cv (nao x nvirt).
  void mo_ov_tensor(const double* co, int nocc, const double* cv, int nvirt, double* bia) const;
  // Common-window NMR: form all seven ordinary transitions in one unpack.
  // london enters as the raw projection [x,ia,P]; outputs are [x,P,ia].
  // With a valid moments loan, b0 enters holding the raw occupied
  // London projection. Save B0 and all three B1 blocks [I,P,active]
  // into that same loan for the adjoint, without storing AO fields.
  void nmr_transitions(const double* co, int nocc, int ncore, const double* cv, int nv,
                       const double* c1, const double* london, double* b0, double* b1, Arena::Tail moments) const;
  // Same MO-pair tensor with FP32 products and storage.
  void mo_ov_tensor_f32(const double* co, int nocc, const double* cv, int nvirt, float* bia) const;
  // Single-unpack FP32 MO-pair tensor written into host memory (naux x (nocc * nvirt) col-major) using bounded
  // GPU slab scratch (<=256 MiB): eliminates repeated B_j unpacks and skinny-N GEMMs in tiled post-SCF RI.
  void mo_ov_tensor_f32_to_host(const double* co, int nocc, const double* cv, int nvirt, float* h_bia) const;
  // The auxiliary metric in spherical functions (naux_raw x naux_raw, row-major), on the host.
  bool metric(double* out, double* w = nullptr, double lindep = 0);
  bool build_cholesky(double* out, double lindep);
  // W is naux_eff x naux_raw, row-major on the host. Rectangular for spectral compression.
  void build(const double* w, int naux_eff);
  // TenXC: two raw kernels, one packed exchange factor. The Coulomb handle stays independent.
  void build_exchange(GtoDf& j, double a, double cutoff, double tol, double* stats);
  void build_window(double a, double delta, double omega_x, double omega_f, double* w, double* scale);
  void window_view(GtoDf& j, const double* scale);
  // Native admission evidence shared only by the two handles of a
  // response. Report a path when it actually runs, not on allocation.
  enum FieldPath { Projected = 1, Adjoint = 2, Ward = 4, Occupied = 8, Tiled = 16, Transport = 32,
                   Moments = 64, OrbitalMO = 128, OrbitalK = 256, Narrow = 512,
                   WindowRoots = 1024, GroupedChart = 2048 };
  void mark_field_path(FieldPath path) const {
    if (fields_) fields_->paths |= path;
  }
  int window_fields(GtoDf& j, int no, std::size_t zbytes);
  const double* projected_fields(const std::vector<double>& centres, bool partial = false) const;
  bool combined_exchange() const { return exchange_j_ != nullptr; }
  void grad_exchange(const double* x, int ncol, const double* pc, double* ho, double* ha);
  void coulomb(const double* d, double* j);
  // Split mode: coulomb in two parts around an exchange call, which then also does J on the host blocks it
  // stages (one pass over the host part): coulomb_defer(d) before, coulomb_take(j) after (any order is right,
  // blocks the exchange did not visit are done in take).
  bool coulomb_defer(const double* d);  // false: not split (or no staging), use coulomb
  void coulomb_take(double* j);
  // x, y: device nao x ncol column-major; k += K[X, Y] (device nao x nao, column-major).
  void exchange(const double* x, const double* y, int ncol, double* k);
  // Caches B_P Y (y: device nao x ncol) for exchange_right; the first call (or reserve_exchange_right,
  // outside any arena scope) fixes the capacity.
  void reserve_exchange_right(int ncol);
  void set_exchange_right(const double* y, int ncol);
  // Call reserve_exchange_right outside scratch scopes first. The reference caches B X (stored DF)
  // and overwrites k with K[X, X] in FP64. Delta takes x = change from that
  // reference Y and overwrites k with K[x, Y] + K[x, Y]^T + K[x, x] (FP32 products, FP64 sums).
  // Both use device column-major factors nao x ncol and output nao x nao; delta leaves B Y intact.
  void exchange_reference(const double* x, int ncol, double* k);
  void exchange_delta(const double* x, double* k);
  // For nset left factors X_s (x: device nao x (ncol nset), the sets one after another):
  // k_s = sum_P (B_P X_s)(B_P Y)^T, minus its transpose when anti (K of X_s Y^T - Y X_s^T); k: nset blocks
  // nao x nao, overwritten.
  void exchange_right(const double* x, int nset, double* k, bool anti, bool tf32 = false);
  int exchange_right_cols() const { return by_cols_; }
  std::size_t scf_exchange_floor(int nocc) const {
    return b32_.scf_floor(dev_.arena(), nao(), nocc, naux(), pblk_, by_ != nullptr);
  }
  // Host inputs and output, using the in-core B Co cache from the field derivative.
  void giao_occupied(const double* co, const double* rotation, double* out);
  // co: device nao x nocc for K; d: device nao x nao for J (nullptr means zero density);
  // centres: host nao x 3 (each AO's atom). Optional device naux_raw c_ext_far is subtracted
  // from c_fit = M^-1 (P|D) for far-field RI embedding, even when d is null.
  // vj, vk: device 3 x nao x nao (column-major blocks), overwritten; either may be null.
  // reuse_right: set_exchange_right(co, nocc) just populated the device cache for this same Co.
  // With hybrid, instead return the combined field in vj and leave vk as scratch.
  void giao_jk(const double* co, int nocc, const double* d, const std::vector<double>& centres, double* vj, double* vk,
               bool reuse_right = false, std::optional<double> hybrid = std::nullopt,
               const double* c_ext_far = nullptr, const double* host_co = nullptr);
  // Optional second right projection, unweighted [P,x,I,active].
  struct OccupiedLondon {
    const double* co;
    int nocc;
    double* raw;
  };
  // First-order AO-GIAO derivative of the MO-transformed 3-index tensor:
  //   G^x_{R, l r} = sum_{P, mu, nu} W_{R, P} C_L[mu, l] (+1/2 [(R_mu - R_nu) x (mu r nu | P)]_x) C_R[nu, r]
  // for x in {0, 1, 2}, cl (device nao x nL col-major), cr (device nao x nR col-major), centres (host nao x 3).
  // g_out (device 3 * naux_eff * nL * nR, overwritten): index R + naux_eff * (r + nR * (l + nL * x)).
  void giao_mo_tensor(const double* cl, int nL, const double* cr, int nR, const std::vector<double>& centres,
                      double* g_out, Arena::Tail fields = {}, const OccupiedLondon* occupied = nullptr,
                      const double* host_cl = nullptr);
  // Single-pass exact FP64 GIAO exchange K^(1),x[M] (3 x nao x nao, column-major, antisymmetric; same sign
  // convention as giao_jk) for an arbitrary real symmetric AO matrix M (device nao x nao), without eigendecomposition.
  // Supports omega >= 0 and spectrally compressed stored dense DF.
  void giao_k_mat(const double* dm, const std::vector<double>& centres, double* vk);
  // K[M] Co and (optionally) its three total field derivatives. Same Co as set_exchange_right;
  // no assumption of a positive or low-rank M. Device arrays, column-major blocks, output overwritten.
  // Optional j1 receives the explicit London derivative J^(1)[M0] Co only (no orbital motion).
  void exchange_projected(const double* m0, const double* m1, const double* co, const double* co1,
                          const std::vector<double>& centres, double* out, double* j1, const double* host_co);
  // AO-contracted GPU 3-index correlated NMR Lagrangian contractions L^Gamma_{aI} and L^Gamma_{ic} (0th & 1st order)
  // without forming the O(naux * nv^2) virtual-virtual B_{P,ab} tensor (Gauss, JCP 99, 3629 (1993); Loibl & Schutz,
  // JCP 137, 084107 (2012)). All matrix pointers are device buffers (co/co_act/c_core/cv/c1 col-major; gam0/gam1
  // C-order (naux_eff, noc, nv); outputs l0_ai/l1_ai C-order (nv, nocc) and l0_ic/l1_ic C-order (noc, ncore), overwritten).
  void gamma_lagrangian_nmr(const double* co, int nocc, const double* co_act, int noc, const double* c_core, int ncore,
                            const double* cv, int nv, const double* c1, const double* gam0, const double* gam1,
                            const std::vector<double>& centres, double* l0_ai, double* l1_ai, double* l0_ic,
                            double* l1_ic, bool need_mag = true, Arena::Tail fields = {}, Arena::Tail moments = {});
  void giao_nuclei(const NuclearShielding& task, double* d_mat);
  int npair() const { return nao() * (nao() + 1) / 2; }
  std::size_t stored_fit_bytes() const {
    if (direct_ || window_scale_) return 0;
    const std::size_t elem = b_f32_ ? sizeof(float) : sizeof(double);
    return elem * npair_ * naux() + (row_index_ ? sizeof(int) * npair() : 0);
  }
  // exchange() in single precision (unpacked blocks, products and per-block sums in FP32, summed in FP64):
  // about 1e-7 relative, for early SCF cycles
  void set_exchange_single(bool on) {
    k_single_ = on;
    // Free any externally gpuMalloc'd FP32 unpack cache when returning to FP64 so post-SCF / response phases
    // reclaim full VRAM (e.g. ~0.78 GiB/fit on Caffeine, ~2.77 GiB/fit on Cr(CO)6).
    if (!on && b32_.owns_storage()) {
      dev_.sync();
      b32_.release();
    }
  }
  void release_b32_cache() const noexcept { b32_.release(); }
  void exchange_single(const double* x, const double* y, int ncol, double* k, bool tf32);
  // For a single SCF change use B(Y + x/2) as the right factor instead of B Y.
  void exchange_right_single(const double* x, int nset, double* k, bool delta, bool tf32);
  // K of D = L L^T (l: device nao x nocc, localized occupied orbitals, columns grouped): group g holds the
  // orbitals ooff[g] .. ooff[g + 1] - 1 and their AO domain nidx[noff[g] .. noff[g + 1] - 1] (host lists); the AOs
  // paired with the domain (screened shell pairs) are found here. k (nao x nao) overwritten. FP32 when
  // set_exchange_single is on. Stored B only (not split / direct).
  void exchange_local(const double* l, int nocc, const std::vector<int>& noff, const std::vector<int>& nidx,
                      const std::vector<int>& ooff, double* k);
  // c_P = sum_mn B_P,mn d_mn (device naux, W-fitted representation)
  void fit_coeffs(const double* d, double* c);
  // c_raw = M^-1 (P|D) (device naux_raw, raw spherical auxiliary representation; uncompressed DF only).
  void fit_coeffs_raw(const double* d, double* c_raw);
  // J_mn = sum_P (mn|P) c_raw[P] (direct mode uses c_raw; stored B uses c_w = W M c_raw).
  void aux_j_from_coeffs(const double* c_raw, const double* c_w, double* j);
  // Nuclear gradient of E_J - hyb / 4 tr(D K[D]) for D = X X^T (x: device nao x ncol), the energy of these
  // fits (gto_df_grad.cu): per orbital function m the derivative by its centre, h_ao[d nao + m], and per
  // auxiliary function P likewise h_aux[d naux + P] (device, overwritten); the gradient on atom A is the sum
  // over A's functions of both.
  void grad_jk(const double* x, int ncol, double hyb, double* h_ao, double* h_aux, double j_scale = 1.0,
               const double* p_corr = nullptr);
  // Spin-polarized nuclear gradient of j_scale * E_J[D_tot] - hyb/2 (tr(D_a K[D_a]) + tr(D_b K[D_b]))
  // plus optional separable correlated 1-RDM cross-terms (pa_corr, pb_corr).
  void grad_jk_uks(const double* dm_tot, const double* ca, int na, const double* cb, int nb, double hyb, double* h_ao,
                   double* h_aux, double j_scale = 1.0, const double* pa_corr = nullptr,
                   const double* pb_corr = nullptr);
  // Non-separable 3-center + 2-center correlated DF nuclear gradient (RI-MP2, RI-dRPA; uncompressed DF only).
  // co_act (nao x noc col-major), cv (nao x nv col-major), b0_ia & gam0 (C-order naux x noc x nv, device);
  // h_ao (3 x nao), h_aux (3 x naux), device, overwritten.
  void grad_corr(const double* co_act, int noc, const double* cv, int nv, const double* b0_ia, const double* gam0,
                 double* h_ao, double* h_aux);
  void grad_corr_uks(const double* co_a, int noc_a, const double* cv_a, int nv_a, const double* b0_a,
                     const double* gam0_a, const double* co_b, int noc_b, const double* cv_b, int nv_b,
                     const double* b0_b, const double* gam0_b, double* h_ao, double* h_aux);
  // Non-separable 3-center + 2-center DF nuclear gradient for AO-LS-THC (Song & Martinez, JCP 147, 161723 (2017)):
  // d_x_ao (nao x nmu col-major), d_e_bar (naux x nmu col-major = dE/dE_mat),
  // d_l_j_aux (naux x naux symmetric = 0.5*(Theta @ d_dtheta^T + d_dtheta @ Theta^T)), device;
  // h_ao (3 x nao), h_aux (3 x naux), device, overwritten (uncompressed DF only).
  void grad_corr_thc(const double* d_x_ao, int nmu, const double* d_e_bar, const double* d_l_j_aux, double* h_ao,
                     double* h_aux);

  struct DevBasis {
    Shell* shells = nullptr;
    double *exps = nullptr, *coefs = nullptr, *c2s = nullptr;  // c2s: ncart x nsph column-major
    int* sph_start = nullptr;  // per spherical function: its shell's first Cartesian function
    int* sph_cnt = nullptr;    // per spherical function: its shell's Cartesian count
    // Nonzero shell coefficients by spherical column, in Cartesian order.
    int *sph_off = nullptr, *sph_row = nullptr;
    double* sph_val = nullptr;
    int nshell = 0, ncart = 0, nsph = 0;
  };

  const DevBasis& orbital_basis() const { return orb_; }
  const DevBasis& auxiliary_basis() const { return aux_; }
  const HostBasis& orbital_host() const { return orb_h_; }
  const HostBasis& auxiliary_host() const { return aux_h_; }
  const double* fitting_w() const { return w_; }
  const double* rys() const { return rys_; }
  void set_f32_int3c(bool on) { f32_int3c_ = on; }
  bool f32_int3c() const { return f32_int3c_; }

  // u[m + p nao + n nao pb] = B_(P0 + p),mn for p < pb
  void unpack(int p0, int pb, double* u) const;
  void unpack(int p0, int pb, float* u) const;
  // a[r + c lda] = tmp[r + c m] (r < m, c < ncols)
  void copy_rows(const double* tmp, i64 m, double* a, i64 lda, int ncols);
  // t[m + p nao + o nao pb] -> a[m + o nao + (p0 + p) nao oc]
  void perm_block(const double* t, double* a, int p0, int pb, int oc);

  // nvcc requires enclosing methods of extended device lambdas to be public.
  void grad_exchange_contract(const double* gam, const double* lam, double omega, double* ho, double* ha);
  void giao_jk_pass(const double* co, int nocc, const double* d, const std::vector<double>& centres, double* vj,
                    double* vk, bool reuse_right, std::optional<double> hybrid, const double* c_ext_far,
                    const double* w, double omega, const double* host_co = nullptr);
  void giao_k_mat_pass(const double* dm, const std::vector<double>& centres, double* vk, const double* w,
                       double omega);
  void giao_mo_pass(const double* cl, int nL, const double* cr, int nR, const std::vector<double>& centres,
                    double* g_out, const double* w, double omega, Arena::Tail fields = {},
                    const OccupiedLondon* occupied = nullptr, const double* host_cl = nullptr);

 private:

  Device& dev_;
  HostBasis orb_h_, aux_h_;
  double omega_ = 0.0;
  DevBasis orb_, aux_;
  int naux_eff_ = 0;       // packed columns; primary + kept residual for weighted exchange
  Shell* unit_ = nullptr;  // the constant-1 shell (metric)
  double* w_ = nullptr;  // fitting matrix W (W^T W = M^-1), column-major W^T
  bool w_lower_ = false;  // W lower triangular (Cholesky L^-1)
  double* window_scale_ = nullptr;  // K-only borrowed B; sqrt exchange weight per auxiliary column
  GtoDf* exchange_j_ = nullptr;
  double exchange_a_ = 0;
  int lr_rank_ = 0;
  double *wj_ = nullptr, *lr_vectors_ = nullptr, *lr_values_ = nullptr, *res_values_ = nullptr;
  void pack_exchange_raw(double* out);
  template <class F>
  void grad_3c_contract(double omega, i64 work_per_aux, double* h_ao, double* h_aux, F&& assemble);
  double* rys_ = nullptr;
  int ndev_req_ = -1;      // set_b_device_cols
  int nd_ = 0;             // auxiliary columns of B on the device (b_), the rest in bh_
  double* bh_ = nullptr;   // host part: npair x (naux - nd_) (pinned in split mode, pageable in store_f32)
  bool bh_pinned_ = true;  // true iff bh_ was allocated with gpuMallocHost
  double* b_ = nullptr;    // packed: npair x naux (device part: npair x nd_)
  float* b_f32_ = nullptr; // optional device-resident FP32 copy (npair x naux) paired with FP64 pinned bh_
  bool f32_int3c_ = false; // optional FP32 3-center Coulomb / GIAO integrals
  double* bcol(int p) const { return p < nd_ ? b_ + static_cast<i64>(p) * npair_ : bh_ + static_cast<i64>(p - nd_) * npair_; }
  // Host columns p0 .. p0 + pb - 1 (one unpack block, p0 >= nd_) staged on the device: returns the staged copy
  // (the main stream waits for its copy) and prefetches the next host block; release_block after the last use
  // launched on the main stream.
  const double* stage_block(int p0, int pb) const;
  void release_block(const double* staged) const;
  void stage_copy(int slot, int p0) const;
  // Unpacked block p0 in FP32: from the cache (filled on first use) when it fits in free GPU memory, else
  // unpacked into scratch.
  const float* ublock32(int p0, int pb, float* scratch) const;
  mutable ExchangeCache32 b32_;
  mutable double* stage_[2] = {nullptr, nullptr};
  void j_on_block(int p0, int pb, const double* blk) const;  // pending J: the block's c and J part
  mutable bool pj_active_ = false;
  mutable std::vector<char> pj_done_;  // per host block
  double* pj_dp_ = nullptr;            // packed density (npair)
  double* pj_c_ = nullptr;             // fit coefficients (naux)
  double* pj_jp_ = nullptr;            // packed J (npair)
  mutable int stage_p_[2] = {-1, -1};
  mutable int stage_next_ = 0;
  void* copy_stream_ = nullptr;           // gpuStream_t
  void* ev_copy_[2] = {nullptr, nullptr};  // gpuEvent_t: copy into slot done
  void* ev_used_[2] = {nullptr, nullptr};  // gpuEvent_t: main stream done with slot
  int npair_ = 0, pblk_ = 0;  // stored rows per column, auxiliary functions per unpacked block
  int* row_index_ = nullptr;  // triangular AO pair -> B row + 1; zero denotes a screened pair
  bool k_single_ = false;
  // orbital shell pairs (a >= b) with a primitive pair above the 3c kernel's cut for some auxiliary shell
  std::vector<std::pair<int, int>> pairs_;  // sorted by l_a + l_b
  int max_block_shells(int cmax) const;  // most auxiliary shells in one block of <= cmax Cartesian functions
  double* by_ = nullptr;  // B_P Y of set_exchange_right, per block of pblk: [m + p nao + i nao pb] at P0 nao ncol (direct mode: Y itself, nao x ncol)
  bool by_host_ = false;  // by_ in pinned host memory (work_host_)
  bool work_host_ = false, direct_ = false;
  bool exchange_in_core() const { return !direct_ && b_ && nd_ == naux_eff_ && !work_host_ && !by_host_; }
  // copy-stream pipeline events: [0, 1] slot filled / emptied by the copy stream, [2, 3] slot used by the main stream
  void* pev_[4] = {nullptr, nullptr, nullptr, nullptr};
  void ensure_pipe();
  void by_fetch_issue(int p0, double* slot, int s);  // copy stream: block p0 of host by_ into slot s
  const double* by_fetch_wait(double* slot, int s);   // main stream waits for slot s
  void by_used(int s);                                // main stream done with slot s
  // fn(p0, pb, c0, cb, cart, scratch); workspace in doubles per Cartesian auxiliary.
  template <class F>
  void cartesian_blocks(const char* what, i64 workspace, F&& fn);
  // Direct mode needs full spherical panels rather than packed triangles.
  template <class F>
  void raw_pass(i64 workspace, F&& fn);
  // fn(p0, pb, fields, scratch); fields are three raw AO London panels with the native minus sign.
  template <class F>
  void giao_panels(const std::vector<double>& centres, double omega, i64 workspace, F&& fn);
  // a (rows x naux, column-major, ld rows) <- a W^T (wt) or a W, in place (row chunks)
  void mul_w(double* a, i64 rows, bool wt);
  // a[m + o nao + P nao oc] = (B_P co)_mo for co nao x oc
  void co_aux(const double* co, int oc, double* a);
  // direct mode: c_raw_P = sum_mn (P|mn) d_mn; c = M^-1 c_raw; j = sum_P (mn|P) c_P (overwritten)
  void direct_craw(const double* d, double* craw);
  void minv_vec(const double* craw, double* c);
  void direct_j(const double* c, double* j);
  // direct mode: k_s (+)= sum_o (Q|mn) X_s,no (M^-1)_QR (R|kl) Y_lo, s < nset (x: nset sets of ncol columns)
  void direct_exchange(const double* x, int nset, const double* y, int ncol, double* k, bool add);
  bool dj_active_ = false, dj_have_c_ = false;  // direct coulomb_defer: d, its c_raw from the next pass
  double* dj_d_ = nullptr;
  double* dj_c_ = nullptr;
  int by_cols_ = 0, by_cap_ = 0;
  // One response at a time: the view fills the triangle, then the
  // Coulomb projection, its adjoint and the projected K action read it.
  bool saved_orbitals(const std::vector<double>& centres, const double* coeff, int count) const;
  struct WindowFields {
    double* packed = nullptr;
    double* raw = nullptr;
    int columns = 0;
    int paths = 0;
    int no = 0;
    std::vector<double> coeff;
    std::vector<double> centres;
    bool skip = false;
    ~WindowFields();
  };
  std::shared_ptr<WindowFields> fields_;
  struct LondonCache {
    Arena::Tail tail;
    double omega = 0.0;
    bool skip = false;
  } london_;
  template <class Fill>
  std::pair<const double*, i64> london_cartesian(double omega, bool skip, double* scratch, i64 pairs,
                                                int c0, int cb, bool one_panel, Fill&& fill);
};

// Shell Cartesian offsets must be set before upload; the host basis can be shared across ranks.
GtoDf::DevBasis upload_basis(Device& dev, const HostBasis& h, bool dense = true);
void fill_auxiliary_metric(Device& dev, const GtoDf::DevBasis& orb, const GtoDf::DevBasis& aux, const double* rys,
                           double omega, double* z, bool lower);
// Compute (P|Q); optionally return its inverse Cholesky factor to the host or directly into device storage.
bool auxiliary_metric(Device& dev, const GtoDf::DevBasis& orb, const GtoDf::DevBasis& aux, const double* rys,
                      double omega, double* out, double* w, double lindep, double* device_w = nullptr);
// Transform the middle axis of [outer][cart][stride] to columns j0 .. j0 + nj - 1.
// For a sliced auxiliary block (outer == 1), input column zero is Cartesian function cbase.
void sph_axis(Device& dev, const GtoDf::DevBasis& b, int j0, int nj, int cbase, i64 stride, i64 outer,
              const double* in, double* out);
// T^T X T for cb column-major nco x nco orbital blocks (tmp: nco x nao x cb).
void orb_to_sph(Device& dev, const GtoDf::DevBasis& orb, const double* cart, double* tmp, double* out, int cb);
// Transform all three axes directly into out[pair(m,n) + p*npair] for p in [0,pb).
// With a device list of surviving m + n*nao, write just those rows with stride nrows.
void pack_3c(Device& dev, const GtoDf::DevBasis& orb, const GtoDf::DevBasis& aux, int p0, int pb, int c0,
             const double* cart, double* out, const int* rows = nullptr, int nrows = 0);
// In place, for each column-major exchange block: K <- K - K^T.
void antisymmetrize_exchange(Device& dev, int n, int nset, double* k);
// Three column-major blocks: j -= hybrid/2 * (raw_k - raw_k^T).
void giao_potential(Device& dev, int n, double hybrid, double* j, const double* raw_k);

// Reusable magnetic J/K panel in the caller's arena. Accumulate all three
// field axes in double; the final skew subtraction is after the last block.
class GiaoPanel {
 public:
  GiaoPanel(Device& dev, const GtoDf::DevBasis& orb, const GtoDf::DevBasis& aux, int cmax,
            const double* co, int nocc, const double* centres, const double* cfit, const int* row_index);
  void add(int p0, int pb, int c0, const double* cart, i64 component_stride, const double* bco,
           double* vj, double* vk, PhaseTimer* timer = nullptr) const;
  // Split-phase interface for AO-pair-blocked GIAO streaming: call accumulate_fields once per column-shell
  // chunk (do_mirror=false), then finish_k(..., need_mirror=true) once after all chunks complete.
  void accumulate_fields(int p0, int pb, int c0, const double* cart, i64 component_stride, double* vj,
                         int b_sph0, int b_sph1, i64 pair_off, i64 pair_stride, bool do_mirror) const;
  void finish_k(int pb, const double* bco, double* vk, bool need_mirror = false,
                PhaseTimer* timer = nullptr, int p0 = 0) const;
  void save_fields(double* packed, int columns) { packed_ = packed; columns_ = columns; }
  bool save_orbitals(double* raw) {
    if (cof_ || !raw) return false;
    raw_ = raw;
    return true;
  }

 private:
  Device& dev_;
  const GtoDf::DevBasis &orb_, &aux_;
  const double *co_, *centres_, *cfit_;
  const int* row_index_;
  int nocc_;
  double *fields_ = nullptr, *gt_ = nullptr, *gc_ = nullptr;
  double *packed_ = nullptr, *raw_ = nullptr;
  int columns_ = 0;
  float *cof_ = nullptr, *bpf_ = nullptr, *vkf_ = nullptr;
};

}  // namespace ldft::gto
