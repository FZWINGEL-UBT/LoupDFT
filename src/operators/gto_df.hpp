// Layer 3 (operators): density-fitted Coulomb and exchange over a Gaussian basis (PLAN.md section 14).
//
// B_P,mn = sum_Q W_PQ (Q | m n) with W = M^(-1/2) (or its pseudo-inverse) of the auxiliary metric
// M_PQ = (P|Q), all in real spherical functions (cart2sph matrices from the caller). Then
//   J[D]_mn = sum_P B_P,mn sum_kl B_P,kl D_kl,
//   K[X, Y]_mn = sum_P (B_P X)_mi (B_P Y)_ni   (K of the density D = X Y^T; any X, Y with the same columns).
// B is stored on the device for m >= n only, B_P,mn at pair(m, n) + P npair (npair = nao (nao + 1) / 2,
// pair(m, n) = n nao - n (n - 1) / 2 + m - n): J is two products with it. K unpacks blocks of pblk auxiliary
// functions to u[m + p nao + n nao pblk] (p local); then B_P X for the block is one product (nao pblk x ncol)
// and K one more with the contraction over (p, column).
// London orbitals (GIAO): the imaginary parts of the field derivatives of J and K,
//   (g_x mn | P) = -1/2 [(R_m - R_n) x (m r n | P)]_x,  (m r_d n|P) = (m (r - R_n)_d n|P) + R_n,d (m n|P),
// both from one Rys pass per m >= n shell pair (coulomb_3c_r: the b tables to l_b + 1; r_d is symmetric in
// m, n), streamed over auxiliary blocks against c_fit = M^-1 (P|D) and BC'_P = sum_Q (M^-1)_PQ (Q|m n) Co_n,o:
//   vj_x = sum_P (g_x|P) c_fit,P,  vk_x = 2 sum_P (g_x,P Co)(BC'_P)^T - transpose (as molecular_nmr's jk_giao_df
//   before its final sign).
#pragma once

#include <vector>

#include "core/device.hpp"
#include "numerics/gto_coulomb.hpp"

namespace ldft::gto {

struct HostBasis {
  std::vector<Shell> shells;  // cart: offsets filled by the constructor
  std::vector<double> exps, coefs;
  std::vector<double> c2s;  // ncart x nsph, row-major
  int nsph = 0;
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
  double omega() const { return omega_; }
  Device& device() { return dev_; }
  // Half-transformed MO-pair tensor B_{P,ia} (column-major naux x (nocc * nvirt), index P + naux * (a + nvirt * i))
  // on the device for occupied block co (nao x nocc) and virtual block cv (nao x nvirt).
  void mo_ov_tensor(const double* co, int nocc, const double* cv, int nvirt, double* bia) const;
  // Same MO-pair tensor with FP32 products and storage.
  void mo_ov_tensor_f32(const double* co, int nocc, const double* cv, int nvirt, float* bia) const;
  // The auxiliary metric in spherical functions (naux_raw x naux_raw, row-major), on the host.
  std::vector<double> metric();
  // Builds B with the fitting matrix W (naux_raw x naux_raw, row-major, host).
  void build(const std::vector<double>& w);
  // Builds spectrally compressed B with rectangular W_r (naux_eff x naux_raw, row-major, naux_eff <= naux_raw).
  void build(const std::vector<double>& w, int naux_eff);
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
  // For nset left factors X_s (x: device nao x (ncol nset), the sets one after another):
  // k_s = sum_P (B_P X_s)(B_P Y)^T, minus its transpose when anti (K of X_s Y^T - Y X_s^T); k: nset blocks
  // nao x nao, overwritten.
  void exchange_right(const double* x, int nset, double* k, bool anti);
  int exchange_right_cols() const { return by_cols_; }
  // co: device nao x nocc (may be nullptr when nocc == 0 or vk == nullptr); d: device nao x nao (may be nullptr
  // when vj == nullptr); centres: host nao x 3 (each AO's atom); c_ext_far: optional device naux_raw vector
  // subtracted from c_fit = M^-1 (P|D) for exact zero-cost far-field RI embedding GIAO
  // (V_ext_far = -sum_P (mn|P) c_ext_far[P]); vj, vk: device 3 x nao x nao (either may be nullptr), overwritten.
  void giao_jk(const double* co, int nocc, const double* d, const std::vector<double>& centres, double* vj, double* vk,
               const double* c_ext_far = nullptr);
  // First-order AO-GIAO derivative of the MO-transformed 3-index tensor:
  //   G^x_{R, l r} = sum_{P, mu, nu} W_{R, P} C_L[mu, l] (+1/2 [(R_mu - R_nu) x (mu r nu | P)]_x) C_R[nu, r]
  // for x in {0, 1, 2}, cl (device nao x nL col-major), cr (device nao x nR col-major), centres (host nao x 3).
  // g_out (device 3 * naux_eff * nL * nR, overwritten): index R + naux_eff * (r + nR * (l + nL * x)).
  void giao_mo_tensor(const double* cl, int nL, const double* cr, int nR, const std::vector<double>& centres,
                      double* g_out);
  // Single-pass exact FP64 GIAO exchange K^(1),x[M] (3 x nao x nao, column-major, antisymmetric; same sign
  // convention as giao_jk) for an arbitrary real symmetric AO matrix M (device nao x nao), without eigendecomposition.
  // Supports omega >= 0 and spectrally compressed stored dense DF.
  void giao_k_mat(const double* dm, const std::vector<double>& centres, double* vk);
  // AO-contracted GPU 3-index correlated NMR Lagrangian contractions L^Gamma_{aI} and L^Gamma_{ic} (0th & 1st order)
  // without forming the O(naux * nv^2) virtual-virtual B_{P,ab} tensor (Gauss, JCP 99, 3629 (1993); Loibl & Schutz,
  // JCP 137, 084107 (2012)). All matrix pointers are device buffers (co/co_act/c_core/cv/c1 col-major; gam0/gam1
  // C-order (naux_eff, noc, nv); outputs l0_ai/l1_ai C-order (nv, nocc) and l0_ic/l1_ic C-order (noc, ncore), overwritten).
  void gamma_lagrangian_nmr(const double* co, int nocc, const double* co_act, int noc, const double* c_core, int ncore,
                            const double* cv, int nv, const double* c1, const double* gam0, const double* gam1,
                            const std::vector<double>& centres, double* l0_ai, double* l1_ai, double* l0_ic,
                            double* l1_ic);
  int npair() const { return npair_; }
  // exchange() in single precision (unpacked blocks, products and per-block sums in FP32, summed in FP64):
  // about 1e-7 relative, for early SCF cycles
  void set_exchange_single(bool on) { k_single_ = on; }
  void exchange_single(const double* x, const double* y, int ncol, double* k);
  void exchange_right_single(const double* x, int nset, double* k);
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
  void grad_jk(const double* x, int ncol, double hyb, double* h_ao, double* h_aux);
  // Spin-polarized nuclear gradient of E_J[D_tot] - hyb/2 (tr(D_a K[D_a]) + tr(D_b K[D_b])) where
  // D_a = ca ca^T (nao x na), D_b = cb cb^T (nao x nb; nb == 0 allowed), D_tot = dm_tot (or D_a + D_b if nullptr).
  void grad_jk_uks(const double* dm_tot, const double* ca, int na, const double* cb, int nb, double hyb, double* h_ao,
                   double* h_aux);

  struct DevBasis {
    Shell* shells = nullptr;
    double *exps = nullptr, *coefs = nullptr, *c2s = nullptr;  // c2s: ncart x nsph column-major
    int* sph_start = nullptr;  // per spherical function: its shell's first Cartesian function
    int* sph_cnt = nullptr;    // per spherical function: its shell's Cartesian count
    int nshell = 0, ncart = 0, nsph = 0;
  };

  DevBasis upload(HostBasis& h);
  // (public for the device lambdas)
  // out[a + (j - j0) os_j + o os_o] = sum over the shell of j of c2s[c, j] in[a + (c - cbase) is_j + o is_o]
  void sph_axis(const DevBasis& b, int j0, int nj, int cbase, i64 na, i64 nouter, const double* in, i64 is_j,
                i64 is_o, double* out, i64 os_j, i64 os_o);
  // pack / unpack (public for the device lambdas)
  void pack_block(const double* full, int p0, int pb);  // full[m + n nao + p nao^2] -> b_
  void pack_block_into(const double* full, int pb, double* out);  // full -> out[pair(m, n) + p npair]
  // u[m + p nao + n nao pb] = B_(P0 + p),mn for p < pb
  void unpack(int p0, int pb, double* u) const;
  void unpack(int p0, int pb, float* u) const;
  // T^T X T for cb column-major nco x nco orbital blocks (tmp: nco x nao x cb)
  void orb_to_sph(const double* cart, double* tmp, double* out, int cb);
  // a[r + c lda] = tmp[r + c m] (r < m, c < ncols)
  void copy_rows(const double* tmp, i64 m, double* a, i64 lda, int ncols);
  // t[m + p nao + o nao pb] -> a[m + o nao + (p0 + p) nao oc]
  void perm_block(const double* t, double* a, int p0, int pb, int oc);

 private:

  Device& dev_;
  HostBasis orb_h_, aux_h_;
  double omega_ = 0.0;
  DevBasis orb_, aux_;
  int naux_eff_ = 0;       // effective auxiliary columns in B (<= aux_.nsph when spectrally compressed)
  Shell* unit_ = nullptr;  // the constant-1 shell (metric)
  double* w_ = nullptr;  // fitting matrix W (W^T W = M^-1), column-major W^T
  bool w_lower_ = false;  // W lower triangular (Cholesky L^-1)
  double* rys_ = nullptr;
  int ndev_req_ = -1;      // set_b_device_cols
  int nd_ = 0;             // auxiliary columns of B on the device (b_), the rest in bh_
  double* bh_ = nullptr;   // pinned host part: npair x (naux - nd_)
  double* b_ = nullptr;    // packed: npair x naux (device part: npair x nd_)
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
  mutable float* b32_ = nullptr;
  mutable bool b32_tried_ = false;
  mutable std::vector<char> b32_ok_;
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
  int npair_ = 0, pblk_ = 0;  // auxiliary functions per unpacked block
  bool k_single_ = false;
  // orbital shell pairs (a >= b) with a primitive pair above the 3c kernel's cut for some auxiliary shell
  std::vector<std::pair<int, int>> pairs_;  // sorted by l_a + l_b
  static constexpr int kPairSmallMaxL = (kSmallL > kSmallLR ? kSmallL : kSmallLR) > kSmallLIp
                                            ? (kSmallL > kSmallLR ? kSmallL : kSmallLR)
                                            : kSmallLIp;
  int pair_upto_[kPairSmallMaxL + 1] = {};  // pairs with l_a + l_b <= L
  // Triples of the listed pairs with auxiliary shells s0 .. s1 - 1, those with l_a + l_b + l_c <= lmax
  // first; returns their number.
  int max_block_shells(int cmax) const;  // most auxiliary shells in one block of <= cmax Cartesian functions
  // two_center_only: pairs with both shells on one centre left out (GIAO)
  int block_triples(int s0, int s1, std::vector<Triple>& tr, int lmax, bool two_center_only = false) const;
  std::vector<Shell> all_h_;  // orbital then auxiliary shells (host copy of the device list, l for the 3c split)
  double* by_ = nullptr;  // B_P Y of set_exchange_right, per block of pblk: [m + p nao + i nao pb] at P0 nao ncol (direct mode: Y itself, nao x ncol)
  bool by_host_ = false;  // by_ in pinned host memory (work_host_)
  bool work_host_ = false, direct_ = false;
  // copy-stream pipeline events: [0, 1] slot filled / emptied by the copy stream, [2, 3] slot used by the main stream
  void* pev_[4] = {nullptr, nullptr, nullptr, nullptr};
  void ensure_pipe();
  void by_fetch_issue(int p0, double* slot, int s);  // copy stream: block p0 of host by_ into slot s
  const double* by_fetch_wait(double* slot, int s);   // main stream waits for slot s
  void by_used(int s);                                // main stream done with slot s
  // Three-centre integrals over all auxiliary blocks: fn(p0, pb, full, scratch) with
  // full[m + n nao + p nao^2] = (m n | P0 + p) in spherical functions and scratch_per_c bytes per (Cartesian)
  // auxiliary function of the block for the caller.
  template <class F>
  void raw_pass(const char* what, double scratch_per_c, F&& fn);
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
};

}  // namespace ldft::gto
