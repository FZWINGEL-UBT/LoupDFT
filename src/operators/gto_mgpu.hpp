// Layer 3 (operators): multi-GPU coordination for the native molecular Gaussian engine (PLAN.md section 15.1, stage D).
//
// Runs G ranks in one process (one host thread and Device per GPU via Core's Comm + RankThreads, zero MPI):
//  - Distributed dense DF: auxiliary columns P are split across the G GPUs (round-robin for triangular W load
//    balance), dividing B, B Y (CPHF cache), and BC' (GIAO) VRAM by G, while build, J, K, exchange_right, and
//    giao_jk divide both 3-centre integrals and GEMM work by G.
//  - Distributed XC grid (GtoGrid): spatial point chunks assigned across GPUs by cost; vxc (plain and incremental
//    modes 1/2/3), vxc_giao, and xc_grad reduce the nao x nao (or 3 x nao x nao) matrices and scalars.
//  - Distributed COSX (GtoSnK): spatial point chunks assigned across GPUs; S_num is summed to form global Q = S S_num^-1,
//    and exchange / exchange_right sum the linear partial matrices across ranks.
#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/comm.hpp"
#include "core/device.hpp"
#include "operators/gto_df.hpp"
#include "operators/gto_grid.hpp"
#include "operators/gto_snk.hpp"

namespace ldft::gto {

struct GtoMgpuRank;
struct CoreGiao;

class GtoMgpu {
 public:
  GtoMgpu(std::vector<int> gpus, HostBasis orb, HostBasis aux, double arena_gib, double omega = 0.0);
  ~GtoMgpu();
  GtoMgpu(const GtoMgpu&) = delete;
  GtoMgpu& operator=(const GtoMgpu&) = delete;

  int grid_npoints() const { return grid_npoints_; }
  int nao() const { return orb_h_.nsph; }
  int naux() const { return naux_eff_; }
  int naux_raw() const { return aux_h_.nsph; }
  double omega() const { return omega_; }
  int npair() const { return orb_h_.nsph * (orb_h_.nsph + 1) / 2; }
  std::size_t stored_fit_bytes() const;
  int ngpu() const { return static_cast<int>(gpus_.size()); }
  std::string backend() const;
  void rank_layout(int rank, int* gpu, int* fitted, int* raw, int* grid, int* cosx) const;

  bool metric(double* out, double* w = nullptr, double lindep = 0);
  bool build_cholesky(double* out, double lindep, int* prepared = nullptr, const CoreGiao* core = nullptr);
  void build(const double* w);
  void build(const double* w, int naux_eff);

  void set_exchange_single(bool on);
  void set_xc_mode(int mode);

  void eigh(int n, const double* f, const double* s, double* w, double* c);
  void scf_residual(const double* f, const double* s, const double* co, int nocc, double* err);
  // Root: arguments are device pointers on rank zero. Distribute inputs and leave
  // the reduced result there on its stream, never staging an AO matrix on the host.
  enum class Memory { Host, Root };
  Device& root_device();
  void coulomb(const double* d, double* j, Memory mem = Memory::Host);
  void exchange(const double* x, const double* y, int ncol, double* k, Memory mem = Memory::Host, bool tf32 = false);
  void set_exchange_right(const double* y, int ncol, Memory mem = Memory::Host);
  int exchange_right_cols() const { return by_cols_; }
  enum class RightOp { Product, Antisymmetric, ScfDelta, Reference };
  // A host Product with co returns K Co in the same layout as x.
  void exchange_right(const double* x, int nset, RightOp op, double* k, Memory mem = Memory::Host,
                      bool tf32 = false, const double* co = nullptr);
  // With a hybrid fraction, return (minus_J - hybrid/2 minus_K) Co in vj instead of both AO matrices.
  // vj or vk may be nullptr to skip J or K respectively (nocc == 0 skips K); c_ext_far optionally subtracts
  // a raw-aux external field vector from c_fit (for implicit solvation / embedding).
  void giao_jk(const double* co, int nocc, const double* d, const std::vector<double>& centres, double* vj,
               double* vk, std::optional<double> hybrid = std::nullopt, const double* c_ext_far = nullptr);
  void giao_occupied(const double* co, const double* rotation, double* out);
  void core_giao(const CoreGiao& task);
  void giao_nuclei(const NuclearShielding& task);

  // Distributed MO 3-index tensor B_{P, l r} (out: host (nL, nR, naux_eff) C-order, P fastest).
  void mo_ov_tensor(const double* cl, int nL, const double* cr, int nR, double* out);
  // Device-resident variants on root_device() for ri_drpa / ri_drpa_uks on multi-GPU fits.
  void mo_ov_tensor_dev(const double* d_cl, int nL, const double* d_cr, int nR, double* d_out);
  void mo_ov_tensor_dev_f32(const double* d_cl, int nL, const double* d_cr, int nR, float* d_out);
  // Distributed GIAO MO 3-index derivative G^x_{P, l r} (g_out: host (3, nL, nR, naux_eff) C-order, P fastest).
  void giao_mo_tensor(const double* cl, int nL, const double* cr, int nR, const std::vector<double>& centres,
                      double* g_out);
  // Distributed GIAO exchange K^(1)[M] for a general real symmetric AO matrix M (dm: host nao x nao, vk: host 3 x nao x nao).
  void giao_k_mat(const double* dm, const std::vector<double>& centres, double* vk);
  // Distributed fused correlated NMR 3-index Gamma Lagrangian (0th & optional 1st order) on GPU.
  // All matrix/tensor arguments are host pointers; when need_mag == false, c1/gam1/l1_ai/l1_ic may be nullptr.
  void gamma_lagrangian_nmr(const double* co, int nocc, const double* co_act, int noc, const double* c_core, int ncore,
                            const double* cv, int nv, const double* c1, const double* gam0, const double* gam1,
                            const std::vector<double>& centres, double* l0_ai, double* l1_ai, double* l0_ic,
                            double* l1_ic, bool need_mag = true);

  void set_grid(std::span<const double> points, const std::vector<double>& centres, int block, const int* order);
  void grid_weights(int natm, const double* atoms, const double* radii, int n,
                    const double* points, const int* owner, double* weights);
  std::pair<double, double> vxc(const GtoXc& xc, const double* x, const double* y, int ncol, double* v,
                               double* device_en = nullptr);
  std::pair<double, double> vxc_uks(const GtoXc& xc, const double* xa, const double* ya, int ncola, const double* xb,
                                    const double* yb, int ncolb, double* va, double* vb);
  std::array<double, 3> vxc_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ,
                                double* va, double* vb);
  void vxc_giao(const GtoXc& xc, const double* x, const double* y, int ncol, double* v, bool project = false);
  void vxc_giao_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ, double* va,
                    double* vb);
  // Distributed Dobson (1993) / Maximoff-Scuseria (2004) / Bates-Furche (2012) / Holzer-Franzke (JCP 157,
  // 204102, 2022) c-mGGA current-density GIAO RHS and paramagnetic CPHF current kernel across grid shards.
  void vxc_giao_current_rhs(const GtoXc& xc, const double* x, int ncol, const double* l_oo, double* v_curr);
  void vxc_giao_current_rhs_uks(const GtoXc& xc, const double* xa, int na_occ, const double* l_oo_a, const double* xb,
                                int nb_occ, const double* l_oo_b, double* va_curr, double* vb_curr);
  void vxc_current_kernel(int spin, const double* x, int ncol, const double* l_pert, double* v_curr);

  // Distributed fused f_xc linear-response & GIAO-f_xc operators across grid shards (RKS & UKS).
  void fxc_set_ref(const double* x0, int ncol0);
  void fxc_apply(const GtoXc& xc, const double* dx, const double* dy, int ncol_d, double h, double* v,
                 bool proj_right = false);
  void fxc_giao(const GtoXc& xc, const double* dm_delta, double h, double* v);
  void fxc_set_ref_uks(const double* xa0, int na0, const double* xb0, int nb0);
  void fxc_apply_uks(const GtoXc& xc, const double* dxa, const double* dya, int na_d, const double* dxb,
                     const double* dyb, int nb_d, double h, double* va, double* vb, bool proj_right = false);
  void fxc_giao_uks(const GtoXc& xc, const double* dma_delta, const double* dmb_delta, double h, double* va,
                    double* vb);
  double xc_grad(const GtoXc& xc, const double* x, int ncol, int natm, const std::vector<double>& atoms,
                 const std::vector<int>& ao_atom, const std::vector<int>& owner, const std::vector<double>& vol,
                 const std::vector<double>& radii_a, double* grad);

  std::vector<double> snk_set_grid(std::span<const double> points, int block);
  void snk_set_q(const std::vector<double>& q);
  void snk_exchange(const double* x, const double* y, int ncol, double* k, bool update, Memory mem = Memory::Host);
  void snk_set_right(const double* y, int ncol);
  int snk_right_cols() const { return snk_right_cols_; }
  void snk_exchange_right(const double* x, int nset, bool anti, double* k, Memory mem = Memory::Host);

 private:
  bool reserve_dipoles();
  std::vector<int> prepare_fit_rows();
  void build_fit(const double* w, const std::vector<int>& rows, int naux_eff);
  std::vector<int> gpus_;
  HostBasis orb_h_, aux_h_;
  double omega_ = 0.0;
  int naux_eff_ = 0;
  std::vector<std::pair<int, int>> pairs_;
  bool single_ = false;
  int xc_mode_ = 0;
  int by_cols_ = 0;
  std::vector<double> right_y_;  // exact host key for reuse of B Co by GIAO
  int snk_right_cols_ = 0;
  int grid_npoints_ = 0;
  bool distinct_gpus_ = true;
  std::vector<std::unique_ptr<Comm>> comms_;
  std::unique_ptr<RankThreads> threads_;
  std::vector<std::unique_ptr<GtoMgpuRank>> ranks_;
  std::vector<int> s_first_, s_last_;  // auxiliary shell range per rank
  std::vector<int> q_first_, q_last_;  // spherical auxiliary function range per rank
  std::vector<int> aux_sph_off_;       // spherical offset per auxiliary shell (size naux_shell + 1)
  std::vector<std::vector<int>> grid_pt_idx_;  // original point indices per rank (for xc_grad)
};

}  // namespace ldft::gto
