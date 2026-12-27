// Layer 3 (operators): exchange-correlation over a Gaussian basis on a molecular grid (PLAN.md section 14).
//
// Points (x, y, z, weight) from the caller (PySCF's Becke grids for now), split by recursive bisection into
// compact chunks; per chunk only the shells whose extent (|value| or |gradient| of a Cartesian component above
// 1e-15) reaches its bounding box are kept. Per chunk of ng points the active spherical AO values and
// gradients Phi (4 ng x nact, column-major: rows c ng + g for component c = value, d/dx, d/dy, d/dz) come from
// the Cartesian shells, each shell's block of cart2sph applied in the kernel. Then for a closed-shell density
// D (gathered to the active functions): rho = sum Phi0 (Phi0 D), grad rho = 2 sum Phi_a (Phi0 D), the
// functional per point, and
//   V_mn = sum_g w [vrho phi_m phi_n + 2 vsigma grad rho . (grad phi_m phi_n + phi_m grad phi_n)].
// The GIAO term (London orbitals: the imaginary part of the field derivative of V,
//   g_x,m = (R_m x r)_x / 2 phi_m, V^(x)_mn = int v[g_x,m phi_n] - (m <-> n)) has the same layout.
// Functionals: Slater + PW92 (LDA), PBE, each part scaled (PBE0: exchange 0.75, the rest in the caller's K).
#pragma once

#include <array>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "core/device.hpp"
#include "core/phase_timer.hpp"
#include "numerics/gto_coulomb.hpp"

namespace ldft::gto {

constexpr int kMaxGridCart = 28;  // Cartesian functions of an orbital shell (l <= 6)

enum GtoXcKind : int {
  kGtoLda = 0,
  kGtoPbe = 1,
  kGtoSrPbeDrpa = 2,    // TenXC-v3: CHG-PBE short-range exchange + UEG-fitted sr-dRPA-PBE correlation
  kGtoSrPbe = 3,        // CHG-PBE short-range exchange + pure sr-PBE correlation (for lr-dRPA + lr-SOSEX/AXK)
  kGtoSrLda = 4,        // Savin/GAP short-range LDA exchange + UEG-fitted sr-LDA-dRPA correlation
  kGtoSrHjsDrpa = 5,    // Lever 1: HJS wPBE short-range exchange + UEG-fitted sr-dRPA-PBE correlation
  kGtoSrHjs = 6,        // Lever 1/2: HJS wPBE short-range exchange + pure sr-PBE correlation
  kGtoR2Scan = 7,       // Full-range meta-GGA r2SCAN (Furness et al., JPCL 11, 8208 (2020))
  kGtoSrR2ScanDrpa = 8,     // TenXC-v3 meta-GGA anchor: sr-wr2SCAN exchange + UEG-fitted sr-r2SCAN-dRPA correlation
  kGtoSrR2Scan = 9,         // TenXC-v3 meta-GGA anchor: sr-wr2SCAN exchange + pure sr-r2SCAN correlation
  kGtoSrR2ScanItyhDrpa = 10,      // TenXC-v4: exact ITYH sr-r2SCAN exchange + UEG-fitted sr-r2SCAN-dRPA correlation
  kGtoSrR2ScanItyh = 11,          // TenXC-v4: exact ITYH sr-r2SCAN exchange + pure sr-r2SCAN correlation
  kGtoSrR2ScanItyhSosex = 12,     // TenXC-v6: ITYH sr-r2SCAN x + UEG-matched sr-r2SCAN-SOSEX c (eta >= 0)
  kGtoSrR2ScanItyhAxk = 13,       // TenXC-v6: ITYH sr-r2SCAN x + UEG-matched sr-r2SCAN-AXK c (eta >= 0)
  kGtoSrR2ScanItyhDrpaDamp = 14,  // TenXC-v6: ITYH sr-r2SCAN x + damped non-negative sr-r2SCAN-dRPA c (eta >= 0)
  kGtoSrR2ScanItyhV7 = 15,        // TenXC-v7: ITYH sr-r2SCAN x(omega_x) + 3-range Dyson+MR,OS complementary sr-r2SCAN c
  kGtoXcKindMax = kGtoSrR2ScanItyhV7,
};

LDFT_HD inline bool is_gto_mgga(int kind) {
  return kind == kGtoR2Scan || kind == kGtoSrR2ScanDrpa || kind == kGtoSrR2Scan ||
         kind == kGtoSrR2ScanItyhDrpa || kind == kGtoSrR2ScanItyh ||
         kind == kGtoSrR2ScanItyhSosex || kind == kGtoSrR2ScanItyhAxk || kind == kGtoSrR2ScanItyhDrpaDamp ||
         kind == kGtoSrR2ScanItyhV7;
}
struct GtoXc {
  int kind = kGtoPbe;
  double x_scale = 1.0, c_scale = 1.0;
  double omega = 0.0;        // range-separation parameter mu (bohr^-1) for kGtoSr* (omega_x in v7)
  double omega_c_lo = 0.0;   // TenXC-v7: LR Dyson cutoff omega_lo (if <= 0, falls back to omega)
  double omega_c_hi = 1.5;   // TenXC-v7: MR OS cutoff omega_hi (bohr^-1)
  double c_mr_os = 0.65;     // TenXC-v7: MR OS-MP2 coupling weight
  // TenXC-v7.2 opt-in extensions (default 0 -> identical to v7):
  // - Two-scale SR exchange (Henderson, Izmaylov, Scuseria & Savin, J. Chem. Phys. 128, 194105 (2008)):
  //   adds x_sr2_scale * E_x^{SR-ITYH-r2SCAN}(omega_x2) to the semilocal exchange channel.
  // - mr_mode_xc: 0 = legacy v7 signed omega_c_hi convention; 3 = v7.2 ring_diff; 4 = v8 log_rpa (mr_beta > 0).
  double x_sr2_scale = 0.0;
  double omega_x2 = 0.0;
  int mr_mode_xc = 0;
  double mr_beta = 1.0;
  double mr_eta = 0.0;  // 5 = TenXC v9 Log-RPA with rematched quartic increment
  bool window_source = false;  // common Coulomb J handle, not a split range fit
  bool f32_giao_xc = false;    // optional FP32 SGEMM contractions in vxc_giao / fxc_giao
};

// Host-only spatial split. Order maps sorted positions to the caller's indices.
// A prepared order skips the geometric work; bisection lengths depend only on n and block.
std::vector<std::pair<int, int>> grid_chunks(int n, int ranks, int block, const double* points, int* order);
// PBE potential of n closed-shell points (device): rho and v are n x 4 (rho, grad rho; d e / d rho,
// 2 d e / d sigma grad rho). Points without density get zeros.
void pbe_points(Device& dev, long long n, const double* rho, double* v);
void becke_weights(Device& dev, int natm, const double* atoms, const double* radii, int n,
                   const double* points, const int* owner, double* weights);
// Accumulate Becke partition weight nuclear gradient d/dR_K sum_g w_g f_g into device d_gacc (3 * natm).
// d_pts: device 4 * npoints [x,y,z,w]; d_owner: device npoints; d_vol: device npoints (unpartitioned quadrature
// volumes); d_f: device npoints (dE/dw_g); h_atoms: host 3 * natm (Bohr); h_radii_a: host natm * natm (same table
// as GtoGrid::xc_grad, Becke 1988 / Treutler-Ahlrichs 1995).
void accum_becke_weight_grad(Device& dev, int npoints, const double* d_pts, const int* d_owner,
                             const double* d_vol, const double* d_f, int natm, const double* h_atoms,
                             const double* h_radii_a, double* d_gacc);

class GtoGrid {
 public:
  // Cartesian shell offsets set; borrow the fit's device ncart x nao column-major transform.
  // centres: nao x 3; points: npoints x 4 (x, y, z, w); block: chunk size (0: 4096).
  // For spatially partitioned shards, ranges cover points in order with contiguous [begin,end) chunks.
  GtoGrid(Device& dev, const std::vector<Shell>& shells, const std::vector<double>& exps,
          const std::vector<double>& coefs, const double* c2s, int nao, const std::vector<double>& centres,
          std::span<const double> points, int block = 0,
          const std::vector<std::pair<int, int>>* ranges = nullptr, const int* order = nullptr);
  ~GtoGrid();
  GtoGrid(const GtoGrid&) = delete;
  GtoGrid& operator=(const GtoGrid&) = delete;

  int nao() const { return nao_; }
  int npoints() const { return npoints_; }
  // The density D = X Y^T (x, y: device nao x ncol column-major, y may be x; D symmetric);
  // v: device nao x nao, overwritten; returns (E_xc, electrons).
  // Optional TenXC.screened energy-only subtraction from the same density; not part of E_xc or V_xc.
  // With device_en, write (E_xc, electrons) there instead of returning them to the host per chunk.
  std::pair<double, double> vxc(const GtoXc& xc, const double* x, const double* y, int ncol, double* v,
                                double* screened_ueg = nullptr, double* device_en = nullptr,
                                std::size_t cache_floor = 0);
  // Unrestricted spin-polarized XC (general / range-separated / meta-GGA):
  // D_a = X_a Y_a^T (ncola cols), D_b = X_b Y_b^T (ncolb cols; may be 0).
  // va, vb: device nao x nao, overwritten; returns (E_xc, total_electrons).
  std::pair<double, double> vxc_uks(const GtoXc& xc, const double* xa, const double* ya, int ncola,
                                    const double* xb, const double* yb, int ncolb, double* va, double* vb);
  // Nonlocal VV10 van der Waals correlation (Vydrov & Van Voorhis, J. Chem. Phys. 133, 244103 (2010)):
  // total density D = X Y^T (ncol cols), parameters b > 0, C > 0; writes symmetric AO potential v (nao x nao)
  // and returns (E_c^nl, total_electrons). Always exact FP64.
  std::pair<double, double> vv10(double b, double c, const double* x, const double* y, int ncol, double* v);
  // Spin-polarized XC for D_a = Xa Xa^T (nao x na_occ), D_b = Xb Xb^T (nao x nb_occ; nb_occ == 0 allowed);
  // va, vb: device nao x nao, overwritten; returns {E_xc, nelec_a, nelec_b}.
  std::array<double, 3> vxc_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ,
                                double* va, double* vb);
  // vxc and vxc_uks: density and V products in FP32 (about 1e-7 relative; early SCF cycles)
  void set_single(bool on) { single_ = on; }
  // 0: plain; 1: also store each point's potential and density (the reference); 2: V of (potential - reference)
  // only, its product in FP32 (E_xc and N stay those of the full density); 3: as 2, but x = X - X_r and
  // y = X + X_r (X_r the reference's factor, X aligned to it): rho = rho_ref + sum (Phi x)(Phi y), that product
  // in FP32 (errors ~1e-7 of the change). set_single also takes the density product to FP32.
  void set_mode(int m) { mode_ = m; }
  // Closed-shell density of frozen neighbours on the points (4 x npoints: rho, grad rho; the caller's point order,
  // host; null: none). vxc and vxc_giao then add v_PBE[rho + rho_f] - v_PBE[rho] to the potential and
  // E_PBE[rho + rho_f] - E_PBE[rho] - E_PBE[rho_f] to the energy. LDA / GGA potentials, RKS only.
  void set_frozen_density(const double* rho);
  void set_frozen_orbitals(GtoGrid& source, const double* x, int ncol);  // x: host, nao of source x ncol
  // rho, grad rho of D = 2 X X^T (x: device nao x ncol) on the points: 4 x npoints, the caller's order, host.
  void density_values(const double* x, int ncol, double* rho);
  // The same on the device, chunk-major (4 n values per chunk at 4 p0); out must be zero.
  void density_device(const double* x, int ncol, double* out);
  // v: device 3 x nao x nao (antisymmetric), overwritten. Supports all XC kinds (LDA, GGA, mGGA, SR).
  void vxc_giao(const GtoXc& xc, const double* x, const double* y, int ncol, double* v);
  // va, vb: device 3 x nao x nao (antisymmetric), overwritten. Supports all XC kinds (LDA, GGA, mGGA, SR).
  void vxc_giao_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ, double* va,
                    double* vb);
  // Dobson (1993) / Maximoff-Scuseria (2004) / Bates-Furche (2012) / Holzer-Franzke (JCP 157, 204102, 2022)
  // current-density meta-GGA (c-mGGA) response for tau_tilde = tau_phys - |j|^2 / (2 rho).
  // Caches per-point current weights wt_c = w * v_tau / rho (spin=0 RKS; spin=1,2 UKS alpha,beta) and writes
  // V_curr[j_ext - j_p[D_oo^(1)]] (3 x nao x nao, antisymmetric). l_oo: optional device 3 x nao x ncol
  // satisfying D_oo^(1),x = L_oo^x X^T - X (L_oo^x)^T.
  void vxc_giao_current_rhs(const GtoXc& xc, const double* x, int ncol, const double* l_oo, double* v_curr);
  void vxc_giao_current_rhs_uks(const GtoXc& xc, const double* xa, int na_occ, const double* l_oo_a, const double* xb,
                                int nb_occ, const double* l_oo_b, double* va_curr, double* vb_curr);
  // Paramagnetic current-density CPHF kernel V_curr[j_p[D^(1)]] (3 x nao x nao, antisymmetric) using cached
  // wt_c (spin: 0=RKS, 1=UKS alpha, 2=UKS beta). D^(1),x = L^x X^T - X (L^x)^T (x: nao x ncol, l_pert: 3 x nao x ncol).
  void vxc_current_kernel(int spin, const double* x, int ncol, const double* l_pert, double* v_curr);

  // Cached ground-state density (rho_0, grad rho_0, tau_0) for fused GPU f_xc linear response in correlated NMR
  // Z-vector solves (D_0 = X_0 X_0^T; x0: device nao x ncol0 col-major).
  void fxc_set_ref(const double* x0, int ncol0);
  // Fused single-pass GPU central-FD f_xc[delta_D] reusing cached fxc_rg0_ and phi_cache_:
  //   ncol_d > 0 : delta_D = dX dY^T + dY dX^T (dx, dy: device nao x ncol_d col-major);
  //   ncol_d == 0: delta_D = symmetric AO matrix dx (device nao x nao col-major, dy ignored).
  // When proj_right == false: writes symmetric nao x nao matrix v (device, overwritten).
  // When proj_right == true (requires ncol_d > 0): writes (f_xc[delta_D] @ dY) directly (nao x ncol_d col-major,
  // avoiding the O(nao^2 * ngrid) potential matrix assembly in Z-vector PCG iterations!).
  void fxc_apply(const GtoXc& xc, const double* dx, const double* dy, int ncol_d, double h, double* v,
                 bool proj_right = false);
  // Fused single-pass GPU central-FD dV_xc^(1),x/dD [dm_delta] (3 x nao x nao antisymmetric, overwritten)
  // reusing cached fxc_rg0_ and phi_cache_ for symmetric AO matrix dm_delta (device nao x nao).
  void fxc_giao(const GtoXc& xc, const double* dm_delta, double h, double* v);
  // Dense RKS v8 response. Host inputs/outputs, each orbital block column-major.
  // Cache is scoped to one real Z solve and invalidated by the next fxc_set_ref.
  std::size_t fxc_inner_bytes(int occ) const;
  bool fxc_inner_configure(const GtoXc& xc, const double* co, int occ);
  void fxc_inner_apply(const double* dx, int occ, double* v);
  // A0 Co alone, or [A0 Co, A0 Co1_(x,y,z), A1_(x,y,z) Co] from the same FD pair.
  // False means insufficient scratch: the caller must use the full AO operators.
  bool fxc_project(const GtoXc& xc, const double* dm, const double* right, int occ, bool magnetic, double h, double* v,
                   double* points = nullptr, double scale = 1.);
  // Spin-polarized cached ground-state density (ra, ga, ta, rb, gb, tb: 10 doubles/pt) for fused UKS f_xc
  // linear response (D_0a = Xa0 Xa0^T, D_0b = Xb0 Xb0^T; nb0 == 0 allowed).
  void fxc_set_ref_uks(const double* xa0, int na0, const double* xb0, int nb0);
  // Fused single-pass GPU central-FD UKS f_xc[delta_Da, delta_Db] with tail-positivity step clamp:
  //   na_d >= 0, nb_d >= 0 with (na_d > 0 || nb_d > 0) -> factor mode: delta_Ds = dXs dYs^T + dYs dXs^T;
  //   na_d < 0 && nb_d < 0 -> symmetric AO matrix mode: delta_Da = dxa (nao x nao), delta_Db = dxb (nao x nao).
  // When proj_right == false: writes symmetric nao x nao matrices (va, vb).
  // When proj_right == true (factor mode only): writes (f_xc_a @ dya) into va (nao x na_d) and (f_xc_b @ dyb)
  // into vb (nao x nb_d), avoiding O(nao^2 * ngrid) potential matrix assembly in UKS Z-vector PCG!
  void fxc_apply_uks(const GtoXc& xc, const double* dxa, const double* dya, int na_d, const double* dxb,
                     const double* dyb, int nb_d, double h, double* va, double* vb, bool proj_right = false);
  // Fused single-pass GPU central-FD dV_xc^(1),x_UKS / d(Da, Db) [dma_delta, dmb_delta] (va, vb each 3 x nao x nao
  // antisymmetric) reusing cached fxc_rg0_uks_ and phi_cache_.
  void fxc_giao_uks(const GtoXc& xc, const double* dma_delta, const double* dmb_delta, double h, double* va,
                    double* vb);

  // Nuclear gradient of E_xc = sum_g w_g f(rho_g, sigma_g) for D = X X^T (gto_grid_grad.cu): the orbitals'
  // centres, the points moving with their atoms and the Becke weights' response. atoms: natm x 3 (Bohr);
  // ao_atom: each AO's atom; owner / vol: per point of the caller's list, its atom (< 0: none, weight 0) and
  // its atomic quadrature weight (w = vol P_owner / sum_B P_B); radii_a: natm x natm Becke size adjustments
  // (nu = mu + a_AB (1 - mu^2)); grad: host natm x 3, overwritten. Returns E_xc.
  double xc_grad(const GtoXc& xc, const double* x, int ncol, int natm, const std::vector<double>& atoms,
                 const std::vector<int>& ao_atom, const std::vector<int>& owner, const std::vector<double>& vol,
                 const std::vector<double>& radii_a, double* grad);
  // Spin-polarized nuclear gradient of LDA/PBE E_xc for D_a = Xa Xa^T, D_b = Xb Xb^T (nb_occ == 0 allowed).
  double xc_grad_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ, int natm,
                     const std::vector<double>& atoms, const std::vector<int>& ao_atom,
                     const std::vector<int>& owner, const std::vector<double>& vol,
                     const std::vector<double>& radii_a, double* grad);
  // Fused single-pass nuclear gradient of E_xc[D_0] + Tr[P_corr V_xc[D_0]] (fixed orbitals):
  double xc_grad_relaxed(const GtoXc& xc, const double* xf, int ncol, const double* p_corr, double h, int natm,
                         const std::vector<double>& atoms, const std::vector<int>& ao_atom,
                         const std::vector<int>& owner, const std::vector<double>& vol,
                         const std::vector<double>& radii_a, double* grad);
  double xc_grad_relaxed_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ,
                             const double* pa_corr, const double* pb_corr, double h, int natm,
                             const std::vector<double>& atoms, const std::vector<int>& ao_atom,
                             const std::vector<int>& owner, const std::vector<double>& vol,
                             const std::vector<double>& radii_a, double* grad);
  // Phi of chunk c (4 n x nact) and its second derivatives (6 n x nact: xx, xy, xz, yy, yz, zz).
  void eval_ao2(int c, double* phi, double* hes);

  // Phi of chunk c into phi (4 n x nact): public for the device lambdas.
  void eval_ao(int c, double* phi);
  // Phi of chunk c: from the AO cache (filled on first use) when it fits on the device, else eval_ao into scratch.
  const double* ao(int c, double* scratch, bool fixed_workspace, std::size_t cache_floor = 0);
  // x[act, :] of chunk c into xsub (nact x ncol); acc[act, act] += sub.
  template <class T>
  void gather_rows(int c, const double* x, int ncol, T* xsub);
  template <class T>
  void scatter_add(int c, const T* sub, double* acc);
  // rho, grad rho, the potential factors pv and ew, nw of chunk c (Phi in phi; xs: nact x ncol scratch,
  // px / py: 4 n x ncol)
  // T is the precision of Phi x and Phi y only. Accumulate rho, grad rho and tau in double.
  // For float with distinct factors, xs holds both panels and py follows px.
  template <class T>
  void density(int c, const GtoXc& xc, const T* phi, const double* x, const double* y, int ncol, T* xs,
               T* px, T* py, double* pv, double* ew, double* nw, PhaseTimer* pt = nullptr,
               const double* base = nullptr, double* rg = nullptr);
  // Spin-polarized rho_a, rho_b, grad rho_a, grad rho_b, potential factors pva, pvb (4 n each), ew, nwa, nwb.
  void density_uks(int c, const GtoXc& xc, const double* phi, const double* xa, int na_occ, const double* xb,
                   int nb_occ, double* xsa, double* xsb, double* pxa, double* pxb, double* pva, double* pvb,
                   double* ew, double* nwa, double* nwb, PhaseTimer* pt = nullptr, bool f32 = false);
  // Point-wise XC potential/energy at D_0 and directional central-FD derivative along P_corr for chunk c
  // (from Q0 = Phi D0 and QP = Phi P_corr; called by gto_grid_grad.cu: xc_grad_relaxed[_uks]).
  void xc_pot_and_deriv(int c, const GtoXc& xc, const double* phi, const double* q0, const double* qp, double h,
                        double* pv0, double* pvd, double* ew0, double* ewd);
  void xc_pot_and_deriv_uks(int c, const GtoXc& xc, const double* phi, const double* q0a, const double* q0b,
                            const double* qpa, const double* qpb, double h, double* pv0a, double* pv0b,
                            double* pvda, double* pvdb, double* ew0, double* ewd);

 private:
  Device& dev_;
  int nshell_ = 0, ncart_ = 0, nao_ = 0, npoints_ = 0, block_ = 0;
  bool cartesian_ = false, single_ = false;
  int mode_ = 0;
  double* pv_ref_ = nullptr;  // 5 npoints, chunk-major (4 or 5 n per chunk at 5 p0)
  double* rg_ref_ = nullptr;  // reference rho, grad rho, optional tau
  int ref_kind_ = -1;
  double* pv_ref_uks_ = nullptr;  // lazy 10 npoints (5 alpha + 5 beta per chunk at 10 p0), gpuMalloc
  double* rg_ref_uks_ = nullptr;  // lazy 10 npoints reference (ra, gra, ta, rb, grb, tb), gpuMalloc
  int ref_kind_uks_ = -1;
  static long long next_id();
  const long long id_ = next_id();
  long long frozen_source_ = -1;  // id_ of the grid that frozen_map_ (4 npoints, gpuMalloc) reads from
  i64* frozen_map_ = nullptr;
  double* frozen_ = nullptr;  // 4 npoints, chunk-major (4 n per chunk at 4 p0), gpuMalloc; null: none
  double* wt_c_ = nullptr;   // lazy npoints (RKS Dobson current weight w * v_tau / rho), gpuMalloc
  double* wt_ca_ = nullptr;  // lazy npoints (UKS alpha Dobson current weight), gpuMalloc
  double* wt_cb_ = nullptr;  // lazy npoints (UKS beta Dobson current weight), gpuMalloc
  struct FxcInner;
  std::unique_ptr<FxcInner> fxc_inner_;
  double* fxc_rg0_ = nullptr;  // lazy 5 * npoints reference (rho_0, grad rho_0, tau_0) for fused fxc_apply/fxc_giao
  double* fxc_rg0_uks_ = nullptr;  // lazy 10 * npoints reference (ra, ga, ta, rb, gb, tb) for UKS fxc_apply/giao
  Shell* shells_ = nullptr;
  int* sph_ = nullptr;  // each shell's first spherical function
  struct Chunk {
    int p0, n;          // points
    int s0, ns;         // active shells: act_shell_[s0 .. s0 + ns), their first compact column act_col_[...]
    int a0, na;         // active functions: act_ao_[a0 .. a0 + na)
  };
  std::vector<Chunk> chunks_;
  double* phi_cache_ = nullptr;  // 4 n x na at phi_off_[c]; owned unless borrowed
  Arena::Tail phi_tail_, projection_tail_;
  int projection_chunks_ = 0;
  std::vector<long long> phi_off_;
  std::vector<char> phi_ok_;  // 1: FP64 ready; 2: also converted in the current projection loan
  bool phi_tried_ = false;
  std::vector<int> perm_;  // sorted point -> caller's index
  int nact_max_ = 0;
  int *act_shell_ = nullptr, *act_col_ = nullptr, *act_ao_ = nullptr;
  double *exps_ = nullptr, *coefs_ = nullptr, *centres_ = nullptr, *points_ = nullptr;
  const double* c2s_ = nullptr;
};

}  // namespace ldft::gto
