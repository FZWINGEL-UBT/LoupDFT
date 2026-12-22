// Layer 3 (operators): GPU implicit solvation (SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE, O(N) ddCOSMO / ddPCM)
// and variational Thole-damped induced-dipole Polarizable Embedding (PE).
//
// References:
//   - York & Karplus, J. Phys. Chem. A 103, 11060 (1999) (Smooth COSMO / Gaussian-blurred cavity charges).
//   - Lange & Herbert, J. Chem. Phys. 133, 244111 (2010) (SwIG / ISWIG PCM & smooth nuclear gradients).
//   - Cances, Maday, Stamm, J. Chem. Phys. 139, 054111 (2013) (ddCOSMO domain decomposition).
//   - Lipparini, Stamm, Cances, Maday, Mennucci, J. Chem. Theory Comput. 9, 3637 (2013) (ddCOSMO gradients).
//   - Lipparini et al., J. Chem. Phys. 141, 184108 (2014) (ddCOSMO QM/SCF linear scaling).
//   - Stamm, Cances, Lipparini, Maday, J. Chem. Phys. 144, 054101 (2016) (ddPCM).
//   - Thole, Chem. Phys. 59, 341 (1981); van Duijnen & Swart, J. Phys. Chem. A 102, 2399 (1998).
//   - Olsen, Aidas, Kongsted, J. Chem. Theory Comput. 6, 3721 (2010) (Polarizable Embedding).
#pragma once

#include <vector>

#include "core/device.hpp"
#include "core/types.hpp"
#include "numerics/gto_ext1e.hpp"
#include "operators/gto_df.hpp"

namespace ldft::gto {

// Owns device arrays for a Gaussian basis (shells, primitives, c2s, shell_atom, screened pair lists)
// allocated via gpuMalloc so arena scratch remains completely free across calls.
class GtoExtBasis {
 public:
  GtoExtBasis() = default;
  ~GtoExtBasis();
  GtoExtBasis(const GtoExtBasis&) = delete;
  GtoExtBasis& operator=(const GtoExtBasis&) = delete;

  void init(Device& dev, const HostBasis& hb, const std::vector<int>& shell_atom, bool build_pairs);
  void release();

  const ExtBasis& view() const { return view_; }
  const ExtPairs& pairs() const { return pairs_; }
  const ExtPairs& pairs_2c() const { return pairs_2c_; }
  const HostBasis& host() const { return host_; }
  int nao() const { return view_.nsph; }
  int nshell() const { return view_.nshell; }

 private:
  Device* dev_ = nullptr;
  HostBasis host_;
  ExtBasis view_{};
  ExtPairs pairs_{};
  ExtPairs pairs_2c_{};
  Shell* d_shells_ = nullptr;
  double* d_exps_ = nullptr;
  double* d_coefs_ = nullptr;
  double* d_c2s_ = nullptr;
  int* d_shell_atom_ = nullptr;
  int* d_pa_ = nullptr;
  int* d_pb_ = nullptr;
  int* d_pa2_ = nullptr;
  int* d_pb2_ = nullptr;
};

// ========================================================================================================
// GtoPcm: Matrix-free GPU SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE
// ========================================================================================================

enum class PcmMethod : int {
  kCpcm = 0,
  kCosmo = 1,
  kIefpcm = 2,
  kSsvpe = 3,
};

class GtoPcm {
 public:
  explicit GtoPcm(Device& dev) : dev_(dev) {}
  ~GtoPcm();
  GtoPcm(const GtoPcm&) = delete;
  GtoPcm& operator=(const GtoPcm&) = delete;

  // Builds smooth SwIG (swig_mode == 0) or ISWIG (swig_mode == 1) cavity on atomic Lebedev grids.
  // atom_coords: (natm, 3) Bohr; atom_charges: (natm); atom_radii: (natm) Bohr;
  // leb_xyz: (nleb, 3) unit sphere; leb_w: (nleb) weights summing to 4*pi; xi_leb: York-Karplus/Lange-Herbert XI.
  void setup(int natm, const double* atom_coords, const double* atom_charges, const double* atom_radii, int nleb,
             const double* leb_xyz, const double* leb_w, double xi_leb, PcmMethod method, double eps,
             int swig_mode = 0);

  // Solves PCM equations for symmetric density d_dm_sph (device nao x nao), computes solvation energy E_PCM,
  // and writes the symmetric Fock reaction-field matrix to d_v_out (device nao x nao).
  // Fixed external Gaussian charges and dipoles (host arrays; dipoles, zetas nullable) that polarize the continuum
  // together with the solute's density. Replaces the previous set; nsites = 0 removes it.
  void set_sites(int nsites, const double* coords, const double* charges, const double* dipoles, const double* zetas);
  double solve(const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* d_dm_sph, double* d_v_out,
               double tol = 1e-12, int max_iter = 200);

  // GIAO magnetic-field derivative H1_PCM (3 x nao x nao C row-major, device) using converged q_sym.
  void giao_h1(const ExtBasis& orb, const ExtPairs& pairs_2c, const double* rys, double* d_h1_out) const;

  // Exact analytic SwIG cavity + electrostatic nuclear gradient (natm x 3 C row-major, device, overwritten).
  void grad(const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* d_dm_sph,
            double* d_grad_out) const;

  // Matrix-free tiled GPU matvecs & iterative solvers (public for device lambdas).
  void apply_S(const double* x, double* y) const;
  void apply_D(const double* x, double* y, bool transpose) const;
  void apply_K(const double* x, double* y, bool transpose) const;
  void apply_R(const double* x, double* y, bool transpose) const;
  double solve_cg(const double* rhs, double* x, double tol, int max_iter);
  double solve_gmres(const double* rhs, double* x, bool transpose, double tol, int max_iter);

  int npoints() const { return npts_; }
  int natm() const { return natm_; }
  int last_iters() const { return last_iters_; }
  double last_residual() const { return last_res_; }
  const double* d_coords() const { return d_coords_; }
  const double* d_zetas() const { return d_zetas_; }
  const double* d_q_sym() const { return d_q_sym_; }
  const double* d_area() const { return d_area_; }
  const double* d_phi() const { return d_phi_; }

 private:
  void free_buffers();

  Device& dev_;
  PcmMethod method_ = PcmMethod::kCpcm;
  int swig_mode_ = 0;
  int natm_ = 0;
  int npts_ = 0;
  double eps_ = 78.3553;
  double f_eps_ = 0.0;
  bool has_guess_ = false;
  int last_iters_ = 0;
  double last_res_ = 0.0;

  // Cavity geometry and atom data on device
  double* d_atom_coords_ = nullptr;   // natm x 3
  double* d_atom_charges_ = nullptr;  // natm
  double* d_atom_radii_ = nullptr;    // natm
  double* d_r_in_ = nullptr;          // natm (SwIG)
  double* d_r_sw_ = nullptr;          // natm (SwIG)

  double* d_coords_ = nullptr;   // npts x 3
  double* d_normals_ = nullptr;  // npts x 3
  double* d_zetas_ = nullptr;    // npts
  double* d_weights_ = nullptr;  // npts
  double* d_F_ = nullptr;        // npts (switching function)
  double* d_area_ = nullptr;     // npts (w * R^2 * F)
  double* d_r_vdw_ = nullptr;    // npts
  double* d_s_diag_ = nullptr;   // npts
  double* d_d_diag_ = nullptr;   // npts
  double* d_k_inv_ = nullptr;    // npts (Jacobi preconditioner 1 / K_ii)
  int* d_owner_ = nullptr;       // npts (QM atom index)

  // Persistent state across SCF iterations (for warm starts, GIAO, and gradients)
  double* d_v_ext_ = nullptr;   // potential of the external sites on the surface (set_sites), or null
  double* d_v_nuc_ = nullptr;  // npts
  double* d_phi_ = nullptr;    // npts
  double* d_q_ = nullptr;      // npts
  double* d_y_adj_ = nullptr;  // npts (K^T y = phi)
  double* d_q_sym_ = nullptr;  // npts (0.5 * (q + R^T y))
};

// ========================================================================================================
// GtoDdCosmo: O(N) GPU domain-decomposition COSMO & ddPCM
// ========================================================================================================

class GtoDdCosmo {
 public:
  explicit GtoDdCosmo(Device& dev) : dev_(dev) {}
  ~GtoDdCosmo();
  GtoDdCosmo(const GtoDdCosmo&) = delete;
  GtoDdCosmo& operator=(const GtoDdCosmo&) = delete;

  // Builds overlapping sphere cavity, real spherical harmonics Y_lm (up to lmax, default 6),
  // sparse neighbor graph, and O(N) coupling blocks L (and double-layer blocks D for ddPCM).
  void setup(int natm, const double* atom_coords, const double* atom_charges, const double* atom_radii, int nleb,
             const double* leb_xyz, const double* leb_w, int lmax, double eta, double eps, bool is_ddpcm);

  // Sets the molecular volume quadrature grid (e.g., Becke atomic grid) for Psi and V_psi on GPU.
  // grid_coords: (ngrid, 3) Bohr; grid_weights: (ngrid) full quadrature weights (including Becke weights);
  // grid_owner: (ngrid) owning atom index; grid_vol: (ngrid) raw atomic spherical volume weight (before Becke,
  // optional for gradient); becke_radii_a: (natm x natm) Treutler-Ahlrichs size adjustments (optional for grad).
  void set_vol_grid(int ngrid, const double* grid_coords, const double* grid_weights, const int* grid_owner,
                    const double* grid_vol = nullptr, const double* becke_radii_a = nullptr);

  // Solves ddCOSMO or ddPCM equations on GPU for symmetric density d_dm_sph (device nao x nao),
  // writes symmetric reaction-field Fock matrix to d_v_out (device nao x nao), and returns solvation energy.
  double solve(const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* d_dm_sph, double* d_v_out,
               double tol = 1e-11, int max_iter = 200);

  // Exact gauge-invariant GIAO H1_dd (3 x nao x nao C row-major, device) from converged X and S.
  void giao_h1(const ExtBasis& orb, const ExtPairs& pairs_2c, const double* rys, const double* d_ao_centers,
               double* d_h1_out) const;

  // Exact analytic nuclear gradient (natm x 3 C row-major, device, overwritten).
  void grad(const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* d_dm_sph,
            double* d_grad_out) const;

  // Sparse O(N) GPU matvecs & solvers (public for device lambdas).
  void apply_L(const double* x, double* y, bool transpose) const;
  void apply_D_ddpcm(const double* x, double* y, bool transpose) const;
  void apply_B_ddpcm(const double* x, double* y, double diag_scale, bool transpose) const;
  void solve_L_diis(const double* rhs, double* x, bool transpose, double tol, int max_iter);
  void solve_B_gmres(const double* rhs, double* x, double diag_scale, bool transpose, double tol, int max_iter);
  void eval_psi_and_vpsi(const ExtBasis& orb, const double* d_dm_sph, const double* d_x_sol, double* d_psi_out,
                         double* d_vpsi_out) const;

  int natm() const { return natm_; }
  int lmax() const { return lmax_; }
  int nlm() const { return nlm_; }
  int nexposed() const { return nexp_; }
  int last_iters() const { return last_iters_; }
  double last_residual() const { return last_res_; }

 private:
  void free_cavity();
  void free_vol_grid();

  Device& dev_;
  bool is_ddpcm_ = false;
  int natm_ = 0;
  int nleb_ = 0;
  int lmax_ = 6;
  int nlm_ = 49;
  int nexp_ = 0;
  int nnbr_ = 0;  // total directed overlapping neighbor pairs (j, k)
  double eta_ = 0.1;
  double eps_ = 78.3553;
  double f_eps_ = 0.0;
  bool has_guess_ = false;
  int last_iters_ = 0;
  double last_res_ = 0.0;

  // Host copies kept for lightweight control & setup
  std::vector<double> h_atom_coords_, h_atom_charges_, h_atom_radii_;
  std::vector<double> h_leb_xyz_, h_leb_w_, h_ylm_1sph_;
  std::vector<int> h_nbr_row_ptr_, h_nbr_col_idx_;
  std::vector<int> h_nbr_t_row_ptr_, h_nbr_t_col_idx_, h_nbr_t_blk_idx_;

  // Device cavity & sparse O(N) operator buffers
  double* d_atom_coords_ = nullptr;
  double* d_atom_charges_ = nullptr;
  double* d_atom_radii_ = nullptr;
  double* d_leb_xyz_ = nullptr;     // nleb x 3
  double* d_leb_w_ = nullptr;       // nleb
  double* d_ylm_1sph_ = nullptr;    // nlm x nleb (row-major [lm, n])
  double* d_ui_ = nullptr;          // natm x nleb
  double* d_fi_ = nullptr;          // natm x nleb
  double* d_exp_coords_ = nullptr;  // nexp x 3
  int* d_exp_atom_ = nullptr;       // nexp
  int* d_exp_leb_ = nullptr;        // nexp
  double* d_v_nuc_exp_ = nullptr;   // nexp

  double* d_L_diag_ = nullptr;     // natm x nlm
  double* d_L_blocks_ = nullptr;   // nnbr x nlm x nlm (row-major [blk][lm][l'm'])
  double* d_D_diag_ = nullptr;     // natm x nlm x nlm (ddPCM only)
  double* d_D_blocks_ = nullptr;   // nnbr x nlm x nlm (ddPCM only)
  int* d_nbr_row_ptr_ = nullptr;   // natm + 1
  int* d_nbr_col_idx_ = nullptr;   // nnbr
  int* d_nbr_t_row_ptr_ = nullptr; // natm + 1 (transpose CSR)
  int* d_nbr_t_col_idx_ = nullptr; // nnbr
  int* d_nbr_t_blk_idx_ = nullptr; // nnbr

  // Persistent converged multipole vectors
  double* d_phi_ = nullptr;    // natm x nlm
  double* d_psi_ = nullptr;    // natm x nlm
  double* d_x_sol_ = nullptr;  // natm x nlm (L X = phi_eff)
  double* d_s_adj_ = nullptr;  // natm x nlm (L^T S = psi)
  double* d_s_eff_ = nullptr;  // natm x nlm (adjoint weights for Phi)
  double* d_q_surf_ = nullptr; // nexp (effective surface charges for GIAO/grad)

  // Volume quadrature grid on device
  int ngrid_ = 0;
  double* d_g_coords_ = nullptr;   // ngrid x 3
  double* d_g_weights_ = nullptr;  // ngrid
  double* d_g_vol_ = nullptr;      // ngrid (optional)
  double* d_radii_a_ = nullptr;    // natm x natm (optional)
  int* d_g_owner_ = nullptr;       // ngrid
  double* d_fak_pol_ = nullptr;    // ngrid x nlm (row-major [g, lm])
};

// ========================================================================================================
// GtoPe: Variational GPU Thole-Damped Induced-Dipole Polarizable Embedding
// ========================================================================================================

class GtoPe {
 public:
  explicit GtoPe(Device& dev) : dev_(dev) {}
  ~GtoPe();
  GtoPe(const GtoPe&) = delete;
  GtoPe& operator=(const GtoPe&) = delete;

  // Sets MM sites for Thole-damped induced-dipole polarization (Olsen, Aidas, Kongsted 2010; Thole 1981).
  // coords: (nsites, 3) Bohr; charges: (nsites) e (nullable); perm_dipoles: (nsites, 3) e*Bohr (nullable);
  // alphas_pol: (nsites) isotropic OR (nsites, 6) symmetric (xx,xy,xz,yy,yz,zz) in Bohr^3;
  // mol_ids: optional (nsites) molecule IDs to exclude intramolecular polarization (nullable = no exclusions);
  // thole_a: exponential Thole damping parameter (default 2.1304, van Duijnen & Swart 1998).
  void setup(int nsites, const double* coords, const double* charges, const double* perm_dipoles,
             const double* alphas_pol, bool aniso, double thole_a = 2.1304, const int* mol_ids = nullptr,
             bool damp_perm = true);

  // Solves (alpha^-1 - T_Thole) mu_ind = E_QM + E_perm on GPU via block-3x3 Jacobi-CG.
  // d_e_qm: device (nsites, 3) total QM electric field (nuclear + electronic);
  // d_mu_ind_out: device (nsites, 3) converged induced dipoles (also cached internally).
  // Returns variational induction energy E_ind = -0.5 * sum_a mu_ind_a . (E_QM_a + E_perm_a).
  double solve(const double* d_e_qm, double* d_mu_ind_out, double tol = 1e-12, int max_iter = 200);

  // Exact variational MM nuclear gradient (nsites, 3) on GPU (overwritten):
  //   d(E_QM-perm + E_ind)/dR_a = -q_a E_QM_a + H_QM_a (p_perm_a + mu_ind_a)
  //                             + Thole induced-induced & permanent-induced pair gradients.
  // d_e_qm: device (nsites, 3) total QM field; d_hess_qm: device (nsites, 6) total QM Hessian d_i d_j Phi_QM.
  void grad_mm(const double* d_e_qm, const double* d_hess_qm, double* d_grad_mm_out) const;

  // Public for device lambdas.
  void apply_A(const double* mu, double* out) const;
  void apply_precond(const double* r, double* z) const;

  int nsites() const { return nsites_; }
  int last_iters() const { return last_iters_; }
  double last_residual() const { return last_res_; }
  const double* d_mu_ind() const { return d_mu_ind_; }
  const double* d_e_perm() const { return d_e_perm_; }

 private:
  void free_buffers();

  Device& dev_;
  int nsites_ = 0;
  double thole_a_ = 2.1304;
  bool damp_perm_ = true;
  bool has_guess_ = false;
  int last_iters_ = 0;
  double last_res_ = 0.0;

  double* d_coords_ = nullptr;      // nsites x 3
  double* d_charges_ = nullptr;     // nsites
  double* d_perm_dip_ = nullptr;    // nsites x 3
  double* d_alpha_sym_ = nullptr;   // nsites x 6 (xx, xy, xz, yy, yz, zz)
  double* d_alpha_inv_ = nullptr;   // nsites x 6
  double* d_alpha_iso_ = nullptr;   // nsites (1/3 tr(alpha))
  int* d_mol_ids_ = nullptr;        // nsites (optional; -1 if unused)
  double* d_e_perm_ = nullptr;      // nsites x 3
  double* d_mu_ind_ = nullptr;      // nsites x 3
};

// ========================================================================================================
// GtoProjector: V = sum_k w_k |k><k| over the occupied orbitals |k> of frozen solvent molecules
// (Huzinaga & Cantu, J. Chem. Phys. 55, 5543 (1971); loupdft/projector.py builds the orbitals)
// ========================================================================================================

class GtoProjector {
 public:
  explicit GtoProjector(Device& dev) : dev_(dev) {}
  ~GtoProjector() { release(); }
  GtoProjector(const GtoProjector&) = delete;
  GtoProjector& operator=(const GtoProjector&) = delete;

  // nmol molecules of nsh_mol shells each (same shell sequence), nocc orbitals each. c_cart (host): the orbitals in
  // Cartesian functions, (nmol, nocc, ncart_mol) C order. weights, centers (host): per orbital w_k and the center
  // (nmol * nocc, 3) of the molecule's London phase.
  void setup(const ExtBasis& orb, int nmol, int nsh_mol, std::vector<Shell> shells, const double* exps,
             const double* coefs, int nprim, int nocc, const double* c_cart, const double* weights,
             const double* centers);
  void vmat(double* d_v) const;                                                         // (nao, nao)
  void giao_h1(const ExtBasis& orb, const double* d_ao_centers, double* d_h1) const;     // (3, nao, nao) row-major
  void energies(const double* d_dm, double* d_e) const;                                 // w_k <k|D|k>, (norb)
  void grad_ao(const ExtBasis& orb, const double* d_dm, double* d_g) const;             // (nao, 3): sum per atom
  int norb() const { return nmol_ * nocc_; }

 private:
  void release();
  void half(const ExtBasis& orb, CrossWhat what, double* d_out) const;  // (nao x norb) column-major per component

  Device& dev_;
  int nmol_ = 0, nsh_mol_ = 0, nocc_ = 0, ncart_mol_ = 0, nao_ = 0;
  Shell* d_shells_ = nullptr;
  double* d_exps_ = nullptr;
  double* d_coefs_ = nullptr;
  double* d_c_ = nullptr;     // ncart_mol x nocc x nmol
  double* d_w_ = nullptr;     // norb
  double* d_cen_ = nullptr;   // norb x 3
  double* d_s_ = nullptr;     // <m|k>, nao x norb
  double* d_sw_ = nullptr;    // <m|k> w_k
};

}  // namespace ldft::gto
